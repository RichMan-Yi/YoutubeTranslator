#!/usr/bin/env python3
"""偵測 whisper 在配樂／montage 段「靜默漏聽」的區段，並補回字幕。

whisper 遇到背景音樂會把語音判為 no-speech 整段丟棄（時間碼直接跳過），
retranscribe_hallucinations.py 只處理幻覺重複、抓不到這種漏洞。

本工具用獨立的 silero-vad 找出「VAD 偵測到人聲、但 SRT 沒有字幕」的區段，再補：
  - OCR 模式（--video，有硬字幕影片最準）：OCR 那幾段畫面字幕
  - whisper 模式：切出該段音訊、關掉 no-speech 門檻重跑 whisper
  - auto（預設）：給了 --video 就 OCR，否則 whisper
  - --detect-only：只列出漏洞清單，不補（純偵測）

用法：
  python3 scripts/recover_gaps.py <whisper.srt> <vocals.wav> \
      [--video <mp4>] [--mode auto|ocr|whisper] [--min-gap 2.0] [--detect-only] [-o 輸出.srt]

輸出：<srt>.recovered.srt（原字幕 + 補回的字幕，依時間碼合併重編號）。
OCR 補回的是原文（韓文），仍需翻譯。
"""

import argparse
import os
import re
import sys
import tempfile

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srt_utils import parse_srt, sec_to_ts as ts

# retranscribe_hallucinations.py 重跑失敗時蓋的佔位符——它有可能蓋錯（該段其實是
# 被音樂干擾的對話），所以不列入「已有字幕」的覆蓋範圍，交由 VAD 仲裁：
# 真音樂 → VAD 無人聲、佔位符保留；有對話 → 當漏洞補回、佔位符撤下
PLACEHOLDER_RE = re.compile(r"^[（(]\s*(音樂|음악|music)\s*[)）]$", re.IGNORECASE)


# ---------- SRT ----------
def write_srt(cues, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, c in enumerate(sorted(cues, key=lambda x: x["start"]), 1):
            f.write(f"{i}\n{ts(c['start'])} --> {ts(c['end'])}\n{c['text']}\n\n")
    os.replace(tmp, path)  # 原子替換：當 checkpoint 用時，寫到一半被殺不留壞檔


# ---------- 區間運算 ----------
def merge_intervals(ivs, gap=0.0):
    if not ivs:
        return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def subtract(seg, covered):
    """從 seg=(s,e) 減去 covered（已排序合併的區間），回傳剩餘子區間。"""
    s, e = seg
    out = []
    for cs, ce in covered:
        if ce <= s:
            continue
        if cs >= e:
            break
        if cs > s:
            out.append((s, min(cs, e)))
        s = max(s, ce)
        if s >= e:
            break
    if s < e:
        out.append((s, e))
    return out


# ---------- VAD ----------
def vad_speech(wav_path):
    # 不用 silero 的 read_audio（走 torchcodec 會 dylib 載入失敗）；改用 soundfile 讀。
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    print("🔊 silero-vad 偵測人聲…", flush=True)
    model = load_silero_vad()
    data, sr = sf.read(wav_path)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    wav = torch.from_numpy(data).float()
    if sr != 16000:
        import torchaudio.functional as AF
        wav = AF.resample(wav, sr, 16000)
    segs = get_speech_timestamps(wav, model, sampling_rate=16000, return_seconds=True)
    return [(s["start"], s["end"]) for s in segs]


def find_gaps(cues, speech, min_gap, cue_pad=0.3):
    covered = merge_intervals([(c["start"]-cue_pad, c["end"]+cue_pad) for c in cues])
    missed = []
    for seg in speech:
        missed += subtract(seg, covered)
    missed = merge_intervals(missed, gap=1.0)          # 相鄰漏洞合併
    return [(s, e) for s, e in missed if e - s >= min_gap]


# ---------- 補洞 ----------
def recover_ocr(video, gaps, pad=1.0):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ocr_srt",
        os.path.join(os.path.dirname(__file__), "ocr_srt.py"))
    ocr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ocr)
    new = []
    for i, (s, e) in enumerate(gaps, 1):
        print(f"  OCR 補洞 {i}/{len(gaps)}：{s:.1f}~{e:.1f}s", flush=True)
        for cs, ce, text in ocr.extract(video, max(0, s-pad), e+pad, quiet=True):
            new.append({"start": cs, "end": ce, "text": text})
    return new


def recover_whisper(wav_path, gaps, pad=1.0, lang="ko"):
    # in-process 呼叫：mlx_whisper 的 ModelHolder 會快取模型，
    # 多個洞只載一次 large-v3（CLI 子行程每個洞都要冷啟動重載）
    import mlx_whisper
    sys.path.insert(0, os.path.dirname(__file__))
    from retranscribe_hallucinations import is_hallucination
    from whisper_prompt import build_prompt

    prompt = build_prompt()
    data, sr = sf.read(wav_path)

    def transcribe(clip, use_prompt):
        result = mlx_whisper.transcribe(
            clip,
            path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
            language=lang or None,
            condition_on_previous_text=False,
            no_speech_threshold=1.0,          # 關閉 no-speech 門檻：強制辨識
            compression_ratio_threshold=1.8,
            initial_prompt=(prompt or None) if use_prompt else None,
        )
        segs = []
        for seg in result["segments"]:
            text = seg["text"].strip()
            # 強制辨識最容易產幻覺，補回前先過幻覺檢查；
            # 純數字／符號（如音樂段吐出的「1」）也不是對白，直接丟
            if not text or is_hallucination(text) or not re.search(r"[^\W\d_]", text):
                continue
            segs.append({"start": seg["start"], "end": seg["end"], "text": text})
        return segs

    new = []
    for i, (s, e) in enumerate(gaps, 1):
        a, b = max(0, s-pad), e+pad
        print(f"  whisper 補洞 {i}/{len(gaps)}：{s:.1f}~{e:.1f}s", flush=True)
        with tempfile.TemporaryDirectory() as td:
            clip = os.path.join(td, "clip.wav")
            sf.write(clip, data[int(a*sr):int(b*sr)], sr)
            segs = transcribe(clip, use_prompt=True)
            # initial_prompt 在音樂背景音訊上會誘發提前終止——兩種塌陷型態：
            # ① 只吐一小段就停（覆蓋率低）② 單一 segment 蓋滿整窗但只有一句話（文字密度低）。
            # 疑似塌陷就去 prompt 重試，取辨識出較多文字者。
            cov = sum(g["end"]-g["start"] for g in segs) / max(b-a, 1e-6)
            chars = sum(len(g["text"]) for g in segs)
            density = chars / max(b-a, 1e-6)          # 正常語速 ≥2 字/秒
            if prompt and (cov < 0.4 or density < 1.5):
                retry = transcribe(clip, use_prompt=False)
                rchars = sum(len(g["text"]) for g in retry)
                if rchars > chars:
                    print(f"    prompt 塌陷（覆蓋 {cov:.0%}、密度 {density:.1f} 字/s；"
                          f"重試 {chars}→{rchars} 字），改用無 prompt 結果", flush=True)
                    segs = retry
        for g in segs:
            new.append({"start": g["start"]+a, "end": g["end"]+a, "text": g["text"]})
    return new


def dedup_against(new, cues, pad=0.3):
    """丟棄與現有 cue 時間重疊的補回 cue（避免 padding 造成重複）。"""
    covered = merge_intervals([(c["start"]-pad, c["end"]+pad) for c in cues])
    out = []
    for c in new:
        mid = (c["start"]+c["end"])/2
        if not any(cs <= mid <= ce for cs, ce in covered):
            out.append(c)
    return out


def clean_recovered(new):
    """只清理補回的 OCR 碎片（合併閃動重複、去短噪）。
    ⚠️ 只能套在補回段——clean_srt 的短句／雜訊過濾若套到 whisper 全文會誤刪對白。"""
    if not new:
        return new
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_srt",
        os.path.join(os.path.dirname(__file__), "clean_srt.py"))
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    ents = [{"start": c["start"], "end": c["end"], "text": c["text"]} for c in new]
    ents = cs.clean_entries(ents, min_duration=0.3)
    ents = cs.merge_entries(ents, gap_threshold=1.2, sim_threshold=0.50)
    ents = [e for e in ents if not cs.is_noise(e["text"])]
    return ents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("srt")
    ap.add_argument("wav")
    ap.add_argument("--video", help="OCR 模式用的影片檔")
    ap.add_argument("--mode", choices=["auto", "ocr", "whisper"], default="auto")
    ap.add_argument("--min-gap", type=float, default=2.0, help="漏洞最短秒數（預設 2.0）")
    ap.add_argument("--lang", default="ko", help="whisper 補洞語言代碼（如 ko、ja）")
    ap.add_argument("--detect-only", action="store_true", help="只列漏洞、不補")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()

    all_cues = parse_srt(args.srt)
    cues, placeholders = [], []
    for c in all_cues:
        (placeholders if PLACEHOLDER_RE.match(c["text"].strip()) else cues).append(c)
    if placeholders:
        print(f"ℹ️ {len(placeholders)} 條（音樂）佔位符不列入覆蓋範圍，交由 VAD 仲裁")
    speech = vad_speech(args.wav)
    gaps = find_gaps(cues, speech, args.min_gap)

    total = sum(e-s for s, e in gaps)
    print(f"\n📊 現有 {len(all_cues)} 條字幕；偵測到 {len(gaps)} 個漏洞，共 {total:.1f}s：")
    for s, e in gaps:
        print(f"   {ts(s)} → {ts(e)}  （{e-s:.1f}s）")

    if args.detect_only or not gaps:
        if not gaps:
            print("✅ 無漏洞。")
        return

    mode = args.mode
    if mode == "auto":
        mode = "ocr" if args.video else "whisper"
    if mode == "ocr" and not args.video:
        sys.exit("❌ OCR 模式需要 --video")

    print(f"\n🩹 補洞模式：{mode}")
    new = recover_ocr(args.video, gaps) if mode == "ocr" else recover_whisper(args.wav, gaps, lang=args.lang)
    new = dedup_against(new, cues)
    if mode == "ocr":
        new = clean_recovered(new)   # 合併 OCR 閃動碎片（只清補回段，原字幕不動）
    print(f"➕ 補回 {len(new)} 條字幕")

    # 佔位符若被補回內容覆蓋，代表原本蓋掉的是真對話 → 撤下；否則保留（真音樂）
    kept = [p for p in placeholders
            if not any(n["start"] < p["end"] and n["end"] > p["start"] for n in new)]
    if len(kept) < len(placeholders):
        print(f"🗑 撤下 {len(placeholders)-len(kept)} 條被補回內容覆蓋的（音樂）佔位符")

    out = args.output or (os.path.splitext(args.srt)[0] + ".recovered.srt")
    write_srt(cues + kept + new, out)
    print(f"✅ 合併輸出 → {out}（{len(cues)+len(kept)+len(new)} 條）")


if __name__ == "__main__":
    main()

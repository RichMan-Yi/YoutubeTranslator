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
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf


# ---------- SRT ----------
def parse_srt(path):
    blocks = re.split(r"\n\n+", Path(path).read_text(encoding="utf-8").strip())
    cues = []
    for b in blocks:
        lines = b.strip().splitlines()
        if len(lines) < 3:
            continue
        m = re.search(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)", lines[1])
        if not m:
            continue
        g = list(map(int, m.groups()))
        st = g[0]*3600+g[1]*60+g[2]+g[3]/1000
        en = g[4]*3600+g[5]*60+g[6]+g[7]/1000
        cues.append({"start": st, "end": en, "text": "\n".join(lines[2:]).strip()})
    return cues


def ts(s):
    h=int(s//3600); m=int(s%3600//60); sec=int(s%60); ms=int(round((s-int(s))*1000))
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def write_srt(cues, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(sorted(cues, key=lambda x: x["start"]), 1):
            f.write(f"{i}\n{ts(c['start'])} --> {ts(c['end'])}\n{c['text']}\n\n")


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


def recover_whisper(wav_path, gaps, pad=1.0, lang="Korean"):
    data, sr = sf.read(wav_path)
    try:
        prompt = subprocess.check_output(
            ["python3", os.path.join(os.path.dirname(__file__), "whisper_prompt.py")],
            text=True).strip()
    except Exception:
        prompt = ""
    new = []
    for i, (s, e) in enumerate(gaps, 1):
        a, b = max(0, s-pad), e+pad
        print(f"  whisper 補洞 {i}/{len(gaps)}：{s:.1f}~{e:.1f}s", flush=True)
        with tempfile.TemporaryDirectory() as td:
            clip = os.path.join(td, "clip.wav")
            sf.write(clip, data[int(a*sr):int(b*sr)], sr)
            cmd = ["mlx_whisper", clip,
                   "--model", "mlx-community/whisper-large-v3-mlx",
                   "--output-format", "srt", "--output-dir", td,
                   "--condition-on-previous-text", "False",
                   "--no-speech-threshold", "1.0",           # 關閉 no-speech 門檻：強制辨識
                   "--compression-ratio-threshold", "1.8"]
            if lang:
                cmd += ["--language", lang]
            if prompt:
                cmd += ["--initial-prompt", prompt]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            srt = os.path.join(td, "clip.srt")
            if os.path.exists(srt):
                for c in parse_srt(srt):
                    new.append({"start": c["start"]+a, "end": c["end"]+a, "text": c["text"]})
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
    ap.add_argument("--lang", default="Korean", help="whisper 補洞語言")
    ap.add_argument("--detect-only", action="store_true", help="只列漏洞、不補")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()

    cues = parse_srt(args.srt)
    speech = vad_speech(args.wav)
    gaps = find_gaps(cues, speech, args.min_gap)

    total = sum(e-s for s, e in gaps)
    print(f"\n📊 現有 {len(cues)} 條字幕；偵測到 {len(gaps)} 個漏洞，共 {total:.1f}s：")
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

    out = args.output or (os.path.splitext(args.srt)[0] + ".recovered.srt")
    write_srt(cues + new, out)
    print(f"✅ 合併輸出 → {out}（{len(cues)+len(new)} 條）")


if __name__ == "__main__":
    main()

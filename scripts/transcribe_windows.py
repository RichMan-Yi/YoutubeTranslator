#!/usr/bin/env python3
"""只對「參考字幕出現的時間窗」跑 whisper 聽寫，跳過其餘段落。

用途：演唱會等長片，官方硬字幕（OCR 產出）只出現在 ment／談話段——
字幕出現處＝值得聽寫的地方。以它為地圖做選擇性聽寫：
  - 避開純音樂段的 whisper 幻覺（不聽就不會錯）
  - 2 小時演唱會實際要聽的可能只有 20~40 分鐘，大幅省時

用法：
    python3 scripts/transcribe_windows.py <參考.srt> <audio.wav> \
        [--language ja] [--pad 1.5] [--merge-gap 6.0] [--prompt "詞1, 詞2."] [-o 輸出.srt]

輸出 <audio>.windows.srt：只含時間窗內的聽寫（原語言），時間碼為全片絕對時間。
後續接 translate_srt.py（可用 --ref 帶回參考字幕做雙來源融合翻譯）。
"""

import argparse
import os
import sys
import tempfile

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srt_utils import parse_srt, sec_to_ts
from recover_gaps import merge_intervals, write_srt
from retranscribe_hallucinations import is_hallucination


def windows_from_srt(ref_path, pad, merge_gap, min_len=1.0):
    """參考字幕 → 合併後的時間窗清單 [(start, end)]。"""
    cues = parse_srt(ref_path)
    ivs = [(max(0.0, c["start"] - pad), c["end"] + pad) for c in cues]
    return [(s, e) for s, e in merge_intervals(ivs, gap=merge_gap) if e - s >= min_len]


_DEMUCS = None


def _demucs_vocals(clip, sr):
    """對單一窗口的音訊做人聲分離，回傳同採樣率的 vocals（mono numpy）。
    按窗分段跑的原因：demucs 就算 split=True，整條輸入/輸出張量仍全駐 RAM，
    2 小時以上長片會把 16GB 撐爆；按窗口切每段只有幾分鐘，記憶體有界。"""
    global _DEMUCS
    import torch
    import torchaudio.functional as TF
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    if _DEMUCS is None:
        _DEMUCS = get_model("htdemucs")
        _DEMUCS.eval()
    model = _DEMUCS
    wav = torch.from_numpy(clip.T).float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0).repeat(2, 1)
    wav = wav.unsqueeze(0)
    if sr != model.samplerate:
        wav = TF.resample(wav.squeeze(0), sr, model.samplerate).unsqueeze(0)
    with torch.no_grad():
        sources = apply_model(model, wav, split=True, overlap=0.25)
    vocals = sources[0, model.sources.index("vocals")].mean(0)
    return TF.resample(vocals, model.samplerate, sr).numpy()


def transcribe_windows(wav_path, windows, language, prompt="", demucs=False,
                       checkpoint_path=None, carry=None):
    """逐窗聽寫。checkpoint_path：每完成一個窗口就落盤（防長跑中途被殺全滅）。"""
    import mlx_whisper  # ModelHolder 會快取模型，多窗只載一次

    data, sr = sf.read(wav_path)
    cues = list(carry or [])
    total = sum(e - s for s, e in windows)
    done = 0.0
    for i, (s, e) in enumerate(windows, 1):
        print(f"  窗口 {i}/{len(windows)}：{sec_to_ts(s)} → {sec_to_ts(e)}"
              f"（{e-s:.0f}s，累計 {100*done/max(total,1):.0f}%）", flush=True)
        with tempfile.TemporaryDirectory() as td:
            clip = os.path.join(td, "clip.wav")
            clip_data = data[int(s*sr):int(e*sr)]
            if demucs:
                clip_data = _demucs_vocals(clip_data, sr)
            sf.write(clip, clip_data, sr)
            result = mlx_whisper.transcribe(
                clip,
                path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
                language=language or None,
                condition_on_previous_text=False,
                no_speech_threshold=0.3,
                compression_ratio_threshold=1.8,
                initial_prompt=prompt or None,
            )
        for seg in result["segments"]:
            text = seg["text"].strip()
            if not text or is_hallucination(text):
                continue
            cues.append({"start": seg["start"] + s, "end": seg["end"] + s, "text": text})
        done += e - s
        if checkpoint_path:
            write_srt(cues, checkpoint_path)
    return cues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_srt", help="參考字幕（決定聽寫時間窗，如 OCR 英文硬字幕）")
    ap.add_argument("wav")
    ap.add_argument("--language", default="ja", help="whisper 語言代碼（ja、ko…）")
    ap.add_argument("--pad", type=float, default=1.5, help="每窗前後外擴秒數（預設 1.5）")
    ap.add_argument("--merge-gap", type=float, default=6.0,
                    help="相鄰窗間隔小於此秒數則合併（預設 6.0）")
    ap.add_argument("--prompt", default="", help="whisper initial prompt（專有名詞）")
    ap.add_argument("--demucs", action="store_true",
                    help="每個窗口先做人聲分離再聽寫（長片替代全片 demucs，記憶體有界）")
    ap.add_argument("--resume", action="store_true",
                    help="輸出檔已存在時，跳過已完成的窗口續跑")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()

    windows = windows_from_srt(args.ref_srt, args.pad, args.merge_gap)
    total = sum(e - s for s, e in windows)
    print(f"🗺  {len(windows)} 個時間窗，共 {total/60:.1f} 分鐘（來自 {args.ref_srt}）")
    if not windows:
        sys.exit("❌ 參考字幕沒有可用時間窗")

    out = args.output or (os.path.splitext(args.wav)[0] + ".windows.srt")
    carry = []
    if args.resume and os.path.exists(out):
        prev = parse_srt(out)
        if prev:
            last = max(c["end"] for c in prev)
            skip = [w for w in windows if w[1] <= last + 0.5]
            windows = [w for w in windows if w[1] > last + 0.5]
            carry = [{"start": c["start"], "end": c["end"], "text": c["text"]} for c in prev]
            print(f"▶️ 續跑：沿用 {len(carry)} 條、跳過 {len(skip)} 個已完成窗口，剩 {len(windows)} 個")

    cues = transcribe_windows(args.wav, windows, args.language, args.prompt,
                              demucs=args.demucs, checkpoint_path=out, carry=carry)
    write_srt(cues, out)
    print(f"✅ 聽寫 {len(cues)} 條 → {out}")


if __name__ == "__main__":
    main()

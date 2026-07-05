#!/usr/bin/env python3
"""分塊全片 demucs 人聲分離——長片（>40 分鐘）唯一安全的全片作法。

apply_model(split=True) 只限制模型運算記憶體，整條輸入／輸出張量仍全駐 RAM
（四軌 ≈85MB/分鐘，2 小時直接撐爆 16GB）。本工具分塊處理：
  - 每塊預設 10 分鐘，前後各多讀 overlap 秒
  - 相鄰塊在 overlap 區線性 crossfade，避免邊界爆音
  - 逐塊寫檔（記憶體有界；每塊峰值 ≈3GB）

用法：
    python3 scripts/demucs_chunked.py <in.wav> [-o vocals.wav] [--chunk 600] [--overlap 4]

輸出與輸入同採樣率的 mono 人聲 wav（whisper 直接可用）。
"""

import argparse
import os
import time

import numpy as np
import soundfile as sf

_MODEL = None


def _demucs_vocals(clip, sr):
    """單塊人聲分離（與 transcribe_windows 相同邏輯），回傳同採樣率 mono numpy。"""
    global _MODEL
    import torch
    import torchaudio.functional as TF
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    if _MODEL is None:
        _MODEL = get_model("htdemucs")
        _MODEL.eval()
    model = _MODEL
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


def process(in_path, out_path, chunk_s=600, overlap_s=4.0):
    info = sf.info(in_path)
    sr, total = info.samplerate, info.frames
    chunk = int(chunk_s * sr)
    ov = int(overlap_s * sr)
    n_chunks = (total + chunk - 1) // chunk
    print(f"🎚 {total/sr/60:.1f} 分鐘 @ {sr}Hz → {n_chunks} 塊（每塊 {chunk_s}s、overlap {overlap_s}s）")

    fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
    prev_tail = None  # 前一塊對 [e_prev, e_prev+ov) 的渲染，供 crossfade

    with sf.SoundFile(out_path, "w", samplerate=sr, channels=1, subtype="PCM_16") as out:
        for i in range(n_chunks):
            s, e = i * chunk, min((i + 1) * chunk, total)
            rs, re_ = max(0, s - ov), min(total, e + ov)
            data, _ = sf.read(in_path, start=rs, stop=re_, dtype="float64")
            t0 = time.time()
            v = _demucs_vocals(data, sr)
            # 對齊 read 區偏移，取本塊 core
            core = v[s - rs: s - rs + (e - s)].astype(np.float32)
            if prev_tail is not None and len(core) >= ov:
                n = min(ov, len(prev_tail), len(core))
                core[:n] = prev_tail[:n] * (1 - fade_in[:n]) + core[:n] * fade_in[:n]
            # 保存本塊對 [e, e+ov) 的渲染給下一塊 crossfade
            prev_tail = v[e - rs: e - rs + ov].astype(np.float32) if re_ > e else None
            out.write(core)
            print(f"  塊 {i+1}/{n_chunks}（{s/sr:.0f}~{e/sr:.0f}s）"
                  f" {time.time()-t0:.0f}s，{(e-s)/sr/(time.time()-t0):.1f}x 即時", flush=True)
    print(f"✅ 輸出 {out_path}（{total/sr:.1f}s）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("-o", "--output")
    ap.add_argument("--chunk", type=float, default=600, help="每塊秒數（預設 600）")
    ap.add_argument("--overlap", type=float, default=4.0, help="邊界 crossfade 秒數（預設 4）")
    args = ap.parse_args()
    out = args.output or (os.path.splitext(args.wav)[0] + ".vocals.wav")
    process(args.wav, out, args.chunk, args.overlap)


if __name__ == "__main__":
    main()

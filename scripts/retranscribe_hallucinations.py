#!/usr/bin/env python3
"""
retranscribe_hallucinations.py - 偵測 SRT 幻覺區段，切出對應音訊重新轉錄

用法：
    python3 retranscribe_hallucinations.py <input.srt> <audio.wav> [--language ko]

流程：
    1. 偵測幻覺字幕（空格分詞重複 ≥8 次，或無空格的連續重複片段）
    2. 將連續幻覺區段的時間範圍（前後各加 1 秒）用 ffmpeg 切出
    3. 對切出的音訊單獨重跑 whisper（短片段通常不會再卡進重複循環）
    4. 將新結果的時間碼平移後接回字幕，輸出 <stem>.fixed.srt
    5. 若重跑後仍是幻覺，該段以單條（音樂）取代
"""

import re
import sys
import subprocess
import tempfile
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))
from whisper_prompt import build_prompt  # 與語音辨識步驟共用 glossary 的專有名詞提示
from srt_utils import parse_srt, ts_to_sec as t2s, sec_to_ts as s2t

HAL_THRESH = 8    # 重複次數門檻
PAD = 1.0         # 切音訊時前後各留的秒數


def is_hallucination(text: str) -> bool:
    """偵測幻覺：空格分詞重複，或無空格的連續重複片段（如 어머어머어머…）"""
    tokens = text.split()
    if len(tokens) >= HAL_THRESH:
        _, count = Counter(tokens).most_common(1)[0]
        if count >= HAL_THRESH:
            return True
    compact = text.replace(" ", "")
    return bool(re.search(r"(.{1,6}?)\1{%d,}" % (HAL_THRESH - 1), compact))


def retranscribe(audio: str, start: float, end: float, language: str,
                 initial_prompt: str = "",
                 clamp: tuple[float, float] | None = None) -> list[dict]:
    """切出 [start, end] 音訊重跑 whisper，回傳平移回原時間軸的 segments。
    clamp=(lo, hi)：時間碼裁到此區間內（丟棄幾乎整段落在 pad 區、
    重複聽到鄰居 cue 內容的 segment）。"""
    import mlx_whisper

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        clip = tmp.name
    subprocess.run(
        ["ffmpeg", "-i", audio, "-ss", str(start), "-to", str(end),
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", clip, "-y"],
        check=True, capture_output=True,
    )
    try:
        result = mlx_whisper.transcribe(
            clip,
            path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
            language=language or None,
            condition_on_previous_text=False,
            no_speech_threshold=0.3,
            compression_ratio_threshold=1.8,
            initial_prompt=initial_prompt or None,
        )
    finally:
        Path(clip).unlink(missing_ok=True)

    lo, hi = clamp if clamp else (start, end)
    segments = []
    for seg in result["segments"]:
        text = seg["text"].strip()
        if not text or is_hallucination(text):
            continue
        s = max(seg["start"] + start, lo)
        e = min(seg["end"] + start, hi)
        if e - s < 0.2:  # 幾乎整段落在 pad 區 → 是鄰居 cue 已有的內容
            continue
        segments.append({"time": f"{s2t(s)} --> {s2t(e)}", "text": text})
    return segments


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print("用法：python3 retranscribe_hallucinations.py <input.srt> <audio.wav> [--language ko]")
        sys.exit(1)
    srt_path, audio_path = args[0], args[1]
    language = "ko"
    if "--language" in sys.argv:
        language = sys.argv[sys.argv.index("--language") + 1]

    entries = parse_srt(srt_path)
    flags = [is_hallucination(e["text"]) for e in entries]
    n_hal = sum(flags)
    print(f"📝 字幕 {len(entries)} 條，偵測到幻覺 {n_hal} 條")
    if n_hal == 0:
        print("✅ 無幻覺，不需處理")
        sys.exit(0)

    initial_prompt = build_prompt()  # 與步驟 5 共用的專有名詞提示
    if initial_prompt:
        print(f"📖 套用術語提示：{initial_prompt}")

    output = []
    i = 0
    while i < len(entries):
        if not flags[i]:
            output.append(entries[i])
            i += 1
            continue
        # 連續幻覺區段
        j = i
        while j < len(entries) and flags[j]:
            j += 1
        hal_start = t2s(entries[i]["time"].split("-->")[0].strip())
        hal_end = t2s(entries[j - 1]["time"].split("-->")[1].strip())
        seg_start = max(0.0, hal_start - PAD)
        seg_end = hal_end + PAD
        print(f"🔁 重聽 {s2t(seg_start)} → {s2t(seg_end)}（{j - i} 條幻覺）…")
        new_segs = retranscribe(audio_path, seg_start, seg_end, language, initial_prompt,
                                clamp=(hal_start, hal_end))
        # 音樂背景片段的解碼常觸發溫度回退（採樣、非確定性），單次重跑可能整段
        # 又塌成幻覺被濾光；initial_prompt 也會誘發提前終止（同 recover_gaps 的坑）。
        # 給（音樂）定論前先「去 prompt」再試一次，取文字較多者。
        chars = sum(len(s["text"]) for s in new_segs)
        if chars < (hal_end - hal_start) * 1.5:
            print("   ↳ 結果過少，去 prompt 重試…")
            retry = retranscribe(audio_path, seg_start, seg_end, language, "",
                                 clamp=(hal_start, hal_end))
            if sum(len(s["text"]) for s in retry) > chars:
                new_segs = retry
        if new_segs:
            print(f"   ↳ 救回 {len(new_segs)} 條")
            output.extend(new_segs)
        else:
            print("   ↳ 仍無有效內容，標為（音樂）")
            output.append({
                "time": f"{s2t(hal_start)} --> {s2t(hal_end)}",
                "text": "（音樂）",
            })
        i = j

    output.sort(key=lambda e: t2s(e["time"].split("-->")[0].strip()))
    out_path = re.sub(r"\.srt$", "", srt_path) + ".fixed.srt"
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, e in enumerate(output, 1):
            f.write(f"{idx}\n{e['time']}\n{e['text']}\n\n")
    print(f"\n✅ 完成：{out_path}（{len(output)} 條）")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract hardcoded Korean subtitles from video using macOS Vision OCR."""

import sys
import cv2
import numpy as np
import tempfile
import os
import re
from pathlib import Path

import Quartz
import Vision
from Foundation import NSURL


def ocr_with_vision(img_array):
    """OCR a numpy BGR image using macOS Vision framework."""
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, img_array)
    tmp.close()
    try:
        url = NSURL.fileURLWithPath_(tmp.name)
        src = Quartz.CGImageSourceCreateWithURL(url, None)
        cg_image = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
        if cg_image is None:
            return ""

        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(True)
        request.setRecognitionLanguages_(["ko", "en"])

        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, {})
        success, _ = handler.performRequests_error_([request], None)

        if not success or not request.results():
            return ""

        lines = []
        for obs in request.results():
            candidates = obs.topCandidates_(1)
            if candidates and candidates[0].confidence() > 0.3:
                lines.append(candidates[0].string())
        return " ".join(lines).strip()
    finally:
        os.unlink(tmp.name)


def is_subtitle_text(text):
    """Return True if text looks like subtitle content (has Korean chars, not garbage)."""
    if not text:
        return False
    korean = len(re.findall(r"[가-힣]", text))
    total = len(re.sub(r"\s", "", text))
    return total >= 2 and korean / max(total, 1) >= 0.3


def texts_are_same(a, b):
    """Fuzzy match: same if normalized texts match."""
    def normalize(t):
        return re.sub(r"\s+", "", t)
    return normalize(a) == normalize(b)


def extract_subtitles(video_path, fps_sample=3, subtitle_ratio=0.20, x_skip_ratio=0.12):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Cannot open: {video_path}")

    total_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(total_fps / fps_sample))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    subtitle_y = int(height * (1 - subtitle_ratio))
    x_start = int(width * x_skip_ratio)

    print(f"Video: {width}x{height} @ {total_fps:.1f}fps, {total_frames} frames")
    print(f"Sampling every {frame_step} frames, subtitle zone y>{subtitle_y} x>{x_start}")

    segments = []
    current_text = ""
    current_start = None
    current_end = None

    frame_idx = 0
    processed = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            timestamp = frame_idx / total_fps

            # Crop subtitle zone, skip noisy left edge
            crop = frame[subtitle_y:, x_start:]

            # Upscale for better OCR
            scale = 3
            large = cv2.resize(crop, (crop.shape[1] * scale, crop.shape[0] * scale),
                               interpolation=cv2.INTER_CUBIC)

            text = ocr_with_vision(large)

            # Filter to subtitle-like content only
            if not is_subtitle_text(text):
                text = ""

            if text and texts_are_same(text, current_text):
                current_end = timestamp
            elif text:
                if current_text:
                    segments.append((current_start, current_end + 1.0 / fps_sample, current_text))
                current_text = text
                current_start = timestamp
                current_end = timestamp
            else:
                if current_text:
                    segments.append((current_start, current_end + 1.0 / fps_sample, current_text))
                current_text = ""
                current_start = None
                current_end = None

            processed += 1
            if processed % 30 == 0:
                pct = 100 * frame_idx / total_frames
                print(f"  {timestamp:.1f}s ({pct:.0f}%) — last: {text!r:.60}", flush=True)

        frame_idx += 1

    if current_text:
        segments.append((current_start, current_end + 1.0 / fps_sample, current_text))

    cap.release()
    return segments


def seconds_to_srt(s):
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int((s % 1) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def write_srt(segments, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for i, (start, end, text) in enumerate(segments, 1):
            f.write(f"{i}\n{seconds_to_srt(start)} --> {seconds_to_srt(end)}\n{text}\n\n")
    print(f"\nWrote {len(segments)} entries to {output_path}")


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else "건더기 1도 없는 편식짬뽕.mp4"
    output = sys.argv[2] if len(sys.argv) > 2 else "ocr_raw.srt"

    segments = extract_subtitles(video, fps_sample=3)
    write_srt(segments, output)

    print("\nFirst 15 segments:")
    for s, e, t in segments[:15]:
        print(f"  [{seconds_to_srt(s)} --> {seconds_to_srt(e)}] {t}")

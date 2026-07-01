#!/usr/bin/env python3
"""從影片的硬字幕（burned-in subtitle）用 macOS Vision OCR 抽出 SRT。

針對「白字＋半透明黑底、置中於畫面下方」的韓文硬字幕設計。
三重雜訊過濾：① 只辨識 ko-KR ② 文字框需置中 ③ 文字框背景需為暗色（黑底框），
可擋掉背景遊戲機標籤、角落 logo、置中貼圖／promo 文字。

用法：
    python3 scripts/ocr_srt.py "<影片檔>" [輸出.srt]

輸出原始韓文 SRT（翻譯前請人工快速校對 OCR 錯字），再接 scripts/translate_srt.py。
"""

import sys
import os
import re
import tempfile

import cv2
import numpy as np
import Quartz
import Vision
from Foundation import NSURL


# ---- 可調參數（皆可用環境變數覆蓋，方便不同影片版面）----------------------
_env = lambda k, d: type(d)(os.environ[k]) if k in os.environ else d
SAMPLE_FPS = _env("OCR_SAMPLE_FPS", 3.0)     # 每秒取樣影格數（越高時間碼越準、越慢）
BAND_RATIO = _env("OCR_BAND_RATIO", 0.25)    # 從畫面底部往上取多少比例當字幕帶
UPSCALE = _env("OCR_UPSCALE", 3)             # OCR 前放大倍率（小字提升辨識）
CX_LO = _env("OCR_CX_LO", 0.20)              # 文字框水平中心下限（置中字幕）
CX_HI = _env("OCR_CX_HI", 0.80)              # 文字框水平中心上限
DARK_LUMA = _env("OCR_DARK_LUMA", 70)        # 「暗像素」亮度上限（0–255）
DARK_FRAC_MIN = _env("OCR_DARK_FRAC_MIN", 0.35)  # 黑底框暗像素比例下限；設 0 停用黑底過濾
KOREAN_RATIO_MIN = _env("OCR_KOREAN_RATIO_MIN", 0.3)  # 韓文字比例下限（濾符號／拉丁雜訊）
LANG = _env("OCR_LANG", "ko-KR")             # Vision 辨識語言
MIN_CHARS = _env("OCR_MIN_CHARS", 2)         # 去空白後最少字數
CONF_MIN = _env("OCR_CONF_MIN", 0.3)         # Vision 候選信心下限
CX_RANGE = (CX_LO, CX_HI)
# --------------------------------------------------------------------------


def _ocr(img_bgr):
    """對 BGR numpy 影像做 Vision OCR，回傳 [(cx, cy, bbox_norm, text)]。
    bbox 為 Vision 正規化座標（原點左下）。"""
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, img_bgr)
    tmp.close()
    try:
        url = NSURL.fileURLWithPath_(tmp.name)
        src = Quartz.CGImageSourceCreateWithURL(url, None)
        cg = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
        if cg is None:
            return []
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(True)
        req.setRecognitionLanguages_([LANG])  # 只認指定語言，避免拉丁雜訊
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, {})
        ok, _ = handler.performRequests_error_([req], None)
        if not ok or not req.results():
            return []
        out = []
        for obs in req.results():
            cand = obs.topCandidates_(1)
            if not cand or cand[0].confidence() < CONF_MIN:
                continue
            bb = obs.boundingBox()
            cx = bb.origin.x + bb.size.width / 2
            cy = bb.origin.y + bb.size.height / 2
            out.append((cx, cy, bb, cand[0].string()))
        return out
    finally:
        os.unlink(tmp.name)


def _is_korean_text(text):
    korean = len(re.findall(r"[가-힣]", text))
    total = len(re.sub(r"\s", "", text))
    return total >= MIN_CHARS and korean / max(total, 1) >= KOREAN_RATIO_MIN


def _dark_background(band_bgr, bb):
    """文字框（含外擴邊界）周邊是否為暗色黑底框。band 原點左上，bb 正規化原點左下。"""
    h, w = band_bgr.shape[:2]
    x0 = int(bb.origin.x * w)
    x1 = int((bb.origin.x + bb.size.width) * w)
    # Vision y 原點在下，影像 y 原點在上，需翻轉
    y_top = int((1 - (bb.origin.y + bb.size.height)) * h)
    y_bot = int((1 - bb.origin.y) * h)
    pad_x = int(0.02 * w)
    pad_y = int(0.25 * (y_bot - y_top) + 2)
    x0 = max(0, x0 - pad_x); x1 = min(w, x1 + pad_x)
    y_top = max(0, y_top - pad_y); y_bot = min(h, y_bot + pad_y)
    if x1 <= x0 or y_bot <= y_top:
        return False
    region = band_bgr[y_top:y_bot, x0:x1]
    luma = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    dark_frac = np.mean(luma < DARK_LUMA)
    return dark_frac >= DARK_FRAC_MIN


def _frame_text(band_bgr):
    """回傳該影格字幕帶內、通過過濾的字幕文字（多行由上而下串接）。"""
    large = cv2.resize(band_bgr, (band_bgr.shape[1] * UPSCALE, band_bgr.shape[0] * UPSCALE),
                       interpolation=cv2.INTER_CUBIC)
    kept = []
    for cx, cy, bb, text in _ocr(large):
        if not (CX_RANGE[0] <= cx <= CX_RANGE[1]):
            continue
        if not _is_korean_text(text):
            continue
        if DARK_FRAC_MIN > 0 and not _dark_background(band_bgr, bb):
            continue  # 黑底框過濾；DARK_FRAC_MIN=0 時停用（白字無底框的影片）
        kept.append((cy, text))
    kept.sort(key=lambda b: -b[0])  # cy 大 = 視覺上方，先輸出
    return " ".join(t for _, t in kept).strip()


def _same(a, b):
    # 只比韓文字，忽略標點與空白：合併 OCR 標點抖動造成的相鄰重複，但不誤併不同句
    only = lambda t: "".join(re.findall(r"[가-힣]", t))
    return only(a) == only(b)


def extract(video_path, start=0.0, end=None, quiet=False):
    """OCR 影片字幕。可選 [start, end] 秒窗口（供補洞逐段呼叫）。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"無法開啟影片：{video_path}")
    vfps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(vfps / SAMPLE_FPS)))
    band_y = int(h * (1 - BAND_RATIO))
    start_idx = int(start * vfps)
    if start_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    if not quiet:
        print(f"影片 {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{h} @ {vfps:.1f}fps, {total} 影格")
        win = f"，窗口 {start:.1f}~{'末' if end is None else f'{end:.1f}'}s" if (start or end) else ""
        print(f"每 {step} 影格取樣（≈{SAMPLE_FPS}fps），字幕帶 y>{band_y}{win}", flush=True)

    segs = []
    cur_text, cur_start, cur_end = "", None, None
    dt = 1.0 / SAMPLE_FPS
    idx = start_idx
    processed = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = idx / vfps
        if end is not None and t > end:
            break
        if idx % step == 0:
            text = _frame_text(frame[band_y:, :])
            if text and cur_text and _same(text, cur_text):
                cur_end = t
            elif text:
                if cur_text:
                    segs.append((cur_start, cur_end + dt, cur_text))
                cur_text, cur_start, cur_end = text, t, t
            else:
                if cur_text:
                    segs.append((cur_start, cur_end + dt, cur_text))
                cur_text, cur_start, cur_end = "", None, None
            processed += 1
            if not quiet and processed % 30 == 0:
                print(f"  {t:6.1f}s ({100*idx/total:4.0f}%)  {text[:40]!r}", flush=True)
        idx += 1
    if cur_text:
        segs.append((cur_start, cur_end + dt, cur_text))
    cap.release()
    return segs


def _ts(s):
    h = int(s // 3600); m = int(s % 3600 // 60); sec = int(s % 60); ms = int(round((s - int(s)) * 1000))
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def write_srt(segs, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, (s, e, t) in enumerate(segs, 1):
            f.write(f"{i}\n{_ts(s)} --> {_ts(e)}\n{t}\n\n")
    print(f"\n寫入 {len(segs)} 條字幕 → {path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("用法：python3 scripts/ocr_srt.py <影片檔> [輸出.srt]")
    video = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(video)[0] + ".ocr.srt"
    segments = extract(video)
    write_srt(segments, out)
    print("\n前 15 條：")
    for s, e, t in segments[:15]:
        print(f"  [{_ts(s)} --> {_ts(e)}] {t}")

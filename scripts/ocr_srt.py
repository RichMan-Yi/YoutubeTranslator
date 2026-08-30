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
from collections import Counter

import cv2
import numpy as np
import objc
import Vision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srt_utils import sec_to_ts as _ts


# ---- 可調參數（皆可用環境變數覆蓋，方便不同影片版面）----------------------
_env = lambda k, d: type(d)(os.environ[k]) if k in os.environ else d
SAMPLE_FPS = _env("OCR_SAMPLE_FPS", 3.0)     # 每秒取樣影格數（越高時間碼越準、越慢）
BAND_RATIO = _env("OCR_BAND_RATIO", 0.25)    # 從畫面底部往上取多少比例當字幕帶
UPSCALE = _env("OCR_UPSCALE", 3)             # OCR 前放大倍率（小字提升辨識）
CX_LO = _env("OCR_CX_LO", 0.20)              # 文字框水平中心下限（置中字幕）
CX_HI = _env("OCR_CX_HI", 0.80)              # 文字框水平中心上限
DARK_LUMA = _env("OCR_DARK_LUMA", 70)        # 「暗像素」亮度上限（0–255）
DARK_FRAC_MIN = _env("OCR_DARK_FRAC_MIN", 0.35)  # 黑底框暗像素比例下限；設 0 停用黑底過濾
KOREAN_RATIO_MIN = _env("OCR_KOREAN_RATIO_MIN", 0.3)  # 目標文字比例下限（濾符號／其他語系雜訊）
LANG = _env("OCR_LANG", "ko-KR")             # Vision 辨識語言
MIN_CHARS = _env("OCR_MIN_CHARS", 2)         # 去空白後最少字數
CONF_MIN = _env("OCR_CONF_MIN", 0.3)         # Vision 候選信心下限
DIFF_SKIP = _env("OCR_DIFF_SKIP", 1.5)       # 字幕帶與上一取樣影格的平均灰階差低於此值 → 沿用上次 OCR 結果；設 0 停用
WATERMARK_FRAC = _env("OCR_WATERMARK_FRAC", 0.6)  # 同位置同文字出現於 ≥ 此比例取樣影格 → 判為浮水印／logo 剔除；設 >1 停用
CX_RANGE = (CX_LO, CX_HI)

# 目標文字系統（script）：比例過濾與去重比對都以此為準。
# 預設從 OCR_LANG 推斷，可用 OCR_SCRIPT 明確指定（hangul|latin|kana）。
_SCRIPT_CHARS = {
    "hangul": r"가-힣",
    "latin": r"A-Za-z0-9",
    "kana": r"぀-ヿ一-鿿",   # 假名＋漢字（日文字幕）
}
SCRIPT = _env("OCR_SCRIPT", "") or {"ko": "hangul", "en": "latin", "ja": "kana"}.get(
    LANG.split("-")[0], "hangul")
_SCRIPT_RE = re.compile(f"[{_SCRIPT_CHARS[SCRIPT]}]")
# --------------------------------------------------------------------------


def _ocr(img_bgr):
    """對 BGR numpy 影像做 Vision OCR，回傳 [(cx, cy, bbox_norm, text)]。
    bbox 為 Vision 正規化座標（原點左下）。
    影像以記憶體 PNG bytes 直接餵 Vision，不落地磁碟。
    整段包在 autorelease pool 裡：長迴圈中 ObjC 物件（CGImage、觀察結果）
    否則不會釋放，數小時的影片會緩慢漲爆記憶體、被系統 jetsam 收割。"""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return []
    with objc.autorelease_pool():
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(True)
        req.setRecognitionLanguages_([LANG])  # 只認指定語言，避免其他語系雜訊
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(buf.tobytes(), {})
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
            # bb 轉純 Python tuple 再帶出 pool，避免 ObjC 物件逃出釋放範圍
            out.append((cx, cy, (bb.origin.x, bb.origin.y, bb.size.width, bb.size.height),
                        str(cand[0].string())))
    return out


def _is_target_text(text):
    hits = len(_SCRIPT_RE.findall(text))
    total = len(re.sub(r"\s", "", text))
    return total >= MIN_CHARS and hits / max(total, 1) >= KOREAN_RATIO_MIN


def _dark_background(band_bgr, bb):
    """文字框（含外擴邊界）周邊是否為暗色黑底框。band 原點左上，
    bb 為正規化 (x, y, w, h) tuple、原點左下。"""
    h, w = band_bgr.shape[:2]
    bx, by, bw, bh = bb
    x0 = int(bx * w)
    x1 = int((bx + bw) * w)
    # Vision y 原點在下，影像 y 原點在上，需翻轉
    y_top = int((1 - (by + bh)) * h)
    y_bot = int((1 - by) * h)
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


def _frame_blocks(band_bgr):
    """回傳該影格字幕帶內、通過過濾的文字塊 [(cy, cx, text)]（cy 大＝視覺上方）。
    保留每塊的位置，供浮水印偵測（同位置同文字反覆出現）逐塊剔除。"""
    large = cv2.resize(band_bgr, (band_bgr.shape[1] * UPSCALE, band_bgr.shape[0] * UPSCALE),
                       interpolation=cv2.INTER_CUBIC)
    kept = []
    for cx, cy, bb, text in _ocr(large):
        if not (CX_RANGE[0] <= cx <= CX_RANGE[1]):
            continue
        if not _is_target_text(text):
            continue
        if DARK_FRAC_MIN > 0 and not _dark_background(band_bgr, bb):
            continue  # 黑底框過濾；DARK_FRAC_MIN=0 時停用（白字無底框的影片）
        kept.append((cy, cx, text))
    kept.sort(key=lambda b: -b[0])  # cy 大 = 視覺上方，先輸出
    return kept


def _join_blocks(blocks):
    """把 [(cy, cx, text)] 串成一條字幕文字。"""
    return " ".join(t for _, _, t in blocks).strip()


def _frame_text(band_bgr):
    """回傳該影格字幕帶內、通過過濾的字幕文字（多行由上而下串接）。"""
    return _join_blocks(_frame_blocks(band_bgr))


def _wm_key(block):
    """浮水印比對鍵：位置量化到 0.1 桶（容忍抖動）＋只比目標文字（忽略標點空白）。"""
    cy, cx, text = block
    only = "".join(_SCRIPT_RE.findall(text)).lower()
    return (round(cx, 1), round(cy, 1), only)


def _build_segments(samples, drop_keys, dt):
    """由 [(t, [blocks])] 重建字幕段落，過程中剔除 drop_keys 中的浮水印塊。
    與串流時相同的相鄰合併規則（_same），確保過濾前後段落切分一致。"""
    segs = []
    cur_text, cur_start, cur_end = "", None, None
    for t, blocks in samples:
        text = _join_blocks([b for b in blocks if _wm_key(b) not in drop_keys])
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
    if cur_text:
        segs.append((cur_start, cur_end + dt, cur_text))
    return segs


def _same(a, b):
    # 只比目標文字（忽略標點空白、拉丁不分大小寫）：
    # 合併 OCR 標點抖動造成的相鄰重複，但不誤併不同句
    only = lambda t: "".join(_SCRIPT_RE.findall(t)).lower()
    return only(a) == only(b)


def extract(video_path, start=0.0, end=None, quiet=False,
            checkpoint_path=None, carry=None):
    """OCR 影片字幕。可選 [start, end] 秒窗口（供補洞逐段呼叫）。
    checkpoint_path：每完成一條字幕就把（carry＋目前所有 segs）寫入該檔——
    長片跑數小時，行程若被系統收割（記憶體壓力 jetsam）不會全滅，可 --resume 續跑。"""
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
    carry = list(carry or [])

    def _checkpoint():
        if checkpoint_path:
            write_srt(carry + segs, checkpoint_path, quiet=True)

    cur_text, cur_start, cur_end = "", None, None
    dt = 1.0 / SAMPLE_FPS
    idx = start_idx
    processed = 0
    prev_gray, prev_blocks = None, []
    ocr_errors = 0
    samples = []              # [(t, blocks)]，供結尾浮水印偵測與過濾重建
    block_hist = Counter()    # 浮水印鍵 → 出現的取樣影格數
    while True:
        if idx % step != 0:
            # 非取樣影格只 grab（解碼不轉換），跳過 retrieve 的影像複製
            if not cap.grab():
                break
            idx += 1
            continue
        ret, frame = cap.read()
        if not ret:
            break
        t = idx / vfps
        if end is not None and t > end:
            break
        band = frame[band_y:, :]
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        # 字幕帶與上一取樣影格幾乎相同 → 沿用上次結果，省掉重複 OCR
        # （字幕通常停留 2~3 秒，@3fps 同樣內容會被取樣 6~9 次）
        if DIFF_SKIP > 0 and prev_gray is not None \
                and cv2.absdiff(gray, prev_gray).mean() < DIFF_SKIP:
            blocks = prev_blocks
        else:
            try:
                blocks = _frame_blocks(band)
            except Exception as exc:  # Vision 偶發失誤不該讓數小時的任務全滅
                ocr_errors += 1
                if ocr_errors <= 3 and not quiet:
                    print(f"  ⚠️ OCR 失誤（{t:.1f}s）：{exc}", flush=True)
                blocks = prev_blocks
        prev_gray, prev_blocks = gray, blocks
        samples.append((t, blocks))
        for k in {_wm_key(b) for b in blocks}:   # 每格每鍵只計一次
            block_hist[k] += 1
        text = _join_blocks(blocks)
        # 串流 checkpoint 用「全部塊」的文字（含潛在浮水印）：崩潰續跑的保命檔，
        # 浮水印過濾只在完整跑完時套用，不影響 --resume 的正確性
        if text and cur_text and _same(text, cur_text):
            cur_end = t
        elif text:
            if cur_text:
                segs.append((cur_start, cur_end + dt, cur_text))
                _checkpoint()
            cur_text, cur_start, cur_end = text, t, t
        else:
            if cur_text:
                segs.append((cur_start, cur_end + dt, cur_text))
                _checkpoint()
            cur_text, cur_start, cur_end = "", None, None
        processed += 1
        if not quiet and processed % 30 == 0:
            print(f"  {t:6.1f}s ({100*idx/max(total,1):4.0f}%)  {text[:40]!r}", flush=True)
        idx += 1
    if cur_text:
        segs.append((cur_start, cur_end + dt, cur_text))
        _checkpoint()
    cap.release()
    if ocr_errors and not quiet:
        print(f"⚠️ 共 {ocr_errors} 次 OCR 失誤（已沿用前一影格結果略過）")

    # 浮水印／logo 剔除：同位置同文字出現於 ≥ WATERMARK_FRAC 比例取樣影格（且 ≥10 格）→ 判為浮水印。
    # 真字幕文字持續變化，不會有單一（位置＋文字）霸佔大半影格；設 WATERMARK_FRAC>1 停用。
    n = len(samples)
    drop = set()
    if WATERMARK_FRAC <= 1 and n >= 10:
        floor = max(10, n * WATERMARK_FRAC)
        drop = {k for k, c in block_hist.items() if c >= floor and k[2]}
    if not drop:
        return carry + segs
    filtered = _build_segments(samples, drop, dt)
    if not quiet:
        print(f"🚱 浮水印剔除 {len(drop)} 種固定文字（{len(segs)}→{len(filtered)} 條）："
              f"{'、'.join(sorted({k[2] for k in drop}))[:80]}")
    return carry + filtered


def write_srt(segs, path, quiet=False):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, (s, e, t) in enumerate(segs, 1):
            f.write(f"{i}\n{_ts(s)} --> {_ts(e)}\n{t}\n\n")
    os.replace(tmp, path)  # 原子替換，checkpoint 寫到一半被殺也不會留半個檔
    if not quiet:
        print(f"\n寫入 {len(segs)} 條字幕 → {path}")


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not argv:
        sys.exit("用法：python3 scripts/ocr_srt.py <影片檔> [輸出.srt] [--resume]")
    video = argv[0]
    out = argv[1] if len(argv) > 1 else os.path.splitext(video)[0] + ".ocr.srt"

    prior, start_at = [], 0.0
    if "--resume" in sys.argv and os.path.exists(out):
        from srt_utils import parse_srt
        ents = parse_srt(out)
        if ents:
            # 最後一條可能在被中斷時還沒收尾，丟棄並從它的起點重新 OCR
            prior = [(e["start"], e["end"], e["text"]) for e in ents[:-1]]
            start_at = ents[-1]["start"]
            print(f"▶️ 續跑：沿用 {len(prior)} 條，從 {start_at:.1f}s 繼續")

    segments = extract(video, start=start_at, checkpoint_path=out, carry=prior)
    write_srt(segments, out)
    print("\n前 15 條：")
    for s, e, t in segments[:15]:
        print(f"  [{_ts(s)} --> {_ts(e)}] {t}")

#!/usr/bin/env python3
"""偵測影片是否有內嵌硬字幕，並判定字幕語言——統一入口流程的步驟 0。

抽 N 格畫面（均勻分布），對底部字幕帶分別以 ko／en／ja 跑 Vision OCR，
套「置中＋script 比例」過濾後統計每種語言的命中率，輸出覆蓋率與路由建議：
  - 無硬字幕        → /caption（whisper only）
  - 有，同語音語言  → /hardsub（OCR 為主，whisper 全片當 ref＋補洞）
  - 有，跨語言      → /livesub 或 whisper 全片＋OCR ref（視無字幕區 VAD 而定）

用法：
    python3 scripts/detect_hardsub.py <影片檔> [--samples 16] [--band 0.30]
"""

import argparse
import re
import sys

import cv2
import objc
import Vision

LANGS = {
    "ko-KR": ("hangul", re.compile(r"[가-힣]")),
    "ja-JP": ("kana",   re.compile(r"[぀-ゟ゠-ヿ]")),   # 只算假名（漢字中日文皆有，不可靠）
    "en-US": ("latin",  re.compile(r"[A-Za-z]")),
}
CX_LO, CX_HI = 0.20, 0.80
CONF_MIN = 0.3


def _ocr_texts(img_bgr, lang):
    """對影像跑單語言 OCR，回傳通過置中過濾的文字清單。"""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return []
    with objc.autorelease_pool():
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(True)
        req.setRecognitionLanguages_([lang])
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
            if not (CX_LO <= cx <= CX_HI):
                continue
            out.append(str(cand[0].string()))
    return out


def _is_sub_like(text, lang):
    """該文字是否像該語言的字幕（script 比例＋雜訊過濾）。"""
    script_re = LANGS[lang][1]
    hits = len(script_re.findall(text))
    total = len(re.sub(r"\s", "", text))
    if total < 2 or hits / max(total, 1) < 0.5:
        return False
    if lang == "en-US":
        # 真英文字幕是正常句（含小寫、≥2 詞或 ≥6 字母）；舞台 LED／logo 多為全大寫短串
        if not re.search(r"[a-z]", text):
            return False
        letters = len(re.findall(r"[A-Za-z]", text))
        if letters < 6 and len(text.split()) < 2:
            return False
    return True


def detect(video_path, samples=16, band=0.30):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"無法開啟影片：{video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    band_y = int(h * (1 - band))
    hits = {lang: 0 for lang in LANGS}
    examples = {lang: [] for lang in LANGS}

    for i in range(samples):
        idx = int(total * (0.03 + 0.94 * i / max(samples - 1, 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        t = idx / max(cap.get(cv2.CAP_PROP_FPS), 1)
        band_img = cv2.resize(frame[band_y:, :], None, fx=2, fy=2,
                              interpolation=cv2.INTER_CUBIC)
        for lang in LANGS:
            texts = [x for x in _ocr_texts(band_img, lang) if _is_sub_like(x, lang)]
            if texts:
                hits[lang] += 1
                if len(examples[lang]) < 3:
                    examples[lang].append(f"{t:.0f}s: {' '.join(texts)[:50]}")
        print(f"  取樣 {i+1}/{samples}（{t:.0f}s）"
              f" {'／'.join(f'{l[:2]}:{hits[l]}' for l in LANGS)}", flush=True)
    cap.release()
    return hits, examples, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--band", type=float, default=0.30)
    args = ap.parse_args()

    hits, examples, n = detect(args.video, args.samples, args.band)
    thresh = max(2, round(n * 0.12))
    found = {l: c for l, c in hits.items() if c >= thresh}

    print("\n── 偵測結果 ─────────────────────")
    for lang, c in sorted(hits.items(), key=lambda x: -x[1]):
        mark = "✅" if lang in found else "  "
        print(f" {mark} {lang}: {c}/{n} 格命中")
        for ex in examples[lang]:
            print(f"      例：{ex}")
    if not found:
        print("\n📌 判定：無硬字幕 → 走 /caption（whisper only）")
    else:
        dom = max(found, key=found.get)
        cov = found[dom] / n
        print(f"\n📌 判定：有硬字幕（{dom}，覆蓋率約 {cov:.0%}）")
        print("   → 字幕語言＝語音語言：/hardsub（OCR 為主、whisper 全片當 ref＋補洞）")
        print("   → 字幕語言≠語音語言：覆蓋率低且無字幕區為音樂（演唱會）走 /livesub；")
        print("     否則 whisper 全片為主、OCR 當 ref（translate --ref）")


if __name__ == "__main__":
    main()

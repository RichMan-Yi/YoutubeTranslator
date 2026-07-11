#!/usr/bin/env python3
"""Post-process OCR SRT: merge duplicates, filter noise, produce clean SRT."""

import os
import re
import sys

from srt_utils import parse_srt as _parse_srt, sec_to_ts as sec_to_srt, ts_to_sec as srt_to_sec

# 目標文字系統：雜訊判定、比例計算都以此為準。
# 預設 hangul（韓文硬字幕）；英文硬字幕用 CLEAN_SCRIPT=latin，日文用 kana。
_SCRIPT_CHARS = {
    "hangul": r"가-힣",
    "latin": r"A-Za-z0-9",
    "kana": r"぀-ヿ一-鿿",   # 假名＋漢字
}
SCRIPT = os.environ.get("CLEAN_SCRIPT", "hangul")
_SCRIPT_RE = re.compile(f"[{_SCRIPT_CHARS[SCRIPT]}]")


def parse_srt(path):
    entries = _parse_srt(path)
    for e in entries:
        e["text"] = " ".join(e["text"].split())  # OCR 產出偶有多行，攤平成單行
    return entries


def korean_ratio(text):
    """目標文字比例（沿用舊名以保持相容；實際依 CLEAN_SCRIPT 計算）。"""
    hits = len(_SCRIPT_RE.findall(text))
    total = len(re.sub(r"\s", "", text))
    return hits / max(total, 1)


def text_similarity(a, b):
    """Simple character overlap ratio.

    latin 模式改比「詞集合」：英文只有 26 個字母，任兩句的字元集合
    Jaccard 幾乎都 >0.55，會把整片不同句子連鎖合併成巨型區塊；
    詞級比對才能區分「同句重複取樣」與「不同句」。"""
    if SCRIPT == "latin":
        a_words = {w.strip(".,!?:;-'\"").lower() for w in a.split()} - {""}
        b_words = {w.strip(".,!?:;-'\"").lower() for w in b.split()} - {""}
        if not a_words or not b_words:
            return 0
        inter = len(a_words & b_words)
        union = len(a_words | b_words)
        a_norm = re.sub(r"\W+", "", a).lower()
        b_norm = re.sub(r"\W+", "", b).lower()
        shorter, longer = sorted((a_norm, b_norm), key=len)
        substr_ratio = len(shorter) / max(len(longer), 1) if shorter and shorter in longer else 0
        return max(inter / max(union, 1), substr_ratio)
    a_clean = re.sub(r"\s+", "", a)
    b_clean = re.sub(r"\s+", "", b)
    if not a_clean or not b_clean:
        return 0
    a_set = set(a_clean)
    b_set = set(b_clean)
    # Jaccard similarity on character sets (fast approximation)
    inter = len(a_set & b_set)
    union = len(a_set | b_set)
    # Also check if one is substring of the other
    shorter = a_clean if len(a_clean) < len(b_clean) else b_clean
    longer = b_clean if len(a_clean) < len(b_clean) else a_clean
    substr_ratio = len(shorter) / max(len(longer), 1) if shorter in longer else 0
    return max(inter / max(union, 1), substr_ratio)


def extract_clean_text(raw_text):
    """
    Remove common UI elements from OCR text, keep narrative subtitle.
    UI patterns: 직원호출, 닫기, 선택 완료, 브이디컴*, prices like 12,000, etc.
    """
    text = raw_text

    # Remove UI button labels and noise patterns
    ui_patterns = [
        r"직원호출",
        r"닫기",
        r"선택\s*완료",
        r"브이디컴\S*",
        r"[《》【】\[\]{}]+",    # bracket noise
        r"[·•▲▶\-]+",          # bullet/arrow noise
        r"담기",
    ]
    # 數字／長英文只在「整條目標文字比例低（疑似 UI 雜訊）」時才移除，
    # 否則會刪掉真對白裡的數字（「3개월」→「개월」）與英文詞。
    # latin 模式下英文與數字本身就是字幕內容，一律不套。
    if SCRIPT != "latin" and korean_ratio(text) < 0.5:
        ui_patterns += [
            r"[0-9,]+원?",      # prices / numbers
            r"[a-zA-Z]{3,}",    # long English words (OCR noise)
        ]
    for pat in ui_patterns:
        text = re.sub(pat, " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove leading punctuation/noise chars
    text = re.sub(r"^[\W]+", "", text).strip()
    text = re.sub(r"[\W]+$", "", text).strip()

    return text


def is_noise(text):
    """True if this entry is noise (no meaningful target-script content)."""
    if not text:
        return True
    hits = len(_SCRIPT_RE.findall(text))
    if hits < 2:
        return True
    # latin 模式：真字幕是正常英文句（含小寫）；舞台 LED／畫面視覺文字
    # 幾乎都是全大寫或大寫+數字亂碼（AU3OCA、IRDCORE），全無小寫即視為雜訊
    if SCRIPT == "latin" and not re.search(r"[a-z]", text):
        return True
    return False


def merge_entries(entries, gap_threshold=1.2, sim_threshold=0.55):
    """
    Merge consecutive entries that overlap in time or are within gap_threshold
    seconds and have similar text content.
    """
    if not entries:
        return []

    groups = []
    current_group = [entries[0]]

    for entry in entries[1:]:
        last = current_group[-1]
        time_gap = entry["start"] - last["end"]
        # 保留空白傳入：latin 模式需要以空白斷詞做詞級比對
        sim = text_similarity(entry["text"], last["text"])
        if time_gap <= gap_threshold and sim >= sim_threshold:
            current_group.append(entry)
        else:
            groups.append(current_group)
            current_group = [entry]

    groups.append(current_group)

    merged = []
    for group in groups:
        start = group[0]["start"]
        end = group[-1]["end"]
        # Pick text with highest target-script ratio from the group
        best = max(group, key=lambda e: (
            korean_ratio(e["text"]),
            len(_SCRIPT_RE.findall(e["text"]))
        ))
        text = best["text"]
        merged.append({"start": start, "end": end, "text": text})

    return merged


def clean_entries(entries, min_duration=0.5):
    """Clean individual entry texts and filter noise."""
    cleaned = []
    for e in entries:
        text = extract_clean_text(e["text"])
        if is_noise(text):
            continue
        duration = e["end"] - e["start"]
        if duration < min_duration:
            continue
        cleaned.append({"start": e["start"], "end": e["end"], "text": text})
    return cleaned


def write_srt(entries, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, e in enumerate(entries, 1):
            f.write(f"{i}\n{sec_to_srt(e['start'])} --> {sec_to_srt(e['end'])}\n{e['text']}\n\n")


if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "ocr_raw.srt"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "ocr_clean.srt"

    entries = parse_srt(input_path)
    print(f"Parsed {len(entries)} raw entries")

    # Step 1: clean individual texts
    entries = clean_entries(entries, min_duration=0.3)
    print(f"After text cleaning: {len(entries)} entries")

    # Step 2: merge near-duplicates
    entries = merge_entries(entries, gap_threshold=1.2, sim_threshold=0.50)
    print(f"After merging duplicates: {len(entries)} entries")

    # Step 3: filter again after merge
    entries = [e for e in entries if not is_noise(e["text"])]
    print(f"After final noise filter: {len(entries)} entries")

    write_srt(entries, output_path)
    print(f"\nWritten to {output_path}")
    print("\nAll entries:")
    for e in entries:
        print(f"  [{sec_to_srt(e['start'])} --> {sec_to_srt(e['end'])}] {e['text']}")

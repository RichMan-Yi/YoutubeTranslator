#!/usr/bin/env python3
"""Post-process OCR SRT: merge duplicates, filter noise, produce clean SRT."""

import re
import sys
from pathlib import Path


def parse_srt(path):
    text = Path(path).read_text(encoding="utf-8")
    blocks = re.split(r"\n\n+", text.strip())
    entries = []
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        try:
            idx = int(lines[0].strip())
        except ValueError:
            continue
        times = lines[1].strip()
        m = re.match(r"(\d+:\d+:\d+,\d+)\s*-->\s*(\d+:\d+:\d+,\d+)", times)
        if not m:
            continue
        start = srt_to_sec(m.group(1))
        end = srt_to_sec(m.group(2))
        content = " ".join(lines[2:]).strip()
        entries.append({"start": start, "end": end, "text": content})
    return entries


def srt_to_sec(s):
    h, m, rest = s.split(":")
    sec, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000


def sec_to_srt(s):
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int(round((s % 1) * 1000))
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def korean_ratio(text):
    korean = len(re.findall(r"[가-힣]", text))
    total = len(re.sub(r"\s", "", text))
    return korean / max(total, 1)


def text_similarity(a, b):
    """Simple character overlap ratio."""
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
        r"[0-9,]+원?",          # prices / numbers
        r"[a-zA-Z]{3,}",        # long English words (OCR noise)
        r"[《》【】\[\]{}]+",    # bracket noise
        r"[·•▲▶\-]+",          # bullet/arrow noise
        r"담기",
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
    """True if this entry is noise (no meaningful Korean content)."""
    if not text:
        return True
    korean = len(re.findall(r"[가-힣]", text))
    if korean < 2:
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
        sim = text_similarity(
            re.sub(r"\s+", "", entry["text"]),
            re.sub(r"\s+", "", last["text"])
        )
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
        # Pick text with highest Korean ratio from the group
        best = max(group, key=lambda e: (
            korean_ratio(e["text"]),
            len(re.findall(r"[가-힣]", e["text"]))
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

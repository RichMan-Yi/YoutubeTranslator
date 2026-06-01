#!/usr/bin/env python3
"""
translate_srt.py - 使用 Ollama 將韓文 SRT 翻譯成繁體中文

用法：
    python3 translate_srt.py <input.srt>

功能：
    - 自動偵測並合併 whisper 幻覺區段 → （音樂）
    - 批次翻譯，節省時間
    - 支援中斷續傳（自動存進度）
"""

import re
import sys
import json
import requests
from pathlib import Path
from collections import Counter

# ── 設定 ──────────────────────────────────────────────────
OLLAMA_URL  = "http://localhost:11434/api/generate"
MODEL       = "qwen2.5:7b"
BATCH_SIZE  = 8    # 每次送幾條給模型翻譯
HAL_THRESH  = 8    # 同一詞重複幾次以上視為幻覺
# ──────────────────────────────────────────────────────────


def is_hallucination(text: str) -> bool:
    """判斷單條字幕是否為 whisper 幻覺（同一詞大量重複）"""
    tokens = text.split()
    if len(tokens) < HAL_THRESH:
        return False
    most_common, count = Counter(tokens).most_common(1)[0]
    return count >= HAL_THRESH


def parse_srt(path: str) -> list[dict]:
    """解析 SRT，回傳 [{index, time, text}, ...]"""
    content = Path(path).read_text(encoding="utf-8")
    blocks  = re.split(r"\n{2,}", content.strip())
    entries = []
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        text = "\n".join(lines[2:]).strip()
        if not text:
            continue
        entries.append({
            "index": lines[0].strip(),
            "time":  lines[1].strip(),
            "text":  text,
        })
    return entries


def merge_hallucinations(entries: list[dict]) -> list[dict]:
    """合併連續幻覺區段為單條（音樂）"""
    merged = []
    i = 0
    while i < len(entries):
        e = entries[i]
        if is_hallucination(e["text"]):
            # 找連續幻覺的結尾
            j = i + 1
            while j < len(entries) and is_hallucination(entries[j]["text"]):
                j += 1
            start = e["time"].split("-->")[0].strip()
            end   = entries[j - 1]["time"].split("-->")[1].strip()
            merged.append({
                "index": e["index"],
                "time":  f"{start} --> {end}",
                "text":  "（音樂）",
                "done":  True,
            })
            i = j
        else:
            e["done"] = False
            merged.append(e)
            i += 1
    return merged


def ollama_translate(texts: list[str]) -> list[str]:
    """送一批韓文給 Ollama，回傳繁中翻譯"""
    numbered = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts))
    prompt = (
        "請將以下韓文字幕翻譯成繁體中文。\n"
        "規則：\n"
        "- 逐條翻譯，格式嚴格為 [序號] 譯文\n"
        "- 保留英文詞語、人名原樣\n"
        "- 口語化、自然，不要加額外說明\n\n"
        + numbered
    )
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt,
                  "stream": False, "options": {"temperature": 0.1}},
            timeout=180,
        )
        r.raise_for_status()
        raw = r.json()["response"].strip()

        # 解析 [n] 譯文
        results = [""] * len(texts)
        for line in raw.splitlines():
            m = re.match(r"\[(\d+)\]\s*(.*)", line.strip())
            if m:
                idx = int(m.group(1)) - 1
                if 0 <= idx < len(texts):
                    results[idx] = m.group(2).strip()

        # 若某條沒解析到，降回單條翻譯
        for i, (orig, trans) in enumerate(zip(texts, results)):
            if not trans:
                results[i] = ollama_translate_one(orig)

        return results

    except Exception as exc:
        print(f"  ⚠️  批次失敗（{exc}），改用單條翻譯")
        return [ollama_translate_one(t) for t in texts]


def ollama_translate_one(text: str) -> str:
    """翻譯單條（備援）"""
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": MODEL,
                  "prompt": f"將以下韓文翻譯成繁體中文，只輸出譯文：\n{text}",
                  "stream": False, "options": {"temperature": 0.1}},
            timeout=60,
        )
        return r.json()["response"].strip()
    except Exception as exc:
        print(f"  ❌ 單條翻譯也失敗：{exc}")
        return text


def check_ollama():
    """確認 Ollama 正在執行"""
    try:
        requests.get("http://localhost:11434", timeout=3)
    except Exception:
        print("❌ Ollama 未啟動，請先執行：ollama serve")
        sys.exit(1)


def main():
    if len(sys.argv) < 2:
        print("用法：python3 translate_srt.py <input.srt>")
        sys.exit(1)

    input_path    = sys.argv[1]
    stem          = re.sub(r"\.srt$", "", input_path)
    output_path   = stem + ".zh-Hant.srt"
    progress_path = stem + ".progress.json"

    check_ollama()

    print(f"📂 讀取：{input_path}")
    entries = parse_srt(input_path)
    print(f"📝 原始字幕：{len(entries)} 條")

    entries = merge_hallucinations(entries)
    hal_count = sum(1 for e in entries if e["done"])
    print(f"🎵 幻覺合併後：{len(entries)} 條（合併了 {hal_count} 條）")

    # 載入進度（中斷續傳）
    progress: dict[str, str] = {}
    if Path(progress_path).exists():
        progress = json.loads(Path(progress_path).read_text(encoding="utf-8"))
        done_cnt = sum(1 for e in entries if e["index"] in progress or e["done"])
        print(f"▶️  找到進度檔，已完成約 {done_cnt}/{len(entries)} 條")

    # 批次翻譯
    batch_idxs:  list[int] = []
    batch_texts: list[str] = []
    total = len(entries)

    for idx, entry in enumerate(entries):
        if entry["done"]:           # 幻覺，跳過
            continue
        if entry["index"] in progress:  # 已翻，載入
            entry["translated"] = progress[entry["index"]]
            entry["done"] = True
            continue

        batch_idxs.append(idx)
        batch_texts.append(entry["text"])

        if len(batch_texts) >= BATCH_SIZE:
            pct = int((idx + 1) / total * 100)
            print(f"  [{pct:3d}%] 翻譯第 {idx+1}/{total} 條…")
            translations = ollama_translate(batch_texts)
            for bidx, trans in zip(batch_idxs, translations):
                entries[bidx]["translated"] = trans
                entries[bidx]["done"] = True
                progress[entries[bidx]["index"]] = trans
            Path(progress_path).write_text(
                json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            batch_idxs  = []
            batch_texts = []

    # 最後一批
    if batch_texts:
        print(f"  [100%] 翻譯最後 {len(batch_texts)} 條…")
        translations = ollama_translate(batch_texts)
        for bidx, trans in zip(batch_idxs, translations):
            entries[bidx]["translated"] = trans
            entries[bidx]["done"] = True
            progress[entries[bidx]["index"]] = trans
        Path(progress_path).write_text(
            json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 輸出 SRT
    with open(output_path, "w", encoding="utf-8") as f:
        for i, entry in enumerate(entries, 1):
            trans = entry.get("translated") or entry["text"]
            f.write(f"{i}\n{entry['time']}\n{trans}\n\n")

    print(f"\n✅ 完成！共 {len(entries)} 條 → {output_path}")

    # 清理進度檔
    if Path(progress_path).exists():
        Path(progress_path).unlink()


if __name__ == "__main__":
    main()

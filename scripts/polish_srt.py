#!/usr/bin/env python3
"""
polish_srt.py - 用本機 Ollama 檢查 SRT 語句是否通順，不通順則修正

用法：
    python3 polish_srt.py <input.srt> --lang ko                      # 檢查韓文原文
    python3 polish_srt.py <input.srt> --lang zh                      # 檢查中文譯文（只看通順度）
    python3 polish_srt.py <zh.srt> --lang zh --source <韓文.srt>     # 對照原文校對（抓誤譯/漏譯）

功能：
    - 批次送 Ollama 檢查，只修正明顯不通順的句子，其餘原樣保留
    - 不更動時間碼
    - 支援中斷續傳（自動存進度）
    - 輸出 <stem>.polished.srt，並列出所有被修改的條目供人工確認
"""

import re
import sys
import json
import requests
from pathlib import Path

from srt_utils import parse_srt

OLLAMA_URL = "http://localhost:11434/api/generate"
# 韓文潤稿需要韓文能力好的模型；qwen2.5 會把正常韓文口語誤判為錯誤
MODELS     = {"ko": "exaone3.5:7.8b", "zh": "qwen2.5:14b"}
BATCH_SIZE = 8
NUM_CTX    = 8192  # 明確設定 context window，避免 prompt（原文+譯文配對較長）被靜默截斷

PROMPTS = {
    "ko": (
        "以下是韓文影片字幕（語音辨識產出，可能有辨識錯誤）。\n"
        "請逐條判斷韓文語句是否通順：\n"
        "- 通順的句子：只輸出 OK\n"
        "- 只有明顯不通順（辨識錯字、詞序錯亂、語法不對）才修正，輸出修正後的韓文\n"
        "- 口語、語氣詞、半語（반말）、不完整的短句都算通順，輸出 OK\n"
        "- 外來語（如 애티튜드、멘트）原樣保留，不要換成固有詞或漢字詞\n"
        "- 文法正確的句子即使可以說得更好也輸出 OK，禁止換句話說\n"
        "- 不要翻譯、不要加任何標籤或說明\n"
        "- 範例：「밥 먹었어?」是正常半語 → 輸出 OK（改成「밥 먹었어요?」是錯誤行為）\n"
        "- 每行輸出格式：[序號] OK，或 [序號] 後直接接修正的句子\n\n"
    ),
    "zh": (
        "以下是繁體中文影片字幕（機器翻譯產出）。\n"
        "請逐條判斷中文語句是否通順：\n"
        "- 通順的句子：只輸出 OK\n"
        "- 只有明顯不通順（翻譯腔、語序錯亂、用詞不當）才修正，輸出自然的繁體中文口語\n"
        "- 口語、短句都算通順；英文詞語、人名保留原樣\n"
        "- 不要加說明，格式嚴格為 [序號] OK 或 [序號] 修正後中文\n\n"
    ),
    # 對照原文校對中文譯文：抓誤譯、漏譯，而不只是潤飾（原文語言不限韓文）
    "zh_source": (
        "以下是影片字幕的「原文」與「中文機器翻譯」配對。\n"
        "請逐條校對中文是否正確傳達原文意思：\n"
        "- 翻譯正確且通順：只輸出 OK\n"
        "- 有誤譯、漏譯、語意偏差或翻譯腔才修正，輸出正確且自然的繁體中文口語\n"
        "- 以原文意思為準；口語、短句若意思正確即算 OK\n"
        "- 英文詞語、人名保留原樣；不要加任何說明\n"
        "- 格式嚴格為 [序號] OK 或 [序號] 修正後中文\n\n"
    ),
}

SKIP_PATTERN = re.compile(r"^（.*）$")  # （音樂）等標記不送檢


def ollama_polish(texts: list[str], lang: str,
                  sources: list[str | None] | None = None) -> list[str]:
    use_source = lang == "zh" and sources is not None
    if use_source:
        prompt = PROMPTS["zh_source"]
        numbered = "\n".join(
            f"[{i+1}] 原：{s or '（無原文）'} ／ 中：{t}"
            for i, (t, s) in enumerate(zip(texts, sources))
        )
    else:
        prompt = PROMPTS[lang]
        numbered = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts))
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": MODELS[lang], "prompt": prompt + numbered,
                  "stream": False, "options": {"temperature": 0.1, "num_ctx": NUM_CTX}},
            timeout=180,
        )
        r.raise_for_status()
        raw = r.json()["response"].strip()
        results = list(texts)  # 預設原樣保留
        for line in raw.splitlines():
            m = re.match(r"\[(\d+)\]\s*(.*)", line.strip())
            if m:
                idx = int(m.group(1)) - 1
                fixed = m.group(2).strip()
                if "／" in fixed:  # 模型回傳「韓：… ／ 中：…」配對時只取中文側
                    fixed = fixed.split("／")[-1].strip()
                # 「原句 → 修正句」「原句 -> 修正句」只取最後一段（修正句）
                if "→" in fixed:
                    fixed = fixed.split("→")[-1].strip()
                if "->" in fixed:
                    fixed = fixed.split("->")[-1].strip()
                # 只剝已知的模型輸出標籤（「修正後中文:」「中:」…），避免誤傷「說話人：」開頭的正常譯文
                fixed = re.sub(r"^(?:修正(?:後|后)?(?:中文|句子|版本)?|中文?|韓文?|譯文|译文|翻譯|翻译|中譯|中译)\s*[:：]\s*",
                               "", fixed)
                fixed = re.sub(r"^(\[\d+\]\s*)+", "", fixed)  # 剝掉殘留的序號標記（須在標籤之後）
                fixed = re.sub(r"\s*OK\s*$", "", fixed).strip()  # 剝掉句尾殘留的 OK 標記
                fixed = re.sub(r"\s*[(（][^()（）]*[)）]\s*$", "", fixed)  # 剝掉句尾括號註解
                fixed = fixed.strip("「」\"' 　").rstrip(")）").strip()  # 剝掉外層引號與殘留括號

                if not (0 <= idx < len(texts)) or not fixed or fixed.upper() == "OK":
                    continue
                # 安全網：清理後仍帶「推理洩漏」標記 → 放棄修正，保留原譯（寧可不改也不污染）
                LEAK_MARKERS = ("修正", "翻譯成", "可以翻", "更自然", "->", "→",
                                "同 [", "同[", "**", " 或 ")
                if any(s in fixed for s in LEAK_MARKERS):
                    continue
                # 非中文腳本污染（西里爾、日文假名）→ 放棄；韓文 Hangul 不在此列，料理名可保留
                if re.search(r"[Ѐ-ӿ぀-ヿ]", fixed):
                    continue
                if lang == "ko" and re.search(r"[一-鿿]", fixed):
                    continue  # 韓文修正不該混入漢字，視為模型輸出污染
                if lang == "ko" and re.search(r"[A-Za-z]{4,}", fixed) and not re.search(r"[A-Za-z]{4,}", texts[idx]):
                    continue  # 原文沒有英文卻冒出英文 → 夾帶註解，丟棄
                results[idx] = fixed
        return results
    except Exception as exc:
        print(f"  ⚠️  批次失敗（{exc}），該批原樣保留")
        return list(texts)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or "--lang" not in sys.argv:
        print("用法：python3 polish_srt.py <input.srt> --lang ko|zh [--source <韓文.srt>]")
        sys.exit(1)
    input_path = args[0]
    lang = sys.argv[sys.argv.index("--lang") + 1]
    if lang not in MODELS:
        print(f"不支援的語言：{lang}（可用：{', '.join(MODELS)}）")
        sys.exit(1)

    # --source <韓文.srt>：中文模式下對照原文校對，抓誤譯/漏譯
    source_path = None
    if "--source" in sys.argv:
        source_path = sys.argv[sys.argv.index("--source") + 1]
        if lang != "zh":
            print("⚠️  --source 僅用於 --lang zh，本次忽略")
            source_path = None

    stem          = re.sub(r"\.srt$", "", input_path)
    output_path   = stem + ".polished.srt"
    progress_path = stem + ".polish-progress.json"

    try:
        requests.get("http://localhost:11434", timeout=3)
    except Exception:
        print("❌ Ollama 未啟動，請先執行：ollama serve")
        sys.exit(1)

    entries = parse_srt(input_path)
    print(f"📂 {input_path}：{len(entries)} 條（模式：{lang}）")

    # 載入對照原文。先以「起始時間碼」精確配對（同一流程產出的檔案時間碼相同）；
    # 沒對上的改用「時間重疊」配對（如對照另一來源的字幕：OCR 硬字幕 vs whisper 時間軸不同步）
    if source_path:
        src_entries = parse_srt(source_path)
        src_map = {e["time"].split("-->")[0].strip(): e["text"] for e in src_entries}
        matched = 0
        for e in entries:
            start = e["time"].split("-->")[0].strip()
            e["source"] = src_map.get(start)
            if e["source"] is None:
                s, en = e["start"], e["end"]
                hits = [(min(en, r["end"]) - max(s, r["start"]), r["text"])
                        for r in src_entries
                        if r["start"] < en and r["end"] > s]
                if hits:
                    e["source"] = " / ".join(dict.fromkeys(t for _, t in sorted(hits, reverse=True)))
            if e["source"]:
                matched += 1
        print(f"📑 對照原文：{source_path}（配對 {matched}/{len(entries)} 條）")

    progress: dict[str, str] = {}
    if Path(progress_path).exists():
        progress = json.loads(Path(progress_path).read_text(encoding="utf-8"))
        print(f"▶️  找到進度檔，已完成 {len(progress)} 條")

    batch_idxs, batch_texts, batch_srcs = [], [], []
    total = len(entries)

    def flush():
        nonlocal batch_idxs, batch_texts, batch_srcs
        if not batch_texts:
            return
        sources = batch_srcs if source_path else None
        results = ollama_polish(batch_texts, lang, sources)
        for bidx, fixed in zip(batch_idxs, results):
            entries[bidx]["polished"] = fixed
            progress[entries[bidx]["index"]] = fixed
        Path(progress_path).write_text(
            json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        batch_idxs, batch_texts, batch_srcs = [], [], []

    for idx, entry in enumerate(entries):
        if SKIP_PATTERN.match(entry["text"]):
            entry["polished"] = entry["text"]
            continue
        if lang == "ko" and not re.search(r"[가-힣]", entry["text"]):
            entry["polished"] = entry["text"]  # 不含韓文（如英文歌詞）不送檢，避免被翻譯
            continue
        if entry["index"] in progress:
            entry["polished"] = progress[entry["index"]]
            continue
        batch_idxs.append(idx)
        batch_texts.append(entry["text"])
        batch_srcs.append(entry.get("source"))
        if len(batch_texts) >= BATCH_SIZE:
            print(f"  [{int((idx + 1) / total * 100):3d}%] 檢查第 {idx+1}/{total} 條…")
            flush()
    flush()

    changed = [(e["index"], e["text"], e["polished"])
               for e in entries if e["polished"] != e["text"]]

    with open(output_path, "w", encoding="utf-8") as f:
        for i, e in enumerate(entries, 1):
            f.write(f"{i}\n{e['time']}\n{e['polished']}\n\n")

    print(f"\n✅ 完成：{output_path}（修正 {len(changed)}/{len(entries)} 條）")
    if changed:
        print("\n修改清單：")
        for idx, before, after in changed:
            print(f"  #{idx}\n    原：{before}\n    改：{after}")

    if Path(progress_path).exists():
        Path(progress_path).unlink()


if __name__ == "__main__":
    main()

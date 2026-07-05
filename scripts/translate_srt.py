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

from srt_utils import parse_srt, ts_to_sec

# ── 設定 ──────────────────────────────────────────────────
OLLAMA_URL    = "http://localhost:11434/api/generate"
MODEL         = "qwen2.5:14b"
BATCH_SIZE    = 8    # 每次送幾條給模型翻譯
CONTEXT_SIZE  = 3    # 每批附帶前幾條（原文+譯文）當上下文，提升連貫度
NUM_CTX       = 8192 # Ollama context window；不設會用偏小預設(2k/4k)，prompt 會被靜默截斷
HAL_THRESH    = 8    # 同一詞重複幾次以上視為幻覺
GAP_THRESHOLD = 0.7  # 秒；相鄰 cue 間隔大於此 → 視為句子邊界
MAX_CUES      = 6    # 一句最多合併幾條 cue（防止整段黏成一句）
MAX_CHARS     = 80   # 一句合併的韓文字數上限
GLOSSARY_PATH = Path(__file__).with_name("glossary.json")  # 術語表（與本腳本同目錄）
# ──────────────────────────────────────────────────────────


def load_glossary() -> dict[str, str]:
    """讀取 glossary.json，攤平成 {韓文: 中文}。底線開頭的鍵視為說明、略過。"""
    if not GLOSSARY_PATH.exists():
        return {}
    try:
        data = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"⚠️  術語表讀取失敗（{exc}），本次不套用")
        return {}
    flat: dict[str, str] = {}
    for key, val in data.items():
        if key.startswith("_"):
            continue
        if isinstance(val, dict):
            flat.update(val)
        elif isinstance(val, str):
            flat[key] = val
    return flat


def glossary_hint(texts: list[str], glossary: dict[str, str]) -> str:
    """挑出本批字幕實際出現的術語，組成提示字串；都沒出現則回傳空字串。"""
    if not glossary:
        return ""
    joined = "\n".join(texts)
    hits = {ko: zh for ko, zh in glossary.items() if ko in joined}
    if not hits:
        return ""
    lines = "\n".join(f"- {ko} → {zh}" for ko, zh in hits.items())
    return "以下專有名詞請使用固定譯法：\n" + lines + "\n\n"


def recent_context(entries: list[dict], before_idx: int,
                   n: int = CONTEXT_SIZE) -> list[tuple[str, str]]:
    """取 before_idx 之前最近 n 條『已有譯文』的 (原文, 譯文)，依原順序回傳。"""
    pairs: list[tuple[str, str]] = []
    j = before_idx - 1
    while j >= 0 and len(pairs) < n:
        e = entries[j]
        trans = e.get("translated") or (e["text"] if e.get("done") else None)
        if trans:
            pairs.append((e["text"], trans))
        j -= 1
    return list(reversed(pairs))


# 句末訊號：標點、或該語言常見終結語尾
_SENT_END_PUNCT = tuple("。.!?！？…")
_SENT_END_RES = {
    "ko": re.compile(r"(다|요|까|죠|네|군요|는데요|을게요|ㄹ게요|습니다|ㅂ니다)[.!?！？…]?$"),
    "ja": re.compile(r"(です|ます|でした|ました|ません|ましょう|ください|だよ|だね|よね|だ|よ|ね|か|の)$"),
    "en": re.compile(r"[.!?…][\"')]?$"),
}
SOURCE_LANG = "ko"   # 原文語言，--source-lang 覆蓋（ko|ja|en）
LANG_NAMES = {"ko": "韓文", "ja": "日文", "en": "英文"}


def group_sentences(entries: list[dict]) -> list[list[int]]:
    """把連續可翻譯 cue 依『句末標點/語尾 + 時間間隔』合併成句子。
    回傳 list[list[int]]：每子清單是組成一句的 entries 索引。
    done（如（音樂））自成單組，且為硬邊界、不與前後合併。"""
    groups: list[list[int]] = []
    cur: list[int] = []
    n = len(entries)
    for i, e in enumerate(entries):
        if e["done"]:
            if cur:
                groups.append(cur)
                cur = []
            groups.append([i])
            continue
        cur.append(i)
        text = e["text"].rstrip()
        end_here = text.endswith(_SENT_END_PUNCT) or bool(_SENT_END_RES[SOURCE_LANG].search(text))
        # 與下一條的時間間隔（下一條是 done 或結尾 → 斷句）
        if not end_here:
            if i + 1 >= n or entries[i + 1]["done"]:
                end_here = True
            else:
                gap = ts_to_sec(entries[i + 1]["time"].split("-->")[0]) - ts_to_sec(e["time"].split("-->")[1])
                if gap > GAP_THRESHOLD:
                    end_here = True
        # 容量上限：避免無標點長串黏成一句
        cur_chars = sum(len(entries[k]["text"].replace(" ", "")) for k in cur)
        if len(cur) >= MAX_CUES or cur_chars >= MAX_CHARS:
            end_here = True
        if end_here:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


_PUNCT = "，。、！？；：…,.!?;:"


def _nearest_punct_cut(zh: str, target: int, lo: int, hi: int, window: int = 4) -> int:
    """在 target 附近找標點，回傳『標點之後』的切點；找不到則回 target。"""
    for d in range(window + 1):
        for t in (target + d, target - d):
            if lo < t < hi and zh[t - 1] in _PUNCT:
                return t
    return target


def split_translation(zh: str, ko_lens: list[int]) -> list[str] | None:
    """把整句中文譯文依各 cue 韓文字數比例切回 n 段，切點就近對齊標點。
    切不出 n 段非空 → 回傳 None（交由呼叫端保底逐條翻）。"""
    zh = zh.strip()
    n = len(ko_lens)
    if n == 1:
        return [zh]
    total = sum(ko_lens) or 1
    L = len(zh)
    if L < n:  # 中文太短，切不出 n 段
        return None
    cuts: list[int] = []
    cum = 0
    prev = 0
    for i in range(n - 1):
        cum += ko_lens[i]
        target = round(cum / total * L)
        cut = _nearest_punct_cut(zh, target, prev, L)
        cut = min(max(cut, prev + 1), L - (n - 1 - i))  # 保證遞增且後面還切得出非空段
        cuts.append(cut)
        prev = cut
    parts, start = [], 0
    for c in cuts:
        parts.append(zh[start:c].strip())
        start = c
    parts.append(zh[start:].strip())
    return parts if all(parts) else None


def is_hallucination(text: str) -> bool:
    """偵測幻覺：空格分詞重複，或無空格的連續重複片段（如 어머어머어머…）"""
    tokens = text.split()
    if len(tokens) >= HAL_THRESH:
        _, count = Counter(tokens).most_common(1)[0]
        if count >= HAL_THRESH:
            return True
    compact = text.replace(" ", "")
    return bool(re.search(r"(.{1,6}?)\1{%d,}" % (HAL_THRESH - 1), compact))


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


def _post_generate(prompt: str, timeout: int = 180) -> str:
    """送一次 generate 請求，回傳 response 文字。明確帶 num_ctx 避免 prompt 被靜默截斷。"""
    r = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "prompt": prompt,
              "stream": False, "options": {"temperature": 0.1, "num_ctx": NUM_CTX}},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["response"].strip()


def _parse_numbered(raw: str, n: int) -> list[str]:
    """解析模型輸出的 [n] 譯文，回傳長度 n 的清單（沒解析到的為空字串）。
    模型偶爾把一條譯文折成多行：緊接在 [n] 行後的非空行視為續行接回；
    空行視為段落結束（結尾的說明文字通常隔著空行，不會被誤接）。"""
    results = [""] * n
    last = -1
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            last = -1
            continue
        m = re.match(r"\[(\d+)\]\s*(.*)", line)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < n:
                results[idx] = m.group(2).strip()
                last = idx
            else:
                last = -1
        elif last >= 0:
            results[last] = (results[last] + " " + line).strip()
    return results


def ollama_translate(texts: list[str], glossary: dict[str, str] | None = None,
                     context: list[tuple[str, str]] | None = None,
                     refs: list[str] | None = None) -> list[str]:
    """送一批原文給 Ollama，回傳繁中翻譯。refs 為對應序號的參考字幕（如官方英文硬字幕）。"""
    numbered = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts))
    hint = glossary_hint(texts, glossary or {})
    ctx_block = ""
    if context:
        ctx_lines = "\n".join(f"{o} → {t}" for o, t in context)
        ctx_block = (
            "【前文參考】以下為前幾條的原文與譯文，已翻譯完成。\n"
            "請勿重複輸出，僅用於延續語氣、稱呼與話題：\n"
            + ctx_lines + "\n\n"
        )
    ref_block = ""
    if refs and any(refs):
        ref_lines = "\n".join(f"[{i+1}] {r}" for i, r in enumerate(refs) if r)
        ref_block = (
            "【官方字幕參考】以下為對應序號的官方英文字幕（同一句話的另一個翻譯來源）。\n"
            "翻譯仍以原文為語意基準，用它解歧義、校正聽寫錯誤與人名拼法；"
            "不要翻譯或輸出這段參考本身：\n"
            + ref_lines + "\n\n"
        )
    keep_rule = ("- 保留英文詞語、人名原樣\n" if SOURCE_LANG != "en"
                 else "- 人名、團名、專有名詞保留原樣\n")
    prompt = (
        f"請將以下{LANG_NAMES[SOURCE_LANG]}字幕翻譯成繁體中文。\n"
        "規則：\n"
        "- 逐條翻譯，格式嚴格為 [序號] 譯文\n"
        + keep_rule
        + "- 口語化、自然，不要加額外說明\n\n"
        + ctx_block
        + hint
        + ref_block
        + "請翻譯以下字幕：\n"
        + numbered
    )
    try:
        results = _parse_numbered(_post_generate(prompt), len(texts))
        missing = [i for i, t in enumerate(results) if not t]

        # #3 對齊驗證：解析不全時，先「整批原樣重試一次」（保留上下文，優於直接落單條）
        if missing:
            retry = _parse_numbered(_post_generate(prompt), len(texts))
            for i in missing:
                if retry[i]:
                    results[i] = retry[i]
            missing = [i for i, t in enumerate(results) if not t]

        # 仍對不齊 → 落單條翻譯（無上下文、品質較弱），並明確標示是哪幾條
        if missing:
            print(f"  ⚠️  本批 {len(missing)} 條對齊失敗，改用單條翻譯（無上下文，可能較弱）："
                  f"{[i + 1 for i in missing]}")
            for i in missing:
                results[i] = ollama_translate_one(texts[i], glossary,
                                                  refs[i] if refs else None)

        return results

    except Exception as exc:
        print(f"  ⚠️  批次失敗（{exc}），改用單條翻譯")
        return [ollama_translate_one(t, glossary, refs[i] if refs else None)
                for i, t in enumerate(texts)]


def ollama_translate_one(text: str, glossary: dict[str, str] | None = None,
                         ref: str | None = None) -> str:
    """翻譯單條（備援）"""
    hint = glossary_hint([text], glossary or {})
    ref_part = f"（官方英文字幕參考，僅供解歧義：{ref}）\n" if ref else ""
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": MODEL,
                  "prompt": f"將以下{LANG_NAMES[SOURCE_LANG]}翻譯成繁體中文，只輸出譯文：\n"
                            f"{hint}{ref_part}{text}",
                  "stream": False, "options": {"temperature": 0.1, "num_ctx": NUM_CTX}},
            timeout=60,
        )
        r.raise_for_status()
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
    global SOURCE_LANG
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("用法：python3 translate_srt.py <input.srt> "
              "[--source-lang ko|ja|en] [--ref <參考字幕.srt>]")
        sys.exit(1)
    if "--source-lang" in sys.argv:
        SOURCE_LANG = sys.argv[sys.argv.index("--source-lang") + 1]
        if SOURCE_LANG not in LANG_NAMES:
            print(f"不支援的原文語言：{SOURCE_LANG}（可用：{', '.join(LANG_NAMES)}）")
            sys.exit(1)
    ref_path = None
    if "--ref" in sys.argv:
        ref_path = sys.argv[sys.argv.index("--ref") + 1]

    input_path    = args[0]
    stem          = re.sub(r"\.srt$", "", input_path)
    output_path   = stem + ".zh-Hant.srt"
    progress_path = stem + ".progress.json"

    check_ollama()

    glossary = load_glossary()
    if glossary:
        print(f"📖 術語表：{len(glossary)} 條")

    # 參考字幕（如官方英文硬字幕 OCR）：按時間碼重疊配對到每句，翻譯時注入 prompt
    ref_entries: list[dict] = []
    if ref_path:
        ref_entries = parse_srt(ref_path)
        print(f"📑 參考字幕：{ref_path}（{len(ref_entries)} 條，依時間碼配對）")

    print(f"📂 讀取：{input_path}（原文語言：{LANG_NAMES[SOURCE_LANG]}）")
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

    # 句子級翻譯：先把 cue 合併成句子，整句翻譯後再切回各 cue 時間碼
    groups = group_sentences(entries)
    total_g = len(groups)
    print(f"🔗 合併為 {total_g} 句（平均 {len(entries) / max(total_g, 1):.1f} cue/句）")

    batch_groups: list[list[int]] = []  # 本批的句子（每句是 entries 索引清單）
    batch_texts:  list[str] = []        # 每句合併後的原文
    batch_refs:   list[str] = []        # 每句對應的參考字幕（無則空字串）

    def group_ref(grp: list[int]) -> str:
        """取與該句時間重疊的參考字幕文字（去重串接）。"""
        if not ref_entries:
            return ""
        gs = ts_to_sec(entries[grp[0]]["time"].split("-->")[0])
        ge = ts_to_sec(entries[grp[-1]]["time"].split("-->")[1])
        hits = [r["text"] for r in ref_entries if r["start"] < ge and r["end"] > gs]
        return " / ".join(dict.fromkeys(hits))

    def assign_group(grp: list[int], ztext: str, ref: str = "") -> None:
        """把整句譯文切回各 cue；切不乾淨則保底逐條翻，確保每條都有內容。"""
        if len(grp) == 1:
            parts = [ztext.strip()]
        else:
            ko_lens = [len(entries[k]["text"].replace(" ", "")) for k in grp]
            parts = split_translation(ztext, ko_lens)
        if parts is None:
            print(f"  ⚠️  整句切回失敗，該句 {len(grp)} 條改逐條翻譯")
            parts = [ollama_translate_one(entries[k]["text"], glossary, ref or None)
                     for k in grp]
        for k, part in zip(grp, parts):
            entries[k]["translated"] = part
            entries[k]["done"] = True
            progress[entries[k]["index"]] = part

    def flush() -> None:
        nonlocal batch_groups, batch_texts, batch_refs
        if not batch_texts:
            return
        context = recent_context(entries, batch_groups[0][0])
        refs = batch_refs if any(batch_refs) else None
        translations = ollama_translate(batch_texts, glossary, context, refs)
        for grp, ztext, ref in zip(batch_groups, translations, batch_refs):
            assign_group(grp, ztext, ref)
        Path(progress_path).write_text(
            json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        batch_groups, batch_texts, batch_refs = [], [], []

    for gi, grp in enumerate(groups):
        if any(entries[k]["done"] for k in grp):   # （音樂）等，用原 text 輸出、不翻
            continue
        if all(entries[k]["index"] in progress for k in grp):  # 中斷續傳：整句已翻
            for k in grp:
                entries[k]["translated"] = progress[entries[k]["index"]]
                entries[k]["done"] = True
            continue
        batch_groups.append(grp)
        batch_texts.append(" ".join(entries[k]["text"] for k in grp))
        batch_refs.append(group_ref(grp))
        if len(batch_texts) >= BATCH_SIZE:
            print(f"  [{int((gi + 1) / total_g * 100):3d}%] 翻譯第 {gi + 1}/{total_g} 句…")
            flush()

    if batch_texts:
        print(f"  [100%] 翻譯最後 {len(batch_texts)} 句…")
    flush()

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

#!/usr/bin/env python3
"""
whisper_prompt.py - 從 glossary.json 組出 whisper 的 --initial-prompt 字串

用法：
    mlx_whisper ... --initial-prompt "$(python3 scripts/whisper_prompt.py)"

規則：
    - 取所有「非底線」分類（團體、成員…）的『韓文 key』
    - 另外加上 _whisper_only 清單（只幫辨識、不需中譯的韓文詞，如泰菜名）
    - 輸出一段以逗號分隔、句號結尾的自然韓文提示，偏向模型解碼這些拼法
    - glossary 不存在或為空時，輸出空字串（whisper 等同未提示）
"""

import json
from pathlib import Path

GLOSSARY_PATH = Path(__file__).with_name("glossary.json")


def build_prompt() -> str:
    if not GLOSSARY_PATH.exists():
        return ""
    try:
        data = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return ""

    terms: list[str] = []
    for key, val in data.items():
        if key == "_whisper_only" and isinstance(val, list):
            terms.extend(str(t) for t in val)
            continue
        if key.startswith("_"):
            continue
        if isinstance(val, dict):
            terms.extend(val.keys())  # 韓文 key

    # 去重、保留順序
    terms = list(dict.fromkeys(t.strip() for t in terms if t.strip()))
    if not terms:
        return ""
    return ", ".join(terms) + "."


if __name__ == "__main__":
    print(build_prompt())

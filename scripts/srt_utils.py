"""SRT 共用工具：解析與時間碼轉換。

各腳本原本各自維護一份 parse_srt／秒數↔時間碼轉換，
同類 bug（如毫秒進位）得逐檔修；統一收斂到這裡。
"""

import re
from pathlib import Path

_TIME_RE = re.compile(r"(\d+:\d+:\d+[,.]\d+)\s*-->\s*(\d+:\d+:\d+[,.]\d+)")


def ts_to_sec(t: str) -> float:
    """'HH:MM:SS,mmm'（或 '.' 分隔毫秒）→ 秒。"""
    t = t.strip().replace(",", ".")
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def sec_to_ts(s: float) -> str:
    """秒 → 'HH:MM:SS,mmm'。負數視為 0。
    先轉總毫秒再拆，避免 round((s%1)*1000) 進位成 1000 產出非法時間碼。"""
    total_ms = max(0, int(round(s * 1000)))
    h, rem = divmod(total_ms, 3600000)
    m, rem = divmod(rem, 60000)
    sec, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def parse_srt(path) -> list[dict]:
    """解析 SRT，回傳 [{index, time, start, end, text}, ...]。
    - index／time 為原始字串，start／end 為秒（float）
    - text 多行以 '\\n' 保留
    - 缺行、時間碼格式錯誤、內文為空的 block 一律跳過
    """
    content = Path(path).read_text(encoding="utf-8")
    blocks = re.split(r"\n{2,}", content.strip())
    entries = []
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        m = _TIME_RE.match(lines[1].strip())
        if not m:
            continue
        text = "\n".join(lines[2:]).strip()
        if not text:
            continue
        entries.append({
            "index": lines[0].strip(),
            "time": lines[1].strip(),
            "start": ts_to_sec(m.group(1)),
            "end": ts_to_sec(m.group(2)),
            "text": text,
        })
    return entries

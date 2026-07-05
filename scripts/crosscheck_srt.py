#!/usr/bin/env python3
"""句子級跨來源交叉校對——用另一來源的字幕（如官方英文硬字幕）檢查中文譯文。

定位：**預篩工具**（實測 qwen2.5:14b 對照 ground truth：precision／recall 皆約 50%），
產報告供分流，不自動改。字幕 ≤500 條時，首選作法是把「中文↔參考」配對清單
全部倒給 Claude 直接掃描（實測 434 對全掃、38 處錯誤全中）；本工具用於
超長片預篩或離線批次。

⚠️ 為何不用 polish_srt 做這件事：cue 級重疊配對會把同一句參考字幕配到多條相鄰
短 cue，模型會把整句翻譯塞進每一條（實測 305/434 條被改壞）。本工具改成：
  1. 先把中文 cue 依標點／時間間隔合併成「句子」（超短感嘆句直接跳過）
  2. 句子級與參考字幕按時間重疊配對
  3. 只判斷「明確錯誤」（人名錯、意思相反、亂譯），粒度／詳略差異不報
  4. **輸出報告、不自動改**——修正由人（或 Claude）核對後套用

用法：
    python3 scripts/crosscheck_srt.py <中文.srt> <參考.srt> [-o report.md]
"""

import argparse
import os
import re
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srt_utils import parse_srt, sec_to_ts

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:14b"
NUM_CTX = 8192
BATCH = 6
GAP_BREAK = 0.7      # 相鄰 cue 間隔大於此秒數 → 斷句
MAX_CUES = 6
MAX_CHARS = 60
_ZH_END = tuple("。！？…!?")

PROMPT = (
    "以下每組是影片同一時段的「中文字幕」與「官方字幕」（另一語言的官方翻譯）。\n"
    "注意兩者粒度不同：中文是逐句碎片，官方字幕常一次涵蓋好幾句話；"
    "同一時段也可能有多人說話，中文可能是官方字幕沒收錄的另一人插話。\n"
    "請只報「明確錯誤」：\n"
    "- **人名／團名／專有名詞錯誤**（音譯錯、寫成別人、亂碼）→ 報，並給正確寫法\n"
    "- 中文意思與官方字幕**明確相反**，或完全對不上官方字幕的任何部分且像亂譯 → 報\n"
    "以下一律輸出 OK、不要報：\n"
    "- 中文只對應官方字幕的一小部分（粒度差異）\n"
    "- 官方字幕沒收錄的簡短口語與應答（謝謝、好啊、帥吧、是的…）\n"
    "- 詳略、斷句、語氣、敬語差異\n"
    "格式嚴格為：[序號] OK，或 [序號] 問題=一句話說明；建議=修正後的繁體中文。不要輸出其他說明。\n\n"
)
MIN_ZH_CHARS = 5  # 句子總字數小於此值（純感嘆／應答）不送檢，機械性砍掉粒度誤報


def group_zh(entries):
    """中文 cue 合併成句子，回傳 list[list[entry]]。"""
    groups, cur = [], []
    for i, e in enumerate(entries):
        cur.append(e)
        end = e["text"].rstrip().endswith(_ZH_END)
        if not end and i + 1 < len(entries):
            if entries[i + 1]["start"] - e["end"] > GAP_BREAK:
                end = True
        chars = sum(len(x["text"]) for x in cur)
        if end or len(cur) >= MAX_CUES or chars >= MAX_CHARS or i + 1 == len(entries):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def ref_for(grp, refs):
    gs, ge = grp[0]["start"], grp[-1]["end"]
    hits = [r["text"] for r in refs if r["start"] < ge and r["end"] > gs]
    return " / ".join(dict.fromkeys(hits))


def ask(batch):
    numbered = "\n".join(
        f"[{i+1}] 中文：{zh}\n    官方：{ref}" for i, (zh, ref) in enumerate(batch))
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL, "prompt": PROMPT + numbered, "stream": False,
        "options": {"temperature": 0.1, "num_ctx": NUM_CTX}}, timeout=180)
    r.raise_for_status()
    out = [None] * len(batch)
    for line in r.json()["response"].splitlines():
        m = re.match(r"\[(\d+)\]\s*(.*)", line.strip())
        if not m:
            continue
        idx = int(m.group(1)) - 1
        body = m.group(2).strip()
        if 0 <= idx < len(batch) and body.upper() != "OK" and "問題" in body:
            out[idx] = body
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zh_srt")
    ap.add_argument("ref_srt")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()

    zh = parse_srt(args.zh_srt)
    refs = parse_srt(args.ref_srt)
    groups = group_zh(zh)
    tasks = []  # (group, zh_text, ref_text)
    skipped_short = 0
    for g in groups:
        zh_text = " ".join(e["text"] for e in g)
        if len(re.sub(r"[\s，。！？…]", "", zh_text)) < MIN_ZH_CHARS:
            skipped_short += 1
            continue
        ref = ref_for(g, refs)
        if ref:
            tasks.append((g, zh_text, ref))
    print(f"📊 {len(zh)} 條 → {len(groups)} 句；跳過超短句 {skipped_short}，"
          f"{len(tasks)} 句有參考字幕可比對")

    flagged = []
    for bi in range(0, len(tasks), BATCH):
        chunk = tasks[bi:bi + BATCH]
        try:
            results = ask([(z, r) for _, z, r in chunk])
        except Exception as exc:
            print(f"  ⚠️ 批次失敗（{exc}），跳過")
            continue
        for (g, z, r), verdict in zip(chunk, results):
            if verdict:
                flagged.append((g, z, r, verdict))
        print(f"  [{min(bi+BATCH, len(tasks))}/{len(tasks)}] 已標記 {len(flagged)}", flush=True)

    out_path = args.output or (os.path.splitext(args.zh_srt)[0] + ".crosscheck.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# 交叉校對報告：{os.path.basename(args.zh_srt)}\n\n"
                f"參考來源：{os.path.basename(args.ref_srt)}；"
                f"{len(tasks)} 句比對、標記 {len(flagged)} 句。\n"
                f"**僅供人工核對，未自動修改。**\n\n")
        for g, z, r, verdict in flagged:
            span = f"{sec_to_ts(g[0]['start'])} → {sec_to_ts(g[-1]['end'])}"
            idxs = ",".join(e["index"] for e in g)
            f.write(f"## [{span}]（cue {idxs}）\n- 中文：{z}\n- 官方：{r}\n- {verdict}\n\n")
    print(f"✅ 報告 → {out_path}（標記 {len(flagged)}/{len(tasks)} 句）")


if __name__ == "__main__":
    main()

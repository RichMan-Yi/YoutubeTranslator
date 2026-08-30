#!/usr/bin/env python3
"""影片處理進度帳本：讓任何中途中斷（當機、jetsam、/clear）都能從斷點續跑。

每支影片一個工作目錄 processing/<影片名>/，所有中間檔都放裡面，
目錄裡的 state.json 記錄 URL、路由與每個步驟的完成狀態（原子寫入）。

用法（<dir> 一律是該影片的工作目錄）：
  python3 scripts/pipeline_state.py init <dir> --url <URL> --id <影片ID> --title <標題>
  python3 scripts/pipeline_state.py mark <dir> <step> [--output 產出檔] [--current 目前主檔] \
      [--note 備註] [--status done|skipped]
  python3 scripts/pipeline_state.py set <dir> --route caption|hardsub|livesub   # 記錄路由決策
  python3 scripts/pipeline_state.py status <dir>        # 已完成步驟＋目前主檔（續跑時先看這個）
  python3 scripts/pipeline_state.py readme <dir>        # 由 state 產出 README.md 內容（stdout）

慣例步驟名（依路由取用）：download, detect, audio, demucs, whisper, ocr, clean,
hallucination, gaps, windows, translate, polish, crosscheck, finalize
"""

import argparse
import json
import os
import sys
from datetime import datetime

STATE = "state.json"

# 各路由的標準步驟序（set --route 時預填為 unstarted；臨時步驟仍可隨時 mark 附加）
ROUTE_STEPS = {
    "caption": ["download", "detect", "audio", "demucs", "whisper",
                "hallucination", "gaps", "translate", "polish", "finalize"],
    "hardsub": ["download", "detect", "ocr", "clean", "audio", "demucs",
                "whisper", "gaps", "translate", "polish", "finalize"],
    "livesub": ["download", "detect", "ocr", "clean", "audio", "windows",
                "translate", "polish", "crosscheck", "finalize"],
}


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load(d):
    p = os.path.join(d, STATE)
    if not os.path.exists(p):
        sys.exit(f"❌ 找不到 {p}（先跑 init）")
    with open(p) as f:
        st = json.load(f)
    # 舊記錄缺 seq 時按檔案順序補號（JSON key 順序＝寫入順序）
    used = [s["seq"] for s in st.get("steps", {}).values() if "seq" in s]
    nxt = max(used, default=0) + 1
    for s in st.get("steps", {}).values():
        if "seq" not in s:
            while nxt in used:
                nxt += 1
            s["seq"] = nxt
            used.append(nxt)
    return st


def save(d, st):
    st["updated"] = now()
    p = os.path.join(d, STATE)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init")
    p.add_argument("dir")
    p.add_argument("--url", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--route", default="")

    p = sub.add_parser("mark")
    p.add_argument("dir")
    p.add_argument("step")
    p.add_argument("--output", default="")
    p.add_argument("--current", default="", help="此步驟後的主 srt（續跑時接手用）")
    p.add_argument("--note", default="")
    p.add_argument("--status", default="done", choices=["done", "skipped", "started"])

    p = sub.add_parser("set")
    p.add_argument("dir")
    p.add_argument("--route", required=True)

    p = sub.add_parser("status")
    p.add_argument("dir")

    p = sub.add_parser("ps", help="掃描所有工作目錄，列出進行中／下一步（即時視圖，無第二份資料）")
    p.add_argument("root", nargs="?", default="processing")

    p = sub.add_parser("get", help="印出單一步驟的狀態（unstarted|started|done|skipped），供腳本判斷續跑")
    p.add_argument("dir")
    p.add_argument("step")

    p = sub.add_parser("readme")
    p.add_argument("dir")

    a = ap.parse_args()

    if a.cmd == "init":
        os.makedirs(a.dir, exist_ok=True)
        p = os.path.join(a.dir, STATE)
        if os.path.exists(p):
            sys.exit(f"⚠️ {p} 已存在——要續跑請先看 status，不要重新 init")
        save(a.dir, {"url": a.url, "video_id": a.id, "title": a.title,
                     "route": a.route, "created": now(), "current": "", "steps": {}})
        print(f"✅ 已建立 {p}")

    elif a.cmd == "mark":
        st = load(a.dir)
        prev = st["steps"].get(a.step)
        seq = prev["seq"] if prev and "seq" in prev else \
            max((s.get("seq", 0) for s in st["steps"].values()), default=0) + 1
        st["steps"][a.step] = {"seq": seq, "status": a.status, "output": a.output,
                               "note": a.note, "time": now()}
        if a.current:
            st["current"] = a.current
        save(a.dir, st)
        print(f"✅ {a.step} → {a.status}" + (f"（主檔：{a.current}）" if a.current else ""))

    elif a.cmd == "set":
        st = load(a.dir)
        st["route"] = a.route
        # 預填該路由的標準步驟為 unstarted（已有記錄的不動），讓 status 顯示完整計畫
        for name in ROUTE_STEPS.get(a.route, []):
            if name not in st["steps"]:
                seq = max((s.get("seq", 0) for s in st["steps"].values()), default=0) + 1
                st["steps"][name] = {"seq": seq, "status": "unstarted",
                                     "output": "", "note": "", "time": ""}
        save(a.dir, st)
        print(f"✅ 路由 → {a.route}（未執行步驟已預填）")

    elif a.cmd == "status":
        st = load(a.dir)
        print(f"標題：{st['title']}\nURL：{st['url']}\n路由：{st['route'] or '（未定）'}")
        print(f"目前主檔：{st['current'] or '（無）'}")
        print("步驟：")
        for name, s in sorted(st["steps"].items(), key=lambda kv: kv[1]["seq"]):
            mark = {"done": "✅", "skipped": "⏭️", "unstarted": "⬜"}.get(s["status"], "🔄")
            extra = "、".join(x for x in [s["output"], s["note"]] if x)
            print(f"  {s['seq']:02d} {mark} {name}  {s['time']}" + (f"  {extra}" if extra else ""))
        if not st["steps"]:
            print("  （尚無）")

    elif a.cmd == "ps":
        dirs = sorted(d for d in (os.path.join(a.root, n) for n in os.listdir(a.root))
                      if os.path.exists(os.path.join(d, STATE))) if os.path.isdir(a.root) else []
        if not dirs:
            print("（無進行中的工作目錄）")
        for d in dirs:
            st = load(d)
            steps = sorted(st["steps"].items(), key=lambda kv: kv[1]["seq"])
            running = []
            for n, s in steps:
                if s["status"] == "started":
                    mins = (datetime.now() - datetime.strptime(s["time"], "%Y-%m-%d %H:%M:%S")).total_seconds() / 60
                    running.append(f"{n}（已 {mins:.0f} 分）")
            nxt = next((n for n, s in steps if s["status"] == "unstarted"), None)
            done = sum(1 for _, s in steps if s["status"] in ("done", "skipped"))
            print(f"▶ {st['title']}")
            print(f"    進度 {done}/{len(steps)}"
                  + (f"｜🔄 {'、'.join(running)}" if running else "")
                  + (f"｜下一步：{nxt}" if nxt and not running else ""))

    elif a.cmd == "get":
        st = load(a.dir)
        s = st["steps"].get(a.step)
        print(s["status"] if s else "unstarted")

    elif a.cmd == "readme":
        st = load(a.dir)
        final = st["steps"].get("finalize", {}).get("output", "") or st["current"]
        n = ""
        fp = os.path.join(a.dir, final) if final else ""
        if fp and os.path.exists(fp):
            with open(fp) as f:
                n = f"（{f.read().count(' --> ')} 條）"
        print(f"# {st['title']}\n")
        print(f"- 原始連結：{st['url']}")
        print(f"- 處理日期：{st['created'][:10]}")
        print(f"- 流程：/{st['route'] or 'caption'}")
        if final:
            print(f"- 最終字幕：{final}{n}")


if __name__ == "__main__":
    main()

# TODO — 正確性／效能改進清單

（2026-07-05 演唱會影片全流程已驗證完成；多語言化、長片流程、長任務防護的
說明都已寫入 CLAUDE.md 與 caption.md。事故記錄與教訓見 git log 與 CLAUDE.md「長任務防護」。）

## 待辦（未來改進）

### 更新 hardsub.md（skill 落後於腳本能力）
補上多語言參數（`OCR_LANG`／`OCR_SCRIPT`／`CLEAN_SCRIPT`）、OCR checkpoint／`--resume`、
翻譯步驟的 `--source-lang` 與 `--ref` 融合翻譯。

### 新增 /livesub skill（演唱會／長片硬字幕流程）
把 CLAUDE.md 裡驗證過的流程寫成一步步的操作手冊：
判斷條件（長片＋硬字幕＋歌曲不翻）→ 全片 OCR（含 resume）→ clean（latin/kana）→
`transcribe_windows.py --demucs` 按窗聽寫 → 融合翻譯 → 潤稿 →
人工抽查清單（人名聽錯、「謝謝觀看」幻覺、歌詞殘留、VCR 補譯）→ 歸檔。

### 句子級的跨來源交叉校對
用另一來源字幕（如官方英文硬字幕）自動校對譯文，目前只能人工抽查。
cue 級 polish 已實測不可行（重疊配對把同一句英文塞進多條相鄰 cue，305/434 被改壞）。
正確做法：沿用 `translate_srt.group_sentences` 把譯文合併成句子再與另一來源配對比對，
只在語意明顯矛盾時標記／修正。適用場景再出現時實作。

### 通用分塊全片 demucs（可選）
`transcribe_windows.py --demucs` 解決了「有硬字幕地圖」的長片。
**無硬字幕的長片**（>40 分鐘）目前沒有安全的人聲分離路徑——
需要一個分塊處理版（如 10 分鐘一塊、邊界重疊淡接、逐塊寫檔）。遇到再做。

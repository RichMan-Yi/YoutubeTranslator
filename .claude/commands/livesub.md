演唱會／長片（>40 分鐘）且**硬字幕語言≠語音語言**時的字幕流程（例：日語演唱會＋官方英文硬字幕）。核心思路：硬字幕出現處＝值得翻譯的談話（ment）地圖——**只聽寫有字幕的時間窗**（2h 演唱會實測省 75% 聽寫量、避開音樂段幻覺），翻譯時雙來源融合。歌曲預設不翻。

> 由 `/caption` 步驟 1.5 的 `detect_hardsub.py` 路由到此。判定條件：
> 有硬字幕、字幕語言≠語音語言、覆蓋率低（~20-40%）且無字幕區以音樂為主。
> 若無字幕區仍有大量對話（VAD 檢查），改走 whisper 全片＋翻譯時 `--ref`。
> 實戰參照：2026-07-05 的 2h11m i-dle 橫濱場（輸出於 output/20260705/）。

依序執行，每步完成後再繼續。長任務全部掛背景（`run_in_background`）＋`caffeinate`。

**工作目錄與續跑**（同 /caption 步驟 0，含長任務先 mark started）：每支影片一個 `processing/<影片名>/`，
所有檔案放裡面；開工前先 `pipeline_state.py ps` 掃全局（各影片進度／進行中／下一步），
再 `init`（已有 state.json＝續跑，用 `status` 看單支進度、從第一個未完成步驟接手），每完成一步 `mark`（步驟名：download、detect、ocr、clean、
windows、translate、polish、crosscheck、finalize），最後由 `readme` 子命令產 README.md。

---

## 步驟 1｜下載與偵察

```bash
yt-dlp --cookies-from-browser chrome -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best" -o "processing/<影片名>/%(title)s.%(ext)s" "<URL>"
python3 scripts/detect_hardsub.py "<影片檔>"   # 確認字幕語言與覆蓋率
```

另抽 2～3 格有字幕的畫面確認版面（黑底有無、位置），決定 `OCR_*` 參數。

---

## 步驟 2｜全片 OCR 硬字幕（長跑，1.5～2 小時）

```bash
OCR_LANG=en-US OCR_DARK_FRAC_MIN=0 caffeinate -i python3 scripts/ocr_srt.py "<影片檔>"
```

- 語言依偵測結果（`en-US`／`ja-JP`／`ko-KR`）；官方白字無黑底 → `OCR_DARK_FRAC_MIN=0`
- **邊跑邊寫 checkpoint**，中斷後同指令加 `--resume` 續跑（會沿用已完成部分）
- 期間可並行步驟 3 的音訊提取（但**不要**並行全片 demucs——記憶體會撞）

---

## 步驟 3｜清理＋提取音訊

```bash
CLEAN_SCRIPT=latin python3 scripts/clean_srt.py "<影片檔名>.ocr.srt" "<影片檔名>.clean.srt"
ffmpeg -i "<影片檔>" -vn -ar 16000 -ac 1 -c:a pcm_s16le "audio_<id>.wav" -y
```

- `CLEAN_SCRIPT` 依字幕語言（latin／kana／hangul）；latin 模式會濾舞台 LED 全大寫雜訊
- 讀 `.clean.srt` 確認條數合理（演唱會 2h 約 200～400 條）、抽查內容

---

## 步驟 4｜按窗聽寫（demucs＋whisper 只跑字幕窗口）

⚠️ **不要全片 inline demucs**（該作法已棄用，35 分鐘實測即 OOM；需要全片時用 `demucs_chunked.py`）、**不要全片 whisper**（音樂段大量幻覺）。

```bash
caffeinate -i python3 scripts/transcribe_windows.py \
  "<影片檔名>.clean.srt" "audio_<id>.wav" --language ja --demucs
```

- `--language` 依語音語言；`--demucs` 按窗人聲分離（記憶體有界）
- 逐窗 checkpoint；中斷後加 `--resume` 跳過已完成窗口
- 輸出 `audio_<id>.windows.srt`（語音原文，時間碼為全片絕對時間）

---

## 步驟 5｜融合翻譯（原文為主、硬字幕為 ref）

```bash
python3 scripts/translate_srt.py "audio_<id>.windows.srt" \
  --source-lang ja --ref "<影片檔名>.clean.srt"
```

- 原文聽寫是語意基準；官方字幕按時間碼注入 prompt，解歧義、校人名
- 翻譯後跑 opencc 簡繁轉換（同 /caption 步驟 5）

---

## 步驟 6｜潤稿＋交叉校對

```bash
# 潤稿：對照「聽寫原文」（同時間軸一對一，安全）
python3 scripts/polish_srt.py "<輸出的 .zh-Hant.srt>" --lang zh --source "audio_<id>.windows.srt"
# 潤稿後再跑一次 opencc

# （選用）crosscheck 預篩：對照「官方硬字幕」產報告（句子級，不自動改）
# 實測 precision/recall 約 50%，僅當超長片的分流輔助；主力是步驟 7 的 Claude 全檔掃描
python3 scripts/crosscheck_srt.py "<潤稿後 .srt>" "<影片檔名>.clean.srt"
```

⚠️ 不要拿官方字幕（跨來源）當 polish 的 `--source`——cue 級配對會把同一句塞進多條相鄰 cue。

---

## 步驟 7｜Claude 全檔掃描修正（主力步驟）

寫暫存腳本把「中文譯文 ↔ 官方字幕」按時間重疊配對、全部輸出成清單，**由 Claude 逐條掃描**
（實測 434 對可一次讀完，錯誤全中，優於 crosscheck 預篩）。重點：

1. **人名／團名聽錯**：粉絲名（如 Neverland 會被聽成各種變體）、成員名、節目名——統一修正
2. **whisper 幻覺**：「謝謝觀看／ご視聴ありがとう」類幻覺句（多在歌曲邊緣窗口）——刪除
3. **歌曲段殘留**：歌詞碎片、LED 文字亂譯——依「歌曲不翻」原則刪除
4. **VCR／短劇段**：若官方字幕有完整劇情而聽寫失敗（背景音樂太吵），
   用官方字幕的時間軸補譯（人工翻譯插入）
5. 修正後重新編號排序、確認時間碼單調

---

## 步驟 8｜整理檔案

處理日期資料夾（`YYYYMMDD`）。mark finalize（`--output` 帶最終字幕檔名）、
`pipeline_state.py readme` 產 README.md，然後 `mv "processing/<影片名>" "output/<YYYYMMDD>/<影片名>"`。
確認 `processing/` 已清空（state.json 隨資料夾保留，作為處理紀錄）。

完成後回報：影片標題、OCR 條數、窗口數與聽寫分鐘數、最終字幕條數、人工修正摘要。

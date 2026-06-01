# CLAUDE.md

執行流程請見 `.claude/commands/yt.md`（`/yt` skill）。
以下是執行過程中需要注意的技術細節。

## 注意事項

### 日期資料夾
使用**處理日期**（下載並製作字幕當天），不使用 YouTube 上傳日期或影片內容日期。

### demucs 採樣率
ffmpeg 輸出的 `audio_<id>.wav` 是 16kHz，但 demucs（htdemucs）需要 44.1kHz。
**必須在呼叫 `apply_model` 前先升頻，輸出後再降回 16kHz。**
漏掉此步驟會導致音訊時長壓縮至原始的 1/3（16000/44100），whisper 產出的時間碼全部錯誤。

### demucs 儲存音訊
`torchaudio.save` 在新版本需要 TorchCodec，容易出現 dylib 載入失敗。
改用 `soundfile.write` 儲存，可完全避開此問題。

### whisper 幻覺處理
演唱會、音樂活動等有大量背景音樂的影片，whisper 會產生重複幻覺音節。
`scripts/translate_srt.py` 會自動偵測（同一詞重複 ≥8 次）並合併為一條 `（音樂）`，無需手動處理。

### 翻譯工具
使用 `scripts/translate_srt.py` + Ollama（qwen2.5:7b）本機翻譯。
- Ollama 需在背景執行（Mac app 自動啟動，或 `brew services start ollama`）
- 翻譯後用 `opencc`（s2tw）做簡繁轉換，確保全為繁體中文

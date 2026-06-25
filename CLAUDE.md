# CLAUDE.md

執行流程請見 `.claude/commands/caption.md`（`/caption` skill）。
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

### whisper 辨識參數
- `--no-speech-threshold 0.3`：預設 0.6 太嚴，會漏掉安靜段落的對話
- `--compression-ratio-threshold 1.8`：過濾重複幻覺
- `--initial-prompt`：由 `scripts/whisper_prompt.py` 從 `glossary.json` 組出專有名詞提示
  （只取韓文側＋`_whisper_only`），讓 whisper 正確拼出團名／成員名；
  `retranscribe_hallucinations.py` 重聽時也會套用同一份提示

### demucs 一律執行
無論影片類型都跑人聲分離：訪談類不會變差，演唱會／音樂類明顯改善辨識品質。

### whisper 幻覺處理
演唱會、音樂活動等有大量背景音樂的影片，whisper 會產生重複幻覺音節。
偵測規則：同一詞重複 ≥8 次，或無空格的連續重複片段（如「어머어머어머…」）。
- `scripts/retranscribe_hallucinations.py` 會把幻覺區段的音訊切出來重跑 whisper，救回被吃掉的對話
- `scripts/translate_srt.py` 翻譯時會把殘留的幻覺合併為一條 `（音樂）`

### 翻譯與潤稿工具
使用 `scripts/translate_srt.py` + Ollama 本機翻譯。
- 翻譯模型：`qwen2.5:14b`（本機為 M4/16GB；32b 約 20GB 裝不下，14b 約 9GB 是上限）
- 自動套用 `scripts/glossary.json` 術語表（團名／成員名等，僅注入該批有出現的詞）
  與前 3 條「原文＋譯文」滾動上下文，提升用詞一致性與跨批連貫度
- Ollama 需在背景執行（Mac app 自動啟動，或 `brew services start ollama`）
- 翻譯後用 `opencc`（s2tw）做簡繁轉換，確保全為繁體中文
  （安裝：`pip install opencc-python-reimplemented --break-system-packages`）
- 改用本機 Ollama 的原因：不消耗 Claude context、且無網路也能運作

潤稿用 `scripts/polish_srt.py`：
- 中文用 `qwen2.5:14b`；**韓文必須用 `exaone3.5:7.8b`**（韓文是語言能力問題，換大的 qwen 也救不了）
- 中文潤稿可加 `--source <韓文.srt>` 對照原文校對，抓誤譯／漏譯（非僅潤飾通順）
- qwen 韓文能力不足：實測潤 686 條韓文改了 177 條且多為誤改
  （半語改敬語、改變原意、把「애티튜드」改成亂碼「애ude」、混入漢字），故韓文不可用 qwen

# CLAUDE.md

執行流程（**統一入口：/caption**，其步驟 1.5 用 `detect_hardsub.py` 偵測後路由）：

```
偵測硬字幕（每支影片都做）
├─ 無硬字幕 → /caption（whisper only）
└─ 有硬字幕（同時判定字幕語言）
   ├─ 字幕語言 == 語音語言 → /hardsub：OCR 為主來源，whisper 全片當 ref＋補洞
   └─ 字幕語言 != 語音語言
      ├─ 覆蓋率低且無字幕區為音樂（演唱會）→ /livesub：按窗聽寫＋融合翻譯
      └─ 無字幕區仍有大量對話 → /caption 全片 whisper＋翻譯時 --ref
```

原則：**whisper 無論哪條路都跑**；有硬字幕就雙來源整合（translate `--ref` 融合翻譯）。

以下是執行過程中需要注意的技術細節。

## 注意事項

### 工作目錄與續跑（processing/＋state.json）
處理中的影片放 `processing/<影片名>/`（所有中間檔集中、根目錄保持乾淨），
目錄內 `state.json` 由 `scripts/pipeline_state.py` 維護（init／mark／set／status／readme／ps）：
記 URL、路由決策、每步驟完成狀態與「目前主 srt」。**每完成一步就 mark**——
任何中斷（當機、jetsam、/clear）後用 `status` 看進度、從第一個未完成步驟續跑。
為什麼不用檔案存在推斷進度：分不出「跑過但無產出（如無幻覺）」和「還沒跑」，
路由與主檔指標也需要顯式記錄。完工後 `readme` 子命令產 README.md、
整個目錄搬進 `output/<日期>/`（state.json 保留當處理紀錄）。

### 日期資料夾
使用**處理日期**（下載並製作字幕當天），不使用 YouTube 上傳日期或影片內容日期。
日期資料夾下**每支影片建立獨立子資料夾**（名稱＝影片名），同一天多支影片不可混放。
每個影片子資料夾內放 `README.md`：原始連結（URL）、處理日期、使用流程、最終字幕檔名與條數。
長期保留的成品另有 `output/permanent/`（同樣每影片一個子資料夾）。

### demucs 採樣率
ffmpeg 輸出的 `audio_<id>.wav` 是 16kHz，但 demucs（htdemucs）需要 44.1kHz。
**必須在呼叫 `apply_model` 前先升頻，輸出後再降回 16kHz。**
漏掉此步驟會導致音訊時長壓縮至原始的 1/3（16000/44100），whisper 產出的時間碼全部錯誤。

### demucs 分段處理
`apply_model` 預設 `split=False`，會把整條音軌一次餵進模型；htdemucs 訓練 segment 僅約 8 秒，
長片在 16GB 記憶體上會大量 swap 甚至 OOM。**必須帶 `split=True, overlap=0.25`**（demucs CLI 內部亦如此）。
⚠️ **全片 inline 作法（整條音軌一次進 apply_model）已棄用，不設時長門檻**：
split=True 只解決模型運算記憶體，整條輸入／輸出張量仍全駐 RAM，且實際峰值遠高於
「四軌 ≈85MB/分鐘」的帳面估算（resample 副本、padding、Metal 配置行為都不在模型裡）——
2 小時實測撐爆 16GB，**35 分鐘影片在帳面 12GB 可用時實測仍兩度被 jetsam 收割**。
動態算「可用記憶體→安全時長」不可行：估算模型已知會低估，且可用記憶體跑到一半就會變。
一律改用（峰值只由塊長決定、與影片總長無關）：
- 有硬字幕地圖 → `transcribe_windows.py --demucs`（按窗分段）
- 需要全片 → `demucs_chunked.py`（預設 600 秒一塊、邊界 crossfade、逐塊寫檔；
  實測約 4.9x 即時、品質無可聞差異；記憶體緊張時 `--chunk 300`）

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
- ⚠️ **重跑本身也會隨機塌陷**（音樂背景片段常觸發溫度回退＝採樣解碼，同一段有時整段
  又吐幻覺被濾光→誤蓋 `（音樂）`，實測 30 秒真對話就這樣被蓋掉）。已加兩層防護：
  ① retranscribe 結果過少（<1.5 字/秒）時自動去 prompt 重試、取文字較多者
  ② recover_gaps 不把 `（音樂）` 佔位符算進字幕覆蓋範圍，交由獨立 VAD 仲裁——
  真音樂則保留佔位符、有人聲則補回對話並撤下佔位符（**gaps 步驟因此必跑**，
  它是誤蓋 `（音樂）` 的最後防線）
- `scripts/translate_srt.py` 翻譯時會把殘留的幻覺合併為一條 `（音樂）`

### 硬字幕偵測（detect_hardsub.py）
`scripts/detect_hardsub.py` 是路由用的偵測器：抽 16 格、對**底部字幕帶**分別跑 ko／ja／en
Vision OCR，套「置中＋script 比例」過濾後統計命中率，回報覆蓋率與路由建議。
- **靠 macOS Vision（PyObjC）**：跟 `ocr_srt.py` 同一顆 OCR 引擎，**只能在 Mac 跑**
  （換平台要改 PaddleOCR／Tesseract）。
- ⚠️ **只掃底部 30% 帶＋水平置中**：故只認得「畫面正下方置中」的字幕。回報的**覆蓋率＝
  底部帶命中格數／總格數，不等於畫面上字幕總量**。字幕散在各處的綜藝／vlog（頂部標籤、
  側邊字卡、全螢幕 gag、非置中說話者標籤）會被**嚴重低估、甚至誤判無字幕**。
- **懷疑有 off-band 字幕時**（覆蓋率偏低、或影片本來就是重編輯綜藝）：用全畫面 OCR
  逐格掃描（對整格 OCR、印出每個文字塊的正規化 cx/cy 與九宮格區塊）核對真實分佈，
  再決定要不要放寬 `OCR_BAND_RATIO`／`OCR_CX_LO/HI`／`OCR_DARK_FRAC_MIN`。
  ⚠️ 放寬位置過濾會同時收進大量實景招牌雜訊（店招、車站告示、廣告），需搭配黑底框
  或人工分辨「編輯字卡 vs 背景招牌」。

### 硬字幕 OCR（/hardsub）
`scripts/ocr_srt.py` 用 macOS Vision 從畫面下方字幕帶 OCR 出韓文硬字幕。
- **必須用 accurate level**（`VNRequestTextRecognitionLevelAccurate`）：fast level 只支援拉丁字母，
  韓文會辨識成亂碼（如「나왔어」→「LF2k」）。
- **辨識語言只設 `ko-KR`**：加入 `en` 會把畫面雜訊辨識成拉丁字母混入字幕。
- **三重雜訊過濾**（背景遊戲機標籤、角落 logo、置中貼圖／promo 文字）：
  ① 文字框水平置中（`CX_RANGE`）② 文字框背景為暗色（黑底框，`DARK_LUMA`/`DARK_FRAC_MIN`）
  ③ 韓文字比例。其中**黑底框亮度過濾是關鍵**——置中貼圖位置也置中、信心值也可能不高，
  唯一穩定的區分是「真字幕在半透明黑底上、雜訊在亮背景上」。
- 去重比對只比韓文字、忽略標點空白，避免 OCR 標點抖動把同句切成多條。
- 輸出 `.ocr.srt` 後接 `scripts/clean_srt.py` 合併近似重複，再人工校對錯字，最後接翻譯流程。
- 版面不同（字幕非置中／非黑底／非韓文）時調 `ocr_srt.py` 頂部參數。
- `ocr_srt.py` 參數皆可用 `OCR_*` 環境變數覆蓋（如 `OCR_DARK_FRAC_MIN=0` 停用黑底過濾、
  `OCR_BAND_RATIO`、`OCR_CX_LO/HI`、`OCR_LANG`），`extract()` 也支援 `start`/`end` 時窗。
- **浮水印／logo 剔除**（`OCR_WATERMARK_FRAC`，預設 0.6，設 >1 停用）：放寬位置過濾
  （`OCR_CX_LO=0` 或 `OCR_BAND_RATIO` 拉高）掃全畫面時，固定不動的節目 logo／頻道浮水印／
  `출처:…` 來源標註會被收進來；本機制統計「同位置＋同文字」出現於 ≥ 該比例取樣影格者判為
  浮水印剔除。**刻意只用精確文字比對**：真字幕文字持續變化、絕不會觸發，故對正常流程零風險
  （band-only 時通常沒有浮水印命中，輸出與加此功能前完全一致）。
  ⚠️ **限制**：OCR 讀不穩的美術字 logo（同一 logo 每格辨識成 원희는／원희=스／저희는…）
  因無穩定文字鍵而抓不到；不改用「純位置」判定是因為真字幕也位置固定，純位置會誤刪對白
  （誤刪對白遠比殘留 logo 雜訊嚴重）。這種 logo 仍需人工或事後清。

### whisper 漏聽偵測與補聽
whisper 在配樂／intro montage 段會把語音判為 no-speech **整段丟棄**（時間碼直接跳過），
`retranscribe_hallucinations.py` 只抓幻覺重複、抓不到這種「靜默漏聽」。
`scripts/recover_gaps.py` 用**獨立的 silero-vad** 找出「VAD 有人聲、但字幕沒內容」的區段再補：
- 為何用 VAD：whisper 的 no_speech 門檻正是病根，用它自己判斷等於球員兼裁判；
  獨立 VAD 才能客觀指出「哪裡確實有人聲卻被漏掉」，且會自動略過純音樂靜默、避免誤補。
- 補洞兩種模式：`--mode ocr`（有硬字幕影片最準，讀畫面字幕不受背景音樂影響）、
  `--mode whisper`（切出該段、`--no-speech-threshold 1.0` 關門檻強制辨識）。
- **silero-vad 的 `read_audio` 走 torchcodec 會 dylib 載入失敗**（同 demucs 的坑）；
  `recover_gaps.py` 改用 `soundfile` 讀 wav 再傳 tensor 給 `get_speech_timestamps` 規避。
- **不要靠調 whisper 門檻解決漏聽**：降 `no-speech-threshold`／`logprob-threshold` 會把
  真正的音樂誤當語音、狂產幻覺，淨損失。補聽（VAD＋重跑／OCR）才是正解。
- ⚠️ **initial_prompt 會在音樂背景音訊上誘發提前終止**（整窗 15 秒只吐一句就停，
  KBS 廣播開場白實測 13 字 vs 去 prompt 後 103 字）。`recover_gaps.py` 已內建防護：
  帶 prompt 結果覆蓋率 <40% 或文字密度 <1.5 字/秒時，自動去 prompt 重試、取文字較多者；
  純數字／符號的補回段（音樂誤判）也會自動丟棄。
- 輸出 `.recovered.srt`（原字幕＋補回，合併重編號）。OCR 補回的抖動碎片，
  `recover_gaps.py` **只對補回段內部跑 clean_srt 清理**、原 whisper 字幕不碰。
- ⚠️ **clean_srt.py 只能套純 OCR 產出**：它的短句(min_duration)／雜訊(is_noise)過濾
  若套到 whisper 全文會誤刪短對白（實測整份跑會漏掉十幾句真對白）。補洞後若要省時，
  只翻譯補回段再依時間碼併回舊譯文即可，原譯文原封不動。

### 多語言支援（2026-07 起）
腳本預設韓文，可切換：
- `ocr_srt.py`：`OCR_LANG=en-US`／`ja-JP`（script 類型自動推斷，`OCR_SCRIPT` 可強制 hangul|latin|kana）
- `clean_srt.py`：`CLEAN_SCRIPT=latin`（英文硬字幕；此模式不刪英文與數字，並濾全大寫 LED 雜訊）
- `translate_srt.py`：`--source-lang ko|ja|en`（斷句規則與 prompt 隨語言切換）
- whisper 系列（retranscribe／recover_gaps／transcribe_windows）：`--language`／`--lang` 帶語言碼

### 演唱會／長片硬字幕流程（實戰驗證：2h11m 日文演唱會＋英文硬字幕）
歌曲不翻、只翻 ment。**不要全片 whisper**（音樂段大量幻覺、浪費運算）：
1. 全片 OCR 硬字幕（如英文：`OCR_LANG=en-US OCR_DARK_FRAC_MIN=0`）→ `clean_srt`（`CLEAN_SCRIPT=latin`）
   ——字幕出現處＝ment 時間地圖（2h 演唱會實測只有 33 分鐘，省 75% 聽寫）
2. `transcribe_windows.py <clean.srt> <audio.wav> --language ja --demucs`
   ——只聽字幕窗口、按窗 demucs（記憶體有界）、逐窗 checkpoint、`--resume` 可續跑
3. `translate_srt.py <windows.srt> --source-lang ja --ref <clean.srt>`
   ——**雙來源融合**：原文聽寫為語意基準，官方字幕按時間碼注入 prompt 解歧義／校人名
4. 潤稿：`polish_srt.py --lang zh --source <windows.srt>`（對照**聽寫原文**）。
   ⚠️ 不要拿另一來源（英文字幕）當 polish source——cue 級重疊配對會把同一句英文
   塞進多條相鄰 cue，造成大量重複（實測 305/434 條被改壞）
5. 跨來源矛盾修正（主力：**Claude 全檔掃描**）：把「譯文↔另一來源字幕」按時間重疊
   配對輸出清單、Claude 逐條掃（434 對可一次讀完、錯誤全中）——人名聽錯
   （Neverland／成員名）、「謝謝觀看」幻覺、歌詞殘留刪除、VCR 段用官方字幕時間軸補譯。
   `crosscheck_srt.py` 產報告僅當超長片預篩（qwen 比對 precision/recall 僅約 50%）

### 長任務防護（OCR／逐窗聽寫等小時級任務）
- **PyObjC 迴圈必包 `objc.autorelease_pool()`**：Vision 每次呼叫的 ObjC 物件否則永不釋放，
  數小時累積漲爆記憶體被 jetsam 收割（2h OCR 兩度死在 93～98% 的教訓）
- 邊跑邊寫 checkpoint（原子替換），`--resume` 續跑；別把結果留在記憶體等跑完才寫檔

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

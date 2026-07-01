從影片**內嵌的硬字幕**（burned-in／燒進畫面像素的字幕）用 OCR 抽出原文字幕再翻譯。適用於沒有可下載軟字幕、但畫面有上字幕的影片。從使用者訊息中取得影片 URL（支援 YouTube、Bilibili）；若訊息中未包含 URL，詢問使用者後再繼續。

> 與 `/caption` 的差異：`/caption` 是聽音訊（whisper）；本流程是讀畫面字幕（OCR），來源更精準。
> 適用前提：硬字幕為**置中於畫面下方、白字＋半透明黑底**。版面差異大時需調整 `scripts/ocr_srt.py` 頂部參數。

取得 URL 後，依序執行以下步驟。每個步驟完成後再繼續下一步，不要一次全部執行。

---

## 步驟 0｜確認是硬字幕（沒有軟字幕可下載）

先確認影片沒有可下載的軟字幕——若有，直接抓字幕檔翻譯即可，不需 OCR：

```bash
yt-dlp --list-subs "<URL>" 2>&1 | grep -iE "Available subtitles|Available automatic"
```

- 只出現 `Available automatic captions`（自動生成）→ 沒有人工軟字幕，畫面上的是硬字幕，**繼續本流程**
- 出現 `Available subtitles`（非 automatic）→ 有軟字幕，改用 `yt-dlp --write-sub --sub-langs <lang> --skip-download` 抓下來，跳到步驟 4 翻譯

---

## 步驟 1｜下載影片

OCR 需要畫面，務必下載影片本體（非僅音訊）：

```bash
yt-dlp --cookies-from-browser chrome -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best" -o "%(title)s.%(ext)s" "<URL>"
```

- 下載前請完全關閉 Chrome，否則 cookie 資料庫可能被鎖定而讀取失敗
- 記錄下載後的檔名（含副檔名）

---

## 步驟 2｜OCR 抽字幕

用 macOS Vision OCR 從畫面下方字幕帶抽出原文字幕，輸出原始 SRT：

```bash
caffeinate -i python3 scripts/ocr_srt.py "<影片檔>"
```

- 預設輸出 `<影片檔名>.ocr.srt`
- 三重過濾（只認韓文、文字框置中、文字框背景為暗色黑底框），可擋掉背景文字／角落 logo／置中貼圖
- 跑完讀取 `.ocr.srt` 大致確認有抓到字幕、無明顯整批亂碼
- **若大量遺漏或抓到雜訊**：字幕版面可能不同，調 `scripts/ocr_srt.py` 頂部參數：
  - 字幕不在最下方 → `BAND_RATIO`
  - 字幕非置中 → `CX_RANGE`
  - 黑底框被誤濾／雜訊未濾掉 → `DARK_LUMA`、`DARK_FRAC_MIN`
  - 非韓文字幕 → `_ocr()` 內 `setRecognitionLanguages_(["ko-KR"])` 改對應語言碼（見 `supportedRecognitionLanguages`）

---

## 步驟 3｜清理 SRT

合併相鄰重複、濾除殘留雜訊、去除過短條目：

```bash
python3 scripts/clean_srt.py "<影片檔名>.ocr.srt" "<影片檔名>.clean.srt"
```

輸出 `<影片檔名>.clean.srt`，後續用此檔。

---

## 步驟 3.5｜人工校對 OCR 錯字（必做）

OCR 仍會有零星錯字（形近字、多餘標點、半行漏字）。翻譯前**讀一遍 `.clean.srt`**，對照影片修正明顯錯誤。這步省不掉，但量不大。

> 提示：可同時播放影片快速核對。重點抓「整句語意不通」「明顯非詞彙的字串」。

---

## 步驟 4｜翻譯字幕

接回與 `/caption` 相同的翻譯流程。使用本機 Ollama（需先確認在背景執行），
自動套用句子級翻譯、`qwen2.5:14b`、`glossary.json` 術語表與滾動上下文：

```bash
curl -s http://localhost:11434 | grep -q "running" && echo "OK" || echo "請先啟動 Ollama"

python3 scripts/translate_srt.py "<影片檔名>.clean.srt"
```

翻譯完成後執行簡繁轉換確保全為繁體：

```python
python3 -c "
import opencc, sys
f = sys.argv[1]
cc = opencc.OpenCC('s2tw')
content = open(f).read(); open(f, 'w').write(cc.convert(content))
print('轉換完成')
" "<輸出的 .zh-Hant.srt>"
```

輸出為 `<影片檔名>.clean.zh-Hant.srt`。

---

## 步驟 4.5｜譯文潤稿（選用，預設略過）

> **預設略過**：OCR 來源的字幕多為短碎口語＋專有名詞，實測 `polish_srt.py` 會大量誤改
> （把模型推理文字洩漏進字幕、把中文改回 OCR 亂碼、幻覺、相鄰 cue 內容互搬、混入簡體字）。
> 一般直接用步驟 4 的譯文為最終版。僅在譯文整體品質差、願意逐條檢視修改清單時才執行。

若執行——對照原文校對，`--source` 帶入翻譯時用的韓文 `.srt`：

```bash
python3 scripts/polish_srt.py "<輸出的 .zh-Hant.srt>" --lang zh \
  --source "<翻譯時輸入的 .clean.srt>"
```

- 輸出 `<原檔名>.polished.srt`，**務必逐條檢視修改清單**，誤改的手動改回
- 採用時：潤稿後再跑一次步驟 4 的 opencc 簡繁轉換（qwen 可能輸出簡體字）

最終檔（採用或不採用潤稿）改名為 `<影片檔名>.zh-Hant.srt`。

---

## 步驟 5｜整理檔案

今天的日期作為資料夾名稱（格式 `YYYYMMDD`，使用**處理日期**，不用上傳日期）：

```bash
mkdir -p output/<YYYYMMDD>
mv "<影片檔>" output/<YYYYMMDD>/
mv "<影片檔名>.zh-Hant.srt" output/<YYYYMMDD>/
mv "<影片檔名>.ocr.srt" output/<YYYYMMDD>/      # 保留原始 OCR 結果
mv "<影片檔名>.clean.srt" output/<YYYYMMDD>/    # 保留校對後韓文
```

確認根目錄已清空（只剩 CLAUDE.md、output/、.claude/ 等）。

---

完成後回報：影片標題、OCR 抽出條數、清理後條數、最終字幕條數。

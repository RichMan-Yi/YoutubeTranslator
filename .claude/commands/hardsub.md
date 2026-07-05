從影片**內嵌的硬字幕**（burned-in／燒進畫面像素的字幕）用 OCR 抽出原文字幕，並與 whisper 聽寫**雙來源整合**後翻譯。適用於「字幕語言＝語音語言」的影片（如韓語影片＋韓文硬字幕）。從使用者訊息中取得影片 URL（支援 YouTube、Bilibili）；若訊息中未包含 URL，詢問使用者後再繼續。

> 與其他流程的關係（由 `/caption` 步驟 1.5 的 `detect_hardsub.py` 路由）：
> - `/caption`：無硬字幕，whisper only
> - **本流程**：字幕語言＝語音語言 → **OCR 為主來源**（比聽寫精準）、whisper 全片當 ref＋補洞
> - `/livesub`：字幕語言≠語音語言的演唱會／長片 → 按窗聽寫＋融合翻譯
>
> 原則：**whisper 無論如何都跑**——它校 OCR 錯字（大幅減輕人工校對）、補字幕沒上的對話。

取得 URL 後，依序執行以下步驟。每個步驟完成後再繼續下一步，不要一次全部執行。

---

## 步驟 0｜確認是硬字幕（沒有軟字幕可下載）

```bash
yt-dlp --list-subs "<URL>" 2>&1 | grep -iE "Available subtitles|Available automatic"
```

- 只出現 `Available automatic captions`（自動生成）→ 沒有人工軟字幕，**繼續本流程**
- 出現 `Available subtitles`（非 automatic）→ 有軟字幕，直接 `yt-dlp --write-sub --sub-langs <lang> --skip-download` 抓下來，跳到步驟 5 翻譯（whisper 仍照步驟 4 跑、當 ref）

---

## 步驟 1｜下載影片

```bash
yt-dlp --cookies-from-browser chrome -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best" -o "%(title)s.%(ext)s" "<URL>"
```

- 下載前完全關閉 Chrome（cookie 資料庫鎖定問題）
- 記錄檔名與影片 ID

---

## 步驟 2｜OCR 抽字幕

```bash
caffeinate -i python3 scripts/ocr_srt.py "<影片檔>"
```

- 預設韓文；其他語言設 `OCR_LANG=en-US`／`ja-JP`（script 類型自動推斷，`OCR_SCRIPT` 可強制）
- 白字無黑底框的影片設 `OCR_DARK_FRAC_MIN=0`；其他版面差異調 `OCR_*` 環境變數
  （字幕不在最下方 → `OCR_BAND_RATIO`；非置中 → `OCR_CX_LO/HI`）
- **邊跑邊寫 checkpoint**；長片中斷後加 `--resume` 續跑
- 跑完讀取 `.ocr.srt` 大致確認有抓到字幕、無整批亂碼

---

## 步驟 3｜清理 SRT

```bash
python3 scripts/clean_srt.py "<影片檔名>.ocr.srt" "<影片檔名>.clean.srt"
```

- 韓文預設即可；英文硬字幕加 `CLEAN_SCRIPT=latin`（保留英文數字、濾全大寫 LED 雜訊）、日文 `CLEAN_SCRIPT=kana`
- 輸出 `.clean.srt`，後續用此檔

---

## 步驟 4｜音訊＋人聲分離＋whisper 全片（一律執行）

```bash
ffmpeg -i "<影片檔>" -vn -ar 16000 -ac 1 -c:a pcm_s16le "audio_<id>.wav" -y

# 人聲分離：≤40 分鐘用 /caption 步驟 3 的內嵌作法；長片用分塊工具
caffeinate -i python3 scripts/demucs_chunked.py "audio_<id>.wav" -o vocals_only.wav

# whisper 全片（語言依影片；韓文帶 glossary prompt）
caffeinate -i mlx_whisper "vocals_only.wav" \
  --model mlx-community/whisper-large-v3-mlx \
  --output-format srt --output-dir . --language Korean \
  --condition-on-previous-text False --no-speech-threshold 0.3 \
  --compression-ratio-threshold 1.8 \
  --initial-prompt "$(python3 scripts/whisper_prompt.py)"
```

產出 `vocals_only.srt` = whisper 全片聽寫，供翻譯融合與補洞用。

---

## 步驟 4.5｜補洞：字幕沒覆蓋但有人聲的段落

```bash
python3 scripts/recover_gaps.py "<影片檔名>.clean.srt" "vocals_only.wav" --detect-only
# 有洞再補（洞內容已有 whisper 全文可對照，用 whisper 模式最快）：
caffeinate -i python3 scripts/recover_gaps.py "<影片檔名>.clean.srt" "vocals_only.wav" --mode whisper
```

- 輸出 `.recovered.srt`（OCR 字幕＋補回），**後續用此檔**；無洞則沿用 `.clean.srt`

---

## 步驟 5｜融合翻譯

OCR 為主來源（source），whisper 聽寫當參考（ref）——聽寫會把 OCR 錯字拉回來：

```bash
curl -s http://localhost:11434 | grep -q "running" && echo "OK" || echo "請先啟動 Ollama"

python3 scripts/translate_srt.py "<目前使用的 .srt>" --ref "vocals_only.srt"
# 非韓文來源加 --source-lang ja|en
```

翻譯後 opencc 簡繁轉換：

```bash
python3 -c "
import opencc, sys
f = sys.argv[1]
cc = opencc.OpenCC('s2tw')
content = open(f).read(); open(f, 'w').write(cc.convert(content))
print('轉換完成')
" "<輸出的 .zh-Hant.srt>"
```

---

## 步驟 5.5｜人工抽查 OCR 錯字（減量版）

融合翻譯已讓 whisper 校掉多數 OCR 錯字，不必逐條讀。抽查重點：
- 讀譯文，抓「整句語意不通」的條目，回頭對照 `.clean.srt` 與影片
- 人名／專有名詞是否一致（對照 glossary）

---

## 步驟 6｜譯文潤稿

對照 **OCR 原文**（同一時間軸，一對一配對）：

```bash
python3 scripts/polish_srt.py "<輸出的 .zh-Hant.srt>" --lang zh --source "<翻譯輸入的 .srt>"
```

- 檢視修改清單確認沒改壞；潤稿後再跑一次 opencc
- ⚠️ **不要**拿 whisper 聽寫當 polish 的 `--source`（跨來源 cue 級配對會塞重複句；
  跨來源矛盾用 `crosscheck_srt.py` 產報告人工核對，或直接抽查）

最終檔改名為 `<影片檔名>.zh-Hant.srt`。

---

## 步驟 7｜整理檔案

今天的**處理日期**作為資料夾名稱（`YYYYMMDD`）：

```bash
mkdir -p output/<YYYYMMDD>
mv "<影片檔>" "<影片檔名>.zh-Hant.srt" output/<YYYYMMDD>/
mv "<影片檔名>.ocr.srt" "<影片檔名>.clean.srt" output/<YYYYMMDD>/
mv audio_<id>.wav vocals_only.wav vocals_only.srt output/<YYYYMMDD>/   # 若存在
```

確認根目錄已清空。完成後回報：影片標題、OCR 條數、補洞條數、最終字幕條數。

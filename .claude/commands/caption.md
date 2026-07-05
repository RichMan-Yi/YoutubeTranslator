從使用者訊息中取得影片 URL（支援 YouTube、Bilibili）。若訊息中未包含 URL，詢問使用者後再繼續。

取得 URL 後，依序執行以下步驟。每個步驟完成後再繼續下一步，不要一次全部執行。

---

## 步驟 1｜下載影片

使用 `--cookies-from-browser chrome` 帶入登入 cookie，才能取得需要登入才開放的高畫質（如 1080p/4K、會員限定）影片：

```bash
yt-dlp --cookies-from-browser chrome -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best" -o "%(title)s.%(ext)s" "<URL>"
```

- 下載前請完全關閉 Chrome，否則 cookie 資料庫可能被鎖定而讀取失敗
- Bilibili 同樣適用此 cookie 參數

記錄下載後的檔名（含副檔名）與影片 ID：
- YouTube：URL 中 `v=` 後的部分（如 `dQw4w9WgXcQ`）
- Bilibili：URL 中的 `BV` 開頭字串（如 `BV1bGVL64Ept`）

---

## 步驟 1.5｜偵測硬字幕（路由決策）

**每支影片都先跑**，決定走哪條流程（約 1～2 分鐘）：

```bash
python3 scripts/detect_hardsub.py "<影片檔>"
```

依判定路由（原則：**whisper 無論哪條路都會跑**，有硬字幕就雙來源整合）：

| 判定 | 路由 |
|---|---|
| 無硬字幕 | 繼續本流程（whisper only） |
| 有硬字幕，字幕語言＝語音語言 | 改走 **/hardsub**（OCR 為主來源、whisper 全片當 ref＋補洞） |
| 有硬字幕，字幕語言≠語音語言，覆蓋率低且無字幕區為音樂（演唱會） | 改走 **/livesub** |
| 有硬字幕，字幕語言≠語音語言，無字幕區仍有大量對話 | 繼續本流程，但翻譯時加 `--ref <OCR字幕.srt>` 融合 |

---

## 步驟 2｜提取音訊

```bash
ffmpeg -i "<影片檔>" -vn -ar 16000 -ac 1 -c:a pcm_s16le "audio_<id>.wav" -y
```

---

## 步驟 3｜人聲分離

一律執行，無論影片類型。
⚠️ **長片（>40 分鐘）不可用下方的全片作法**——split=True 仍會把整條輸入/輸出張量駐留 RAM，
2 小時實測撐爆 16GB。長片改用分塊工具（記憶體有界、逐塊寫檔）：

```bash
caffeinate -i python3 scripts/demucs_chunked.py "audio_<id>.wav" -o vocals_only.wav
```

短片（≤40 分鐘）用以下內嵌作法：

```python
python3 -c "
import torch, soundfile as sf
import torchaudio.functional as TF
from demucs.pretrained import get_model
from demucs.apply import apply_model

model = get_model('htdemucs')
model.eval()
data, sr = sf.read('audio_<id>.wav')
wav = torch.from_numpy(data.T).float()
if wav.dim() == 1:
    wav = wav.unsqueeze(0).repeat(2, 1)
wav = wav.unsqueeze(0)
if sr != model.samplerate:
    wav = TF.resample(wav.squeeze(0), sr, model.samplerate).unsqueeze(0)
with torch.no_grad():
    # split=True：分段處理。預設 False 會把整條音軌一次進模型，
    # 長片在 16GB 記憶體上會大量 swap 甚至 OOM（htdemucs 訓練 segment 僅約 8 秒）
    sources = apply_model(model, wav, split=True, overlap=0.25)
vocals_idx = model.sources.index('vocals')
vocals = sources[0, vocals_idx].mean(0)
vocals_16k = TF.resample(vocals, model.samplerate, 16000)
sf.write('vocals_only.wav', vocals_16k.numpy(), 16000)
"
```

輸出為 `vocals_only.wav`。whisper 的輸入改用此檔。

---

## 步驟 4｜語音辨識

使用 `caffeinate` 防止 Mac 休眠。
`--initial-prompt` 由 `scripts/whisper_prompt.py` 從 `glossary.json` 自動組出
（團名、成員名、`_whisper_only` 的韓文詞），讓 whisper 偏向正確拼出專有名詞：

```bash
caffeinate -i mlx_whisper "vocals_only.wav" \
  --model mlx-community/whisper-large-v3-mlx \
  --output-format srt \
  --output-dir . \
  --language Korean \
  --condition-on-previous-text False \
  --no-speech-threshold 0.3 \
  --compression-ratio-threshold 1.8 \
  --initial-prompt "$(python3 scripts/whisper_prompt.py)"
```

若語言非韓文，移除 `--language Korean`（initial-prompt 仍可保留，僅影響專有名詞拼法）。

辨識完成後，讀取產出的 `.srt` 確認內容正常（有無大量重複幻覺）。

---

## 步驟 4.5｜幻覺偵測與重聽

偵測字幕中的幻覺區段（同詞重複、或無空格的連續重複如「어머어머어머…」），
把該段音訊切出來單獨重跑 whisper，救回被幻覺吃掉的對話：

```bash
caffeinate -i python3 scripts/retranscribe_hallucinations.py "<產出的 .srt>" "vocals_only.wav"
```

- 無幻覺時腳本會直接結束，不產生新檔
- 有幻覺時輸出 `<原檔名>.fixed.srt`，**後續步驟改用此檔**
- 重跑後仍無有效內容的區段會標為 `（音樂）`
- 語言非韓文時加 `--language <代碼>`（如 `--language ja`）

---

## 步驟 4.6｜漏聽偵測與補聽

whisper 在**配樂／intro montage 段**會把語音判為 no-speech 整段丟棄（時間碼直接跳過），
步驟 4.5 的幻覺偵測抓不到這種「靜默漏聽」。用獨立的 silero-vad 找出
「VAD 偵測到人聲、但字幕沒內容」的區段並補回：

```bash
# 先只偵測、列出漏洞清單（不動字幕）
python3 scripts/recover_gaps.py "<目前使用的 .srt>" "vocals_only.wav" --detect-only

# 確認後補洞（二選一）：
# A. 有內嵌硬字幕的影片（最準）→ OCR 補，需帶 --video
OCR_DARK_FRAC_MIN=0 caffeinate -i python3 scripts/recover_gaps.py \
  "<目前使用的 .srt>" "vocals_only.wav" --video "<影片檔>" --mode ocr

# B. 無硬字幕 → 切出該段音訊、關 no-speech 門檻重跑 whisper
caffeinate -i python3 scripts/recover_gaps.py \
  "<目前使用的 .srt>" "vocals_only.wav" --mode whisper
```

- 輸出 `<原檔名>.recovered.srt`（原字幕＋補回字幕，依時間碼合併），**後續步驟改用此檔**
- 補洞用 OCR 時，白字無黑底框的影片需設 `OCR_DARK_FRAC_MIN=0`（停用黑底過濾；
  其他版面差異見 `ocr_srt.py` 的 `OCR_*` 環境變數）
- OCR 補回的抖動碎片，`recover_gaps.py` **已在內部只對補回段跑清理合併**，輸出可直接翻譯。
  ⚠️ **不要**對整份 `.recovered.srt` 再跑 `clean_srt.py`——它的短句／雜訊過濾會誤刪
  whisper 的短對白（實測會漏掉十幾句）。clean_srt 只能套在純 OCR 產出。
- 想省時可只翻譯補回段再併回舊譯文（依時間碼），不必整片重譯（原譯文原封不動）
- VAD 只標「確實有人聲卻沒字幕」的段落，會自動略過純音樂靜默，避免誤補
- silero-vad 安裝：`python3 -m pip install silero-vad --break-system-packages`

---

## 步驟 4.7｜原文潤稿（選用，預設略過）

> **預設略過**：步驟 5.5 已改為「對照原文校對」，能涵蓋多數辨識／翻譯錯誤。
> 本步驟在大量專有名詞、口語的影片上容易誤改（半語改敬語、混入漢字、改變原意），
> 一般情況直接跳到步驟 5。僅在原文辨識品質特別差、需要先修原文時才執行。

用本機 Ollama 檢查韓文原文是否通順，明顯辨識錯誤會自動修正
（韓文使用 `exaone3.5:7.8b`，qwen 韓文能力不足會誤改正常口語）：

```bash
python3 scripts/polish_srt.py "<目前使用的 .srt>" --lang ko
```

- 輸出 `<原檔名>.polished.srt`，**若執行則後續步驟改用此檔**
- 腳本會列出所有被修改的條目，檢視清單確認沒有改壞（口語、短句被誤改時，人工改回）

---

## 步驟 5｜翻譯字幕

使用本機 Ollama 翻譯（需先確認 Ollama 在背景執行）。
翻譯腳本會自動套用：**句子級翻譯**（先把碎 cue 合併成完整句子再整句翻、譯後切回原時間碼）、
**qwen2.5:14b** 模型、`glossary.json` 術語表（出現在該批的詞才注入）、滾動上下文：

```bash
# 確認 Ollama 有在跑
curl -s http://localhost:11434 | grep -q "running" && echo "OK" || echo "請先啟動 Ollama"

# 執行翻譯（自動處理幻覺合併、支援中斷續傳）
# 輸入用步驟 4.6 產出的 .recovered.srt（若有跑 4.7 潤稿則用 .polished.srt）
python3 scripts/translate_srt.py "vocals_only.fixed.srt"
```

翻譯完成後，執行簡繁轉換確保全為繁體：

```python
python3 -c "
import opencc, sys
f = sys.argv[1]
cc = opencc.OpenCC('s2tw')
content = open(f).read(); open(f, 'w').write(cc.convert(content))
print('轉換完成')
" <輸出的 .zh-Hant.srt>
```

輸出為 `<原始檔名>.zh-Hant.srt`，放在目前目錄。

> **注意**：translate_srt.py 會自動偵測並合併幻覺區段（同一詞重複 8 次以上）為 `（音樂）`，無需手動處理。

---

## 步驟 5.5｜譯文潤稿

用本機 Ollama **對照韓文原文**校對中文譯文，抓誤譯／漏譯（不只是潤飾通順）。
`--source` 帶入翻譯時用的那個韓文 `.srt`（依時間碼配對）：

```bash
python3 scripts/polish_srt.py "<輸出的 .zh-Hant.srt>" --lang zh \
  --source "<翻譯時輸入的韓文 .srt，如 vocals_only.fixed.srt>"
```

- 輸出 `<原檔名>.polished.srt`，將其改名為正式的 `<影片檔名>.zh-Hant.srt` 再進入整理步驟
- 檢視腳本列出的修改清單，確認沒有改壞
- 潤稿後再跑一次步驟 5 的 opencc 簡繁轉換（qwen 可能輸出簡體字）
- 此步驟對照原文校對後，已能涵蓋多數辨識／翻譯錯誤，**步驟 4.7 原文潤稿可視情況略過**
  （尤其遇到大量專有名詞、口語時，4.7 容易誤改，建議直接用本步驟）

---

## 步驟 6｜整理檔案

今天的日期作為資料夾名稱（格式 `YYYYMMDD`，使用**處理日期**，不用上傳日期）：

```bash
mkdir -p output/<YYYYMMDD>
mv "<影片檔>" output/<YYYYMMDD>/
mv "<影片檔名>.zh-Hant.srt" output/<YYYYMMDD>/
mv "audio_<id>.wav" output/<YYYYMMDD>/
mv "audio_<id>.srt" output/<YYYYMMDD>/   # 若存在
mv "vocals_only.wav" output/<YYYYMMDD>/  # 若存在
```

確認根目錄已清空（只剩 CLAUDE.md、output/、.claude/ 等）。

---

完成後回報：影片標題、使用的流程（有無 demucs）、字幕條數。

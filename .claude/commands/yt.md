從使用者訊息中取得影片 URL（支援 YouTube、Bilibili）。若訊息中未包含 URL，詢問使用者後再繼續。

取得 URL 後，依序執行以下步驟。每個步驟完成後再繼續下一步，不要一次全部執行。

---

## 步驟 1｜下載影片

```bash
yt-dlp -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best" -o "%(title)s.%(ext)s" "<URL>"
```

記錄下載後的檔名（含副檔名）與影片 ID：
- YouTube：URL 中 `v=` 後的部分（如 `dQw4w9WgXcQ`）
- Bilibili：URL 中的 `BV` 開頭字串（如 `BV1bGVL64Ept`）

---

## 步驟 2｜提取音訊

```bash
ffmpeg -i "<影片檔>" -vn -ar 16000 -ac 1 -c:a pcm_s16le "audio_<id>.wav" -y
```

---

## 步驟 3｜判斷是否使用人聲分離

根據影片類型決定：

- **需要 demucs**：演唱會、嘻哈現場、音樂活動、有大量背景音樂的 vlog
- **跳過 demucs**：訪談、紀錄片、對話為主、錄音室品質的內容

若無法判斷，詢問使用者。

---

## 步驟 4A｜人聲分離（需要時執行）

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
    sources = apply_model(model, wav)
vocals_idx = model.sources.index('vocals')
vocals = sources[0, vocals_idx].mean(0)
vocals_16k = TF.resample(vocals, model.samplerate, 16000)
sf.write('vocals_only.wav', vocals_16k.numpy(), 16000)
"
```

輸出為 `vocals_only.wav`。whisper 的輸入改用此檔。

---

## 步驟 5｜語音辨識

使用 `caffeinate` 防止 Mac 休眠：

```bash
# 有做人聲分離時：
caffeinate -i mlx_whisper "vocals_only.wav" \
  --model mlx-community/whisper-large-v3-mlx \
  --output-format srt \
  --output-dir . \
  --language Korean \
  --condition-on-previous-text False \
  --no-speech-threshold 0.6 \
  --compression-ratio-threshold 2.4

# 跳過人聲分離時：
caffeinate -i mlx_whisper "audio_<id>.wav" \
  --model mlx-community/whisper-large-v3-mlx \
  --output-format srt \
  --output-dir . \
  --language Korean \
  --condition-on-previous-text False \
  --no-speech-threshold 0.6 \
  --compression-ratio-threshold 2.4
```

若語言非韓文，移除 `--language Korean`。

辨識完成後，讀取產出的 `.srt` 確認內容正常（有無大量重複幻覺）。

---

## 步驟 6｜翻譯字幕

使用本機 Ollama 翻譯（需先確認 Ollama 在背景執行）：

```bash
# 確認 Ollama 有在跑
curl -s http://localhost:11434 | grep -q "running" && echo "OK" || echo "請先啟動 Ollama"

# 執行翻譯（自動處理幻覺合併、支援中斷續傳）
python3 scripts/translate_srt.py <vocals_<id>.srt 或 audio_<id>.srt>
```

翻譯完成後，執行簡繁轉換確保全為繁體：

```python
python3 -c "
import opencc, sys
f = sys.argv[1]
cc = opencc.OpenCC('s2tw')
open(f, 'w').write(cc.convert(open(f).read()))
print('轉換完成')
" <輸出的 .zh-Hant.srt>
```

輸出為 `<原始檔名>.zh-Hant.srt`，放在目前目錄。

> **注意**：translate_srt.py 會自動偵測並合併幻覺區段（同一詞重複 8 次以上）為 `（音樂）`，無需手動處理。

---

## 步驟 7｜整理檔案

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

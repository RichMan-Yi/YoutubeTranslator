# YT 字幕工作流程

使用 Claude Code 將 YouTube 影片自動轉成繁體中文字幕。

## 流程概覽

```
YouTube URL → 下載 → 音訊提取 → 人聲分離（選用）→ 語音辨識 → 繁中翻譯 → 整理
```

## 系統需求

**macOS + Apple Silicon（M1 以上）**
核心辨識工具 `mlx-whisper` 僅支援 Apple Silicon，無法在 Windows / Intel Mac 上執行。

## 依賴套件

| 工具 | 用途 |
|------|------|
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | 下載 YouTube 影片 |
| [ffmpeg](https://ffmpeg.org/) | 提取音訊 |
| [demucs](https://github.com/facebookresearch/demucs) | 人聲分離（演唱會、現場活動用） |
| [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) | 語音辨識（Apple Silicon） |

```bash
brew install yt-dlp ffmpeg
pip3 install demucs mlx-whisper soundfile
```

## 使用方式

在 Claude Code 中執行：

```
/yt https://www.youtube.com/watch?v=...
```

Claude 會自動完成所有步驟，產出繁體中文 `.srt` 字幕檔。

## 目錄結構

```
YT/
  output/
    YYYYMMDD/        ← 處理日期
      *.mp4
      *.wav
      *.srt          ← 原始辨識結果
      *.zh-Hant.srt  ← 繁體中文字幕
  .claude/
    commands/
      yt.md          ← /yt skill
    settings.json
  CLAUDE.md          ← Claude Code 專用注意事項
  README.md
```

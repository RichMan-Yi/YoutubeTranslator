快速回報影片處理進度。**只跑這一條指令**，把輸出照實轉述（每支一行），不要再跑其他查詢：

```bash
python3 scripts/pipeline_state.py ps
```

- 輸出已含進行中步驟的耗時（「已 N 分」）；只有當耗時明顯異常
  （如 whisper 超過影片長度、demucs 超過影片長度 1/3）才提醒「可能卡死、可續跑」
- 使用者追問細節時才跑 `status "processing/<影片名>"`
- `processing/` 為空＝沒有進行中任務，一句話說明即可

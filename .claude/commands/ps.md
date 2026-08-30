回報影片處理進度。跑這一條指令，**直接把原始輸出貼給使用者**（code block），
不要解讀、不要補充、不要跑其他指令：

```bash
python3 scripts/pipeline_state.py ps
```

輸出本身已含：每支影片的進度 n/m、進行中步驟與已跑分鐘數、下一步。

# Báo cáo Ablation Study — Agentic Self-Correcting Document AI

- **Số mẫu kiểm thử:** `5`
- **VLM Model:** `glm-ocr` (`allow_fallback=False`)

| Cấu hình (`Config`) | Field F1 (%) ↑ | Exact Match `TOTAL_COST` (%) ↑ | Latency (s/ảnh) ↓ | Math Error Rate (%) ↓ | Giảm lỗi toán học (%) ↑ | HITL Rate (%) ↓ | Avg Retries | Rollbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `100.00%` | `100.00%` | `1.798s` | `20.00%` | `+0.00%` | `20.00%` | `0.00` | `0` |
| `agentic_classic` | `100.00%` | `100.00%` | `0.879s` | `20.00%` | `+0.00%` | `20.00%` | `0.40` | `2` |

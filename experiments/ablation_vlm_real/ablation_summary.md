# Báo cáo Ablation Study — Agentic Self-Correcting Document AI

- **Số mẫu kiểm thử:** `5`
- **VLM Model:** `qwen2.5vl:3b` (`allow_fallback=False`)

| Cấu hình (`Config`) | Field F1 (%) ↑ | Exact Match `TOTAL_COST` (%) ↑ | Latency (s/ảnh) ↓ | Math Error Rate (%) ↓ | Giảm lỗi toán học (%) ↑ | HITL Rate (%) ↓ | Avg Retries | Rollbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `100.00%` | `100.00%` | `19.307s` | `20.00%` | `+0.00%` | `20.00%` | `0.20` | `0` |
| `wild_prep_vlm` | `80.00%` | `40.00%` | `52.780s` | `60.00%` | `-200.00%` | `60.00%` | `0.60` | `0` |
| `agentic_vlm` | `78.95%` | `60.00%` | `80.070s` | `40.00%` | `-100.00%` | `40.00%` | `1.00` | `2` |

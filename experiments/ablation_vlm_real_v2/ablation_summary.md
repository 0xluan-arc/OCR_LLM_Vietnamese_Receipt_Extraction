# Báo cáo Ablation Study — Agentic Self-Correcting Document AI

- **Số mẫu kiểm thử:** `5`
- **VLM Model:** `qwen2.5vl:3b` (`allow_fallback=False`)

| Cấu hình (`Config`) | Field F1 (%) ↑ | Exact Match `TOTAL_COST` (%) ↑ | Latency (s/ảnh) ↓ | Math Error Rate (%) ↓ | Giảm lỗi toán học (%) ↑ | HITL Rate (%) ↓ | Avg Retries | Rollbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `100.00%` | `100.00%` | `2.596s` | `20.00%` | `+0.00%` | `20.00%` | `0.20` | `0` |
| `wild_prep_vlm` | `100.00%` | `100.00%` | `17.761s` | `20.00%` | `+0.00%` | `20.00%` | `0.20` | `0` |
| `agentic_vlm` | `100.00%` | `100.00%` | `24.733s` | `20.00%` | `+0.00%` | `20.00%` | `0.40` | `2` |

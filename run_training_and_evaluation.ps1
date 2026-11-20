# ==============================================================================
# QUY TRÌNH TỰ ĐỘNG HÓA TOÀN DIỆN: BASELINE OCR vs MÔ HÌNH MỚI QLoRA LLM
# Đề tài: Ứng dụng OCR kết hợp mô hình ngôn ngữ lớn để trích xuất thông tin trên ảnh hóa đơn bán lẻ Việt Nam.
# ==============================================================================

param(
    [ValidateSet("All", "Baseline", "QLoRA")]
    [string]$Mode = "All",
    [int]$OcrEpochs = 15,
    [int]$QloraEpochs = 4,
    [int]$TestSamples = 20,
    [switch]$QuickTest
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " HỆ THỐNG TRÍCH XUẤT HÓA ĐƠN BÁN LẺ VIỆT NAM (BASELINE OCR vs QLoRA LLM)" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan

$PythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Warning "Không tìm thấy .venv\Scripts\python.exe, dùng python mặc định trên hệ thống."
    $PythonExe = "python"
}

# ------------------------------------------------------------------------------
# PHẦN 1: CHẠY MÔ HÌNH CŨ / BASELINE (Lưu tại artifacts/baseline_ocr)
# ------------------------------------------------------------------------------
if ($Mode -eq "All" -or $Mode -eq "Baseline") {
    Write-Host "`n>>> [PHẦN 1] HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH CŨ (BASELINE -> artifacts/baseline_ocr)..." -ForegroundColor Yellow
    if ($QuickTest) {
        & $PythonExe train_ocr_standalone.py --epochs 2 --batch-size 16 --max-train 30 --max-val 10 `
            --save-model "artifacts/baseline_ocr/best_model.pth" `
            --save-csv "artifacts/baseline_ocr/loss_curve.csv"
    } else {
        & $PythonExe train_ocr_standalone.py --epochs $OcrEpochs --batch-size 16 --max-train 120 --max-val 25 `
            --save-model "artifacts/baseline_ocr/best_model.pth" `
            --save-csv "artifacts/baseline_ocr/loss_curve.csv"
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $PythonExe scripts/evaluate_ocr.py --num-samples $TestSamples `
        --checkpoint "artifacts/baseline_ocr/best_model.pth" `
        --output-dir "artifacts/baseline_ocr"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $PythonExe scripts/evaluate_llm_extraction.py --num-samples $TestSamples `
        --output-dir "artifacts/baseline_ocr"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $PythonExe scripts/plot_results.py `
        --artifacts-dir "artifacts/baseline_ocr" `
        --output-dir "artifacts/baseline_ocr/plots"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ------------------------------------------------------------------------------
# PHẦN 2: CHẠY MÔ HÌNH MỚI CẢI TIẾN QLoRA (Lưu tại artifacts/qlora_llm)
# ------------------------------------------------------------------------------
if ($Mode -eq "All" -or $Mode -eq "QLoRA") {
    Write-Host "`n>>> [PHẦN 2] HUẤN LUYỆN, ĐÓNG GÓI & ĐỐI CHIẾU MÔ HÌNH MỚI (QLoRA -> artifacts/qlora_llm)..." -ForegroundColor Yellow
    $safeQloraEpochs = if ($QuickTest) { 2 } else { $QloraEpochs }
    $maxTrain = if ($QuickTest) { 60 } else { 240 }

    & $PythonExe train_llm_qlora_pipeline.py `
        --epochs $safeQloraEpochs `
        --batch-size 2 `
        --grad-accum 8 `
        --lr 0.0002 `
        --lora-r 16 `
        --lora-alpha 32 `
        --lora-dropout 0.05 `
        --max-seq-length 1536 `
        --max-train $maxTrain `
        --test-samples $TestSamples `
        --output-dir "artifacts/qlora_llm" `
        --baseline-dir "artifacts/baseline_ocr"

    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`n================================================================================" -ForegroundColor Green
Write-Host "🎉 TẤT CẢ QUY TRÌNH ĐÃ HOÀN TẤT THÀNH CÔNG!" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
Write-Host "📂 1. Thư mục Mô hình Cũ (Baseline): D:\OCR_LLM_Vietnamese_Receipt_Extraction\artifacts\baseline_ocr" -ForegroundColor White
Write-Host "   - best_model.pth | loss_curve.csv | ocr_metrics.csv | llm_metrics.csv | summary.csv | plots/" -ForegroundColor Gray
Write-Host "📂 2. Thư mục Mô hình Mới (QLoRA)  : D:\OCR_LLM_Vietnamese_Receipt_Extraction\artifacts\qlora_llm" -ForegroundColor White
Write-Host "   - best_model.pth | merged_model/ | qwen25-receipt-q4_k_m.gguf | Modelfile" -ForegroundColor Gray
Write-Host "   - loss_curve.csv | ocr_metrics.csv | llm_metrics.csv | summary.csv" -ForegroundColor Gray
Write-Host "   - comparison_baseline_vs_qlora.csv (Bảng đối chiếu trực tiếp Cũ vs Mới) | plots/" -ForegroundColor Gray
Write-Host "================================================================================" -ForegroundColor Green

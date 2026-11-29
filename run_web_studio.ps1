# ==============================================================================
# Script Khởi Chạy Nhanh FastAPI Modern Web Studio
# Chạy trực tiếp trong PowerShell: .\run_web_studio.ps1
# ==============================================================================

# Thiết lập UTF-8 chuẩn cho Windows PowerShell để không bị lỗi font tiếng Việt
chcp 65001 > $null
$OutputEncoding = [Console]::InputEncoding = [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$env:PYTHONIOENCODING = "utf-8"

Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "KHỞI CHẠY VIETNAMESE RECEIPT DOCUMENT AI STUDIO (FASTAPI + MODERN SPA)" -ForegroundColor Green
Write-Host "==============================================================================" -ForegroundColor Cyan

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$PythonExe = Join-Path $ScriptDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Host "[!] Không tìm thấy $PythonExe" -ForegroundColor Red
    Exit 1
}

Write-Host "`nCấu hình tự động nạp từ file .env (OCR + Ollama LLM)." -ForegroundColor Gray
Write-Host "Đang mở Web Studio tại : http://localhost:8000" -ForegroundColor Yellow
Write-Host "Swagger API Docs tại   : http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host "Nhấn Ctrl+C để dừng server.`n" -ForegroundColor DarkGray

& $PythonExe -m uvicorn receipt_extraction.api.server:app --host 127.0.0.1 --port 8000 --reload
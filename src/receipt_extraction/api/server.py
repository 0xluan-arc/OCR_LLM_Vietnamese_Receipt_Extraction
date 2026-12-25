"""FastAPI Backend Server cho Hệ thống Trích xuất Hóa đơn Bán lẻ Việt Nam
kết hợp OCR, LLM và Khung lý thuyết Nested Learning (NeurIPS 2025).

Cung cấp các RESTful APIs:
- GET  /api/status        : Kiểm tra trạng thái OCR Engines, Ollama LLM, Continuum Memory System (CMS).
- GET  /api/samples       : Danh sách hóa đơn mẫu có sẵn để chọn nhanh trên Web UI.
- GET  /api/samples/{name}: Tải file ảnh hóa đơn mẫu.
- POST /api/extract       : Trích xuất 12 trường thông tin từ ảnh hóa đơn (OCR -> KIE -> LSS Validator).
- POST /api/cms/save      : Củng cố mẫu hóa đơn đã chuẩn hóa vào CMS và cập nhật Ma trận Delta Rule.
- POST /api/export/excel  : Xuất file Excel (.xlsx) 2 sheet chuẩn kế toán.
- GET  /                  : Phục vụ Giao diện Web Studio hiện đại (SPA).
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import csv
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Đảm bảo đường dẫn import
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from receipt_extraction.cache.content_hash_cache import (
    ReceiptContentHashCache,
    compute_content_cache_key,
)
from receipt_extraction.config import config
from receipt_extraction.classification.receipt_classifier import classify_receipt
from receipt_extraction.extraction.hybrid_extractor import HybridNestedExtractor
from receipt_extraction.extraction.llm_extractor import LLMExtractor, LLMNotConfiguredError
from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
from receipt_extraction.logging_config import get_logger, setup_logging
from receipt_extraction.memory.cms_store import (
    ContinuumMemoryStore,
    MemoryEpisode,
    receipt_data_to_target_vector,
    text_to_l2_normalized_vector,
)
from receipt_extraction.ocr.factory import get_ocr_engine
from receipt_extraction.ocr.small_vlm_engine import SmallVLMOCREngine, VLMBackendUnavailableError
from receipt_extraction.pipeline.agentic_loop import (
    AgenticLoopConfig,
    AgenticSelfCorrectingPipeline,
)
from receipt_extraction.preprocess.image_validator import validate_image
from receipt_extraction.preprocess.preprocessor import PreprocessOptions, preprocess_receipt_image
from receipt_extraction.schemas.receipt import (
    ExtractionMetadata,
    ExtractionResult,
    ReceiptData,
    ReceiptItem,
    ValidationIssue,
    ValidationSeverity,
)
from receipt_extraction.validation.receipt_validator import (
    sanitize_and_ground_receipt_data,
    validate_receipt_data,
)
from receipt_extraction.web.export_utils import draw_ocr_bounding_boxes, export_receipt_to_excel_bytes


logger = get_logger("receipt_extraction.api.server")


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    """Khởi tạo logging, kiểm tra cấu hình bảo mật và kết nối Microsoft SQL Server."""
    setup_logging()
    from receipt_extraction.auth.security import validate_jwt_configuration

    validate_jwt_configuration()
    try:
        from receipt_extraction.db.database import init_db

        init_db(auto_create_database=True)
    except Exception as exc:
        logger.warning("Bỏ qua tự động khởi tạo SQL Server khi start (kiểm tra .env): %s", exc)
    yield


app = FastAPI(
    title="Vietnamese Receipt Document AI Studio",
    description="Backend API kết hợp OCR, Qwen2.5 LLM và Continuum Associative Memory (Nested Learning - NeurIPS 2025)",
    version="1.0.0",
    lifespan=_app_lifespan,
)

# Cache warm instance cho Classic OCR Engines (tránh nạp lại trọng số PaddleOCR/VietOCR mỗi request)
_CLASSIC_OCR_CACHE: Dict[str, Any] = {}
_CLASSIC_OCR_LOCK = threading.Lock()
_ORIG_GET_OCR_ENGINE = get_ocr_engine

# Content-Hash Cache (SHA-256) chỉ lưu kết quả hợp lệ 100% và tự động vô hiệu hóa khi ảnh hoặc tham số đổi
EXTRACTION_CACHE = ReceiptContentHashCache(PROJECT_ROOT / ".cache" / "extractions")


def _get_warm_ocr_engine(engine_name: str, fallback_to_tesseract: bool = True) -> Any:
    """Trả về instance OCR đã nạp sẵn cho các Classic Engine; không cache nếu hàm factory đang bị mock."""
    norm = (engine_name or config.ocr.engine or "tesseract").lower().strip()
    if get_ocr_engine is not _ORIG_GET_OCR_ENGINE or norm not in ("tesseract", "vietocr", "paddleocr", "paddle_vietocr"):
        return get_ocr_engine(norm, fallback_to_tesseract=fallback_to_tesseract)

    cache_key = f"{norm}:{int(fallback_to_tesseract)}"
    with _CLASSIC_OCR_LOCK:
        cached = _CLASSIC_OCR_CACHE.get(cache_key)
        if cached is not None:
            return cached
        inst = get_ocr_engine(norm, fallback_to_tesseract=fallback_to_tesseract)
        _CLASSIC_OCR_CACHE[cache_key] = inst
        return inst

# Kích hoạt CORS giới hạn theo danh sách origin trong .env (cấm wildcard '*' khi bật credentials)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.security.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Khởi tạo singleton CMS Store
CMS_STORE = ContinuumMemoryStore()
STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ==============================================================================
# PYDANTIC SCHEMAS CHO REQUEST / RESPONSE
# ==============================================================================

class CMSSaveRequest(BaseModel):
    receipt_data: Dict[str, Any]
    ocr_text: str
    layout_text: str = ""
    source: str = "human_verified_web_studio"


class ExportExcelRequest(BaseModel):
    receipt_data: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None


# ==============================================================================
# ENDPOINTS
# ==============================================================================

@app.get("/api/status")
def get_system_status() -> Dict[str, Any]:
    """Kiểm tra trạng thái kết nối thực tế của OCR Engines, Ollama LLM, và CMS Memory."""
    # 1. Trạng thái OCR Engines
    engines = {}
    for name in ["tesseract", "vietocr", "paddleocr"]:
        try:
            eng = get_ocr_engine(name)
            ok, msg = eng.is_available()
            engines[name] = {"available": ok, "message": msg or "Sẵn sàng hoạt động"}
        except Exception as e:
            engines[name] = {"available": False, "message": str(e)}

    # 2. Trạng thái Ollama Endpoint (Kiểm tra nhanh qua 127.0.0.1 để tránh treo IPv6 DNS)
    ollama_status = {"connected": False, "model": config.llm.model, "message": "Chưa kết nối"}
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.4)
        res = s.connect_ex(("127.0.0.1", 11434))
        s.close()
        if res == 0:
            url = "http://127.0.0.1:11434/api/tags"
            req = urllib.request.Request(url, headers={"User-Agent": "FastAPI-Studio/1.0"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]
                has_target = any(config.llm.model in m for m in models)
                ollama_status["connected"] = True
                ollama_status["models_available"] = models
                ollama_status["message"] = (
                    f"Đã kết nối! Tìm thấy '{config.llm.model}'" if has_target
                    else f"Đã kết nối Ollama nhưng chưa tải '{config.llm.model}'. Hiện có: {models}"
                )
        else:
            ollama_status["message"] = "Dịch vụ Ollama chưa chạy trên cổng 11434"
    except Exception as exc:
        ollama_status["message"] = f"Không kết nối được ({exc})"

    # 3. Trạng thái Continuum Memory System (CMS) & Ma trận Delta Rule
    delta_matrix = CMS_STORE.delta_memory
    import numpy as np
    matrix_norm = float(np.linalg.norm(delta_matrix.M, ord="fro"))

    cms_info = {
        "episode_count": len(CMS_STORE.episodes),
        "memory_dim": CMS_STORE.memory_dim,
        "delta_matrix_shape": f"{delta_matrix.dim}x{delta_matrix.dim}",
        "delta_matrix_steps": delta_matrix.step_count,
        "delta_matrix_frobenius_norm": round(matrix_norm, 4),
    }

    return {
        "status": "healthy",
        "ocr_engines": engines,
        "ollama_llm": ollama_status,
        "cms_store": cms_info,
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _resolve_sample_dataset_dir(dataset: str = "synthetic_10") -> Path:
    """Ánh xạ mã bộ dữ liệu sang thư mục ảnh tương ứng trên máy."""
    ds = (dataset or "synthetic_10").lower().strip()
    real_root = config.paths.self_captured_300_dir
    mapping = {
        "synthetic_10": config.paths.synthetic_test_10_dir,
        "mcocr_private": real_root / "mcocr_private_test_data" / "test_images",
        "mc_ocr": real_root / "mc_ocr" / "images",
        "uit_mlreceipts": real_root / "uit_mlreceipts" / "images",
    }
    target = mapping.get(ds, config.paths.synthetic_test_10_dir)
    if not target.exists() and ds == "synthetic_10":
        return config.paths.samples_dir
    return target


@app.get("/api/samples")
def list_sample_receipts(dataset: str = "synthetic_10", limit: int = 80) -> List[Dict[str, Any]]:
    """Trả về danh sách ảnh hóa đơn kiểm thử theo bộ dữ liệu (mặc định 10 mẫu chuẩn; hỗ trợ 3 kho ảnh thực tế)."""
    samples_dir = _resolve_sample_dataset_dir(dataset)
    if not samples_dir.exists():
        return []

    samples = []
    img_files = sorted(
        [p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    )
    cap = max(1, min(int(limit or 80), 300))
    for f in img_files:
        if dataset == "synthetic_10" and f.name.startswith("sample_receipt"):
            continue
        title = f.stem.replace("_", " ").title() if dataset == "synthetic_10" else f.name
        samples.append({
            "id": f.stem,
            "filename": f.name,
            "dataset": dataset,
            "title": title,
            "has_gt_json": f.with_suffix(".json").exists(),
        })
        if len(samples) >= cap:
            break
    return samples


@app.get("/api/samples/{filename}")
def get_sample_image(filename: str, dataset: str = "synthetic_10"):
    """Tải file ảnh hóa đơn mẫu (hỗ trợ cả 10 mẫu chuẩn lẫn 3 kho ảnh thực tế)."""
    safe_name = Path(filename).name
    samples_dir = _resolve_sample_dataset_dir(dataset)
    target = samples_dir / safe_name
    if not target.exists():
        target = config.paths.samples_dir / safe_name

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu: {safe_name}")
    media_type = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(str(target), media_type=media_type)


# Khóa tuần tự hóa suy luận GPU/Ollama (tránh 2 request đồng thời nạp đè VLM + LLM làm tràn VRAM)
_GPU_INFERENCE_LOCK = threading.Semaphore(1)

# Danh sách các tùy chọn VLM trên UI và tên model tương ứng trên Ollama
_VLM_UI_MODEL_MAP: Dict[str, str] = {
    "qwen2.5vl:3b": "qwen2.5vl:3b",
    "glm_ocr": "glm-ocr",
    "paddleocr_vl": "paddleocr-vl-1.6",
    "deepseek_ocr2": "deepseek-ocr-2",
}


def _query_ollama_tags(timeout_sec: float = 2.5) -> Tuple[bool, List[str], Optional[str]]:
    """Truy vấn trực tiếp Ollama `/api/tags` với timeout ngắn để kiểm tra model thực tế trên máy."""
    ollama_base = (config.agentic.vlm_base_url or "http://localhost:11434").rstrip("/")
    tags_url = f"{ollama_base}/api/tags"
    try:
        req = urllib.request.Request(tags_url, headers={"User-Agent": "VietReceipt-API/2.6"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name", "")).strip() for m in payload.get("models", []) if m.get("name")]
        return True, models, None
    except Exception as exc:
        logger.warning("Không thể kết nối Ollama tại %s: %s", tags_url, exc)
        return False, [], str(exc)


@app.get("/api/models/status")
def get_models_status() -> Dict[str, Any]:
    """Trả về trạng thái thực tế của Ollama và danh sách model đã tải trên máy."""
    online, installed, err = _query_ollama_tags(timeout_sec=2.5)
    vlm_availability: Dict[str, Dict[str, Any]] = {}
    for opt_key, expected_name in _VLM_UI_MODEL_MAP.items():
        found = online and any(expected_name.lower() in m.lower() for m in installed)
        vlm_availability[opt_key] = {
            "model_name": expected_name,
            "available": found,
            "install_cmd": f"ollama pull {expected_name}",
        }
    return {
        "ollama_online": online,
        "ollama_error": err,
        "installed_models": installed,
        "vlm_options": vlm_availability,
        "default_llm_model": config.llm.model,
    }


def _load_ablation_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    rows_parsed: List[Dict[str, Any]] = []
    if not csv_path.is_file():
        return rows_parsed
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows_parsed.append(
                {
                    "config": r.get("config", ""),
                    "num_samples": int(float(r.get("num_samples") or 0)),
                    "field_f1_pct": float(r.get("field_f1_pct") or 0.0),
                    "exact_match_total_cost_pct": float(r.get("exact_match_total_cost_pct") or 0.0),
                    "mean_latency_sec": float(r.get("mean_latency_sec") or 0.0),
                    "math_error_rate_pct": float(r.get("math_error_rate_pct") or 0.0),
                    "math_error_reduction_pct": float(r.get("math_error_reduction_pct") or 0.0),
                    "hitl_rate_pct": float(r.get("hitl_rate_pct") or 0.0),
                    "avg_retries": float(r.get("avg_retries") or 0.0),
                    "rollback_count": int(float(r.get("rollback_count") or 0)),
                }
            )
    return rows_parsed


def _load_comprehensive_benchmarks(exp_dir: Path) -> Dict[str, Any]:
    """Tổng hợp đầy đủ dữ liệu đo thật từ thư mục experiments/ để hiển thị trên Web Studio."""
    out: Dict[str, Any] = {
        "reference_papers": [
            {"paper": "MC-OCR 2021 (IEEE-RIVF)", "method": "Faster R-CNN + TransformerOCR (Baseline BTC)", "dataset": "MC-OCR (4 trường)", "metric": "Task 2 CER ↓", "value": "32.19%", "source": "DOI 10.1109/RIVF51545.2021.9642077"},
            {"paper": "MC-OCR 2021 (IEEE-RIVF)", "method": "YOLOv5 + TransformerOCR (Top 1)", "dataset": "MC-OCR (4 trường)", "metric": "Task 2 CER ↓", "value": "22.00%", "source": "DOI 10.1109/RIVF51545.2021.9642077"},
            {"paper": "LMDX 2024 (ACL Findings)", "method": "GPT-3.5+OCR / Gemini Pro+OCR (Zero-shot)", "dataset": "CORD", "metric": "Micro-F1 ↑", "value": "48.92% / 59.57%", "source": "Perot2024_LMDX_ACL2024.pdf (Table 3)"},
            {"paper": "LMDX 2024 (ACL Findings)", "method": "LMDX (PaLM 2-S: Zero-shot / FT 10 mẫu)", "dataset": "CORD", "metric": "Micro-F1 ↑", "value": "66.95% / 90.02%", "source": "Perot2024_LMDX_ACL2024.pdf (Table 3)"},
            {"paper": "Nested Learning 2025 (NeurIPS)", "method": "RetNet (Hebbian) -> HOPE Full (1.3B)", "dataset": "WikiText / Reasoning", "metric": "PPL ↓ / Acc ↑", "value": "18.91 -> 14.39 / 58.04%", "source": "Behrouz2025_NestedLearning (Table 2)"},
        ],
        "ocr_mt2_n20": [
            {"config": "Gốc: Tesseract 5 Raw (không tiền xử lý)", "cer_pct": 93.99, "wer_pct": 154.64, "latency_s": 1.300, "delta": "Mốc đối chứng", "source": "experiments/ocr_engine_benchmark_mt2.md"},
            {"config": "Tesseract 5 + Tiền xử lý (CLAHE + Deskew)", "cer_pct": 50.91, "wer_pct": 86.82, "latency_s": 0.732, "delta": "Giảm -45.84% CER", "source": "experiments/ocr_engine_benchmark_mt2.md"},
            {"config": "PaddleOCR (DBNet) + VietOCR + Tiền xử lý", "cer_pct": 38.22, "wer_pct": 52.06, "latency_s": 1.541, "delta": "Giảm -59.34% CER (15 ảnh thẳng: 18.79%)", "source": "experiments/ocr_engine_benchmark_mt2.md"},
        ],
        "kie_mt3_mt4_n20": [
            {"config": "B1: Regex Baseline", "f1_4": 85.16, "f1_12": 87.61, "item_f1": 82.22, "math_err": 25.00, "halluc": 0.00, "latency_s": 1.67},
            {"config": "B2: LLM Zero-shot (Gốc)", "f1_4": 68.53, "f1_12": 63.75, "item_f1": 18.03, "math_err": 80.00, "halluc": 11.98, "latency_s": 7.24},
            {"config": "B3: LLM + Delta-Rule CMS", "f1_4": 70.06, "f1_12": 72.85, "item_f1": 47.06, "math_err": 50.00, "halluc": 5.29, "latency_s": 6.77},
            {"config": "B4: LLM + CMS + LSS", "f1_4": 91.25, "f1_12": 90.31, "item_f1": 77.08, "math_err": 25.00, "halluc": 2.86, "latency_s": 7.71},
            {"config": "Full Nested-KIE (Hybrid+CMS+LSS)", "f1_4": 91.25, "f1_12": 92.72, "item_f1": 79.17, "math_err": 20.00, "halluc": 1.44, "latency_s": 3.88},
        ],
        "nested_memory_n30": [
            {"method": "Hebbian Rule (Gốc)", "mse": 2.639590, "top1_noisy_pct": 15.6, "note": "Mốc đối chứng (d=128, N=30)"},
            {"method": "Delta Rule", "mse": 0.283675, "top1_noisy_pct": 55.6, "note": "Giảm -89.25% MSE, +40.0% Top-1"},
            {"method": "Delta + Omega Rule (Eq. 68)", "mse": 0.265565, "top1_noisy_pct": 58.9, "note": "Giảm -89.94% MSE, +43.3% Top-1"},
            {"method": "Standard SGD vs MultiScale_Muon_M3", "mse": None, "top1_noisy_pct": None, "note": "Giảm tỷ lệ quên (Forgetting) từ 50.0% xuống 30.0% (-20.0 điểm %)"},
        ],
        "ablation_v1": _load_ablation_csv_rows(exp_dir / "ablation_vlm_real" / "ablation_summary.csv"),
        "ablation_v2": _load_ablation_csv_rows(exp_dir / "ablation_vlm_real_v2" / "ablation_summary.csv"),
        "mcocr_232": None,
    }

    mcocr_232_path = exp_dir / "benchmark_mcocr_test_232.json"
    if mcocr_232_path.is_file():
        try:
            d232 = json.loads(mcocr_232_path.read_text(encoding="utf-8"))
            out["mcocr_232"] = {
                "source_file": "experiments/benchmark_mcocr_test_232.json",
                "total_test_images": d232.get("total_test_images", 232),
                "elapsed_sec": d232.get("elapsed_sec", 0),
                "full_232_metrics": d232.get("full_232_metrics", {}),
                "scaling_curve": d232.get("scaling_curve", []),
            }
        except Exception as exc:
            logger.warning("Không thể đọc benchmark_mcocr_test_232.json: %s", exc)
    return out


@app.get("/api/benchmarks")
def get_real_benchmarks() -> Dict[str, Any]:
    """Đọc dữ liệu thực nghiệm THẬT mới nhất sinh ra từ `scripts/run_ablation.py` và các benchmark trong `experiments/`."""
    exp_dir = PROJECT_ROOT / "experiments"
    if not exp_dir.exists():
        return {
            "available": False,
            "message": "Chưa có dữ liệu thực nghiệm. Vui lòng chạy `scripts/run_ablation.py` để tạo báo cáo.",
        }

    comprehensive = _load_comprehensive_benchmarks(exp_dir)

    json_candidates = sorted(
        [p for p in exp_dir.rglob("ablation_summary.json") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if json_candidates:
        latest = json_candidates[0]
        try:
            payload = json.loads(latest.read_text(encoding="utf-8"))
            rows = payload.get("rows") or payload.get("summary") or []
            if rows:
                return {
                    "available": True,
                    "source_file": str(latest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "generated_at": datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "num_samples": int(payload.get("num_samples") or rows[0].get("num_samples", 0)),
                    "rows": rows,
                    "comprehensive": comprehensive,
                }
        except Exception as exc:
            logger.warning("Không thể đọc file benchmark JSON %s: %s", latest, exc)

    csv_candidates = sorted(
        [p for p in exp_dir.rglob("ablation_summary.csv") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if csv_candidates:
        latest_csv = csv_candidates[0]
        try:
            rows_parsed = _load_ablation_csv_rows(latest_csv)
            if rows_parsed:
                return {
                    "available": True,
                    "source_file": str(latest_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "generated_at": datetime.fromtimestamp(latest_csv.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "num_samples": rows_parsed[0]["num_samples"],
                    "rows": rows_parsed,
                    "comprehensive": comprehensive,
                }
        except Exception as exc:
            logger.warning("Không thể đọc file benchmark CSV %s: %s", latest_csv, exc)

    return {
        "available": False,
        "message": "Chưa có dữ liệu thực nghiệm. Vui lòng chạy `scripts/run_ablation.py` để tạo báo cáo.",
        "comprehensive": comprehensive,
    }


def _build_extractor_for_api(
    extractor_mode: str,
    selected_llm_model: Optional[str],
    enable_lss_retry: bool,
    use_layout: bool,
    allow_fallback: bool,
) -> Tuple[Any, str]:
    """Hàm hợp nhất khởi tạo Extractor cho cả nhánh Baseline và VLM/Agentic."""
    mode_norm = (extractor_mode or "hybrid").lower().strip()
    if mode_norm in ("regex_b1", "regex_baseline", "regex"):
        return RegexBaselineExtractor(), "regex_baseline"
    if mode_norm in ("zero_shot", "llm_zero_shot"):
        return (
            LLMExtractor(
                model=selected_llm_model,
                adaptation_mode="zero_shot",
                use_layout=use_layout,
                enable_lss_retry=enable_lss_retry,
                memory_store=CMS_STORE,
                allow_fallback=allow_fallback,
            ),
            "llm_zero_shot",
        )
    if mode_norm in ("few_shot_cms", "llm_few_shot", "few_shot"):
        return (
            LLMExtractor(
                model=selected_llm_model,
                adaptation_mode="few_shot_cms",
                few_shot_k=2,
                use_layout=use_layout,
                enable_lss_retry=enable_lss_retry,
                memory_store=CMS_STORE,
                allow_fallback=allow_fallback,
            ),
            "llm_few_shot",
        )
    if mode_norm in ("few_shot_layout", "llm_few_shot_layout"):
        return (
            LLMExtractor(
                model=selected_llm_model,
                adaptation_mode="few_shot_layout",
                few_shot_k=2,
                use_layout=True,
                enable_lss_retry=enable_lss_retry,
                memory_store=CMS_STORE,
                allow_fallback=allow_fallback,
            ),
            "llm_few_shot_layout",
        )
    llm_sub = LLMExtractor(
        model=selected_llm_model,
        adaptation_mode="few_shot_cms",
        few_shot_k=2,
        use_layout=use_layout,
        enable_lss_retry=enable_lss_retry,
        memory_store=CMS_STORE,
        allow_fallback=allow_fallback,
    )
    return HybridNestedExtractor(llm_extractor=llm_sub, allow_fallback=allow_fallback), "hybrid"


def _build_agentic_pipeline_for_api(
    ocr_engine: str,
    extractor: Any,
    mode: str,
    enable_preprocessing: bool,
    include_trace_images: bool,
    allow_fallback: bool = False,
) -> AgenticSelfCorrectingPipeline:
    """Khởi tạo AgenticSelfCorrectingPipeline cho API (mặc định allow_fallback=False)."""
    req_name = (ocr_engine or "").lower().strip()
    if req_name in ("small_vlm", "vlm", "paddleocr_vl", "paddleocr-vl-1.6", "glm_ocr", "glm-ocr", "deepseek_ocr2", "deepseek-ocr-2"):
        model_map = {
            "paddleocr_vl": "paddleocr-vl-1.6",
            "paddleocr-vl-1.6": "paddleocr-vl-1.6",
            "glm_ocr": "glm-ocr",
            "glm-ocr": "glm-ocr",
            "deepseek_ocr2": "deepseek-ocr-2",
            "deepseek-ocr-2": "deepseek-ocr-2",
        }
        ocr_inst = SmallVLMOCREngine(
            model_name=model_map.get(req_name),
            allow_fallback=allow_fallback,
        )
    elif "vl" in req_name or ":" in req_name:
        ocr_inst = SmallVLMOCREngine(model_name=ocr_engine.strip(), allow_fallback=allow_fallback)
    elif mode in ("vlm", "agentic_vlm") and req_name not in ("tesseract", "vietocr", "paddleocr"):
        ocr_inst = SmallVLMOCREngine(allow_fallback=allow_fallback)
    else:
        ocr_inst = _get_warm_ocr_engine(req_name or config.ocr.engine, fallback_to_tesseract=allow_fallback)

    return AgenticSelfCorrectingPipeline(
        ocr_engine=ocr_inst,
        extractor=extractor,
        loop_config=AgenticLoopConfig(
            mode=mode,
            enable_wild_preprocessing=enable_preprocessing,
            max_retries=min(1, config.agentic.agentic_max_retries),
            zoom_cutoff_sec=60.0,
            hard_timeout_sec=105.0,
            confidence_threshold=config.agentic.agentic_confidence_threshold,
            crop_padding_ratio=0.20,
            include_trace_images=include_trace_images,
        ),
    )


@app.post("/api/extract")
def extract_receipt(
    file: UploadFile = File(...),
    ocr_engine: str = Form(config.ocr.engine),
    extractor_mode: str = Form("hybrid"),
    enable_lss_retry: bool = Form(True),
    use_layout: bool = Form(False),
    mode: str = Form("baseline"),
    enable_preprocessing: bool = Form(False),
    include_trace_images: bool = Form(False),
    llm_model: Optional[str] = Form(None),
    bypass_cache: bool = Form(False),
    allow_fallback: bool = Form(False),
) -> Dict[str, Any]:
    """Trích xuất 12 trường thông tin từ ảnh hóa đơn tải lên kèm lớp phủ Bounding Box và Pipeline Trace.

    Mặc định `allow_fallback=False`: tuyệt đối không âm thầm fallback về Tesseract hay Regex nếu VLM/LLM không sẵn sàng.
    """
    t0 = time.perf_counter()
    if hasattr(file, "file") and hasattr(file.file, "read"):
        image_bytes = file.file.read()
    else:
        image_bytes = file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Tệp ảnh tải lên rỗng.")

    img_sha256 = hashlib.sha256(image_bytes).hexdigest()
    val_res = validate_image(image_bytes)
    raw_mode = mode if isinstance(mode, str) else getattr(mode, "default", "baseline")
    raw_enable_prep = (
        enable_preprocessing
        if isinstance(enable_preprocessing, bool)
        else bool(getattr(enable_preprocessing, "default", False))
    )
    raw_inc_trace_imgs = (
        include_trace_images
        if isinstance(include_trace_images, bool)
        else bool(getattr(include_trace_images, "default", False))
    )
    raw_bypass_cache = (
        bypass_cache
        if isinstance(bypass_cache, bool)
        else bool(getattr(bypass_cache, "default", False))
    )
    raw_allow_fallback = (
        allow_fallback
        if isinstance(allow_fallback, bool)
        else bool(getattr(allow_fallback, "default", False))
    )
    raw_use_layout = (
        use_layout
        if isinstance(use_layout, bool)
        else bool(getattr(use_layout, "default", False))
    )
    pipeline_mode = (raw_mode or "baseline").lower().strip()
    if pipeline_mode not in ("baseline", "vlm", "agentic_vlm"):
        raise HTTPException(
            status_code=400,
            detail=f"Tham số mode='{raw_mode}' không hợp lệ. Chỉ chấp nhận: 'baseline', 'vlm', 'agentic_vlm'.",
        )

    req_ocr_name = (ocr_engine or config.ocr.engine or "tesseract").lower().strip()
    if req_ocr_name == "dummy":
        raise HTTPException(
            status_code=400,
            detail="DummyOCREngine chỉ dành cho unit test nội bộ và không được phép gọi trên API production.",
        )

    selected_llm_model = llm_model.strip() if isinstance(llm_model, str) and llm_model.strip() else None
    can_use_cache = not raw_bypass_cache
    cache_key = None
    if can_use_cache:
        cache_key = compute_content_cache_key(
            image_bytes,
            {
                "pipeline_mode": pipeline_mode,
                "ocr_engine": req_ocr_name,
                "extractor_mode": (extractor_mode or "hybrid").lower().strip(),
                "enable_lss_retry": bool(enable_lss_retry),
                "use_layout": bool(raw_use_layout),
                "enable_preprocessing": bool(raw_enable_prep),
                "include_trace_images": bool(raw_inc_trace_imgs),
                "llm_model": selected_llm_model or config.llm.model,
            },
        )
        cached_resp = EXTRACTION_CACHE.get(cache_key)
        if cached_resp is not None:
            cached_copy = json.loads(json.dumps(cached_resp, ensure_ascii=False))
            if isinstance(cached_copy.get("metadata"), dict):
                cached_copy["metadata"]["total_elapsed_sec"] = round(time.perf_counter() - t0, 3)
                cached_copy["metadata"]["cache_hit"] = True
            cached_copy.setdefault("image_hash", img_sha256)
            return cached_copy

    # Nhánh mới: Strategy Pattern cho mode="vlm" | "agentic_vlm"
    if pipeline_mode in ("vlm", "agentic_vlm"):
        ext_inst, _ = _build_extractor_for_api(
            extractor_mode=extractor_mode,
            selected_llm_model=selected_llm_model,
            enable_lss_retry=enable_lss_retry,
            use_layout=True,
            allow_fallback=raw_allow_fallback,
        )
        pipe = _build_agentic_pipeline_for_api(
            ocr_engine=ocr_engine,
            extractor=ext_inst,
            mode=pipeline_mode,
            enable_preprocessing=raw_enable_prep,
            include_trace_images=raw_inc_trace_imgs,
            allow_fallback=raw_allow_fallback,
        )
        try:
            with _GPU_INFERENCE_LOCK:
                run_out = pipe.run(
                    image_bytes,
                    mode=pipeline_mode,
                    enable_wild_preprocessing=raw_enable_prep,
                    include_trace_images=raw_inc_trace_imgs,
                )
        except (VLMBackendUnavailableError, LLMNotConfiguredError) as exc:
            logger.warning("VLM/LLM không sẵn sàng trên /api/extract (mode=%s): %s", pipeline_mode, exc)
            raise HTTPException(
                status_code=503,
                detail=f"Dịch vụ AI cục bộ chưa sẵn sàng: {exc}. Hãy bật `ollama serve` và tải model bằng `ollama pull` (hoặc gửi allow_fallback=true nếu muốn chấp nhận fallback).",
            ) from exc
        except RuntimeError as exc:
            logger.exception("Lỗi suy luận AI cục bộ trên /api/extract (mode=%s)", pipeline_mode)
            raise HTTPException(
                status_code=503,
                detail=f"Lỗi gọi Ollama/AI cục bộ: {exc}. Hãy kiểm tra dịch vụ Ollama trên máy.",
            ) from exc

        res = run_out.result
        ocr_res = run_out.ocr_result
        proc_bytes = image_bytes
        try:
            import cv2
            if run_out.processed_image is not None:
                ok_enc, buf = cv2.imencode(".jpg", run_out.processed_image)
                if ok_enc:
                    proc_bytes = buf.tobytes()
        except Exception as exc:
            logger.warning("Không thể mã hóa ảnh sau tiền xử lý để vẽ bbox: %s", exc)

        boxed_bytes = draw_ocr_bounding_boxes(proc_bytes, ocr_res.lines) if ocr_res.lines else proc_bytes
        boxed_base64 = f"data:image/jpeg;base64,{base64.b64encode(boxed_bytes).decode('utf-8')}"
        lines_data = [
            {
                "text": ln.text,
                "confidence": round(ln.confidence or 0.9, 2),
                "bbox": [ln.bounding_box.x_min, ln.bounding_box.y_min, ln.bounding_box.x_max, ln.bounding_box.y_max]
                if ln.bounding_box
                else None,
            }
            for ln in ocr_res.lines
        ]

        actual_eng_vlm = res.metadata.actual_engine_used or res.metadata.ocr_engine
        ocr_fb_used = bool(getattr(pipe.ocr_engine, "last_fallback_used", False))
        ocr_fb_reason = getattr(pipe.ocr_engine, "last_fallback_reason", None)
        ext_fb_used = bool(getattr(ext_inst, "last_fallback_used", False))
        ext_fb_reason = getattr(ext_inst, "last_fallback_reason", None)
        fallback_used = ocr_fb_used or ext_fb_used
        fallback_reason = ocr_fb_reason or ext_fb_reason

        trace_steps_vlm: List[Dict[str, Any]] = [
            {
                "step": 1,
                "name": "In-the-Wild CV Preprocessing" if raw_enable_prep else "Tiền xử lý ảnh tiêu chuẩn",
                "duration_ms": round(run_out.preprocess_time_sec * 1000.0, 2),
                "status": "success",
                "details": f"Transforms: {', '.join(run_out.preprocess_transforms) or 'none'}",
            },
            {
                "step": 2,
                "name": f"Document OCR ({actual_eng_vlm})",
                "duration_ms": round(ocr_res.processing_time_sec * 1000, 2),
                "status": "warning" if ocr_fb_used else ("success" if ocr_res.is_success else "error"),
                "details": f"Engine thực tế: {actual_eng_vlm} | {len(ocr_res.lines)} dòng chữ.",
            },
            {
                "step": 3,
                "name": f"Agentic Pipeline ({pipeline_mode})",
                "duration_ms": round(res.metadata.processing_time_sec * 1000, 2),
                "status": "warning" if res.metadata.needs_human_review else "success",
                "details": f"Retries: {res.metadata.retry_count} | Rollbacks: {run_out.best_state_rollbacks} | Hợp lệ: {res.is_valid}",
            },
        ]

        classification_vlm = classify_receipt(res.data, raw_ocr_text=ocr_res.raw_text).to_dict()
        vlm_payload = {
            "success": res.success,
            "image_hash": img_sha256,
            "receipt_data": res.data.model_dump(),
            "classification": classification_vlm,
            "is_valid": res.is_valid,
            "needs_human_review": res.metadata.needs_human_review,
            "fallback_used": fallback_used,
            "actual_engine": actual_eng_vlm,
            "fallback_reason": fallback_reason,
            "validation_issues": [
                {
                    "code": iss.code,
                    "field_name": iss.field_name,
                    "message": iss.message,
                    "severity": iss.severity.value,
                }
                for iss in res.validation_issues
            ],
            "metadata": {
                "method": res.metadata.method,
                "ocr_engine": res.metadata.ocr_engine,
                "actual_engine_used": actual_eng_vlm,
                "adaptation_mode": res.metadata.adaptation_mode,
                "pipeline_mode": pipeline_mode,
                "total_elapsed_sec": round(time.perf_counter() - t0, 3),
                "input_tokens": res.metadata.input_tokens,
                "output_tokens": res.metadata.output_tokens,
                "retry_count": res.metadata.retry_count,
                "fallback_used": fallback_used,
            },
            "actual_engine_used": actual_eng_vlm,
            "agentic_trace": run_out.agentic_trace,
            "ocr_lines": lines_data,
            "image_boxed_base64": boxed_base64,
            "image_width": val_res.width,
            "image_height": val_res.height,
            "blur_score": round(val_res.blur_score, 1),
            "pipeline_trace": trace_steps_vlm,
        }
        if cache_key is not None and not fallback_used:
            EXTRACTION_CACHE.put(cache_key, vlm_payload)
        return vlm_payload

    # 1. Tiền xử lý ảnh & Đánh giá chất lượng (đo thời gian thực tế bằng perf_counter)
    t_prep_0 = time.perf_counter()
    processed_bytes = image_bytes
    prep_meta = {}
    prep_status = "success"
    try:
        import cv2
        proc_img, prep_meta, _ = preprocess_receipt_image(
            image_bytes,
            PreprocessOptions(
                crop_receipt=raw_enable_prep,
                remove_shadows=raw_enable_prep,
                illumination_compensation=raw_enable_prep,
                deskew=True,
                enhance_contrast=True,
                clahe_clip_limit=2.0,
            ),
        )
        if proc_img is not None:
            ok_enc, buffer = cv2.imencode(".jpg", proc_img)
            if ok_enc:
                processed_bytes = buffer.tobytes()
    except Exception as exc:
        prep_status = "warning"
        logger.warning("Tiền xử lý ảnh gặp lỗi, sử dụng ảnh gốc: %s", exc)
    t_prep_ms = round((time.perf_counter() - t_prep_0) * 1000.0, 2)

    skew_ang = prep_meta.get("skew_angle", 0.0) if isinstance(prep_meta, dict) else 0.0
    trace_steps: List[Dict[str, Any]] = [
        {
            "step": 1,
            "name": "Tiền xử lý ảnh (Image Preprocessing)",
            "duration_ms": t_prep_ms,
            "status": prep_status,
            "details": f"Độ phân giải: {val_res.width}x{val_res.height}px | Độ nét Laplacian: {val_res.blur_score:.1f} | Góc nghiêng: {skew_ang:.1f}°",
        }
    ]

    # 2. Nhận dạng ký tự quang học (OCR Recognition)
    t_ocr_0 = time.perf_counter()
    ocr_fb_used = False
    ocr_fb_reason = None
    try:
        if req_ocr_name in ("small_vlm", "vlm", "paddleocr_vl", "paddleocr-vl-1.6", "glm_ocr", "glm-ocr", "deepseek_ocr2", "deepseek-ocr-2") or "vl" in req_ocr_name or ":" in req_ocr_name:
            model_map = {
                "paddleocr_vl": "paddleocr-vl-1.6",
                "paddleocr-vl-1.6": "paddleocr-vl-1.6",
                "glm_ocr": "glm-ocr",
                "glm-ocr": "glm-ocr",
                "deepseek_ocr2": "deepseek-ocr-2",
                "deepseek-ocr-2": "deepseek-ocr-2",
            }
            engine_inst = SmallVLMOCREngine(
                model_name=model_map.get(req_ocr_name, ocr_engine.strip()),
                allow_fallback=raw_allow_fallback,
            )
            with _GPU_INFERENCE_LOCK:
                ocr_res = engine_inst.recognize(processed_bytes)
            ocr_fb_used = bool(getattr(engine_inst, "last_fallback_used", False))
            ocr_fb_reason = getattr(engine_inst, "last_fallback_reason", None)
        else:
            engine_inst = _get_warm_ocr_engine(req_ocr_name, fallback_to_tesseract=raw_allow_fallback)
            avail_ok, avail_msg = engine_inst.is_available()
            if not avail_ok and not raw_allow_fallback:
                raise HTTPException(
                    status_code=503,
                    detail=f"Động cơ OCR '{req_ocr_name}' chưa sẵn sàng trên máy: {avail_msg}",
                )
            ocr_res = engine_inst.recognize(processed_bytes)
            ocr_fb_used = bool(getattr(engine_inst, "last_fallback_used", False))
            ocr_fb_reason = getattr(engine_inst, "last_fallback_reason", None)
    except (VLMBackendUnavailableError, RuntimeError) as exc:
        logger.warning("OCR Engine '%s' không khả dụng trên /api/extract (baseline): %s", req_ocr_name, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    t_ocr = time.perf_counter() - t_ocr_0

    if ocr_res.error_message:
        trace_steps.append({
            "step": 2,
            "name": f"Nhận dạng OCR ({ocr_engine})",
            "duration_ms": round(t_ocr * 1000, 2),
            "status": "error",
            "details": ocr_res.error_message,
        })
        raise HTTPException(status_code=500, detail=f"Lỗi OCR: {ocr_res.error_message}")

    trace_steps.append({
        "step": 2,
        "name": f"Nhận dạng OCR ({ocr_res.actual_engine_used or ocr_res.engine_name})",
        "duration_ms": round(t_ocr * 1000, 2),
        "status": "warning" if ocr_fb_used else "success",
        "details": f"Nhận diện được {len(ocr_res.lines)} dòng chữ ({len(ocr_res.raw_text)} ký tự).",
    })

    # 3. Truy xuất Ký ức Liên tục CMS (Continuum Memory Step)
    t_cms_0 = time.perf_counter()
    similar_eps = CMS_STORE.retrieve_similar_examples(ocr_res.raw_text, k=2, exclude_near_exact=False)
    t_cms = time.perf_counter() - t_cms_0
    trace_steps.append({
        "step": 3,
        "name": "Bộ nhớ Liên tục Delta Rule (CMS Retrieval)",
        "duration_ms": round(t_cms * 1000, 2),
        "status": "success",
        "details": f"Tìm thấy {len(similar_eps)} mẫu ngữ cảnh tương đồng từ kho {len(CMS_STORE.episodes)} ký ức.",
    })

    # 4. Trích xuất Thực thể Hóa đơn (KIE - Unified Extractor Factory)
    t_kie_0 = time.perf_counter()
    extractor, used_mode = _build_extractor_for_api(
        extractor_mode=extractor_mode,
        selected_llm_model=selected_llm_model,
        enable_lss_retry=enable_lss_retry,
        use_layout=raw_use_layout,
        allow_fallback=raw_allow_fallback,
    )

    fallback_info = None
    try:
        with _GPU_INFERENCE_LOCK:
            receipt_data, evidence = extractor.extract(ocr_res)
    except (LLMNotConfiguredError, RuntimeError) as exc:
        if not raw_allow_fallback:
            logger.warning("LLM extractor lỗi trên /api/extract (allow_fallback=False): %s", exc)
            raise HTTPException(
                status_code=503,
                detail=f"Mô hình LLM cục bộ không sẵn sàng: {exc}. Hãy kiểm tra `ollama serve` / `ollama pull {selected_llm_model or config.llm.model}` hoặc chọn phương pháp Regex B1.",
            ) from exc
        logger.warning("LLM timeout/lỗi kết nối, kích hoạt fallback Regex theo yêu cầu allow_fallback=True: %s", exc)
        fallback_info = f"LLM timeout/lỗi kết nối ({exc}). Hệ thống đã fallback sang Regex B1 theo cờ allow_fallback=true."
        extractor = RegexBaselineExtractor()
        receipt_data, evidence = extractor.extract(ocr_res)
        used_mode = "regex_fallback"

    t_kie = time.perf_counter() - t_kie_0

    fallback_used = ocr_fb_used or bool(fallback_info) or bool(getattr(extractor, "last_fallback_used", False))
    fallback_reason = fallback_info or ocr_fb_reason or getattr(extractor, "last_fallback_reason", None)
    actual_eng_base = ocr_res.actual_engine_used or ocr_res.engine_name

    # Áp dụng bộ chuẩn hóa và khôi phục đối chứng tổng quát
    receipt_data = sanitize_and_ground_receipt_data(receipt_data, raw_ocr_text=ocr_res.raw_text)

    # 5. Kiểm định Số học Tự động & Quét Bỏ sót Trường (LSS Self-Correction)
    issues, is_valid = validate_receipt_data(receipt_data, raw_ocr_text=ocr_res.raw_text)
    if fallback_info:
        issues.append(
            ValidationIssue(
                code="LLM_FALLBACK_NOTICE",
                field_name="system",
                message=fallback_info,
                severity=ValidationSeverity.INFO,
            )
        )

    actionable_issues = [
        iss for iss in issues
        if iss.severity in (ValidationSeverity.WARNING, ValidationSeverity.ERROR)
    ]
    # Đảm bảo nhất quán: is_valid = (len(actionable_issues) == 0)
    is_valid = (len(actionable_issues) == 0)
    needs_review = not is_valid

    trace_steps.append({
        "step": 4,
        "name": f"Trích xuất KIE ({used_mode}) & Kiểm định LSS",
        "duration_ms": round(t_kie * 1000, 2),
        "status": "warning" if needs_review else "success",
        "details": f"Phương thức: {used_mode} ({extractor.name}) | Số cảnh báo LSS: {len(actionable_issues)} | Hợp lệ: {is_valid}",
    })

    # 6. Tạo ảnh có Bounding Box mảnh tinh tế không đè chữ
    boxed_bytes = draw_ocr_bounding_boxes(processed_bytes, ocr_res.lines) if ocr_res.lines else processed_bytes
    boxed_base64 = f"data:image/jpeg;base64,{base64.b64encode(boxed_bytes).decode('utf-8')}"

    # Danh sách OCR Line tuần tự hóa
    lines_data = []
    for line in ocr_res.lines:
        bb = line.bounding_box
        lines_data.append({
            "text": line.text,
            "confidence": round(line.confidence or 0.9, 2),
            "bbox": [bb.x_min, bb.y_min, bb.x_max, bb.y_max] if bb else None,
        })

    classification_base = classify_receipt(receipt_data, raw_ocr_text=ocr_res.raw_text).to_dict()
    base_payload = {
        "success": True,
        "image_hash": img_sha256,
        "receipt_data": receipt_data.model_dump(),
        "classification": classification_base,
        "is_valid": is_valid,
        "needs_human_review": needs_review,
        "fallback_used": fallback_used,
        "actual_engine": actual_eng_base,
        "fallback_reason": fallback_reason,
        "validation_issues": [
            {
                "code": iss.code,
                "field_name": iss.field_name,
                "message": iss.message,
                "severity": iss.severity.value,
            }
            for iss in issues
        ],
        "metadata": {
            "method": extractor.name,
            "ocr_engine": ocr_res.engine_name,
            "actual_engine_used": actual_eng_base,
            "adaptation_mode": used_mode,
            "total_elapsed_sec": round(time.perf_counter() - t0, 3),
            "input_tokens": getattr(extractor, "last_input_tokens", 0),
            "output_tokens": getattr(extractor, "last_output_tokens", 0),
            "retry_count": getattr(extractor, "last_retry_count", 0),
            "fallback_used": fallback_used,
        },
        "ocr_lines": lines_data,
        "image_boxed_base64": boxed_base64,
        "image_width": val_res.width,
        "image_height": val_res.height,
        "blur_score": round(val_res.blur_score, 1),
        "pipeline_trace": trace_steps,
    }
    if cache_key is not None and not fallback_used:
        EXTRACTION_CACHE.put(cache_key, base_payload)
    return base_payload


@app.post("/api/cms/save")
def save_to_cms(req: CMSSaveRequest) -> Dict[str, Any]:
    """Lưu trữ dữ liệu hóa đơn đã được người dùng chỉnh sửa vào CMS và cập nhật Ma trận Delta Rule."""
    try:
        rec_data = ReceiptData(**req.receipt_data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dữ liệu hóa đơn không hợp lệ theo ReceiptData schema: {exc}")

    episode_id = f"user_edit_{int(time.time())}"
    ep = MemoryEpisode(
        episode_id=episode_id,
        ocr_text=req.ocr_text or "Hóa đơn chỉnh sửa trên Web Studio",
        receipt_data=rec_data,
        layout_text=req.layout_text,
        source=req.source,
    )

    # 1. Lưu vào CMS Store
    CMS_STORE.add_verified_episode(
        ocr_text=req.ocr_text or "Hóa đơn chỉnh sửa trên Web Studio",
        receipt_data=rec_data,
        layout_text=req.layout_text,
        episode_id=episode_id,
        source=req.source,
    )

    # 2. Cập nhật Ma trận Delta Rule trực tiếp: M_t = M_{t-1}(I - eta k k^T) + eta v k^T
    k_vec = text_to_l2_normalized_vector(ep.ocr_text, dim=CMS_STORE.memory_dim)
    v_vec = receipt_data_to_target_vector(rec_data, dim=CMS_STORE.memory_dim)
    loss_before, loss_after = CMS_STORE.delta_memory.update(k_vec, v_vec, left_projection=False)

    import numpy as np
    norm = float(np.linalg.norm(CMS_STORE.delta_memory.M, ord="fro"))

    return {
        "success": True,
        "message": f"Đã củng cố hóa đơn vào Bộ nhớ Liên tục CMS (ID: {episode_id}).",
        "total_episodes": len(CMS_STORE.episodes),
        "delta_matrix_steps": CMS_STORE.delta_memory.step_count,
        "loss_before": round(loss_before, 6),
        "loss_after": round(loss_after, 6),
        "matrix_frobenius_norm": round(norm, 4),
    }


@app.post("/api/export/excel")
def export_excel(req: ExportExcelRequest):
    """Xuất trực tiếp file Excel 2 sheet (.xlsx) từ dữ liệu đã chỉnh sửa."""
    try:
        data = ReceiptData(**req.receipt_data)
        meta = ExtractionMetadata(**req.metadata) if req.metadata else None
        excel_bytes = export_receipt_to_excel_bytes(data, meta)
        return Response(
            content=excel_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="hoadon_trich_xuat_nckh.xlsx"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tạo tệp Excel: {exc}")


@app.get("/api/charts/{filename}")
def get_benchmark_chart(filename: str):
    """Tải file biểu đồ đối chứng thực nghiệm độ phân giải cao (300 DPI PNG)."""
    safe_name = Path(filename).name
    if not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tệp biểu đồ định dạng .png")
    target = config.paths.experiments_dir / "charts" / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy biểu đồ: {safe_name}")
    return FileResponse(str(target), media_type="image/png")


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    """Phục vụ logo favicon chuẩn cho thanh tab trình duyệt."""
    fav_svg = STATIC_DIR / "favicon.svg"
    if fav_svg.exists():
        return FileResponse(str(fav_svg), media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="Favicon not found")


@app.get("/", response_class=HTMLResponse)
def serve_index_html():
    """Phục vụ file Single-Page Application (SPA) của Modern AI Web Studio."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse(
            "<h1>Vietnamese Receipt Document AI Studio</h1><p>Đang tải tài nguyên giao diện...</p>",
            status_code=200,
        )
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


# ==============================================================================
# TÍCH HỢP PHÂN HỆ QUẢN LÝ CHI TIÊU & PHÂN QUYỀN ADMIN/USER (MICROSOFT SQL SERVER)
# ==============================================================================
from receipt_extraction.api.routes_admin import router as admin_router
from receipt_extraction.api.routes_auth import router as auth_router
from receipt_extraction.api.routes_expenses import router as expenses_router

app.include_router(auth_router)
app.include_router(expenses_router)
app.include_router(admin_router)


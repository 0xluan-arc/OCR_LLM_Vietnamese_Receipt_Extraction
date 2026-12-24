"""Unit tests cho Bước 3.4: FastAPI /api/extract (baseline vs agentic_vlm) + scripts/run_ablation.py."""

import csv
import importlib.util
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pytest
from fastapi import UploadFile

from receipt_extraction.api import server as api_server
from receipt_extraction.extraction.base import BaseExtractor
from receipt_extraction.ocr.base import BaseOCREngine, OCRBoundingBox, OCRLine, OCRResult
from receipt_extraction.ocr.small_vlm_engine import SmallVLMOCREngine, VLMBackendUnavailableError
from receipt_extraction.pipeline.agentic_loop import AgenticLoopConfig, AgenticSelfCorrectingPipeline
from receipt_extraction.schemas.receipt import ReceiptData, ReceiptItem

# Nạp động module scripts/run_ablation.py để kiểm thử hàm nội bộ
_ABLATION_PATH = Path(__file__).resolve().parent.parent / "scripts" / "run_ablation.py"
_spec = importlib.util.spec_from_file_location("run_ablation_mod", _ABLATION_PATH)
assert _spec and _spec.loader
run_ablation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_ablation)


def _make_jpeg_bytes(width: int = 480, height: int = 640) -> bytes:
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.putText(img, "WINMART", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.putText(img, "TONG CONG: 50.000", (40, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _StubOCREngine(BaseOCREngine):
    def __init__(self, name: str, lines: List[OCRLine]):
        super().__init__(name=name)
        self._lines = lines

    def is_available(self) -> Tuple[bool, Optional[str]]:
        return True, "ok"

    def recognize(self, image_input: Union[str, Path, bytes, Any]) -> OCRResult:
        return OCRResult(
            engine_name=self.name,
            actual_engine_used=self.name,
            lines=list(self._lines),
            raw_text="\n".join(l.text for l in self._lines),
        )


class _StubSeqExtractor(BaseExtractor):
    def __init__(self, outputs: List[ReceiptData]):
        super().__init__(name="stub_extractor")
        self._outputs = outputs
        self._idx = 0

    def extract(self, ocr_result: OCRResult) -> Tuple[ReceiptData, Dict[str, bool]]:
        out = self._outputs[min(self._idx, len(self._outputs) - 1)].model_copy(deep=True)
        self._idx += 1
        return out, {"total_cost": True}


def test_fastapi_extract_baseline_mode_backward_compatible(monkeypatch):
    """POST /api/extract với mode='baseline' giữ nguyên cấu trúc JSON cũ, chặn dummy engine trên production."""
    from fastapi import HTTPException
    from receipt_extraction.ocr.dummy_ocr import DummyOCREngine

    # 1. Production API cấm gọi ocr_engine='dummy'
    upload_dummy = UploadFile(file=io.BytesIO(_make_jpeg_bytes()), filename="test_receipt.jpg")
    with pytest.raises(HTTPException) as exc_info:
        api_server.extract_receipt(
            file=upload_dummy,
            ocr_engine="dummy",
            extractor_mode="regex_b1",
            mode="baseline",
        )
    assert exc_info.value.status_code == 400

    # 2. Chạy baseline với engine được inject trong test
    monkeypatch.setattr(api_server, "get_ocr_engine", lambda *a, **kw: DummyOCREngine())
    upload = UploadFile(file=io.BytesIO(_make_jpeg_bytes()), filename="test_receipt.jpg")
    body = api_server.extract_receipt(
        file=upload,
        ocr_engine="tesseract",
        extractor_mode="regex_b1",
        enable_lss_retry=True,
        use_layout=False,
        mode="baseline",
        enable_preprocessing=False,
        include_trace_images=False,
    )
    assert body["success"] is True
    assert "receipt_data" in body
    assert "validation_issues" in body
    assert "metadata" in body
    assert "agentic_trace" not in body
    assert body["fallback_used"] is False


def test_fastapi_extract_agentic_vlm_with_and_without_trace_images(monkeypatch):
    """POST /api/extract với mode='agentic_vlm' trả actual_engine_used + agentic_trace đúng cờ include_trace_images."""
    mismatch = ReceiptData(
        seller_name="WINMART",
        items=[ReceiptItem(item_name="Sua tuoi", quantity=2.0, unit_price=25000, total_price=50000)],
        subtotal=50000,
        total_cost=500000,
    )
    fixed = ReceiptData(
        seller_name="WINMART",
        items=[ReceiptItem(item_name="Sua tuoi", quantity=2.0, unit_price=25000, total_price=50000)],
        subtotal=50000,
        total_cost=50000,
    )
    ocr_lines = [
        OCRLine(text="WINMART", confidence=0.98, bounding_box=OCRBoundingBox(30, 50, 220, 95)),
        OCRLine(text="TONG CONG: 500.000", confidence=0.90, bounding_box=OCRBoundingBox(30, 470, 350, 520)),
    ]

    def fake_builder(ocr_engine, extractor, mode, enable_preprocessing, include_trace_images, allow_fallback=False):
        return AgenticSelfCorrectingPipeline(
            ocr_engine=_StubOCREngine("small_vlm:glm-ocr", ocr_lines),
            extractor=_StubSeqExtractor([mismatch, fixed]),
            loop_config=AgenticLoopConfig(
                mode=mode,
                enable_wild_preprocessing=enable_preprocessing,
                max_retries=2,
                include_trace_images=include_trace_images,
            ),
        )

    monkeypatch.setattr(api_server, "_build_agentic_pipeline_for_api", fake_builder)

    # 1. include_trace_images=False (mặc định nhẹ)
    u1 = UploadFile(file=io.BytesIO(_make_jpeg_bytes()), filename="hd1.jpg")
    b1 = api_server.extract_receipt(
        file=u1,
        ocr_engine="glm_ocr",
        extractor_mode="hybrid",
        mode="agentic_vlm",
        enable_preprocessing=False,
        include_trace_images=False,
    )
    assert b1["success"] is True
    assert b1["actual_engine_used"] == "small_vlm:glm-ocr"
    assert b1["receipt_data"]["total_cost"] == 50000
    assert b1["is_valid"] is True
    assert isinstance(b1["agentic_trace"], list) and len(b1["agentic_trace"]) >= 1
    assert "crop_base64" not in b1["agentic_trace"][0]

    # 2. include_trace_images=True (đính kèm ảnh crop base64 cho Web Demo / HITL)
    u2 = UploadFile(file=io.BytesIO(_make_jpeg_bytes()), filename="hd2.jpg")
    b2 = api_server.extract_receipt(
        file=u2,
        ocr_engine="glm_ocr",
        extractor_mode="hybrid",
        mode="agentic_vlm",
        enable_preprocessing=True,
        include_trace_images=True,
    )
    assert str(b2["agentic_trace"][0].get("crop_base64", "")).startswith("data:image/jpeg;base64,")


def test_ablation_metrics_calculation_exact():
    """Kiểm chứng logic tính Field F1, Exact Match TOTAL_COST, Math Error Reduction và HITL Rate."""
    baseline_recs = [
        {
            "prediction": {"seller_name": "WINMART", "seller_address": "123 Le Loi", "timestamp": "01/12/2026", "total_cost": 500000},
            "ground_truth": {"seller_name": "WINMART", "seller_address": "123 Le Loi", "timestamp": "01/12/2026", "total_cost": 50000},
            "has_math_error": True,
            "needs_human_review": True,
            "latency_s": 1.0,
            "retry_count": 0,
            "rolled_back_count": 0,
        },
        {
            "prediction": {"seller_name": "CIRCLE K", "seller_address": "45 Hai Ba Trung", "timestamp": "02/12/2026", "total_cost": 80000},
            "ground_truth": {"seller_name": "CIRCLE K", "seller_address": "45 Hai Ba Trung", "timestamp": "02/12/2026", "total_cost": 80000},
            "has_math_error": False,
            "needs_human_review": False,
            "latency_s": 2.0,
            "retry_count": 0,
            "rolled_back_count": 0,
        },
    ]
    m_base = run_ablation.compute_ablation_metrics(baseline_recs)
    assert m_base["exact_match_total_cost_pct"] == 50.0
    assert m_base["math_error_rate_pct"] == 50.0
    assert m_base["hitl_rate_pct"] == 50.0
    assert m_base["mean_latency_sec"] == 1.5
    # 7/8 trường khớp -> F1 = 87.5%
    assert m_base["field_f1_pct"] == 87.5

    improved_recs = [
        {**baseline_recs[0], "prediction": {**baseline_recs[0]["prediction"], "total_cost": 50000}, "has_math_error": False, "needs_human_review": False, "retry_count": 1},
        baseline_recs[1],
    ]
    m_imp = run_ablation.compute_ablation_metrics(improved_recs, baseline_math_error_rate=m_base["math_error_rate_pct"])
    assert m_imp["field_f1_pct"] == 100.0
    assert m_imp["exact_match_total_cost_pct"] == 100.0
    assert m_imp["math_error_rate_pct"] == 0.0
    assert m_imp["math_error_reduction_pct"] == 100.0
    assert m_imp["hitl_rate_pct"] == 0.0


def test_ablation_strictly_enforces_allow_fallback_false():
    """Ràng buộc 2: run_ablation.py cấm tuyệt đối allow_fallback=True và raise lỗi rõ ràng khi thiếu VLM."""
    with pytest.raises(ValueError, match="allow_vlm_fallback=False"):
        run_ablation.build_ablation_pipeline("wild_prep_vlm", allow_vlm_fallback=True)

    bad_vlm = SmallVLMOCREngine(model_name="glm-ocr", allow_fallback=True)
    with pytest.raises(ValueError, match="allow_fallback=False"):
        run_ablation.build_ablation_pipeline("agentic_vlm", vlm_ocr_engine=bad_vlm)

    # Khi allow_fallback=False và backend lỗi -> bắt buộc raise VLMBackendUnavailableError
    failing_vlm = SmallVLMOCREngine(
        model_name="glm-ocr",
        allow_fallback=False,
        custom_infer_fn=lambda _b, _p: (_ for _ in ()).throw(ConnectionError("VLM server down")),
    )
    pipe = run_ablation.build_ablation_pipeline("agentic_vlm", vlm_ocr_engine=failing_vlm)
    with pytest.raises(VLMBackendUnavailableError):
        pipe.run(_make_jpeg_bytes())


def test_ablation_end_to_end_exports_md_csv_and_jsonl(tmp_path: Path):
    """Kiểm chứng run_ablation_study xuất đủ bảng Markdown, CSV và log chi tiết .jsonl từng ảnh."""
    img_path = tmp_path / "receipt_01.jpg"
    img_path.write_bytes(_make_jpeg_bytes())
    samples = [
        {
            "image_id": "receipt_01",
            "image_path": img_path,
            "ground_truth": {"seller_name": "WINMART", "total_cost": 50000},
        }
    ]
    ocr_lines = [
        OCRLine(text="WINMART", confidence=0.98, bounding_box=OCRBoundingBox(30, 50, 220, 95)),
        OCRLine(text="TONG CONG: 500.000", confidence=0.90, bounding_box=OCRBoundingBox(30, 470, 350, 520)),
    ]
    mismatch = ReceiptData(seller_name="WINMART", subtotal=50000, total_cost=500000)
    fixed = ReceiptData(seller_name="WINMART", subtotal=50000, total_cost=50000)

    def mock_builder(cfg_name: str) -> AgenticSelfCorrectingPipeline:
        if cfg_name == "baseline":
            return AgenticSelfCorrectingPipeline(
                ocr_engine=_StubOCREngine("tesseract", ocr_lines),
                extractor=_StubSeqExtractor([mismatch]),
                loop_config=AgenticLoopConfig(mode="baseline"),
            )
        if cfg_name == "wild_prep_vlm":
            return AgenticSelfCorrectingPipeline(
                ocr_engine=_StubOCREngine("small_vlm:glm-ocr", ocr_lines),
                extractor=_StubSeqExtractor([mismatch]),
                loop_config=AgenticLoopConfig(mode="vlm", enable_wild_preprocessing=True),
            )
        return AgenticSelfCorrectingPipeline(
            ocr_engine=_StubOCREngine("small_vlm:glm-ocr", ocr_lines),
            extractor=_StubSeqExtractor([mismatch, fixed]),
            loop_config=AgenticLoopConfig(mode="agentic_vlm", enable_wild_preprocessing=True, max_retries=2),
        )

    out_dir = tmp_path / "out_ablation"
    summary = run_ablation.run_ablation_study(
        samples=samples,
        output_dir=out_dir,
        vlm_model="glm-ocr",
        pipeline_builder=mock_builder,
    )

    assert summary["baseline"]["exact_match_total_cost_pct"] == 0.0
    assert summary["agentic_vlm"]["exact_match_total_cost_pct"] == 100.0
    assert summary["agentic_vlm"]["math_error_reduction_pct"] == 100.0

    assert (out_dir / "ablation_summary.md").is_file()
    assert (out_dir / "ablation_summary.csv").is_file()
    for cfg_name in ("baseline", "wild_prep_vlm", "agentic_vlm"):
        jsonl_file = out_dir / f"ablation_details_{cfg_name}.jsonl"
        assert jsonl_file.is_file()
        row = json.loads(jsonl_file.read_text(encoding="utf-8").strip())
        assert row["image_id"] == "receipt_01"
        assert "actual_engine_used" in row
        assert "retry_count" in row
        assert "rolled_back" in row
        assert "needs_human_review" in row
        assert "latency_s" in row

    with (out_dir / "ablation_summary.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3


def test_web_studio_ui_exposes_agentic_vlm_controls():
    """Kiểm chứng giao diện Web Studio (GET /) đã có đủ điều khiển Pipeline Mode, Wild Prep và Agentic Zoom Trace."""
    resp = api_server.serve_index_html()
    assert resp.status_code == 200
    html = resp.body.decode("utf-8")
    for elem_id in (
        "select-pipeline-mode",
        "toggle-wild-prep",
        "toggle-trace-images",
        "agentic-trace-card",
        "agentic-trace-container",
        "badge-actual-engine",
    ):
        assert elem_id in html, f"Thiếu phần tử UI '{elem_id}' trong index.html"


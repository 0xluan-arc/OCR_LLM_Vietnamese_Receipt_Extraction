"""Unit tests cho Bước 3.3: detect_validation_anomalies + AgenticSelfCorrectingPipeline (5 kịch bản bắt buộc)."""

from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pytest

from receipt_extraction.extraction.base import BaseExtractor
from receipt_extraction.ocr.base import BaseOCREngine, OCRBoundingBox, OCRLine, OCRResult
from receipt_extraction.pipeline.agentic_loop import (
    AgenticLoopConfig,
    AgenticSelfCorrectingPipeline,
    score_extraction_state,
)
from receipt_extraction.schemas.receipt import ReceiptData, ReceiptItem
from receipt_extraction.validation.receipt_validator import detect_validation_anomalies


def _make_test_image(width: int = 500, height: int = 700) -> np.ndarray:
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.putText(img, "SIEU THI CIRCLE K", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.putText(img, "Ca phe sua  2 x 25.000  50.000", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    cv2.putText(img, "TONG CONG:              50.000", (40, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
    return img


class _MockUnloadableVLMEngine(BaseOCREngine):
    """Giả lập SmallVLMOCREngine có theo dõi thứ tự gọi `recognize` và `unload` (kiểm chứng quản lý 6GB VRAM)."""

    def __init__(self, global_result: OCRResult, zoom_texts: Optional[List[str]] = None):
        super().__init__(name="small_vlm:mock-0.9b")
        self.global_result = global_result
        self.zoom_texts = list(zoom_texts or ["TONG CONG: 50.000"])
        self.call_log: List[str] = []
        self.zoom_call_count = 0

    def is_available(self) -> Tuple[bool, Optional[str]]:
        return True, "ok"

    def recognize(self, image_input: Union[str, bytes, np.ndarray, Any]) -> OCRResult:
        if "global_ocr" not in self.call_log:
            self.call_log.append("global_ocr")
            return self.global_result
        idx = min(self.zoom_call_count, len(self.zoom_texts) - 1)
        txt = self.zoom_texts[idx]
        self.zoom_call_count += 1
        self.call_log.append(f"zoom_ocr_{self.zoom_call_count}")
        return OCRResult(
            engine_name=self.name,
            actual_engine_used=self.name,
            lines=[OCRLine(text=txt, confidence=0.98, bounding_box=OCRBoundingBox(0, 0, 100, 30))],
            raw_text=txt,
            markdown_text=txt,
        )

    def unload(self) -> Dict[str, Any]:
        self.call_log.append("unload")
        return {"unloaded": True}


class _SequenceExtractor(BaseExtractor):
    """Giả lập Extractor trả về chuỗi `ReceiptData` theo từng lượt gọi và ghi log để kiểm chứng thứ tự unload VRAM."""

    def __init__(self, responses: List[ReceiptData], shared_log: Optional[List[str]] = None):
        super().__init__(name="mock_extractor")
        self.responses = list(responses)
        self.shared_log = shared_log
        self.calls = 0

    def extract(self, ocr_result: OCRResult) -> Tuple[ReceiptData, Dict[str, bool]]:
        if self.shared_log is not None:
            self.shared_log.append(f"llm_extract_{self.calls + 1}")
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx].model_copy(deep=True), {"total_cost": True}


def _valid_receipt() -> ReceiptData:
    return ReceiptData(
        seller_name="SIEU THI CIRCLE K",
        timestamp="03/12/2026 10:15",
        items=[ReceiptItem(item_name="Ca phe sua", quantity=2.0, unit_price=25000, total_price=50000)],
        subtotal=50000,
        discount=0,
        vat_amount=0,
        total_cost=50000,
    )


def _mismatch_receipt() -> ReceiptData:
    """Hóa đơn bị OCR đọc nhầm tổng tiền 50.000 -> 500.000 (lệch toán học)."""
    return ReceiptData(
        seller_name="SIEU THI CIRCLE K",
        timestamp="03/12/2026 10:15",
        items=[ReceiptItem(item_name="Ca phe sua", quantity=2.0, unit_price=25000, total_price=50000)],
        subtotal=50000,
        discount=0,
        vat_amount=0,
        total_cost=500000,
    )


def _worse_receipt() -> ReceiptData:
    """Trạng thái tệ hơn nữa: mất luôn total_cost + mất seller_name (dùng test Best-State Rollback)."""
    return ReceiptData(
        seller_name=None,
        timestamp="03/12/2026 10:15",
        items=[ReceiptItem(item_name="Ca phe sua", quantity=2.0, unit_price=25000, total_price=999999)],
        subtotal=50000,
        total_cost=None,
    )


def _make_global_ocr(total_text: str = "TONG CONG: 500.000", with_bbox: bool = True) -> OCRResult:
    lines = [
        OCRLine(text="SIEU THI CIRCLE K", confidence=0.97, bounding_box=OCRBoundingBox(40, 50, 350, 95) if with_bbox else None),
        OCRLine(text="Ca phe sua 2 x 25.000 50.000", confidence=0.95, bounding_box=OCRBoundingBox(40, 230, 440, 275) if with_bbox else None),
        OCRLine(text=total_text, confidence=0.92, bounding_box=OCRBoundingBox(40, 530, 440, 575) if with_bbox else None),
    ]
    return OCRResult(
        engine_name="small_vlm:mock-0.9b",
        actual_engine_used="small_vlm:mock-0.9b",
        lines=lines,
        raw_text="\n".join(l.text for l in lines),
    )


def test_scenario_1_baseline_mode_runs_legacy_no_zoom_no_trace():
    """Kịch bản 1: mode='baseline' chạy đúng luồng cũ, KHÔNG kích hoạt Zoom, KHÔNG sinh agentic_trace."""
    img = _make_test_image()
    ocr_eng = _MockUnloadableVLMEngine(_make_global_ocr("TONG CONG: 500.000"))
    ext = _SequenceExtractor([_mismatch_receipt()], shared_log=ocr_eng.call_log)

    pipe = AgenticSelfCorrectingPipeline(
        ocr_engine=ocr_eng,
        extractor=ext,
        loop_config=AgenticLoopConfig(mode="baseline", max_retries=2),
    )
    out = pipe.run(img, mode="baseline")

    assert out.agentic_trace is None
    assert ocr_eng.zoom_call_count == 0
    assert out.result.metadata.retry_count == 0
    assert out.result.metadata.adaptation_mode == "baseline"
    assert out.result.is_valid is False


def test_scenario_2_agentic_vlm_valid_pass_1_stops_immediately():
    """Kịch bản 2: mode='agentic_vlm' khi Lượt 1 hợp lệ -> dừng ngay (0 retry, không zoom)."""
    img = _make_test_image()
    ocr_eng = _MockUnloadableVLMEngine(_make_global_ocr("TONG CONG: 50.000"))
    ext = _SequenceExtractor([_valid_receipt()], shared_log=ocr_eng.call_log)

    pipe = AgenticSelfCorrectingPipeline(
        ocr_engine=ocr_eng,
        extractor=ext,
        loop_config=AgenticLoopConfig(mode="agentic_vlm", max_retries=2),
    )
    out = pipe.run(img)

    assert out.result.is_valid is True
    assert out.result.metadata.needs_human_review is False
    assert out.result.metadata.retry_count == 0
    assert ocr_eng.zoom_call_count == 0
    assert out.agentic_trace == []
    # Kiểm chứng nhả VRAM sau Global OCR trước khi gọi LLM
    assert ocr_eng.call_log == ["global_ocr", "unload", "llm_extract_1"]


def test_scenario_3_agentic_zoom_fixes_total_mismatch_and_unloads_vram():
    """Kịch bản 3: Lượt 1 lệch tổng tiền -> Zoom cắt đúng vùng -> Lượt 2 sửa đúng -> needs_human_review=False."""
    img = _make_test_image()
    ocr_eng = _MockUnloadableVLMEngine(
        _make_global_ocr("TONG CONG: 500.000"),
        zoom_texts=["TONG CONG: 50.000"],
    )
    ext = _SequenceExtractor([_mismatch_receipt(), _valid_receipt()], shared_log=ocr_eng.call_log)

    pipe = AgenticSelfCorrectingPipeline(
        ocr_engine=ocr_eng,
        extractor=ext,
        loop_config=AgenticLoopConfig(
            mode="agentic_vlm",
            max_retries=2,
            include_trace_images=False,
        ),
    )
    out = pipe.run(img)

    assert out.result.is_valid is True
    assert out.result.data.total_cost == 50000
    assert out.result.metadata.needs_human_review is False
    assert out.result.metadata.retry_count == 1
    assert ocr_eng.zoom_call_count >= 1
    assert out.agentic_trace is not None and len(out.agentic_trace) >= 1
    assert out.agentic_trace[0]["accepted"] is True
    assert out.agentic_trace[0]["rolled_back"] is False

    # Kiểm chứng thứ tự quản lý 6GB VRAM: unload sau global_ocr TRƯỚC llm_extract_1, và unload sau zoom_ocr TRƯỚC llm_extract_2
    assert ocr_eng.call_log.index("unload") < ocr_eng.call_log.index("llm_extract_1")
    last_zoom_idx = max(i for i, x in enumerate(ocr_eng.call_log) if x.startswith("zoom_ocr_"))
    llm2_idx = ocr_eng.call_log.index("llm_extract_2")
    assert "unload" in ocr_eng.call_log[last_zoom_idx:llm2_idx]


def test_scenario_4_max_retries_hitl_and_best_state_rollback():
    """Kịch bản 4: Sau max_retries vẫn lệch & lượt sửa làm tệ hơn -> Best-State Rollback + HITL."""
    img = _make_test_image()
    ocr_eng = _MockUnloadableVLMEngine(
        _make_global_ocr("TONG CONG: 500.000"),
        zoom_texts=["???", "???"],
    )
    # Lượt 1 lệch tổng (nhưng vẫn có seller_name + total_cost), Lượt 2 & 3 sửa tệ hơn (mất total_cost + mất seller)
    ext = _SequenceExtractor(
        [_mismatch_receipt(), _worse_receipt(), _worse_receipt()],
        shared_log=ocr_eng.call_log,
    )

    pipe = AgenticSelfCorrectingPipeline(
        ocr_engine=ocr_eng,
        extractor=ext,
        loop_config=AgenticLoopConfig(mode="agentic_vlm", max_retries=2),
    )
    out = pipe.run(img)

    assert out.result.is_valid is False
    assert out.result.metadata.needs_human_review is True
    assert out.result.metadata.retry_count == 2
    assert out.best_state_rollbacks == 2
    # Phải rollback giữ lại trạng thái tốt nhất (Lượt 1 có seller_name & total_cost=500000), KHÔNG nhận _worse_receipt!
    assert out.result.data.seller_name == "SIEU THI CIRCLE K"
    assert out.result.data.total_cost == 500000
    assert all(step["rolled_back"] is True for step in (out.agentic_trace or []))


def test_scenario_5_trace_images_flag_and_fallback_bottom_30_percent_region():
    """Kịch bản 5: include_trace_images=False (nhẹ, không base64) vs True (có base64) + fallback 30% đáy khi thiếu bbox."""
    img = _make_test_image(width=500, height=700)
    # OCR không có bbox nào và thiếu total_cost -> bắt buộc fallback về vùng 30% phía dưới (y: 490..700)
    no_bbox_ocr = _make_global_ocr("Cam on quy khach", with_bbox=False)
    missing_total_data = ReceiptData(
        seller_name="SIEU THI CIRCLE K",
        items=[],
        subtotal=None,
        total_cost=None,
    )

    # Kiểm chứng trực tiếp detect_validation_anomalies fallback vùng 35% đáy (0.65 * 700 = 455)
    _, _, anoms = detect_validation_anomalies(missing_total_data, no_bbox_ocr, image_size=(500, 700))
    total_anoms = [a for a in anoms if a.code == "MISSING_TOTAL_COST"]
    assert len(total_anoms) == 1
    assert total_anoms[0].used_fallback_region is True
    assert total_anoms[0].suspect_bboxes == [(0, 455, 500, 700)]

    # 5a. include_trace_images=False -> KHÔNG có khóa crop_base64 (dùng OCR đọc lệch tổng 999.999 không có bbox để kích hoạt Zoom 35% đáy)
    no_bbox_mismatch_ocr = _make_global_ocr("Cam on quy khach 999.999", with_bbox=False)
    mismatch_total_data = ReceiptData(
        seller_name="SIEU THI CIRCLE K",
        items=[ReceiptItem(item_name="Ca phe sua", quantity=2.0, unit_price=25000, total_price=50000)],
        subtotal=50000,
        total_cost=999999,
    )
    ocr_eng_a = _MockUnloadableVLMEngine(no_bbox_mismatch_ocr, zoom_texts=["TONG CONG: 50.000"])
    ext_a = _SequenceExtractor([mismatch_total_data, _valid_receipt()])
    pipe_a = AgenticSelfCorrectingPipeline(
        ocr_engine=ocr_eng_a,
        extractor=ext_a,
        loop_config=AgenticLoopConfig(mode="agentic_vlm", max_retries=1, include_trace_images=False),
    )
    out_a = pipe_a.run(img)
    assert out_a.agentic_trace and len(out_a.agentic_trace) >= 1
    assert "crop_base64" not in out_a.agentic_trace[0]
    assert out_a.agentic_trace[0]["used_fallback_region"] is True

    # 5b. include_trace_images=True -> CÓ khóa crop_base64 hợp lệ
    ocr_eng_b = _MockUnloadableVLMEngine(no_bbox_mismatch_ocr, zoom_texts=["TONG CONG: 50.000"])
    ext_b = _SequenceExtractor([mismatch_total_data, _valid_receipt()])
    pipe_b = AgenticSelfCorrectingPipeline(
        ocr_engine=ocr_eng_b,
        extractor=ext_b,
        loop_config=AgenticLoopConfig(mode="agentic_vlm", max_retries=1, include_trace_images=True),
    )
    out_b = pipe_b.run(img)
    assert out_b.agentic_trace and len(out_b.agentic_trace) >= 1
    assert str(out_b.agentic_trace[0].get("crop_base64", "")).startswith("data:image/jpeg;base64,")

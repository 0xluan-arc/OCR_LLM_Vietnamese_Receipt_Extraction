"""Vòng lặp Validator-Guided Agentic Zoom (Agentic Self-Correcting Document AI - Bước 3.3).

Thiết kế theo Strategy Pattern đảm bảo tương thích ngược 100%:
- `mode="baseline"`: Chạy đúng luồng cũ (Classic OCR -> Extractor -> Validator), 0 Zoom, `agentic_trace=None`.
- `mode="vlm"`: Wild Preprocessing (tùy chọn) -> Small VLM OCR -> unload VRAM -> Extractor -> Validator.
- `mode="agentic_vlm"`:
    1. Lượt 1 (Global Pass): Wild Preprocessing (tùy chọn) -> OCR/Small VLM -> `unload()` VRAM ->
       LLM/Hybrid Extract -> `detect_validation_anomalies()`.
    2. Lượt 2..max_retries (Active Agentic Zoom):
       - Chọn vùng dị thường có `suspect_bboxes` (hoặc vùng fallback 30% đáy cho `TOTAL_COST`).
       - Ánh xạ ngược qua `CoordinateMapper` -> Crop từ ảnh gốc độ phân giải cao (+padding 12%, upscale 2x, sharpen).
       - Chạy OCR/VLM đọc lại **duy nhất vùng crop** -> gọi `unload()` VRAM trước khi chuyển sang LLM Self-Correction.
       - Hợp nhất thông tin đọc lại + thông báo lỗi toán học từ Validator để LLM tự sửa JSON.
       - **Best-State Rollback**: Chấm điểm mức độ lỗi (`score_extraction_state`). Chỉ chấp nhận trạng thái mới nếu
         số lỗi/điểm phạt GIẢM rõ rệt; nếu sửa làm tệ hơn thì rollback về trạng thái tốt nhất trước đó!
    3. HITL Fallback: Nếu sau `max_retries` vẫn còn lỗi actionable -> giữ trạng thái tốt nhất + gắn cờ
       `needs_human_review=True` + xuất `agentic_trace` nhẹ (chỉ đính kèm base64 crop khi `include_trace_images=True`).
"""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from receipt_extraction.config import config
from receipt_extraction.extraction.base import BaseExtractor
from receipt_extraction.extraction.hybrid_extractor import HybridNestedExtractor
from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
from receipt_extraction.ocr.base import BaseOCREngine, OCRLine, OCRResult
from receipt_extraction.ocr.factory import get_ocr_engine
from receipt_extraction.preprocess.preprocessor import (
    PreprocessOptions,
    _decode_image_with_exif,
    preprocess_receipt_image,
)
from receipt_extraction.preprocess.wild_enhancer import (
    CoordinateMapper,
    WildPreprocessOptions,
    WildReceiptEnhancer,
)
from receipt_extraction.schemas.receipt import (
    ExtractionMetadata,
    ExtractionResult,
    ReceiptData,
    ValidationIssue,
    ValidationSeverity,
)
from receipt_extraction.validation.receipt_validator import (
    ValidationAnomaly,
    detect_validation_anomalies,
    sanitize_and_ground_receipt_data,
    validate_receipt_data,
)


_MATH_ERROR_CODES = {
    "ITEM_MATH_MISMATCH",
    "ITEMS_SUM_SUBTOTAL_MISMATCH",
    "ITEMS_SUM_TOTAL_MISMATCH",
    "ARITHMETIC_MISMATCH_TOTAL",
}


def score_extraction_state(issues: List[ValidationIssue], data: ReceiptData) -> float:
    """Chấm điểm phạt (càng THẤP càng TỐT) cho một trạng thái trích xuất để điều khiển Best-State Rollback.

    Trọng số:
    - Lỗi `ERROR` (thiếu/sai `total_cost`): +10.0
    - Cảnh báo toán học (`ARITHMETIC_MISMATCH_TOTAL`, `ITEM_MATH_MISMATCH`, ...): +5.0
    - Cảnh báo `WARNING` khác: +2.0
    - Thông tin `INFO`: +0.5
    - Tie-breaker: trừ 0.02 cho mỗi trường có giá trị hợp lệ để ưu tiên kết quả đầy đủ hơn khi cùng mức lỗi.
    """
    penalty = 0.0
    for iss in issues:
        if iss.severity == ValidationSeverity.ERROR:
            penalty += 10.0
        elif iss.code in _MATH_ERROR_CODES:
            penalty += 5.0
        elif iss.severity == ValidationSeverity.WARNING:
            penalty += 2.0
        else:
            penalty += 0.5

    filled = sum(
        1
        for f in (
            "seller_name",
            "seller_address",
            "seller_phone",
            "tax_id",
            "invoice_number",
            "timestamp",
            "subtotal",
            "discount",
            "vat_amount",
            "total_cost",
            "payment_method",
        )
        if getattr(data, f, None) is not None
    )
    if data.items:
        filled += 1
    return round(penalty - 0.02 * filled, 4)


@dataclass
class AgenticLoopConfig:
    """Cấu hình cho vòng lặp Agentic Self-Correcting Document AI (khóa tốc độ <= 90s, trần cứng 105s)."""
    mode: str = "baseline"  # "baseline" | "vlm" | "agentic_vlm"
    enable_wild_preprocessing: bool = False
    max_retries: int = 1
    zoom_cutoff_sec: float = 60.0
    hard_timeout_sec: float = 105.0
    confidence_threshold: float = 0.65
    crop_padding_ratio: float = 0.20
    crop_upscale_factor: float = 2.0
    include_trace_images: bool = False
    unload_vlm_between_phases: bool = True


@dataclass
class PipelineRunOutput:
    """Gói đầu ra thống nhất cho cả 3 mode (luôn chứa `ExtractionResult` chuẩn)."""
    result: ExtractionResult
    ocr_result: OCRResult
    processed_image: Optional[np.ndarray] = None
    original_image: Optional[np.ndarray] = None
    mapper: Optional[CoordinateMapper] = None
    agentic_trace: Optional[List[Dict[str, Any]]] = None
    anomalies: List[ValidationAnomaly] = field(default_factory=list)
    vram_unload_events: List[str] = field(default_factory=list)
    best_state_rollbacks: int = 0
    preprocess_transforms: List[str] = field(default_factory=list)
    preprocess_time_sec: float = 0.0


def _encode_image_to_jpeg_bytes(img: np.ndarray) -> bytes:
    if CV2_AVAILABLE:
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            return buf.tobytes()
    raise RuntimeError("Không thể mã hóa ảnh sang JPEG bytes.")


def _encode_image_to_base64_uri(img: np.ndarray) -> Optional[str]:
    try:
        jpg = _encode_image_to_jpeg_bytes(img)
        return f"data:image/jpeg;base64,{base64.b64encode(jpg).decode('utf-8')}"
    except Exception:
        return None


def _is_hallucinated_zoom_text(zoom_text: str) -> bool:
    """Chặn VLM tự bịa hóa đơn mẫu trên vùng crop mờ/trống (vd: 'Sản phẩm A: 100.000', '0987654321')."""
    txt = (zoom_text or "").strip()
    if not txt:
        return True
    low = txt.lower()
    synthetic_markers = (
        "sản phẩm a",
        "san pham a",
        "sản phẩm b",
        "san pham b",
        "sản phẩm c",
        "san pham c",
        "0987654321",
        "0123456789",
        "123456789",
        "tên cửa hàng",
        "ví dụ:",
    )
    if any(m in low for m in synthetic_markers):
        return True
    # Một vùng crop 1 dòng không thể dài quá 350 ký tự trừ khi VLM bị lặp chữ / tự bịa cả tờ hóa đơn
    if len(txt) > 350:
        return True
    return False


def _build_zoom_merged_ocr_result(
    base_ocr: OCRResult,
    zoom_entries: List[Tuple[ValidationAnomaly, str]],
    prev_issues: List[ValidationIssue],
) -> OCRResult:
    """Hợp nhất kết quả OCR ban đầu với kết quả đọc lại từ vùng Zoom + thông báo lỗi toán học."""
    extra_lines: List[OCRLine] = []
    notes: List[str] = ["\n--- [AGENTIC ZOOM RE-OCR & VALIDATOR FEEDBACK] ---"]

    for iss in prev_issues:
        if iss.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING):
            notes.append(f"[LỖI CẦN SỬA - {iss.code}]: {iss.message}")

    for anomaly, zoom_text in zoom_entries:
        clean_z = (zoom_text or "").strip()
        if clean_z and not _is_hallucinated_zoom_text(clean_z):
            notes.append(f"[ĐỌC LẠI VÙNG ZOOM ({anomaly.field_name or anomaly.code})]: {clean_z}")
            for zln in clean_z.splitlines():
                if zln.strip():
                    extra_lines.append(OCRLine(text=zln.strip(), confidence=0.95, bounding_box=None))

    merged_raw = (base_ocr.raw_text or "").rstrip() + "\n" + "\n".join(notes)
    merged_md = (base_ocr.markdown_text or base_ocr.raw_text or "").rstrip() + "\n" + "\n".join(notes)

    return OCRResult(
        engine_name=base_ocr.engine_name,
        actual_engine_used=base_ocr.actual_engine_used,
        lines=list(base_ocr.lines) + extra_lines,
        raw_text=merged_raw,
        markdown_text=merged_md,
        processing_time_sec=base_ocr.processing_time_sec,
    )


class AgenticSelfCorrectingPipeline:
    """Bộ điều phối Strategy Pattern hỗ trợ tương thích ngược 100% (`baseline | vlm | agentic_vlm`)."""

    def __init__(
        self,
        ocr_engine: Optional[BaseOCREngine] = None,
        extractor: Optional[BaseExtractor] = None,
        zoom_ocr_engine: Optional[BaseOCREngine] = None,
        self_correction_fn: Optional[
            Callable[[ReceiptData, OCRResult, List[ValidationIssue], List[Tuple[ValidationAnomaly, str]]], Tuple[ReceiptData, Dict[str, bool]]]
        ] = None,
        loop_config: Optional[AgenticLoopConfig] = None,
    ):
        self.ocr_engine = ocr_engine
        self.extractor = extractor
        self.zoom_ocr_engine = zoom_ocr_engine
        self.self_correction_fn = self_correction_fn
        self.loop_config = loop_config or AgenticLoopConfig(
            mode=config.agentic.pipeline_mode,
            enable_wild_preprocessing=config.agentic.enable_wild_preprocessing,
            max_retries=config.agentic.agentic_max_retries,
            confidence_threshold=config.agentic.agentic_confidence_threshold,
            include_trace_images=config.agentic.include_trace_images,
        )

    def _maybe_unload_vram(
        self,
        engine: Optional[BaseOCREngine],
        phase_tag: str,
        unload_events: List[str],
    ) -> None:
        if not self.loop_config.unload_vlm_between_phases or engine is None:
            return
        unload_fn = getattr(engine, "unload", None)
        if callable(unload_fn):
            unload_fn()
            unload_events.append(phase_tag)

    def _decode_original(self, image_input: Union[str, Path, bytes, np.ndarray]) -> np.ndarray:
        if isinstance(image_input, np.ndarray):
            return image_input.copy()
        decoded = _decode_image_with_exif(image_input)
        if decoded is None:
            raise ValueError("Không thể giải mã ảnh đầu vào trong AgenticSelfCorrectingPipeline.")
        return decoded

    def run(
        self,
        image_input: Union[str, Path, bytes, np.ndarray],
        mode: Optional[str] = None,
        enable_wild_preprocessing: Optional[bool] = None,
        include_trace_images: Optional[bool] = None,
    ) -> PipelineRunOutput:
        t0 = time.time()
        run_mode = (mode or self.loop_config.mode or "baseline").lower().strip()
        use_wild = (
            self.loop_config.enable_wild_preprocessing
            if enable_wild_preprocessing is None
            else bool(enable_wild_preprocessing)
        )
        inc_imgs = (
            self.loop_config.include_trace_images
            if include_trace_images is None
            else bool(include_trace_images)
        )

        # Khởi tạo engine mặc định nếu caller chưa inject
        ocr_eng = self.ocr_engine
        if ocr_eng is None:
            if run_mode in ("vlm", "agentic_vlm"):
                ocr_eng = get_ocr_engine("small_vlm")
            else:
                ocr_eng = get_ocr_engine(config.ocr.engine, fallback_to_tesseract=True)

        zoom_eng = self.zoom_ocr_engine or ocr_eng
        ext = self.extractor or HybridNestedExtractor()

        unload_events: List[str] = []
        prep_transforms: List[str] = []

        # ==================================================================
        # BƯỚC 1: TIỀN XỬ LÝ ẢNH (Tương thích ngược: baseline không bắt buộc wild)
        # ==================================================================
        t_prep_0 = time.perf_counter()
        orig_img = self._decode_original(image_input)
        orig_h, orig_w = orig_img.shape[:2]

        if use_wild:
            enhancer = WildReceiptEnhancer(WildPreprocessOptions(enable_wild_preprocessing=True))
            enh_res = enhancer.enhance(orig_img)
            proc_img = enh_res.image
            orig_img = enh_res.original_image
            mapper = enh_res.mapper
            prep_transforms = list(enh_res.applied_transforms)
        else:
            mapper = CoordinateMapper(orig_width=orig_w, orig_height=orig_h)
            if run_mode == "baseline" and isinstance(image_input, (bytes, str, Path)):
                # Giữ hành vi tiền xử lý nhẹ của baseline cũ
                try:
                    p_img, p_meta, _ = preprocess_receipt_image(
                        image_input,
                        PreprocessOptions(
                            crop_receipt=False,
                            remove_shadows=False,
                            illumination_compensation=False,
                            deskew=True,
                            enhance_contrast=True,
                            clahe_clip_limit=2.0,
                        ),
                    )
                    proc_img = p_img if p_img is not None else orig_img.copy()
                    prep_transforms = list((p_meta or {}).get("applied_transforms", []))
                except Exception as exc:
                    logger.warning("Tiền xử lý tiêu chuẩn gặp lỗi, sử dụng ảnh gốc: %s", exc)
                    proc_img = orig_img.copy()
            else:
                proc_img = orig_img.copy()

        proc_h, proc_w = proc_img.shape[:2]
        preprocess_time_sec = round(time.perf_counter() - t_prep_0, 4)
        if CV2_AVAILABLE and run_mode in ("vlm", "agentic_vlm"):
            from receipt_extraction.preprocess.wild_enhancer import prepare_global_vlm_image_bytes

            # Bản 2 gửi Global VLM (max_side=1024 hoặc 1280/w<=640 cho hóa đơn dài, quality=88); giữ nguyên orig_img độ phân giải cao cho Zoom
            ocr_input: Union[bytes, np.ndarray] = prepare_global_vlm_image_bytes(proc_img, quality=88)
        else:
            ocr_input = _encode_image_to_jpeg_bytes(proc_img) if CV2_AVAILABLE else proc_img

        # ==================================================================
        # BƯỚC 2: GLOBAL OCR PASS + NHẢ VRAM TRƯỚC KHI SANG LLM
        # ==================================================================
        ocr_res = ocr_eng.recognize(ocr_input)
        self._maybe_unload_vram(ocr_eng, "after_global_ocr", unload_events)

        # ==================================================================
        # BƯỚC 3: GLOBAL EXTRACTION PASS (Lượt 1)
        # ==================================================================
        best_data, best_evidence = ext.extract(ocr_res)
        best_data = sanitize_and_ground_receipt_data(best_data, raw_ocr_text=ocr_res.raw_text)

        # Nếu là mode="baseline" hoặc "vlm": Dừng sau Lượt 1 (KHÔNG chạy Agentic Zoom)
        if run_mode != "agentic_vlm":
            issues, is_valid = validate_receipt_data(best_data, raw_ocr_text=ocr_res.raw_text)
            actionable = [i for i in issues if i.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING)]
            is_valid = len(actionable) == 0
            meta = ExtractionMetadata(
                method=ext.name,
                ocr_engine=ocr_res.engine_name,
                actual_engine_used=ocr_res.actual_engine_used or ocr_res.engine_name,
                raw_ocr_text=ocr_res.raw_text,
                processing_time_sec=round(time.time() - t0, 4),
                ocr_character_count=len(ocr_res.raw_text),
                field_evidence=best_evidence,
                adaptation_mode=run_mode,
                retry_count=getattr(ext, "last_retry_count", 0),
                needs_human_review=not is_valid,
                input_tokens=getattr(ext, "last_input_tokens", 0),
                output_tokens=getattr(ext, "last_output_tokens", 0),
            )
            return PipelineRunOutput(
                result=ExtractionResult(
                    success=ocr_res.is_success,
                    data=best_data,
                    metadata=meta,
                    validation_issues=issues,
                    is_valid=is_valid,
                ),
                ocr_result=ocr_res,
                processed_image=proc_img,
                original_image=orig_img,
                mapper=mapper,
                agentic_trace=None,
                anomalies=[],
                vram_unload_events=unload_events,
                best_state_rollbacks=0,
                preprocess_transforms=prep_transforms,
                preprocess_time_sec=preprocess_time_sec,
            )

        # ==================================================================
        # BƯỚC 4: AGENTIC SELF-CORRECTING ZOOM LOOP (mode="agentic_vlm")
        # ==================================================================
        best_issues, best_valid, anomalies = detect_validation_anomalies(
            best_data,
            ocr_res,
            image_size=(proc_w, proc_h),
            confidence_threshold=self.loop_config.confidence_threshold,
        )
        best_score = score_extraction_state(best_issues, best_data)

        agentic_trace: List[Dict[str, Any]] = []
        retries_done = 0
        rollbacks = 0
        current_ocr = ocr_res

        from receipt_extraction.validation.receipt_validator import passes_three_accounting_invariants

        # Luật Tầng 4: Bỏ qua Zoom ngay (~30s) nếu đã có seller_name, total_cost >= 500 và đạt Bất biến 1 + (2 hoặc 3)
        skip_zoom_early = passes_three_accounting_invariants(best_data) and best_valid
        max_zoom_rounds = max(0, int(self.loop_config.max_retries))

        # Chỉ chạy Zoom khi lệch toán học/thiếu trường trọng yếu VÀ chưa vượt quá zoom_cutoff_sec (60s) & hard_timeout_sec (105s)
        while (
            not skip_zoom_early
            and (not best_valid or len(anomalies) > 0)
            and retries_done < max_zoom_rounds
        ):
            elapsed_now = time.time() - t0
            if elapsed_now >= float(self.loop_config.zoom_cutoff_sec) or elapsed_now >= float(self.loop_config.hard_timeout_sec):
                logger.warning(
                    "Bỏ qua vòng Zoom-Crop vì đã chạm ngân sách thời gian (elapsed=%.1fs, cutoff=%.1fs, hard_cap=%.1fs).",
                    elapsed_now,
                    self.loop_config.zoom_cutoff_sec,
                    self.loop_config.hard_timeout_sec,
                )
                break
            # Lọc các anomaly có suspect_bboxes; ưu tiên lỗi tài chính/mặt hàng trước, bỏ qua LOW_OCR_CONFIDENCE nếu đã có lỗi nghiệp vụ
            actionable_anomalies = [a for a in anomalies if a.suspect_bboxes]
            non_conf = [a for a in actionable_anomalies if a.code != "LOW_OCR_CONFIDENCE"]
            if non_conf:
                actionable_anomalies = non_conf
            if not actionable_anomalies:
                break

            retries_done += 1
            zoom_entries: List[Tuple[ValidationAnomaly, str]] = []
            step_records: List[Dict[str, Any]] = []

            # Cắt & Re-OCR tối đa 2 vùng nghi vấn quan trọng nhất trong mỗi lượt (giảm độ trễ và tránh nhiễu)
            for anom in actionable_anomalies[:2]:
                proc_bbox = anom.suspect_bboxes[0]
                crop_img, orig_bbox = mapper.crop_from_original(
                    orig_img,
                    proc_bbox,
                    padding_ratio=self.loop_config.crop_padding_ratio,
                    upscale_factor=self.loop_config.crop_upscale_factor,
                    sharpen=True,
                )
                crop_input: Union[bytes, np.ndarray] = (
                    _encode_image_to_jpeg_bytes(crop_img) if CV2_AVAILABLE else crop_img
                )
                try:
                    zoom_res = zoom_eng.recognize(crop_input, is_zoom_crop=True)
                except TypeError:
                    zoom_res = zoom_eng.recognize(crop_input)
                raw_zoom_text = (zoom_res.raw_text or zoom_res.markdown_text or "").strip()
                zoom_hallucinated = _is_hallucinated_zoom_text(raw_zoom_text)
                zoom_text = "" if zoom_hallucinated else raw_zoom_text
                zoom_entries.append((anom, zoom_text))

                rec: Dict[str, Any] = {
                    "retry_step": retries_done,
                    "anomaly_code": anom.code,
                    "field_name": anom.field_name,
                    "reason": anom.reason,
                    "processed_bbox": list(proc_bbox),
                    "original_bbox": list(orig_bbox),
                    "used_fallback_region": anom.used_fallback_region,
                    "zoom_ocr_text": "[ĐÃ CHẶN ẢO GIÁC VLM]" if zoom_hallucinated else zoom_text,
                    "score_before": best_score,
                }
                if inc_imgs:
                    rec["crop_base64"] = _encode_image_to_base64_uri(crop_img)
                step_records.append(rec)

            # Ràng buộc 3: Nhả VRAM sau lượt Zoom Re-OCR TRƯỚC KHI gọi LLM Self-Correction
            self._maybe_unload_vram(zoom_eng, f"after_zoom_ocr_retry_{retries_done}", unload_events)

            if (time.time() - t0) >= float(self.loop_config.hard_timeout_sec):
                logger.warning(
                    "Chạm trần cứng hard_timeout_sec=%.1fs sau Zoom Re-OCR; dừng ngay để đảm bảo <= 105s.",
                    self.loop_config.hard_timeout_sec,
                )
                for rec in step_records:
                    rec["score_after"] = best_score
                    rec["accepted"] = False
                    agentic_trace.append(rec)
                break

            merged_ocr = _build_zoom_merged_ocr_result(current_ocr, zoom_entries, best_issues)

            # Gọi LLM Self-Correction (hoặc extractor với ngữ cảnh đã hợp nhất vùng Zoom)
            if self.self_correction_fn is not None:
                cand_data, cand_evidence = self.self_correction_fn(
                    best_data, merged_ocr, best_issues, zoom_entries
                )
            else:
                cand_data, cand_evidence = ext.extract(merged_ocr)

            cand_data = sanitize_and_ground_receipt_data(cand_data, raw_ocr_text=merged_ocr.raw_text)
            cand_issues, cand_valid, cand_anomalies = detect_validation_anomalies(
                cand_data,
                merged_ocr,
                image_size=(proc_w, proc_h),
                confidence_threshold=self.loop_config.confidence_threshold,
            )
            cand_score = score_extraction_state(cand_issues, cand_data)

            # Ràng buộc 1 (Best-State Rollback nghiêm ngặt đa tiêu chí):
            # Chỉ chấp nhận khi SỐ LỖI THỰC SỰ GIẢM hoặc cải thiện rõ rệt (>= 0.5 điểm),
            # tránh chấp nhận trạng thái ảo giác chỉ hơn 0.02 điểm nhờ điền bừa subtotal/VAT!
            best_act_cnt = sum(1 for i in best_issues if i.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING))
            cand_act_cnt = sum(1 for i in cand_issues if i.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING))
            is_genuine_improvement = (
                (cand_act_cnt < best_act_cnt and cand_score < best_score)
                or (cand_act_cnt == best_act_cnt and cand_score <= best_score - 0.5)
            )
            if is_genuine_improvement:
                best_data = cand_data
                best_evidence = cand_evidence
                best_issues = cand_issues
                best_valid = cand_valid
                best_score = cand_score
                anomalies = cand_anomalies
                current_ocr = merged_ocr
                for rec in step_records:
                    rec["score_after"] = cand_score
                    rec["accepted"] = True
                    rec["rolled_back"] = False
            else:
                # Lượt tự sửa làm tệ hơn hoặc không cải thiện thực chất -> Rollback về trạng thái tốt nhất!
                rollbacks += 1
                for rec in step_records:
                    rec["score_after"] = cand_score
                    rec["accepted"] = False
                    rec["rolled_back"] = True

            agentic_trace.extend(step_records)

            if best_valid:
                break

        # Kiểm tra HITL Fallback cuối cùng
        actionable_final = [
            i for i in best_issues
            if i.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING)
        ]
        final_is_valid = len(actionable_final) == 0
        needs_human_review = not final_is_valid

        meta = ExtractionMetadata(
            method=f"{ext.name}+agentic_zoom",
            ocr_engine=ocr_res.engine_name,
            actual_engine_used=ocr_res.actual_engine_used or ocr_res.engine_name,
            raw_ocr_text=current_ocr.raw_text,
            processing_time_sec=round(time.time() - t0, 4),
            ocr_character_count=len(current_ocr.raw_text),
            field_evidence=best_evidence,
            adaptation_mode="agentic_vlm",
            retry_count=retries_done,
            needs_human_review=needs_human_review,
            input_tokens=getattr(ext, "last_input_tokens", 0),
            output_tokens=getattr(ext, "last_output_tokens", 0),
        )

        return PipelineRunOutput(
            result=ExtractionResult(
                success=ocr_res.is_success,
                data=best_data,
                metadata=meta,
                validation_issues=best_issues,
                is_valid=final_is_valid,
            ),
            ocr_result=current_ocr,
            processed_image=proc_img,
            original_image=orig_img,
            mapper=mapper,
            agentic_trace=agentic_trace,
            anomalies=anomalies,
            vram_unload_events=unload_events,
            best_state_rollbacks=rollbacks,
            preprocess_transforms=prep_transforms,
            preprocess_time_sec=preprocess_time_sec,
        )

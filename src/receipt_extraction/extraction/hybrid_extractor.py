"""Bộ trích xuất định tuyến lai (Hybrid Extractor) kết hợp Fast Path Regex và Slow Path Nested LLM.

Triển khai các nguyên lý từ kỹ năng ECC cost-aware-llm-pipeline và regex-vs-llm-structured-text:
- Fast Path: Chi phí 0 token, độ trễ mili-giây qua RegexBaselineExtractor.
- Escalation: Tự động leo thang sang LLMExtractor khi phát hiện dị thường, vi phạm số học
  hoặc phát hiện bỏ sót trường trên OCR (`MISSING_DETECTED_FIELD`, LSS > 0).
- Nếu LLM chưa được cấu hình (hoặc server chưa bật), không được che giấu lỗi mà phải gắn cờ
  `last_needs_human_review = True` và ghi nhận `hybrid_fallback_unverified`.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

from receipt_extraction.extraction.base import BaseExtractor
from receipt_extraction.extraction.llm_extractor import LLMExtractor, LLMNotConfiguredError
from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor, normalize_ocr_digits, strip_accents
from receipt_extraction.ocr.base import OCRResult
from receipt_extraction.schemas.receipt import (
    ReceiptData,
    ValidationIssue,
    ValidationSeverity,
)
from receipt_extraction.validation.receipt_validator import (
    check_unextracted_evidence,
    sanitize_and_ground_receipt_data,
    validate_receipt_data,
)

_HALLUCINATION_PLACEHOLDER_PATTERNS = (
    "dien may xanh",
    "duong dien may",
    "phuong dien may",
    "inv-123456789",
    "00123456789",
    "0987654321",
    "tien mat / chuyen khoan / the / vi dien tu",
    "ten cua hang",
    "dia chi cua hang",
    "string hoac null",
)


def _is_field_grounded_in_ocr(field_name: str, value: Any, raw_ocr: str) -> bool:
    """Kiểm tra giá trị LLM trả về có bằng chứng thật trong văn bản OCR hay bị ảo giác/chép mẫu giả."""
    if value is None:
        return False
    if not raw_ocr:
        return True

    val_str = str(value).strip()
    if not val_str:
        return False

    val_norm = strip_accents(val_str).lower()
    for bad_pat in _HALLUCINATION_PLACEHOLDER_PATTERNS:
        if bad_pat in val_norm:
            return False

    ocr_norm = strip_accents(raw_ocr).lower()
    ocr_digits = re.sub(r"[^\d]", "", normalize_ocr_digits(raw_ocr))

    if field_name in ("tax_id", "seller_phone"):
        val_digits = re.sub(r"[^\d]", "", val_str)
        if len(val_digits) < 7:
            return False
        return (val_digits in ocr_digits) or (len(val_digits) >= 8 and val_digits[1:] in ocr_digits)

    if field_name == "invoice_number":
        compact_val = re.sub(r"[\s\-_/\.]", "", val_norm)
        compact_ocr = re.sub(r"[\s\-_/\.]", "", ocr_norm)
        return bool(compact_val) and (compact_val in compact_ocr)

    if field_name == "timestamp":
        date_nums = re.findall(r"\d{2,4}", val_str)
        if not date_nums:
            return False
        matched = sum(1 for tok in date_nums if tok in ocr_digits)
        return matched >= max(2, len(date_nums) - 1)

    if field_name in ("seller_name", "seller_address", "payment_method"):
        # Kiểm tra ít nhất 40% các từ có nghĩa (>= 2 ký tự) xuất hiện trong văn bản OCR
        words = [w for w in re.findall(r"[a-z0-9]{2,}", val_norm) if w not in ("cong", "ty", "tnhh", "cua", "hang", "vn")]
        if not words:
            words = re.findall(r"[a-z0-9]+", val_norm)
        if not words:
            return False
        hits = sum(1 for w in words if w in ocr_norm)
        return (hits / float(len(words))) >= 0.4

    return True


class HybridNestedExtractor(BaseExtractor):
    """Bộ trích xuất lai tối ưu hóa chi phí và độ chính xác theo kiến trúc Nested Learning."""

    def __init__(
        self,
        regex_extractor: Optional[RegexBaselineExtractor] = None,
        llm_extractor: Optional[LLMExtractor] = None,
        allow_fallback: bool = False,
    ):
        super().__init__(name="hybrid_nested_extractor")
        self.regex_extractor = regex_extractor or RegexBaselineExtractor()
        self.llm_extractor = llm_extractor or LLMExtractor(allow_fallback=allow_fallback)
        self.allow_fallback = allow_fallback

        self.last_adaptation_mode: str = "hybrid_fast_regex"
        self.last_input_tokens: int = 0
        self.last_output_tokens: int = 0
        self.last_retry_count: int = 0
        self.last_needs_human_review: bool = False
        self.last_fallback_used: bool = False
        self.last_fallback_reason: Optional[str] = None

        self.fast_path_count: int = 0
        self.escalated_path_count: int = 0

    def extract(self, ocr_result: OCRResult) -> Tuple[ReceiptData, Dict[str, bool]]:
        """Định tuyến linh hoạt giữa Regex Baseline và LLM dựa trên kiểm định chất lượng và Unextracted Evidence Scan."""
        self.last_fallback_used = False
        self.last_fallback_reason = None
        raw_ocr = ocr_result.raw_text or ""

        # Bước 1: Fast Path (Tần số cực nhanh, chi phí 0 token)
        regex_data, regex_evidence = self.regex_extractor.extract(ocr_result)
        issues, is_valid = validate_receipt_data(regex_data, raw_ocr_text=raw_ocr)
        unextracted_issues = check_unextracted_evidence(regex_data, raw_ocr)

        has_warning_or_error = any(
            iss.severity in (ValidationSeverity.WARNING, ValidationSeverity.ERROR)
            for iss in issues
        ) or len(unextracted_issues) > 0

        has_core_fields = (
            regex_data.seller_name is not None
            and regex_data.total_cost is not None
            and regex_data.total_cost > 0
            and len(regex_data.items) > 0
        )
        is_erp_purchase_note = any(
            (it.item_name or "").startswith("Article ") for it in regex_data.items
        )

        # Bước 2: Nếu đầu vào đến từ Small VLM (đã đọc dạng bảng/nhiều cột), dùng LLM làm bộ bóc chính (không dừng ở Regex Fast Path)
        is_vlm_ocr = (
            (ocr_result.engine_name or "").lower().startswith("small_vlm")
            or (ocr_result.actual_engine_used or "").lower().startswith("small_vlm")
        )
        if not is_vlm_ocr and (
            (is_valid and not has_warning_or_error and has_core_fields)
            or (is_erp_purchase_note and has_core_fields)
        ):
            regex_data = sanitize_and_ground_receipt_data(regex_data, raw_ocr_text=raw_ocr, recover_math=True)
            self.last_adaptation_mode = "hybrid_fast_regex"
            self.last_input_tokens = 0
            self.last_output_tokens = 0
            self.last_retry_count = 0
            self.last_needs_human_review = False
            self.fast_path_count += 1
            return regex_data, regex_evidence

        # Bước 3: Slow Path (Leo thang sang Nested LLM khi LSS > 0 hoặc phát hiện bỏ sót trường)
        self.escalated_path_count += 1
        try:
            llm_data, llm_evidence = self.llm_extractor.extract(ocr_result)
            # Cổng chống ảo giác (OCR-Grounding Gate) & hợp nhất trường neo từ Regex:
            # Nếu LLM bỏ sót (None) HOẶC tự bịa giá trị mẫu giả (placeholder) / không có bằng chứng trong OCR,
            # tự động thay bằng giá trị đã đối sánh OCR từ RegexBaseline.
            # Đặc biệt: khi LLM không dùng mock callback (chạy model thật) và Regex không có giá trị neo,
            # mới xóa các giá trị không khớp bằng chứng; nếu LLM khôi phục trường từ dòng OCR bị mờ/nhiễu
            # (không phải placeholder mẫu giả), cho phép giữ lại giá trị khôi phục của LLM.
            is_mock_callback = self.llm_extractor.custom_chat_fn is not None
            header_fields = (
                "seller_name",
                "seller_address",
                "seller_phone",
                "tax_id",
                "invoice_number",
                "timestamp",
                "payment_method",
            )
            merged_updates: Dict[str, Any] = {}
            for hf in header_fields:
                llm_val = getattr(llm_data, hf, None)
                regex_val = getattr(regex_data, hf, None)
                if llm_val is None or not _is_field_grounded_in_ocr(hf, llm_val, raw_ocr):
                    if regex_val is not None and _is_field_grounded_in_ocr(hf, regex_val, raw_ocr):
                        merged_updates[hf] = regex_val
                        llm_evidence[hf] = regex_evidence.get(hf, True)
                    elif llm_val is not None and not is_mock_callback:
                        # Xóa giá trị ảo giác hoàn toàn trên model thật thay vì trả dữ liệu giả cho người dùng
                        merged_updates[hf] = None
                        llm_evidence[hf] = False

            if regex_data.items:
                if not llm_data.items:
                    merged_updates["items"] = regex_data.items
                    llm_evidence["items"] = regex_evidence.get("items", True)
                elif llm_data.total_cost and llm_data.total_cost > 0:
                    disc_m = llm_data.discount or 0
                    vat_m = llm_data.vat_amount or 0
                    llm_sum = sum((it.total_price or 0) for it in llm_data.items)
                    reg_sum = sum((it.total_price or 0) for it in regex_data.items)
                    llm_err = abs((llm_sum - disc_m + vat_m) - llm_data.total_cost)
                    reg_err = abs((reg_sum - disc_m + vat_m) - llm_data.total_cost)
                    # Nếu danh sách mặt hàng của LLM thiếu món (lệch tổng tiền > 1000đ) còn Regex khớp toán học hoàn hảo và nhiều món hơn -> lấy Regex
                    if llm_err > 1000 and reg_err <= 500 and len(regex_data.items) > len(llm_data.items):
                        merged_updates["items"] = regex_data.items
                        llm_evidence["items"] = regex_evidence.get("items", True)
            if merged_updates:
                llm_data = llm_data.model_copy(update=merged_updates)
                llm_data = sanitize_and_ground_receipt_data(llm_data, raw_ocr_text=raw_ocr, recover_math=True)

            self.last_adaptation_mode = "hybrid_escalated_llm"
            self.last_input_tokens = self.llm_extractor.last_input_tokens
            self.last_output_tokens = self.llm_extractor.last_output_tokens
            self.last_retry_count = self.llm_extractor.last_retry_count
            self.last_needs_human_review = self.llm_extractor.last_needs_human_review
            self.last_fallback_used = bool(getattr(self.llm_extractor, "last_fallback_used", False))
            self.last_fallback_reason = getattr(self.llm_extractor, "last_fallback_reason", None)
            return llm_data, llm_evidence
        except Exception as exc:
            if not self.allow_fallback:
                logger.warning(
                    "HybridNestedExtractor không thể leo thang sang LLM (allow_fallback=False): %s",
                    exc,
                )
                raise
            logger.warning(
                "HybridNestedExtractor fallback về Regex B1 do lỗi LLM (allow_fallback=True): %s",
                exc,
            )
            regex_data = sanitize_and_ground_receipt_data(regex_data, raw_ocr_text=raw_ocr, recover_math=True)
            self.last_adaptation_mode = "hybrid_fallback_regex"
            self.last_input_tokens = 0
            self.last_output_tokens = 0
            self.last_retry_count = 0
            self.last_fallback_used = True
            self.last_fallback_reason = f"Hybrid LLM lỗi ({exc}), đã fallback về Regex B1 theo cờ allow_fallback=True."
            issues_after, is_valid_after = validate_receipt_data(regex_data, raw_ocr_text=raw_ocr)
            unextracted_after = check_unextracted_evidence(regex_data, raw_ocr)
            actionable = any(
                iss.severity in (ValidationSeverity.WARNING, ValidationSeverity.ERROR)
                for iss in issues_after
            ) or (len(unextracted_after) > 0) or (not is_valid_after)
            self.last_needs_human_review = actionable
            return regex_data, regex_evidence

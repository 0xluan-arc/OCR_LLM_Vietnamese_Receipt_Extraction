"""Mô-đun kiểm định logic nghiệp vụ, tính nhất quán số học, quét dấu hiệu bỏ sót trường
(Unextracted Evidence Scan) và kiểm tra đối sánh (chống Hallucination).
"""

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from receipt_extraction.schemas.receipt import (
    ReceiptData,
    ValidationIssue,
    ValidationSeverity,
)


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def normalize_text_for_comparison(text: str) -> str:
    """Loại bỏ dấu cách thừa, dấu chấm, phẩy, gạch nối và chuyển về chữ thường để đối sánh."""
    if not text:
        return ""
    return re.sub(r"[\s\.,:\-_/\(\)]", "", text.lower())


def check_unextracted_evidence(data: ReceiptData, raw_ocr_text: str) -> List[ValidationIssue]:
    """Quét dấu hiệu bỏ sót trường (Unextracted Evidence Scan):

    Nếu trong `raw_ocr_text` có xuất hiện nhãn từ khóa rõ ràng của một trường
    (`MST`/`Mã số thuế`, `SDT`/`ĐT`/`Tel`, `So HD`/`Ma GD`, `Dia chi`)
    mà giá trị trích xuất trong `ReceiptData` lại là `None`, bắt buộc phát sinh
    cảnh báo `MISSING_DETECTED_FIELD` (mức WARNING, LSS > 0) để:
    1. Không được phép kết luận "Hóa đơn hợp lệ hoàn toàn".
    2. Bắt buộc `HybridNestedExtractor` phải leo thang (escalate) từ Fast-Path sang LLM!
    """
    issues: List[ValidationIssue] = []
    if not raw_ocr_text:
        return issues

    norm_lines = [_strip_accents(line).strip() for line in raw_ocr_text.splitlines() if line.strip()]
    full_norm = "\n".join(norm_lines)

    # 1. Kiểm tra bỏ sót Mã số thuế (MST)
    if data.tax_id is None:
        if re.search(r"(?:^|\b)(?:m\.?s\.?t|ma\s*so\s*thue|tax\s*id)\s*[:\.\-]?", full_norm, flags=re.IGNORECASE):
            issues.append(
                ValidationIssue(
                    code="MISSING_DETECTED_FIELD",
                    field_name="tax_id",
                    message=(
                        "Văn bản OCR có chứa nhãn Mã số thuế ('MST' / 'Mã số thuế') "
                        "nhưng trường 'tax_id' chưa được trích xuất (None)."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

    # 2. Kiểm tra bỏ sót Số điện thoại cửa hàng (SDT / ĐT / Tel)
    if data.seller_phone is None:
        # Loại trừ trường hợp dòng chứa từ khóa nằm ở phần quảng cáo cuối phiếu sau dòng Tổng thanh toán
        header_and_body_lines: List[str] = []
        for nl in norm_lines:
            if re.search(r"(?:tong\s*thanh\s*toan|tong\s*cong|chuong\s*trinh\s*khuyen\s*mai)", nl, flags=re.IGNORECASE):
                break
            header_and_body_lines.append(nl)
        header_norm = "\n".join(header_and_body_lines) if header_and_body_lines else full_norm

        if re.search(r"(?:^|\b)(?:s\.?d\.?t|dien\s*thoai|\bdt\b|tel(?:ephone)?|hotline)\s*[:\.\-]?", header_norm, flags=re.IGNORECASE):
            issues.append(
                ValidationIssue(
                    code="MISSING_DETECTED_FIELD",
                    field_name="seller_phone",
                    message=(
                        "Văn bản OCR có chứa nhãn Số điện thoại ('SDT' / 'ĐT' / 'Tel') "
                        "nhưng trường 'seller_phone' chưa được trích xuất (None)."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

    # 3. Kiểm tra bỏ sót Số hóa đơn (So HD / Ma GD / So phieu)
    if data.invoice_number is None:
        if re.search(
            r"(?:^|\b)(?:so\s*(?:hd|hoa\s*don|phieu|ban)|hd\s*so|ma\s*(?:hd|gd)|invoice\s*no)\s*[:\.\-]?",
            full_norm,
            flags=re.IGNORECASE,
        ):
            issues.append(
                ValidationIssue(
                    code="MISSING_DETECTED_FIELD",
                    field_name="invoice_number",
                    message=(
                        "Văn bản OCR có chứa nhãn Số hóa đơn ('Số HĐ' / 'Mã GD' / 'Số bàn') "
                        "nhưng trường 'invoice_number' chưa được trích xuất (None)."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

    # 4. Kiểm tra bỏ sót Địa chỉ (Dia chi / D/C)
    if data.seller_address is None:
        if re.search(r"(?:^|\b)(?:dia\s*chi|d/c)\s*[:\.\-]?", full_norm, flags=re.IGNORECASE):
            issues.append(
                ValidationIssue(
                    code="MISSING_DETECTED_FIELD",
                    field_name="seller_address",
                    message=(
                        "Văn bản OCR có chứa nhãn Địa chỉ ('Địa chỉ' / 'Đ/C') "
                        "nhưng trường 'seller_address' chưa được trích xuất (None)."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

    return issues


def check_hallucination(data: ReceiptData, raw_ocr_text: str) -> List[ValidationIssue]:
    """Kiểm tra đối sánh: Các giá trị trích xuất có cơ sở trong văn bản OCR thô hay không."""
    issues: List[ValidationIssue] = []
    if not raw_ocr_text:
        return issues

    norm_ocr = normalize_text_for_comparison(raw_ocr_text)
    # Cũng chuẩn hóa bản OCR đã khử nhiễu ký tự số (@ -> 0, O -> 0, l -> 1) để không phạt nhầm khi đã khôi phục đúng
    from receipt_extraction.extraction.regex_baseline import normalize_ocr_digits
    norm_ocr_denoised = normalize_text_for_comparison(normalize_ocr_digits(raw_ocr_text))

    # 1. Kiểm tra Mã số thuế
    if data.tax_id:
        norm_tax = normalize_text_for_comparison(data.tax_id)
        if norm_tax and (norm_tax not in norm_ocr) and (norm_tax not in norm_ocr_denoised):
            # Cho phép sai khác tối đa 1 chữ số đầu (do khôi phục 6/9 -> 0) nếu 9 chữ số đuôi khớp hoàn toàn
            tail_match = len(norm_tax) >= 10 and (norm_tax[1:] in norm_ocr or norm_tax[1:] in norm_ocr_denoised)
            if not tail_match:
                issues.append(
                    ValidationIssue(
                        code="EVIDENCE_NOT_FOUND_TAX_ID",
                        field_name="tax_id",
                        message=f"Mã số thuế '{data.tax_id}' không tìm thấy bằng chứng đối sánh trong văn bản OCR thô.",
                        severity=ValidationSeverity.WARNING,
                    )
                )

    # 2. Kiểm tra Số hóa đơn
    if data.invoice_number:
        norm_inv = normalize_text_for_comparison(data.invoice_number)
        if norm_inv and (norm_inv not in norm_ocr) and (norm_inv not in norm_ocr_denoised):
            issues.append(
                ValidationIssue(
                    code="EVIDENCE_NOT_FOUND_INVOICE_NO",
                    field_name="invoice_number",
                    message=f"Số hóa đơn '{data.invoice_number}' không tìm thấy bằng chứng đối sánh trong văn bản OCR thô.",
                    severity=ValidationSeverity.WARNING,
                )
            )

    # 3. Kiểm tra Tổng tiền
    if data.total_cost is not None:
        total_str = str(data.total_cost)
        found_cost = (total_str in norm_ocr) or (total_str in norm_ocr_denoised)
        if not found_cost and data.total_cost >= 1000:
            short_k = f"{data.total_cost // 1000}k"
            found_cost = (short_k in norm_ocr) or (short_k in norm_ocr_denoised)
        if not found_cost:
            issues.append(
                ValidationIssue(
                    code="EVIDENCE_NOT_FOUND_TOTAL_COST",
                    field_name="total_cost",
                    message=f"Giá trị tổng tiền '{data.total_cost:,} VND' không tìm thấy chuỗi số tương ứng trong văn bản OCR thô.",
                    severity=ValidationSeverity.WARNING,
                )
            )

    return issues


def validate_arithmetic_consistency(data: ReceiptData) -> List[ValidationIssue]:
    """Kiểm tra tính nhất quán số học của hóa đơn."""
    issues: List[ValidationIssue] = []

    # 1. Kiểm tra từng mặt hàng: Số lượng * Đơn giá == Thành tiền
    for idx, item in enumerate(data.items):
        if item.quantity is not None and item.unit_price is not None and item.total_price is not None:
            expected_item_total = int(round(item.quantity * item.unit_price))
            if abs(expected_item_total - item.total_price) > 500:
                issues.append(
                    ValidationIssue(
                        code="ITEM_MATH_MISMATCH",
                        field_name=f"items[{idx}]",
                        message=(
                            f"Mặt hàng '{item.item_name}': SL ({item.quantity}) * Đơn giá ({item.unit_price:,}) "
                            f"= {expected_item_total:,} VND, khác Thành tiền ghi nhận ({item.total_price:,} VND)."
                        ),
                        severity=ValidationSeverity.WARNING,
                    )
                )

    # 2. Kiểm tra tổng thành tiền các món so với Subtotal hoặc Total
    item_totals = [it.total_price for it in data.items if it.total_price is not None]
    if item_totals and len(item_totals) == len(data.items):
        sum_items = sum(item_totals)
        if data.subtotal is not None:
            if abs(sum_items - data.subtotal) > 1000:
                issues.append(
                    ValidationIssue(
                        code="ITEMS_SUM_SUBTOTAL_MISMATCH",
                        field_name="subtotal",
                        message=f"Tổng thành tiền các mặt hàng ({sum_items:,} VND) không khớp với Tạm tính ({data.subtotal:,} VND).",
                        severity=ValidationSeverity.WARNING,
                    )
                )
        elif data.total_cost is not None:
            expected_total = sum_items - (data.discount or 0) + (data.vat_amount or 0)
            if abs(expected_total - data.total_cost) > 1000:
                issues.append(
                    ValidationIssue(
                        code="ITEMS_SUM_TOTAL_MISMATCH",
                        field_name="total_cost",
                        message=(
                            f"Tổng thành tiền các mặt hàng ({sum_items:,} VND) sau điều chỉnh Giảm giá/VAT ({expected_total:,} VND) "
                            f"khác Tổng thanh toán ({data.total_cost:,} VND)."
                        ),
                        severity=ValidationSeverity.WARNING,
                    )
                )

    # 3. Kiểm tra công thức tổng thể: Subtotal - Discount + VAT == Total
    if data.subtotal is not None and data.total_cost is not None:
        discount = data.discount or 0
        vat = data.vat_amount or 0
        calculated_total = data.subtotal - discount + vat
        diff = abs(calculated_total - data.total_cost)

        if diff > 1000:
            issues.append(
                ValidationIssue(
                    code="ARITHMETIC_MISMATCH_TOTAL",
                    field_name="total_cost",
                    message=(
                        f"Sai lệch số học tổng thể: Tạm tính ({data.subtotal:,}) - Giảm giá ({discount:,}) + VAT ({vat:,}) "
                        f"= {calculated_total:,} VND, nhưng Tổng thanh toán thực tế ghi là {data.total_cost:,} VND (Chênh lệch: {diff:,} VND)."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

    return issues


def validate_receipt_data(data: ReceiptData, raw_ocr_text: str = "") -> Tuple[List[ValidationIssue], bool]:
    """Kiểm tra toàn diện tính toàn vẹn, nhất quán số học, bỏ sót trường và chống Hallucination."""
    all_issues: List[ValidationIssue] = []

    # 1. Kiểm tra sự tồn tại của trường tối quan trọng: total_cost
    if data.total_cost is None:
        all_issues.append(
            ValidationIssue(
                code="MISSING_TOTAL_COST",
                field_name="total_cost",
                message="Không tìm thấy hoặc không trích xuất được trường Tổng tiền thanh toán (total_cost).",
                severity=ValidationSeverity.ERROR,
            )
        )
    elif data.total_cost <= 0:
        all_issues.append(
            ValidationIssue(
                code="INVALID_TOTAL_COST_VALUE",
                field_name="total_cost",
                message=f"Tổng tiền thanh toán phải lớn hơn 0 (ghi nhận: {data.total_cost}).",
                severity=ValidationSeverity.ERROR,
            )
        )

    # 2. Kiểm tra tính hiện diện của Tiêu đề định danh đơn vị bán lẻ (seller_name)
    if not data.seller_name or not str(data.seller_name).strip():
        all_issues.append(
            ValidationIssue(
                code="MISSING_SELLER_NAME",
                field_name="seller_name",
                message=(
                    "Không trích xuất được Tên cửa hàng/Đơn vị bán lẻ (seller_name). "
                    "Hóa đơn có thể bị mờ, rách phần đầu, bị che khuất hoặc ảnh chụp không đầy đủ."
                ),
                severity=ValidationSeverity.WARNING,
            )
        )

    # 3. Kiểm tra định dạng ngày giờ và định danh giao dịch
    if data.timestamp:
        year_match = re.search(r"\b(20[2-3]\d)\b", data.timestamp)
        if not year_match:
            all_issues.append(
                ValidationIssue(
                    code="SUSPICIOUS_TIMESTAMP_FORMAT",
                    field_name="timestamp",
                    message=f"Ngày giờ '{data.timestamp}' có định dạng bất thường hoặc năm không hợp lý.",
                    severity=ValidationSeverity.INFO,
                )
            )
    elif not data.invoice_number:
        all_issues.append(
            ValidationIssue(
                code="MISSING_TRANSACTION_IDENTIFIERS",
                field_name="invoice_number",
                message="Hóa đơn thiếu cả Số hóa đơn lẫn Ngày giờ giao dịch để đối soát giao dịch.",
                severity=ValidationSeverity.INFO,
            )
        )

    # 4. Kiểm tra tính hợp lệ của từng mặt hàng (đơn giá và thành tiền không được bằng 0)
    for idx, it in enumerate(data.items):
        if (it.unit_price is not None and it.unit_price <= 0) or (it.total_price is not None and it.total_price <= 0):
            all_issues.append(
                ValidationIssue(
                    code="ZERO_PRICE_ITEM",
                    field_name=f"items[{idx}]",
                    message=f"Mặt hàng '{it.item_name}' có đơn giá hoặc thành tiền bằng 0 VND, dấu hiệu trích xuất lỗi.",
                    severity=ValidationSeverity.WARNING,
                )
            )

    # 5. Kiểm tra số học
    all_issues.extend(validate_arithmetic_consistency(data))

    # 5.5. Kiểm tra thiếu danh sách mặt hàng khi hóa đơn có tổng tiền > 0 và OCR có dấu hiệu bảng hàng hóa
    if data.total_cost is not None and data.total_cost > 0 and len(data.items) == 0 and raw_ocr_text:
        norm_ocr_items = _strip_accents(raw_ocr_text).lower()
        has_item_table_evidence = bool(
            re.search(r"(?:ten\s*hang|mat\s*hang|don\s*gia|thanh\s*tien|\b\d{12,14}\b)", norm_ocr_items)
        )
        if has_item_table_evidence:
            all_issues.append(
                ValidationIssue(
                    code="MISSING_ITEMS_LIST",
                    field_name="items",
                    message=(
                        f"Hóa đơn có tổng thanh toán {data.total_cost:,} VND và bảng chi tiết hàng hóa trong OCR "
                        "nhưng chưa trích xuất được mặt hàng nào (0 dòng)."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

    # 5.6. Kiểm tra đối soát Tiền khách trả & Tiền thối lại (cash_received - total_cost == change_returned)
    if data.cash_received is not None and data.total_cost is not None and data.total_cost > 0:
        if data.cash_received < data.total_cost - 1000:
            all_issues.append(
                ValidationIssue(
                    code="CASH_LESS_THAN_TOTAL",
                    field_name="cash_received",
                    message=(
                        f"Tiền khách trả ({data.cash_received:,} VND) nhỏ hơn Tổng thanh toán ({data.total_cost:,} VND)."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )
        elif data.change_returned is not None:
            expected_change = data.cash_received - data.total_cost
            if abs(expected_change - data.change_returned) > 1000:
                all_issues.append(
                    ValidationIssue(
                        code="CHANGE_MATH_MISMATCH",
                        field_name="change_returned",
                        message=(
                            f"Tiền thối lại ({data.change_returned:,} VND) không khớp phép trừ "
                            f"Khách trả ({data.cash_received:,}) - Tổng tiền ({data.total_cost:,}) = {expected_change:,} VND."
                        ),
                        severity=ValidationSeverity.WARNING,
                    )
                )

    # 6. Quét dấu hiệu bỏ sót trường (Unextracted Evidence Scan) và đối sánh chống Hallucination
    if raw_ocr_text:
        all_issues.extend(check_unextracted_evidence(data, raw_ocr_text))
        all_issues.extend(check_hallucination(data, raw_ocr_text))

    # Đánh giá is_valid: hợp lệ hoàn toàn nếu không có bất kỳ lỗi ERROR hoặc cảnh báo WARNING nào
    actionable_issues = [
        issue for issue in all_issues
        if issue.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING)
    ]
    is_valid = (len(actionable_issues) == 0)

    return all_issues, is_valid


def sanitize_and_ground_receipt_data(
    data: ReceiptData,
    raw_ocr_text: str = "",
    recover_math: bool = True,
) -> ReceiptData:
    """Mô-đun Chuẩn hóa & Khôi phục Đối chứng Tổng quát (Generic Grounded Post-Processing).

    Áp dụng các quy tắc xử lý tổng quát cho MỌI hóa đơn bán lẻ Việt Nam (không hardcode):
    1. Tách nhãn tổng quát (Generic Key-Value Prefix Stripping).
    2. Kiểm tra Hình thức Mã số thuế vs. Số điện thoại Việt Nam (Generic Tax ID vs Phone Guard).
    3. Làm sạch cột Số lượng bị dính vào đuôi item_name (Generic Item Name Cleaner).
    4. Khôi phục Đối chứng Toán học Tổng quát (General Grounded LSS Math Recovery).
    """
    if not isinstance(data, ReceiptData):
        return data

    # ==========================================================================
    # QUY TẮC 2: TÁCH NHÃN TỔNG QUÁT & CHẶN GIÁ TRỊ MẪU ẢO GIÁC (PLACEHOLDER GUARD)
    # ==========================================================================
    _PLACEHOLDER_INV = {"inv-123456789", "123456789", "00123456789"}
    if data.invoice_number:
        clean_inv = re.sub(
            r"^(?:số\s*hđ|so\s*hd|số\s*hóa\s*đơn|so\s*hoa\s*don|số\s*phiếu|so\s*phieu|mã\s*gd|ma\s*gd|mã\s*hđ|ma\s*hd|số\s*bàn|so\s*ban|bàn\s*số|ban\s*so|bàn|ban|bill\s*no|pos|invoice\s*no)\s*[:\-\.]*\s*",
            "",
            str(data.invoice_number).strip(),
            flags=re.IGNORECASE,
        ).strip()
        if clean_inv.lower() in _PLACEHOLDER_INV and raw_ocr_text and clean_inv.lower() not in raw_ocr_text.lower():
            clean_inv = ""
        data.invoice_number = clean_inv if clean_inv else None

    if data.seller_name:
        sn_clean = str(data.seller_name).strip()
        # Chặn trường hợp LLM lấy nhầm dòng "Tài khoản: 291003..." hoặc chuỗi thuần mã vạch làm tên cửa hàng
        if re.match(r"^(?:tài\s*khoản|tai\s*khoan|stk|account)\s*[:\-]?\s*\d{6,}", sn_clean, flags=re.IGNORECASE) or re.fullmatch(r"[\d\s\-\.]+", sn_clean):
            data.seller_name = None

    if data.payment_method:
        clean_pm = re.sub(
            r"^(?:hình\s*thức\s*thanh\s*toán|hinh\s*thuc\s*thanh\s*toan|hình\s*thức\s*tt|hinh\s*thuc\s*tt|thanh\s*toán|thanh\s*toan|pttt|phương\s*thức\s*tt|phuong\s*thuc\s*tt)\s*[:\-\.]*\s*",
            "",
            str(data.payment_method).strip(),
            flags=re.IGNORECASE,
        ).strip()
        # Chặn lời chào/cảm ơn, nhãn tiền khách trả, hoặc ĐVT bị nhầm là hình thức thanh toán
        pm_norm = _strip_accents(clean_pm).lower().strip()
        if clean_pm and (
            re.search(r"(?:cam\s*on|hen\s*gap\s*lai|quy\s*khach|chao\s*mung|thank\s*you|tien\s*khach\s*(?:tra|dua)|khach\s*(?:tra|dua))", pm_norm)
            or pm_norm in ("got", "goi", "hop", "cai", "chai", "cha", "lon")
        ):
            clean_pm = ""
        data.payment_method = clean_pm if clean_pm else None

    if data.seller_phone:
        clean_phone = re.sub(
            r"^(?:sđt|sdt|đt|dt|tel(?:ephone)?|hotline|điện\s*thoại|dien\s*thoai)\s*[:\-\.]*\s*",
            "",
            str(data.seller_phone).strip(),
            flags=re.IGNORECASE,
        ).strip()
        data.seller_phone = clean_phone if clean_phone else None

    if data.tax_id:
        clean_tax = re.sub(
            r"^(?:mst|mã\s*số\s*thuế|ma\s*so\s*thue|tax\s*id|tax)\s*[:\-\.]*\s*",
            "",
            str(data.tax_id).strip(),
            flags=re.IGNORECASE,
        ).strip()
        data.tax_id = clean_tax if clean_tax else None

    if data.seller_address:
        clean_addr = re.sub(
            r"^(?:địa\s*chỉ|dia\s*chi|đ/c|d/c|add(?:ress)?)\s*[:\-\.]*\s*",
            "",
            str(data.seller_address).strip(),
            flags=re.IGNORECASE,
        ).strip()
        # Loại bỏ ký tự nhiễu viền đầu dòng kiểu 'SN | Chợ Sủi...' hoặc '| 123 Nguyễn Trãi'
        clean_addr = re.sub(r"^(?:[A-Za-z0-9]{1,3}\s*\|\s*|[\|\[\]\(\)\-\_\~\.]+\s*)", "", clean_addr).strip()
        data.seller_address = clean_addr if clean_addr else None

    if data.seller_name:
        clean_seller = str(data.seller_name).strip()
        # Loại bỏ 1-2 ký tự nhiễu chữ thường/ký hiệu dính trước tên cửa hàng IN HOA (vd: 'mi MINIMART ANAN' -> 'MINIMART ANAN')
        clean_seller = re.sub(r"^(?:[a-z]{1,2}\s+|[\|\[\]\(\)\-\_\~\.]+\s*)(?=[A-ZÀ-Ỹ]{3,})", "", clean_seller).strip()
        data.seller_name = clean_seller if clean_seller else None

    # ==========================================================================
    # QUY TẮC 3: KIỂM TRA MÃ SỐ THUẾ VS. SỐ ĐIỆN THOẠI (GENERIC TAX ID VS. PHONE GUARD)
    # ==========================================================================
    if data.tax_id:
        tax_str = str(data.tax_id).strip()
        tax_digits = re.sub(r"\D", "", tax_str)
        phone_digits = re.sub(r"\D", "", str(data.seller_phone or ""))

        # (a) tax_id chứa từ khóa điện thoại
        has_phone_keyword_in_tax = bool(
            re.search(r"(?:sdt|sđt|tel|hotline|đt\b|dt\b|dien\s*thoai|điện\s*thoại)", tax_str, flags=re.IGNORECASE)
        )

        # (b) trùng khớp với số điện thoại đã trích xuất
        matches_phone = bool(phone_digits and len(tax_digits) >= 8 and tax_digits == phone_digits)

        # (c) trong raw_ocr_text không hề có từ khóa thuế mà số này nằm ở dòng SDT/Tel/Hotline
        raw_has_tax_kw = bool(
            re.search(r"(?:^|\b)(?:mst|ma\s*so\s*thue|mã\s*số\s*thuế|tax\s*id)\b", raw_ocr_text, flags=re.IGNORECASE)
        ) if raw_ocr_text else True

        tax_in_phone_line = False
        if raw_ocr_text and tax_digits:
            for line in raw_ocr_text.splitlines():
                line_clean = line.strip()
                if re.search(r"(?:sdt|sđt|tel|hotline|đt\b|dt\b|dien\s*thoai|điện\s*thoại)", line_clean, flags=re.IGNORECASE):
                    if tax_digits in re.sub(r"\D", "", line_clean):
                        tax_in_phone_line = True
                        break

        # Nếu không có từ khóa thuế trong OCR và tax_id là số điện thoại (10-11 số) hoặc mã vạch sản phẩm (12-13 số, vd: 2910357000000)
        is_vietnam_phone_format = bool(len(tax_digits) in (10, 11) and tax_digits.startswith("0") and tax_digits[1] in "357892")
        is_barcode_not_tax = bool(not raw_has_tax_kw and len(tax_digits) in (12, 13))

        if has_phone_keyword_in_tax or matches_phone or (not raw_has_tax_kw and (tax_in_phone_line or is_vietnam_phone_format)):
            # Chuyển sang seller_phone nếu seller_phone chưa có
            if not data.seller_phone:
                clean_phone_val = re.sub(r"^(?:sđt|sdt|đt|dt|tel|hotline)\s*[:\-\.]*\s*", "", tax_str, flags=re.IGNORECASE).strip()
                data.seller_phone = clean_phone_val
            data.tax_id = None
        elif is_barcode_not_tax:
            data.tax_id = None

    # ==========================================================================
    # QUY TẮC 4: LOẠI BỎ DÒNG TỔNG KẾT / THANH TOÁN / ĐVT / MÃ VẠCH BỊ NHẬN NHẦM LÀ MẶT HÀNG
    #            & KHÔI PHỤC TÊN SẢN PHẨM THẬT TỪ MÃ VẠCH TRÊN VĂN BẢN OCR
    # ==========================================================================
    _non_item_payment_re = re.compile(
        r"^(?:tien\s*khach\s*(?:tra|dua)|khach\s*(?:tra|dua)|tien\s*mat|tien\s*(?:thua|thoi|tra\s*lai)|"
        r"tra\s*lai|chuyen\s*khoan|tong\s*(?:cong|tien|thanh\s*toan|so)|tam\s*tinh|thue\s*(?:vat|gtgt)|"
        r"thanh\s*tien|the\s*(?:visa|master|atm|jcb|napas)|vi\s*dien\s*tu|vinid|"
        r"phai\s*(?:t\.?\s*toan|thanh\s*toan|tra)|giam\s*gia|chiet\s*khau|cash|change|subtotal|total|"
        r"gia\s*ban|gia\s*dang\s*ky|mat\s*hang|ten\s*hang|san\s*pham)\b",
        flags=re.IGNORECASE,
    )
    _unit_only_re = re.compile(
        r"^(?:goi|hop|cai|chai|cha|lon|bich|kg|gr|g|thung|vi|tui|ly|phan|bo|doi|cay|tuyp|lo|cuon|"
        r"chiec|quyen|cu|qua|trai|mieng|dia|to|bat|suat|cap|set|hu|loc|bao|can|pcs|unit|box|bag|pack)$",
        flags=re.IGNORECASE,
    )

    def _recover_name_from_barcode(barcode_digits: str, ocr_text: str) -> Optional[str]:
        """Khi LLM điền nhầm mã vạch (vd: '291003160000') vào item_name, tự tìm tên sản phẩm đi kèm mã vạch đó trên OCR."""
        if not barcode_digits or not ocr_text:
            return None
        ocr_lines_list = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
        for idx_l, ln in enumerate(ocr_lines_list):
            if barcode_digits in re.sub(r"\s+", "", ln):
                # Trường hợp 1 (Minimart): [Mã vạch] Tên sản phẩm nằm trên CÙNG 1 dòng
                after_bc = re.sub(r"^.*?" + re.escape(barcode_digits) + r"\s*[\|\-:\.]*\s*", "", ln).strip()
                after_bc = re.sub(r"\s+(?:NT|N0|NO)\s*$", "", after_bc).strip(" |.-_")
                if len(after_bc) >= 3 and re.search(r"[A-Za-zÀ-ỹ]", after_bc) and not _unit_only_re.match(_strip_accents(after_bc).lower()):
                    return after_bc
                # Trường hợp 2 (VinCommerce): Tên sản phẩm nằm ở dòng NGAY PHÍA TRÊN dòng mã vạch
                if idx_l > 0:
                    prev_ln = ocr_lines_list[idx_l - 1]
                    prev_clean = re.sub(r"\s+\d{1,3}(?:[\.,]\d{3})+.*$", "", prev_ln).strip(" |.-_")
                    prev_norm = _strip_accents(prev_clean).lower()
                    if (
                        len(prev_clean) >= 3
                        and re.search(r"[A-Za-zÀ-ỹ]", prev_clean)
                        and not _non_item_payment_re.search(prev_norm)
                        and not any(h in prev_norm for h in ("ten hang", "don gia", "thanh tien", "hoa don"))
                    ):
                        return prev_clean
        return None

    if data.items:
        cleaned_items = []
        for it in data.items:
            raw_nm = (it.item_name or "").strip()
            # Nếu item_name là mã vạch thuần số (7-14 chữ số), tự khôi phục tên sản phẩm thật từ OCR
            digits_only_nm = re.sub(r"[\s\-\.]", "", raw_nm)
            if digits_only_nm.isdigit() and 7 <= len(digits_only_nm) <= 15:
                recovered_nm = _recover_name_from_barcode(digits_only_nm, raw_ocr_text)
                if recovered_nm:
                    it.item_name = recovered_nm
                    raw_nm = recovered_nm
            # Nếu item_name bị dính mã vạch ở đầu (vd: '291003160000 DG Rejoice...'), cắt bỏ mã vạch
            elif re.match(r"^\d{7,14}\s+[A-Za-zÀ-ỹ]", raw_nm):
                it.item_name = re.sub(r"^\d{7,14}\s+", "", raw_nm).strip()
                raw_nm = it.item_name

            nm_norm = re.sub(r"[:\-\.,\s]+", " ", _strip_accents(raw_nm).lower()).strip()
            if not nm_norm or _non_item_payment_re.search(nm_norm) or _unit_only_re.match(nm_norm):
                continue
            # Chặn mã vạch 8-13 số bị nhận nhầm là giá tiền (>= 500 triệu VNĐ) hoặc dòng rỗng 0 đ
            if (it.unit_price is not None and it.unit_price >= 500_000_000) or (it.total_price is not None and it.total_price >= 500_000_000):
                continue
            if (it.unit_price or 0) == 0 and (it.total_price or 0) == 0:
                continue
            cleaned_items.append(it)
        data.items = cleaned_items

    for it in data.items:
        if it.item_name and it.quantity is not None:
            raw_name = it.item_name.strip()
            qty_int = int(round(it.quantity))
            if abs(it.quantity - qty_int) < 1e-4 and qty_int > 0:
                pattern = r"^(.*?)\s+(" + str(qty_int) + r")$"
                m = re.match(pattern, raw_name)
                if m:
                    prefix_name = m.group(1).strip()
                    lower_pref = prefix_name.lower()
                    if len(prefix_name) >= 2 and not lower_pref.endswith(("số", "so", "bàn", "ban")):
                        it.item_name = prefix_name

    # ==========================================================================
    # QUY TẮC 5: KHÔI PHỤC ĐỐI CHỨNG TOÁN HỌC TỔNG QUÁT (GENERAL GROUNDED LSS MATH RECOVERY)
    # ==========================================================================
    if raw_ocr_text and recover_math:
        raw_ocr_fixed = re.sub(r"(?<=\d)/(?=\d{3}\b)", ",", raw_ocr_text)
        norm_ocr = normalize_text_for_comparison(raw_ocr_fixed)
        from receipt_extraction.extraction.regex_baseline import normalize_ocr_digits
        norm_ocr_denoised = normalize_text_for_comparison(normalize_ocr_digits(raw_ocr_fixed))

        def is_grounded(val: Optional[int]) -> bool:
            if val is None:
                return True
            if val <= 0:
                return False
            # Dùng regex boundary để tránh số 50k bị nhận nhầm là substring trong 150k,
            # đồng thời chấp nhận nhiễu khoảng trắng (150 000) và hậu tố thập phân (,00 / .00)
            s = str(val)
            dot_s = f"{val:,}".replace(",", ".")
            comma_s = f"{val:,}"
            space_s = f"{val:,}".replace(",", " ")
            flex_s = comma_s.replace(",", r"[.,\s]+")
            pat = (
                r"(?:^|\D)(?:"
                + re.escape(s)
                + r"|"
                + re.escape(dot_s)
                + r"|"
                + re.escape(comma_s)
                + r"|"
                + re.escape(space_s)
                + r"|"
                + flex_s
                + r")(?:[.,]00)?(?:\D|$)"
            )
            if (
                re.search(pat, raw_ocr_fixed)
                or re.search(pat, norm_ocr_denoised)
                or (s in norm_ocr)
                or (s in norm_ocr_denoised)
            ):
                return True
            if val >= 1000 and val % 1000 == 0:
                sk = f"{val // 1000}k"
                pat_k = r"(?:^|\D)" + re.escape(sk) + r"(?:\D|$)"
                if re.search(pat_k, raw_ocr_fixed, flags=re.IGNORECASE) or re.search(pat_k, norm_ocr_denoised, flags=re.IGNORECASE):
                    return True
            return False

        def extract_amounts_from_line(line: str) -> List[int]:
            line_clean = re.sub(r"(?<=\d)/(?=\d{3}\b)", ",", line)
            amounts = []
            for m in re.finditer(r"\b(\d{1,3}(?:[\.,]\d{3})+|\d+)\s*([kK]|đ|d|vnd)?\b", line_clean):
                raw_tok = m.group(1)
                # Chặn số bắt đầu bằng '0' (SĐT/Hotline như 02471066866, MST 031..., số HĐ 0000123)
                if raw_tok.startswith("0"):
                    continue
                # Chặn chuỗi số liền không có dấu phân cách hàng nghìn dài >= 8 chữ số (hotline 1800/1900, mã vạch 893..., số CT)
                has_sep = ("." in raw_tok) or ("," in raw_tok)
                if not has_sep and len(raw_tok) >= 8:
                    continue
                num_str = raw_tok.replace(".", "").replace(",", "")
                unit = m.group(2)
                try:
                    val = int(num_str)
                    if unit and unit.lower() == "k":
                        val *= 1000
                    if 1000 <= val <= 100_000_000_000:
                        amounts.append(val)
                except ValueError:
                    pass
            return amounts

        _non_monetary_line_re = re.compile(
            r"(?:hotline|tong\s*dai|s\.?d\.?t|dien\s*thoai|\btel\b|\bfax\b|website|www\.|"
            r"m\.?s\.?t|ma\s*so\s*thue|tax\s*(?:id|code)|so\s*tai\s*khoan|\bstk\b|"
            r"so\s*(?:hd|hoa\s*don|phieu|ct)|ma\s*(?:gd|hd|kh|tv)|nvbh|barcode)",
            flags=re.IGNORECASE,
        )
        _payment_tender_skip_re = re.compile(
            r"(?:tien\s*khach\s*(?:tra|dua)|khach\s*(?:tra|dua)|tien\s*(?:thua|thoi|tra\s*lai)|"
            r"tra\s*lai\s*khach|cash\s*tendered|tong\s*tien\s*(?:da|a)\s*giam|da\s*giam)",
            flags=re.IGNORECASE,
        )

        # Tập hợp các chuỗi số định danh (SĐT, Hotline, MST, Số HĐ) không bao giờ được phép làm số tiền
        non_monetary_digit_set = set()
        for id_raw in (data.seller_phone, data.tax_id, data.invoice_number):
            if id_raw:
                d_only = re.sub(r"\D", "", str(id_raw))
                if len(d_only) >= 6:
                    non_monetary_digit_set.add(d_only)
                    non_monetary_digit_set.add(d_only.lstrip("0"))

        def is_non_monetary_value(val: Optional[int]) -> bool:
            if val is None or val <= 0:
                return False
            s_val = str(val)
            # 1. Trùng với SĐT / Hotline / MST / Số HĐ đã bóc tách (kể cả khi mất số 0 đầu)
            if s_val in non_monetary_digit_set:
                return True
            # 2. Tổng đài 1800xxxx / 1900xxxx hoặc số điện thoại Việt Nam bị mất số 0 đầu (9-10 chữ số)
            if re.match(r"^(?:1800|1900)\d{4,6}$", s_val):
                return True
            # 3. Xuất hiện trong OCR dưới dạng có số 0 đứng đầu (02471066866, 090..., 031...) mà KHÔNG xuất hiện dưới dạng tiền có dấu phân cách
            dot_s = f"{val:,}".replace(",", ".")
            comma_s = f"{val:,}"
            has_formatted_money = (dot_s in raw_ocr_fixed) or (comma_s in raw_ocr_fixed)
            if not has_formatted_money:
                if re.search(r"(?:^|\D)0+" + re.escape(s_val) + r"(?:\D|$)", raw_ocr_fixed):
                    return True
                # Hoặc chỉ xuất hiện trên dòng Hotline/SĐT/MST/Website/Mã vạch
                matched_lines = [ln for ln in raw_ocr_fixed.splitlines() if s_val in re.sub(r"\D", "", ln)]
                if matched_lines and all(_non_monetary_line_re.search(_strip_accents(ln)) for ln in matched_lines):
                    return True
            return False

        scanned_totals: List[int] = []
        scanned_subtotals: List[int] = []
        scanned_discounts: List[int] = []
        scanned_vats: List[int] = []
        vat_summary_triples: List[Tuple[int, int, int]] = []

        for line in raw_ocr_text.splitlines():
            line_str = line.strip()
            line_norm = _strip_accents(line_str).lower()
            if _non_monetary_line_re.search(line_norm):
                continue
            amounts = extract_amounts_from_line(line_str)
            if not amounts:
                continue

            # Phát hiện dòng tổng hợp 3 cột chuẩn Hóa đơn GTGT Việt Nam: (Tiền trước thuế, Tiền thuế GTGT, Cộng tiền thanh toán)
            if len(amounts) >= 3:
                a_val, b_val, c_val = amounts[-3], amounts[-2], amounts[-1]
                if a_val >= 1000 and b_val >= 100 and c_val >= 1000 and abs((a_val + b_val) - c_val) <= 10:
                    vat_summary_triples.append((a_val, b_val, c_val))

            if re.search(r"(?:tam\s*tinh|cong\s*tien\s*hang|tien\s*hang|tong\s*tien\s*hang|sub\s*ttl|subtotal|sub\s*total|total\s*bf\.?\s*tax|totalbftax)", line_norm):
                scanned_subtotals.extend(amounts)
            elif re.search(r"(?:total\s*vat|vat|thue\s*gtgt|thue|pb1\b|tax\b)", line_norm) and "af.tax" not in line_norm and "aftax" not in line_norm:
                scanned_vats.extend(amounts)
            elif (
                re.search(r"(?:tong\s*cong|tong\s*tien|thanh\s*toan|phai\s*(?:t\.?\s*toan|tra|tt)|khach\s*phai|tc\b|te\s*:|tong\b|total\s*af\.?\s*tax|total\b)", line_norm)
                and "total qty" not in line_norm
                and "total net" not in line_norm
                and not _payment_tender_skip_re.search(line_norm)
            ):
                scanned_totals.extend(amounts)
            elif re.search(r"(?:giam\s*gia|da\s*giam|ba\s*giam|chiet\s*khau|km\b|khuyen\s*mai|voucher|coupon|disc(?:ount)?)", line_norm):
                scanned_discounts.extend(amounts)

        item_totals = [it.total_price for it in data.items if it.total_price is not None and it.total_price > 0]
        sum_items = sum(item_totals) if item_totals else 0

        # Chặn tuyệt đối SĐT / Hotline / MST / Mã vạch bị nhận nhầm làm số tiền trước khi kiểm tra grounding
        if is_non_monetary_value(data.total_cost):
            data.total_cost = None
        if is_non_monetary_value(data.subtotal):
            data.subtotal = None
        if is_non_monetary_value(data.discount):
            data.discount = None
        if is_non_monetary_value(data.vat_amount):
            data.vat_amount = None

        total_grounded = is_grounded(data.total_cost)
        subtotal_grounded = is_grounded(data.subtotal)
        discount_grounded = is_grounded(data.discount)
        vat_grounded = is_grounded(data.vat_amount)

        # (a) Kiểm tra Discount
        has_discount_kw = bool(
            re.search(r"(?:giam\s*gia|da\s*giam|ba\s*giam|chiet\s*khau|km\b|khuyen\s*mai|voucher|coupon|disc(?:ount)?)", _strip_accents(raw_ocr_text).lower())
        )
        if data.discount is not None:
            if not discount_grounded or not has_discount_kw:
                data.discount = scanned_discounts[0] if (scanned_discounts and has_discount_kw) else None

        # (b) Kiểm tra VAT (chặn VAT ảo giác hoặc VAT vô lý >= 35% Tổng thanh toán)
        has_vat_kw = bool(
            re.search(r"(?:vat|thue\s*gtgt|thue|pb1\b|tax\b)", _strip_accents(raw_ocr_text).lower())
        )
        if data.vat_amount is not None:
            is_absurd_vat = bool(data.total_cost and data.total_cost > 0 and data.vat_amount >= int(0.35 * data.total_cost))
            if not vat_grounded or not has_vat_kw or is_absurd_vat:
                valid_vats = [v for v in scanned_vats if not (data.total_cost and v >= int(0.35 * data.total_cost))]
                data.vat_amount = valid_vats[0] if (valid_vats and has_vat_kw) else None

        # (c) Chặn ảo giác toán học đối với Subtotal:
        # - Nếu subtotal do LLM sinh ra KHÔNG TỒN TẠI trong văn bản raw_ocr_text (ảo giác):
        #   chỉ được khôi phục nếu có con số tạm tính thực tế nằm trên văn bản OCR (scanned_subtotals
        #   hoặc sum_items khi sum_items thực sự tồn tại trên raw_ocr_text); ngược lại BẮT BUỘC đặt subtotal = None.
        # - TUYỆT ĐỐI KHÔNG tự động ép subtotal = sum_items nếu sum_items không khớp với bất kỳ con số nào trên OCR!
        if not subtotal_grounded:
            if scanned_subtotals:
                data.subtotal = scanned_subtotals[0]
            elif sum_items > 0 and is_grounded(sum_items):
                data.subtotal = sum_items
            elif (
                sum_items > 0
                and data.discount
                and data.total_cost
                and is_grounded(data.discount)
                and is_grounded(data.total_cost)
                and abs((sum_items - data.discount + (data.vat_amount or 0)) - data.total_cost) <= 10
            ):
                data.subtotal = sum_items
            else:
                data.subtotal = None

        # (d) Khôi phục Total Cost nếu bị trống (None) hoặc bị ảo giác
        if data.total_cost is None or not total_grounded:
            disc = data.discount or 0
            vat = data.vat_amount or 0
            sub = data.subtotal or (sum_items if (sum_items > 0 and is_grounded(sum_items)) else 0)
            expected_total = (sub - disc + vat) if sub > 0 else 0

            best_candidate = None
            if scanned_totals:
                for c in scanned_totals:
                    if expected_total > 0 and abs(c - expected_total) <= 1000:
                        best_candidate = c
                        break
                if best_candidate is None and sum_items > 0:
                    for c in scanned_totals:
                        if abs(c - sum_items) <= 1000:
                            best_candidate = c
                            break
                if best_candidate is None:
                    best_candidate = scanned_totals[-1]
            elif data.total_cost is not None and expected_total > 0 and is_grounded(expected_total):
                best_candidate = expected_total
            elif data.total_cost is not None and sum_items > 0 and is_grounded(sum_items):
                best_candidate = sum_items
            elif data.total_cost is None and sum_items > 0 and len(data.items) >= 2:
                # Khi OCR mất dòng 'Tổng cộng' nhưng đã bóc đủ >= 2 mặt hàng có thành tiền hợp lệ
                best_candidate = sum_items - disc + vat if (sum_items - disc + vat) > 0 else sum_items

            if best_candidate is not None:
                data.total_cost = best_candidate
            elif data.total_cost is not None and data.total_cost <= 0:
                data.total_cost = None
            # Nếu không tìm thấy ứng viên thay thế tốt hơn trên OCR, giữ lại số LLM trích xuất được
            # để check_hallucination() gắn cờ WARNING cho người dùng kiểm duyệt thay vì xóa trắng về 0 đ.

        # (e) Nếu subtotal chưa có mà trên OCR có dòng tạm tính rõ ràng thì lấy từ dòng tạm tính;
        # tuyệt đối không tự suy diễn subtotal nếu không có đối chứng trên OCR
        if data.subtotal is None and scanned_subtotals:
            data.subtotal = scanned_subtotals[0]

        # (f) Khôi phục tự sửa lỗi toán học LSS (Arithmetic Self-Correction) khi có dòng tổng hợp 3 cột GTGT (a + b = c)
        if vat_summary_triples:
            sub_tri, vat_tri, tot_tri = vat_summary_triples[-1]
            curr_sub = data.subtotal or 0
            curr_vat = data.vat_amount or 0
            curr_tot = data.total_cost or 0
            if curr_tot == 0 or curr_tot == sub_tri or abs((curr_sub + curr_vat) - curr_tot) > 100:
                data.subtotal = sub_tri
                data.vat_amount = vat_tri
                data.total_cost = tot_tri

        # (g) Khôi phục tự sửa lỗi toán học LSS trên hóa đơn bán lẻ khi Subtotal - Discount + VAT khớp chính xác một số trong scanned_totals
        sub_cand = data.subtotal or (scanned_subtotals[0] if scanned_subtotals else 0)
        if sub_cand > 0 and scanned_totals:
            disc_cand = data.discount if (data.discount is not None) else (scanned_discounts[0] if (scanned_discounts and has_discount_kw) else 0)
            vat_cand = data.vat_amount if (data.vat_amount is not None) else (scanned_vats[0] if (scanned_vats and has_vat_kw) else 0)
            expected_tot = sub_cand - disc_cand + vat_cand
            for c_tot in scanned_totals:
                if expected_tot > 0 and abs(c_tot - expected_tot) <= 10:
                    if data.total_cost != c_tot or data.subtotal != sub_cand:
                        data.subtotal = sub_cand
                        if disc_cand > 0 and data.discount is None:
                            data.discount = disc_cand
                        if vat_cand > 0 and data.vat_amount is None:
                            data.vat_amount = vat_cand
                        data.total_cost = c_tot
                    break

        # (h) Khôi phục đối chứng cấu trúc & danh sách mặt hàng LSS (Grounded Structural & Item Self-Correction)
        from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
        from receipt_extraction.ocr.base import OCRResult

        ref_data, _ = RegexBaselineExtractor().extract(OCRResult(engine_name="lss_grounding", raw_text=raw_ocr_text))

        # Trích xuất đối chứng bổ sung cho Hóa đơn GTGT song ngữ Việt - Anh
        for raw_ln in raw_ocr_text.splitlines():
            ln_clean = raw_ln.strip()
            if not ln_clean:
                continue
            # Tên công ty bán hàng (ưu tiên dòng CÔNG TY đầu tiên trên hóa đơn GTGT, loại trừ bảng 4 cột Purchase Note có nhiều cụm Công ty)
            if re.search(r"CÔNG\s*TY|CONG\s*TY", ln_clean, flags=re.IGNORECASE):
                if len(re.findall(r"(?:công\s*ty|cong\s*ty|céng\s*ty|doanh\s*nghiệp)", ln_clean, flags=re.IGNORECASE)) < 2:
                    if not re.search(r"người\s*mua|tên\s*đơn\s*vị|company's\s*name|đơn\s*vị\s*mua|cung\s*cấp\s*giải\s*pháp|phát\s*hành\s*bởi", ln_clean, flags=re.IGNORECASE):
                        m_co = re.search(r"((?:CÔNG\s*TY|CONG\s*TY)[^\(\)|]+)", ln_clean, flags=re.IGNORECASE)
                        if m_co and (not data.seller_name or len(data.seller_name) < 10 or "HOA DON" in data.seller_name.upper()):
                            cand_co = re.sub(r"\s+HOA\s+DON.*$", "", m_co.group(1).strip(), flags=re.IGNORECASE).strip()
                            if len(cand_co) >= 10:
                                data.seller_name = cand_co
            # Địa chỉ người bán (dòng Địa chỉ đầu tiên)
            if data.seller_address is None:
                m_addr = re.search(r"(?:Địa\s*ch[ỉi]|Dia\s*ch[ỉi])(?:\s*\(Address\))?\s*[:\-]?\s*(.+)$", ln_clean, flags=re.IGNORECASE)
                if m_addr:
                    addr_v = re.sub(r"[\)\}\sÑ4]+$", "", m_addr.group(1).strip()).strip()
                    if len(addr_v) >= 10:
                        data.seller_address = addr_v
            # Mã số thuế người bán (dòng MST đầu tiên)
            if data.tax_id is None:
                m_tax = re.search(r"(?:Mã\s*s[ốé]\s*thuế|Ma\s*so\s*thue|MST)(?:\s*\(Tax\s*code\))?\s*[:\-]?\s*([0-9\s\-]{10,18})", ln_clean, flags=re.IGNORECASE)
                if m_tax:
                    t_clean = re.sub(r"\s+", "", m_tax.group(1)).strip("-")
                    if 10 <= len(t_clean) <= 14:
                        data.tax_id = t_clean
            # Số hóa đơn GTGT
            if data.invoice_number is None or len(str(data.invoice_number)) < 4:
                m_inv = re.search(r"(?:Số\s*\(No\.?\)|Số\s*hóa\s*đơn|[$sS][0ốé]\s*[;:])\s*[:;]?\s*(\d{6,8})\b", ln_clean, flags=re.IGNORECASE)
                if m_inv:
                    data.invoice_number = m_inv.group(1).strip()
            # Ngày tháng năm hóa đơn GTGT hoặc ký ngày
            if data.timestamp is None:
                m_ky = re.search(r"(?:Ký\s*ngày|Ky\s*ngay)\s*[:\-]?\s*(\d{2}/\d{2}/\d{4}(?:\s+\d{2}:\d{2}:\d{2})?)", ln_clean, flags=re.IGNORECASE)
                if m_ky:
                    data.timestamp = m_ky.group(1).strip()
                else:
                    m_dt = re.search(r"(?:Ngày|Ngay)(?:\s*\(Date\))?\s*(\d{1,2})\s*tháng(?:\s*\(month\))?\s*(\d{1,2})\s*năm(?:\s*\(year\))?\s*(\d{4})", ln_clean, flags=re.IGNORECASE)
                    if m_dt:
                        data.timestamp = f"{int(m_dt.group(1)):02d}/{int(m_dt.group(2)):02d}/{m_dt.group(3)}"
            # Điện thoại trên hóa đơn GTGT
            if data.seller_phone is None:
                m_ph = re.search(r"(?:Điện\s*thoại|Dien\s*thoai)\s*[:\-]?\s*(0\d[\d\.\s]{7,13}\d)", ln_clean, flags=re.IGNORECASE)
                if m_ph:
                    data.seller_phone = m_ph.group(1).strip()
            # Hình thức thanh toán trên hóa đơn GTGT
            if data.payment_method is None:
                m_pm = re.search(r"Hình\s*thức\s*thanh\s*toán(?:\s*\(Payment\s*method\))?\s*[:\-]?\s*([^\sS]+(?:\s+[^\sS]+){0,2})", ln_clean, flags=re.IGNORECASE)
                if m_pm:
                    pm_v = re.sub(r"\s*Số\s*tài\s*khoản.*$", "", m_pm.group(1).strip(), flags=re.IGNORECASE).strip()
                    if pm_v:
                        data.payment_method = pm_v

        # Khôi phục các trường đơn bị thiếu hoặc bị cắt cụt từ ref_data (Regex Grounded Verifier)
        if (not data.seller_name or (ref_data.seller_name and len(data.seller_name) < len(ref_data.seller_name) and ref_data.seller_name.startswith(data.seller_name))):
            if ref_data.seller_name and "HOA DON" not in ref_data.seller_name.upper():
                data.seller_name = ref_data.seller_name
        for sc_field in ("seller_address", "seller_phone", "tax_id", "invoice_number", "payment_method", "cash_received", "change_returned"):
            curr_v = getattr(data, sc_field, None)
            ref_v = getattr(ref_data, sc_field, None)
            if curr_v is None and ref_v is not None:
                setattr(data, sc_field, ref_v)

        # Khôi phục đầy đủ giờ:phút:giây cho timestamp nếu LLM chỉ trích xuất phần ngày dd/mm/yyyy
        if ref_data.timestamp:
            if data.timestamp is None or (len(data.timestamp) <= 10 and len(ref_data.timestamp) > 10 and ref_data.timestamp.startswith(data.timestamp)):
                data.timestamp = ref_data.timestamp

        # Xóa Giảm giá vô lý < 500đ (vd: LLM nhầm 'Tổng SL sản phẩm: 28' thành Giảm giá = 28đ)
        if data.discount is not None and 0 < data.discount < 500:
            data.discount = None

        # Khôi phục total_cost khi LLM sinh số ảo giác không tồn tại trong văn bản OCR (vd: 245.000 / 252.772) còn Regex bắt đúng số có trong OCR (253.000)
        if (
            raw_ocr_text
            and data.total_cost is not None
            and not is_grounded(data.total_cost)
            and ref_data.total_cost is not None
            and ref_data.total_cost > 0
            and is_grounded(ref_data.total_cost)
        ):
            data.total_cost = ref_data.total_cost

        # Chặn lỗi LLM tự bịa Giảm giá bằng đúng Tổng tiền (vd: discount=253.000, total_cost=1.250 khi hóa đơn KHÔNG có dòng Giảm giá/KM)
        if data.discount is not None and data.discount > 0 and raw_ocr_text:
            ocr_low_disc = _strip_accents(raw_ocr_text).lower()
            has_disc_kw = bool(
                re.search(r"\b(?:giam\s*gia|da\s*giam|a\s*giam|chiet\s*khau|khuyen\s*mai|km|voucher|discount|ck)\b", ocr_low_disc)
            )
            if not has_disc_kw and (data.total_cost is None or data.discount >= data.total_cost * 2):
                if data.total_cost is not None and data.discount > data.total_cost and ref_data.total_cost and abs(ref_data.total_cost - data.discount) <= 500:
                    data.total_cost = ref_data.total_cost
                data.discount = None

        # Loại bỏ số điện thoại giả (placeholder ảo giác như 0987654321 / 0123456789 khi dòng Tel: bị bỏ trống)
        if data.seller_phone:
            ph_digits = re.sub(r"[^\d]", "", str(data.seller_phone))
            if ph_digits in ("0987654321", "0123456789", "0901234567", "0000000000", "1234567890"):
                data.seller_phone = None

        # Sửa lỗi LLM đảo ngược cột Đơn giá (vd: 34.300 hoặc 20.8) sang cột Số lượng (SL) trên hóa đơn siêu thị 'Đơn giá | SL | T.Tiền'
        for it in data.items:
            if (
                it.quantity is not None
                and it.quantity >= 1000
                and it.total_price is not None
                and it.total_price > 0
                and (it.unit_price is None or it.unit_price <= 100)
            ):
                est_qty = float(it.total_price) / float(it.quantity)
                if 0.01 <= est_qty <= 500.0:
                    qty_clean = float(int(round(est_qty))) if abs(est_qty - round(est_qty)) < 0.02 else round(est_qty, 3)
                    if abs(qty_clean * float(it.quantity) - float(it.total_price)) <= 500.0:
                        it.unit_price = int(round(it.quantity))
                        it.quantity = qty_clean
            elif (
                # Trường hợp LLM đọc '20.800  1  20.800' thành quantity=20.8 (float) và unit_price=1 -> bị chuẩn hóa thành 1000
                it.quantity is not None
                and it.quantity >= 2.0
                and not float(it.quantity).is_integer()
                and it.unit_price is not None
                and it.unit_price >= 1000
                and it.unit_price % 1000 == 0
                and 1 <= (it.unit_price // 1000) <= 50
                and it.total_price is not None
                and it.total_price > 0
                and not re.search(r"/\s*kg\b|\bkg\b", it.item_name or "", flags=re.IGNORECASE)
            ):
                cand_qty = float(it.unit_price // 1000)
                cand_up = int(round(float(it.quantity) * 1000.0))
                if abs(cand_qty * cand_up - float(it.total_price)) <= 500.0:
                    it.quantity = cand_qty
                    it.unit_price = cand_up
            elif (
                (it.unit_price is None or it.unit_price == 0)
                and it.quantity is not None
                and 0.0 < it.quantity < 1000.0
                and it.total_price is not None
                and it.total_price > 0
            ):
                it.unit_price = int(round(float(it.total_price) / float(it.quantity)))

        # Kiểm định LSS trên danh sách mặt hàng (Items Arithmetic & Name Grounding)
        is_purchase_note = any((it.item_name or "").startswith("Article ") for it in ref_data.items)
        curr_items_sum = sum((it.total_price or 0) for it in data.items)

        # Phát hiện lỗi LLM lặp cùng 1 tên món (vd: 'sữa chua nếp cẩm vnm') cho >= 4 dòng khác đơn giá
        _repeated_name_hallucination = False
        if len(data.items) >= 4:
            _core_names: Dict[str, set] = {}
            for it in data.items:
                c_nm = re.sub(r"^(?:hop|cai|goi|gio|chai|lon|bich)\s+", "", _strip_accents((it.item_name or "").strip()).lower()).strip()
                if len(c_nm) >= 5:
                    _core_names.setdefault(c_nm, set()).add(it.unit_price or 0)
            if any(len(prices) >= 3 for prices in _core_names.values()):
                _repeated_name_hallucination = True

        has_corrupted_item = (not is_purchase_note) and (
            _repeated_name_hallucination
            or any(
                len((it.item_name or "").strip()) < 2
                or not re.search(r"[A-Za-zÀ-ỹ]", it.item_name or "")
                or bool(re.match(r"^vat\s*\d{1,2}\s*%?$", (it.item_name or "").strip(), flags=re.IGNORECASE))
                or bool(re.search(r"\d{2,3}[\.,]\d{3}", it.item_name or ""))
                or (it.quantity is not None and it.unit_price is not None and it.total_price is not None and abs(it.quantity * it.unit_price - it.total_price) > 100)
                for it in data.items
            )
        )
        target_items_sum = (
            data.subtotal
            if (data.subtotal is not None and data.subtotal > 0)
            else (data.total_cost if (data.total_cost is not None and data.total_cost > 0 and not data.discount and not data.vat_amount) else None)
        )
        items_sum_mismatch = (not is_purchase_note) and (
            target_items_sum is not None and curr_items_sum > 0 and abs(curr_items_sum - target_items_sum) > 1000
        )

        if (not data.items or has_corrupted_item or items_sum_mismatch or is_purchase_note) and ref_data.items:
            ref_sum = sum((it.total_price or 0) for it in ref_data.items)
            # Chỉ ghi đè danh sách mặt hàng của LLM bằng Regex khi:
            # - LLM không trích xuất được món nào / có món bị hỏng / là Purchase Note, HOẶC
            # - Regex khớp toán học với subtotal/total_cost tốt hơn rõ rệt và không làm giảm số lượng mặt hàng hợp lệ.
            regex_matches_target = (target_items_sum is not None and abs(ref_sum - target_items_sum) <= 1000)
            llm_matches_target = (target_items_sum is not None and abs(curr_items_sum - target_items_sum) <= 1000)
            if is_purchase_note or not data.items or has_corrupted_item or (regex_matches_target and not llm_matches_target and len(ref_data.items) >= len(data.items)):
                data.items = ref_data.items

        # Đối chiếu bổ sung Giá gốc (original_price) và khôi phục cặp (SL, Đơn giá) chính xác khi LLM gộp SL=1, Đơn giá=Thành tiền
        if data.items and ref_data.items:
            used_ref_idxs = set()
            for it in data.items:
                if it.total_price is None or it.total_price <= 0:
                    continue
                for r_idx, r_it in enumerate(ref_data.items):
                    if r_idx in used_ref_idxs or r_it.total_price != it.total_price:
                        continue
                    # Nếu ref có (SL, Đơn giá) chi tiết hơn và khớp toán học SL * Đơn giá == Thành tiền
                    if (
                        r_it.quantity is not None
                        and r_it.unit_price is not None
                        and r_it.unit_price > 0
                        and abs(r_it.quantity * r_it.unit_price - r_it.total_price) <= 100
                    ):
                        if (it.quantity is None or it.quantity == 1.0) and r_it.quantity > 1.0 and it.unit_price == it.total_price:
                            it.quantity = r_it.quantity
                            it.unit_price = r_it.unit_price
                    if it.original_price is None and r_it.original_price is not None:
                        it.original_price = r_it.original_price
                    used_ref_idxs.add(r_idx)
                    break

        # Khôi phục mặt hàng viết tắt đơn vị 'k' (ví dụ: 'Lau Thai hai san 1 180k 180k') khi ref_data.items chưa bắt được
        if not data.items or has_corrupted_item or items_sum_mismatch:
            from receipt_extraction.schemas.receipt import ReceiptItem
            k_items: List[ReceiptItem] = []
            for raw_ln in raw_ocr_text.splitlines():
                m_k = re.match(r"^([A-Za-zÀ-ỹ0-9\s]{3,35}?)\s+(\d{1,2})\s+(\d{1,4})[kK]\s+(\d{1,4})[kK]\s*$", raw_ln.strip())
                if m_k:
                    nm_k = m_k.group(1).strip()
                    qty_k = float(m_k.group(2))
                    up_k = int(m_k.group(3)) * 1000
                    tp_k = int(m_k.group(4)) * 1000
                    if abs(qty_k * up_k - tp_k) <= 1000:
                        k_items.append(ReceiptItem(item_name=nm_k, quantity=qty_k, unit_price=up_k, total_price=tp_k))
            if k_items:
                data.items = k_items

        # Khôi phục Tạm tính (subtotal) khi hóa đơn có Giảm giá / VAT nhưng LLM gán nhầm subtotal == total_cost
        if recover_math and data.items and data.total_cost is not None and data.total_cost > 0:
            item_totals_final = [it.total_price for it in data.items if it.total_price is not None]
            if item_totals_final and len(item_totals_final) == len(data.items):
                sum_items_final = sum(item_totals_final)
                disc_v = data.discount or 0
                vat_v = data.vat_amount or 0
                if (disc_v > 0 or vat_v > 0) and sum_items_final > 0:
                    if abs((sum_items_final - disc_v + vat_v) - data.total_cost) <= 500:
                        if (
                            data.subtotal is None
                            or data.subtotal == data.total_cost
                            or abs((data.subtotal - disc_v + vat_v) - data.total_cost) > 1000
                        ):
                            data.subtotal = sum_items_final

    # ==========================================================================
    # TẦNG 4: 3 BẤT BIẾN KẾ TOÁN TỔNG QUÁT (KHÔNG HARDCODE TÊN QUÁN)
    # ==========================================================================
    # Chặn tổng tiền nhiễu < 500 VNĐ
    if data.total_cost is not None and data.total_cost < 500:
        data.total_cost = None

    # Bất biến 1 (Dòng món): tự tính unit_price nếu thiếu; kiểm tra |q*u - t| <= max(100, 1%*t)
    items_inv1_ok = bool(data.items)
    for it in data.items:
        if it.unit_price is None and it.quantity is not None and it.quantity > 0 and it.total_price is not None and it.total_price >= 500:
            it.unit_price = int(round(float(it.total_price) / float(it.quantity)))
        if (
            it.quantity is None
            or it.quantity <= 0
            or it.unit_price is None
            or it.total_price is None
            or it.total_price < 500
            or abs(float(it.quantity) * float(it.unit_price) - float(it.total_price)) > max(100.0, 0.01 * float(it.total_price))
        ):
            items_inv1_ok = False

    # Bất biến 2 (Tổng đơn): S_calc = sum(item.total_price) - discount + vat
    disc_inv = data.discount or 0
    vat_inv = data.vat_amount or 0
    s_calc = sum((it.total_price or 0) for it in data.items) - disc_inv + vat_inv if data.items else 0
    if (data.total_cost is None or data.total_cost < 500) and items_inv1_ok and s_calc >= 500:
        data.total_cost = int(s_calc)

    # Bất biến 3 (Thanh toán): T_pay = cash_received - change_returned
    if (
        data.cash_received is not None
        and data.change_returned is not None
        and data.cash_received > data.change_returned >= 0
    ):
        t_pay = int(data.cash_received - data.change_returned)
        if t_pay >= 500 and s_calc >= 500 and abs(t_pay - s_calc) <= max(100, int(round(0.01 * s_calc))):
            if data.total_cost is None or data.total_cost < 500 or abs(data.total_cost - s_calc) > max(100, int(round(0.01 * s_calc))):
                data.total_cost = t_pay

    return data


def passes_three_accounting_invariants(data: ReceiptData) -> bool:
    """Kiểm tra nhanh điều kiện Bỏ qua Zoom-Crop: có seller_name, total_cost >= 500, đạt Bất biến 1 + (2 hoặc 3)."""
    if not (data.seller_name and data.seller_name.strip()):
        return False
    if data.total_cost is None or data.total_cost < 500:
        return False
    if not data.items:
        return False

    for it in data.items:
        if (
            it.quantity is None
            or it.quantity <= 0
            or it.unit_price is None
            or it.total_price is None
            or it.total_price < 500
        ):
            return False
        if abs(float(it.quantity) * float(it.unit_price) - float(it.total_price)) > max(100.0, 0.01 * float(it.total_price)):
            return False

    s_calc = sum((it.total_price or 0) for it in data.items) - (data.discount or 0) + (data.vat_amount or 0)
    inv2_ok = abs(s_calc - data.total_cost) <= max(100, int(round(0.01 * data.total_cost)))

    inv3_ok = False
    if (
        data.cash_received is not None
        and data.change_returned is not None
        and data.cash_received > data.change_returned >= 0
    ):
        t_pay = int(data.cash_received - data.change_returned)
        inv3_ok = abs(t_pay - data.total_cost) <= 100

    return inv2_ok or inv3_ok


# ==============================================================================
# MỞ RỘNG TƯƠNG THÍCH NGƯỢC CHO AGENTIC ZOOM (BƯỚC 3.3)
# ==============================================================================

from dataclasses import dataclass, field as dc_field


@dataclass
class ValidationAnomaly:
    """Mô tả chi tiết một điểm dị thường dẫn đường cho vòng lặp Agentic Zoom."""
    code: str
    field_name: Optional[str]
    reason: str
    severity: ValidationSeverity = ValidationSeverity.WARNING
    keywords: List[str] = dc_field(default_factory=list)
    suspect_bboxes: List[Tuple[int, int, int, int]] = dc_field(default_factory=list)
    line_indices: List[int] = dc_field(default_factory=list)
    used_fallback_region: bool = False


_TOTAL_NEARBY_KEYWORDS = (
    "tong cong",
    "tong tien",
    "thanh toan",
    "phai t.toan",
    "phai tra",
    "total",
    "tam tinh",
    "subtotal",
    "tong",
)

_HEADER_NEARBY_KEYWORDS = (
    "cua hang",
    "sieu thi",
    "cong ty",
    "dia chi",
    "mst",
    "ma so thue",
    "sdt",
    "dien thoai",
    "so hd",
    "invoice",
)


def _match_suspect_lines_for_issue(
    issue: ValidationIssue,
    data: ReceiptData,
    ocr_lines: List[Any],
    image_size: Optional[Tuple[int, int]] = None,
) -> Tuple[List[Tuple[int, int, int, int]], List[int], List[str], bool]:
    """Truy ngược danh sách `bbox` nghi vấn trên `ocr_lines` cho một lỗi kiểm định.

    Nếu là lỗi `TOTAL_COST` / số học mà không khớp trực tiếp `bbox` nào, tự động tìm dòng có
    từ khóa lân cận (`tổng`, `cộng`, `thanh toán`, `total`, `tiền`) hoặc fallback về vùng
    30% phía dưới hóa đơn.
    """
    bboxes: List[Tuple[int, int, int, int]] = []
    indices: List[int] = []
    keywords: List[str] = []
    used_fallback = False

    field = (issue.field_name or "").lower().strip()
    code = (issue.code or "").upper().strip()

    # 1. Xác định bộ từ khóa tìm kiếm theo loại trường
    if field.startswith("items["):
        m_idx = re.search(r"items\[(\d+)\]", field)
        if m_idx:
            idx = int(m_idx.group(1))
            if 0 <= idx < len(data.items):
                it = data.items[idx]
                if it.item_name:
                    toks = [t for t in re.findall(r"[a-z0-9]{2,}", _strip_accents(it.item_name).lower())]
                    keywords.extend(toks[:4])
                if it.total_price is not None:
                    keywords.append(str(it.total_price))
                if it.unit_price is not None:
                    keywords.append(str(it.unit_price))
    elif field in ("total_cost", "subtotal", "vat_amount", "discount") or "TOTAL" in code or "MATH" in code:
        keywords.extend(_TOTAL_NEARBY_KEYWORDS)
        if data.total_cost is not None:
            keywords.append(str(data.total_cost))
        if data.subtotal is not None:
            keywords.append(str(data.subtotal))
    elif field == "timestamp" or "TIMESTAMP" in code:
        keywords.extend(["ngay", "date", "time", "gio", "202", "/"])
    else:
        keywords.extend(_HEADER_NEARBY_KEYWORDS)

    # 2. Quét trên ocr_lines để bắt các dòng khớp từ khóa và có bbox
    _is_total_issue = field in ("total_cost", "subtotal", "vat_amount", "discount") or "TOTAL" in code or "MATH" in code
    for i, ln in enumerate(ocr_lines or []):
        ln_text = getattr(ln, "text", "") or ""
        ln_norm = _strip_accents(ln_text).lower()
        ln_digits = re.sub(r"[^\d]", "", ln_text)
        bb = getattr(ln, "bounding_box", None)

        # Tránh cắt nhầm dòng tiêu đề bảng ('Tên hàng SL ĐVT Đơn giá Thành tiền') hoặc 'Tel:' khi đang tìm vùng Tổng tiền
        if _is_total_issue and any(hdr in ln_norm for hdr in ("ten hang", "don gia", "hoa don ban hang", "hotline", "tel:", "tong dai")):
            continue

        matched = False
        for kw in keywords:
            if kw.isdigit():
                if kw in ln_digits:
                    matched = True
                    break
            elif kw in ln_norm:
                matched = True
                break

        if matched:
            indices.append(i)
            if bb is not None:
                tup = bb.box_tuple if hasattr(bb, "box_tuple") else tuple(bb)
                if tup not in bboxes:
                    bboxes.append(tup)

    # Với lỗi Tổng tiền / số học, ưu tiên dòng khớp nằm gần cuối hóa đơn thay vì dòng ở đầu trang
    if _is_total_issue and len(bboxes) > 1:
        bboxes.reverse()
        indices.reverse()

    # 3. Fallback vùng hình học nếu không tìm được bbox trực tiếp
    if not bboxes:
        # Ước lượng kích thước ảnh nếu caller không truyền
        if image_size is not None:
            img_w, img_h = int(image_size[0]), int(image_size[1])
        else:
            all_bbs = [getattr(ln, "bounding_box", None) for ln in (ocr_lines or []) if getattr(ln, "bounding_box", None) is not None]
            if all_bbs:
                img_w = max(b.x_max for b in all_bbs)
                img_h = max(b.y_max for b in all_bbs)
            else:
                img_w, img_h = 0, 0

        if img_w > 0 and img_h > 0:
            if field in ("total_cost", "subtotal", "vat_amount", "discount", "cash_received", "change_returned") or "TOTAL" in code or "MATH" in code:
                # Fallback vùng 35% phía dưới hóa đơn (khu vực tổng cộng / tiền thối)
                bboxes.append((0, int(round(img_h * 0.65)), img_w, img_h))
                used_fallback = True
            elif field in ("seller_name", "seller_address", "seller_phone", "tax_id", "invoice_number"):
                # Fallback vùng 25% phía trên hóa đơn (khu vực tên cửa hàng / header)
                bboxes.append((0, 0, img_w, int(round(img_h * 0.25))))
                used_fallback = True
            elif field.startswith("items["):
                # Fallback vùng thân giữa hóa đơn (25% - 80%)
                bboxes.append((0, int(round(img_h * 0.25)), img_w, int(round(img_h * 0.80))))
                used_fallback = True

    return bboxes, indices, keywords, used_fallback


def detect_validation_anomalies(
    data: ReceiptData,
    ocr_result: Any,
    image_size: Optional[Tuple[int, int]] = None,
    confidence_threshold: float = 0.65,
) -> Tuple[List[ValidationIssue], bool, List[ValidationAnomaly]]:
    """Mở rộng tương thích ngược của `validate_receipt_data(...)` dành cho Agentic Zoom.

    Trả về `(issues, is_valid, anomalies)`:
    - `issues`, `is_valid`: giữ nguyên 100% logic của `validate_receipt_data`.
    - `anomalies`: danh sách điểm dị thường (lệch toán học, thiếu `total_cost`, sai ngày,
      hoặc dòng OCR có `confidence < confidence_threshold`) kèm `suspect_bboxes` và
      cơ chế fallback vùng 30% phía dưới cho `TOTAL_COST`.
    """
    raw_text = getattr(ocr_result, "raw_text", "") if ocr_result is not None else ""
    ocr_lines = getattr(ocr_result, "lines", []) if ocr_result is not None else []

    issues, is_valid = validate_receipt_data(data, raw_ocr_text=raw_text)
    anomalies: List[ValidationAnomaly] = []

    # 1. Chuyển các lỗi/cảnh báo kiểm định nghiệp vụ & toán học thành ValidationAnomaly
    for iss in issues:
        is_actionable = (
            iss.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING)
            or iss.code == "SUSPICIOUS_TIMESTAMP_FORMAT"
        )
        if not is_actionable:
            continue
        bboxes, line_idxs, kws, used_fb = _match_suspect_lines_for_issue(
            iss, data, ocr_lines, image_size=image_size
        )
        anomalies.append(
            ValidationAnomaly(
                code=iss.code,
                field_name=iss.field_name,
                reason=iss.message,
                severity=iss.severity,
                keywords=kws,
                suspect_bboxes=bboxes,
                line_indices=line_idxs,
                used_fallback_region=used_fb,
            )
        )

    # 2. Quét thêm các dòng OCR có độ tin cậy thấp (confidence < confidence_threshold)
    for idx, ln in enumerate(ocr_lines or []):
        conf = getattr(ln, "confidence", 1.0)
        if conf is not None and float(conf) < float(confidence_threshold):
            bb = getattr(ln, "bounding_box", None)
            ln_bboxes = [bb.box_tuple] if (bb is not None and hasattr(bb, "box_tuple")) else []
            anomalies.append(
                ValidationAnomaly(
                    code="LOW_OCR_CONFIDENCE",
                    field_name=f"ocr_line[{idx}]",
                    reason=f"Dòng OCR '{getattr(ln, 'text', '')}' có độ tin cậy thấp ({float(conf):.2f} < {confidence_threshold:.2f}).",
                    severity=ValidationSeverity.WARNING,
                    keywords=[getattr(ln, "text", "")],
                    suspect_bboxes=ln_bboxes,
                    line_indices=[idx],
                    used_fallback_region=False,
                )
            )

    return issues, is_valid, anomalies

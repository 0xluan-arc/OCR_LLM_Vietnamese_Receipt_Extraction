"""Unit tests cho module kiểm định nghiệp vụ (Validator) và chống Hallucination."""

import pytest
from receipt_extraction.schemas.receipt import (
    ReceiptData,
    ReceiptItem,
    ValidationSeverity
)
from receipt_extraction.validation.receipt_validator import (
    validate_receipt_data,
    validate_arithmetic_consistency,
    check_hallucination
)
from receipt_extraction.extraction.llm_extractor import (
    LLMExtractor,
    LLMNotConfiguredError
)


def test_validator_missing_total_cost():
    """Kiểm tra báo lỗi khi hóa đơn không trích xuất được tổng tiền."""
    data = ReceiptData(seller_name="Cửa hàng A")
    issues, is_valid = validate_receipt_data(data, raw_ocr_text="Cửa hàng A")
    
    assert is_valid is False
    codes = [issue.code for issue in issues]
    assert "MISSING_TOTAL_COST" in codes


def test_validator_arithmetic_consistency_valid():
    """Kiểm tra khi các phép tính số học khớp chuẩn xác."""
    data = ReceiptData(
        seller_name="Circle K",
        subtotal=85000,
        discount=5000,
        vat_amount=6400,
        total_cost=86400  # 85000 - 5000 + 6400 = 86400
    )
    issues = validate_arithmetic_consistency(data)
    assert len(issues) == 0


def test_validator_arithmetic_consistency_mismatch():
    """Kiểm tra khi phép tính số học bị sai lệch lớn."""
    data = ReceiptData(
        seller_name="Circle K",
        subtotal=85000,
        discount=0,
        vat_amount=0,
        total_cost=100000  # Lệch 15.000 so với subtotal
    )
    issues = validate_arithmetic_consistency(data)
    codes = [issue.code for issue in issues]
    assert "ARITHMETIC_MISMATCH_TOTAL" in codes


def test_validator_hallucination_detection():
    """Kiểm tra phát hiện trường dữ liệu bịa (không xuất hiện trong văn bản OCR)."""
    data = ReceiptData(
        seller_name="Circle K",
        tax_id="9999999999",  # MST giả định không có trong text
        total_cost=86400
    )
    raw_ocr = "Circle K 123 Nguyen Thi Minh Khai Tong tien: 86.400"
    issues = check_hallucination(data, raw_ocr)
    
    codes = [issue.code for issue in issues]
    assert "EVIDENCE_NOT_FOUND_TAX_ID" in codes


def test_llm_extractor_unconfigured_error():
    """Kiểm tra LLMExtractor ném lỗi rõ ràng khi chưa cấu hình API key."""
    extractor = LLMExtractor(provider="openai", api_key=None)
    configured, reason = extractor.is_configured()
    assert configured is False
    assert "LLM_API_KEY" in reason

    with pytest.raises(LLMNotConfiguredError):
        from receipt_extraction.ocr.base import OCRResult
        extractor.extract(OCRResult(engine_name="dummy", raw_text="test"))


def test_hotline_and_phone_never_accepted_as_total_cost():
    """Hồi quy: Hotline 02471066866 (VinMart) hoặc Tổng đài 18001067 (BHX) tuyệt đối không được nhận làm Tổng tiền."""
    from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
    from receipt_extraction.ocr.base import OCRResult
    from receipt_extraction.schemas.receipt import ReceiptData, ReceiptItem
    from receipt_extraction.validation.receipt_validator import sanitize_and_ground_receipt_data

    vinmart_ocr = (
        "VinCommerce\n"
        "Đậu hũ non Bibigo 220gr\n"
        "8938508547111 9.100 2 18.200\n"
        "MIWON Lá Kim tẩm dầu Ô Liu 15g\n"
        "8935304200226 26.400 3 79.200\n"
        "Sữa đậu nành Fami nguyên chất gói 200ml\n"
        "8934614021644 3.700 2 7.400\n"
        "TỔNG TIỀN PHẢI T.TOÁN 104.800\n"
        "TỔNG TIỀN ĐÃ GIẢM 0\n"
        "TIỀN KHÁCH TRẢ 104.800\n"
        "TIỀN MẶT 104.800\n"
        "TIỀN TRẢ LẠI 0\n"
        "Hotline: 02471066866 Website: vinmart.com\n"
    )

    # Kịch bản 1: LLM nhầm Hotline 02471066866 thành total_cost = 2471066866 -> Validator phải chặn và khôi phục 104800
    bad_llm = ReceiptData(
        seller_name="VinCommerce",
        seller_phone="02471066866",
        total_cost=2471066866,
        items=[
            ReceiptItem(item_name="Đậu hũ non Bibigo", quantity=2, unit_price=9100, total_price=18200),
            ReceiptItem(item_name="MIWON Lá Kim", quantity=3, unit_price=26400, total_price=79200),
            ReceiptItem(item_name="Sữa đậu nành Fami", quantity=2, unit_price=3700, total_price=7400),
        ],
    )
    sanitized = sanitize_and_ground_receipt_data(bad_llm, vinmart_ocr)
    assert sanitized.total_cost == 104800
    assert sanitized.seller_phone == "02471066866"

    # Kịch bản 2: RegexBaselineExtractor cũng phải lấy đúng 104800, không lấy Hotline
    reg_data, _ = RegexBaselineExtractor().extract(OCRResult(engine_name="tesseract", raw_text=vinmart_ocr))
    assert reg_data.total_cost == 104800

    # Kịch bản 3: Tổng đài 18001067 (Bách Hóa Xanh) cũng bị chặn tuyệt đối
    bhx_ocr = (
        "BÁCH HÓA XANH\n"
        "Thanh toán: 86.000\n"
        "Tổng đài góp ý/khiếu nại: 18001067\n"
    )
    bad_bhx = ReceiptData(seller_name="Bách Hóa Xanh", total_cost=18001067)
    sanitized_bhx = sanitize_and_ground_receipt_data(bad_bhx, bhx_ocr)
    assert sanitized_bhx.total_cost == 86000


def test_original_price_qty_unit_and_cash_change_minimart_anan():
    """Hồi quy: Bắt đúng Giá gốc (Giá đăng ký), SL × Đơn giá (kể cả ĐVT lỗi OCR 'HO2'), Tiền khách trả và Tiền thối lại."""
    from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
    from receipt_extraction.ocr.base import OCRResult
    from receipt_extraction.schemas.receipt import ReceiptData, ReceiptItem
    from receipt_extraction.validation.receipt_validator import (
        sanitize_and_ground_receipt_data,
        validate_receipt_data,
    )

    minimart_ocr = (
        "MINIMART ANAN\n"
        "Chợ Sủi Phú Thị Gia Lâm\n"
        "HÓA ĐƠN BÁN HÀNG\n"
        "Tên hàng SL ĐVT Đơn giá Thành tiền\n"
        "8934673578345 Sữa đàn bò không đường 180ml NT\n"
        "Giá đăng ký: 7,250\n"
        "Giá bán: 8 HO2 6,750 54,000\n"
        "Tổng số: 8\n"
        "Tổng cộng : 54,000\n"
        "Tổng tiền : 54,000\n"
        "Tiền khách trả: VND 505,000\n"
        "Tiền trả lại VND: 451,000\n"
        "Số GD: 000AC2212008001270 Ngày: 10/08/2020-16:43\n"
    )

    # 1. RegexBaselineExtractor bắt thẳng SL=8, Giá gốc=7250, Đơn giá=6750, Thành tiền=54000, Khách trả=505000, Thối lại=451000
    reg_data, _ = RegexBaselineExtractor().extract(OCRResult(engine_name="tesseract", raw_text=minimart_ocr))
    assert len(reg_data.items) == 1
    assert reg_data.items[0].quantity == 8.0
    assert reg_data.items[0].original_price == 7250
    assert reg_data.items[0].unit_price == 6750
    assert reg_data.items[0].total_price == 54000
    assert reg_data.cash_received == 505000
    assert reg_data.change_returned == 451000

    # 2. Giả lập LLM bóc thiếu SL (SL=1, Đơn giá=54000) và thiếu Giá gốc/Tiền thối -> Validator tự khôi phục đầy đủ
    llm_partial = ReceiptData(
        seller_name="MINIMART ANAN",
        total_cost=54000,
        items=[ReceiptItem(item_name="Sữa đàn bò không đường 180ml", quantity=1.0, unit_price=54000, total_price=54000)],
    )
    sanitized = sanitize_and_ground_receipt_data(llm_partial, minimart_ocr)
    assert sanitized.items[0].quantity == 8.0
    assert sanitized.items[0].original_price == 7250
    assert sanitized.items[0].unit_price == 6750
    assert sanitized.items[0].total_price == 54000
    assert sanitized.cash_received == 505000
    assert sanitized.change_returned == 451000

    # 3. Kiểm tra đối soát tiền thối: 505,000 - 54,000 = 451,000 (không phát sinh cảnh báo tiền thối)
    issues_ok, _ = validate_receipt_data(sanitized)
    assert not any(iss.code in ("CHANGE_MATH_MISMATCH", "CASH_LESS_THAN_TOTAL") for iss in issues_ok)

    # 4. Nếu tiền thối sai (ví dụ 400,000) -> phải phát sinh cảnh báo CHANGE_MATH_MISMATCH
    sanitized.change_returned = 400000
    issues_bad, is_valid_bad = validate_receipt_data(sanitized)
    assert is_valid_bad is False
    assert any(iss.code == "CHANGE_MATH_MISMATCH" for iss in issues_bad)


def test_noisy_prefix_before_gia_ban_recovers_real_product_names():
    """Hồi quy: Nhiễu OCR đầu dòng ('SSSSSÊ? Gia ban: 10 Gor', 'Sk Giában: 30 GOT') phải ghép đúng tên sản phẩm dòng trên."""
    from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
    from receipt_extraction.ocr.base import OCRResult

    noisy_ocr = (
        "MINIMART ANAN\n"
        "Chợ Sủi Phú Thị Gia Lâm\n"
        "HÓA ĐƠN BÁN HÀNG\n"
        "8934561020035 Phở vifon bò NT\n"
        "Giá đăng ký: 5,500\n"
        "SSSSSÊ? Gia ban: 10 Gor 5,100 51,000\n"
        "291039660000 mi kokomi mi 80 N0\n"
        "Giá đăng ký: 3,500\n"
        "Sk Giában: 30 GOT 3,167 95,010\n"
        "Tổng cộng : 146,010\n"
        "Tiền khách trả: VND 500,000\n"
        "Tiền trả lại VND: 353,990\n"
    )
    data, _ = RegexBaselineExtractor().extract(OCRResult(engine_name="tesseract", raw_text=noisy_ocr))
    assert len(data.items) == 2
    assert data.items[0].item_name == "Phở vifon bò"
    assert data.items[0].quantity == 10.0
    assert data.items[0].original_price == 5500
    assert data.items[0].unit_price == 5100
    assert data.items[0].total_price == 51000

    assert data.items[1].item_name == "mi kokomi mi 80"
    assert data.items[1].quantity == 30.0
    assert data.items[1].original_price == 3500
    assert data.items[1].unit_price == 3167
    assert data.items[1].total_price == 95010

    assert data.cash_received == 500000
    assert data.change_returned == 353990


def test_minimart_257k_noisy_items_seller_cleanup_and_missing_items_guard():
    """Hồi quy: Bắt đủ 2 mặt hàng (xúc xích cp 10c + dầu Meizan 10L), làm sạch nhiễu tên shop/địa chỉ và chặn báo hợp lệ khi 0 mặt hàng."""
    from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
    from receipt_extraction.ocr.base import OCRResult
    from receipt_extraction.schemas.receipt import ReceiptData
    from receipt_extraction.validation.receipt_validator import (
        sanitize_and_ground_receipt_data,
        validate_receipt_data,
    )

    ocr_257k = (
        "mi MINIMART ANAN\n"
        "SN | Chợ Sủi Phú Thị Gia Lâm\n"
        "HÓA ĐƠN BÁN HÀNG\n"
        "Tên hàng SL ĐVT Đơn giá Thành tiền\n"
        "291012390000 xúc xích cp 10c NT\n"
        "| 1 TU1 32,000 32,000\n"
        "291005810000 dầu Meizan 10L NT\n"
        "I CH4 225,000 225,000 ]\n"
        "Tổng số: 2\n"
        "Tổng cộng : 257,000\n"
        "Tiền khách trả: VND 257,000\n"
        "Số GD: 000AC2212008002215 Ngày: 16/08/2020\n"
    )

    # 1. Regex bắt đủ 2 mặt hàng, tổng = 257,000
    reg_data, _ = RegexBaselineExtractor().extract(OCRResult(engine_name="tesseract", raw_text=ocr_257k))
    assert len(reg_data.items) == 2
    assert reg_data.items[0].item_name == "xúc xích cp 10c"
    assert reg_data.items[0].total_price == 32000
    assert reg_data.items[1].item_name == "dầu Meizan 10L"
    assert reg_data.items[1].total_price == 225000
    assert reg_data.total_cost == 257000
    assert reg_data.cash_received == 257000

    # 2. Làm sạch nhiễu tên cửa hàng ('mi MINIMART ANAN' -> 'MINIMART ANAN') và địa chỉ ('SN | Chợ Sủi...' -> 'Chợ Sủi...')
    sanitized = sanitize_and_ground_receipt_data(reg_data, ocr_257k)
    assert sanitized.seller_name == "MINIMART ANAN"
    assert sanitized.seller_address == "Chợ Sủi Phú Thị Gia Lâm"

    # 3. Nếu 0 mặt hàng mà tổng = 257,000 và OCR có bảng hàng -> BẮT BUỘC cảnh báo MISSING_ITEMS_LIST, không được báo hợp lệ!
    empty_items_data = ReceiptData(seller_name="MINIMART ANAN", total_cost=257000, items=[])
    issues, is_valid = validate_receipt_data(empty_items_data, raw_ocr_text=ocr_257k)
    assert is_valid is False
    assert any(iss.code == "MISSING_ITEMS_LIST" for iss in issues)


def test_garbled_price_line_after_barcode_recovers_full_items():
    """Hồi quy: Khi OCR làm hỏng dòng giá thành 'là ------- 1B 19 5,100 51,000', vẫn phải ghép đúng tên sản phẩm mã vạch phía trên và suy đúng SL=10."""
    from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
    from receipt_extraction.ocr.base import OCRResult

    garbled_ocr = (
        "MINIMART ANAN\n"
        "Chợ Sủi Phú Thị Gia Lâm\n"
        "HÓA ĐƠN BÁN HÀNG\n"
        "8934561020035 Phở vifon bò NT\n"
        "Giá đăng ký: 5,500\n"
        "là ------- 1B 19 5,100 51,000\n"
        "291039660000 mi kokomi mi 80 N0\n"
        "Giá đăng ký: 3,500\n"
        "--- 39 3,167 95,010\n"
        "Tổng cộng : 146,010\n"
        "Tiền khách trả: VND 500,000\n"
        "Tiền trả lại VND: 353,990\n"
    )
    data, _ = RegexBaselineExtractor().extract(OCRResult(engine_name="tesseract", raw_text=garbled_ocr))
    assert len(data.items) == 2
    assert data.items[0].item_name == "Phở vifon bò"
    assert data.items[0].quantity == 10.0
    assert data.items[0].original_price == 5500
    assert data.items[0].unit_price == 5100
    assert data.items[0].total_price == 51000

    assert data.items[1].item_name == "mi kokomi mi 80"
    assert data.items[1].quantity == 30.0
    assert data.items[1].original_price == 3500
    assert data.items[1].unit_price == 3167
    assert data.items[1].total_price == 95010

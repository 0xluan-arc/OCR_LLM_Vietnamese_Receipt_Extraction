"""Unit tests cho bộ phân loại Loại Hóa đơn & Lĩnh vực Kinh doanh (ReceiptClassifier)."""

import io
import cv2
import numpy as np
from fastapi import UploadFile

from receipt_extraction.api import server as api_server
from receipt_extraction.classification.receipt_classifier import classify_receipt
from receipt_extraction.schemas.receipt import ReceiptData, ReceiptItem


def test_classify_supermarket_pos_receipt():
    data = ReceiptData(
        seller_name="SIÊU THỊ TIỆN LỢI CIRCLE K",
        items=[ReceiptItem(item_name="Sữa tươi Vinamilk", quantity=1, unit_price=30000, total_price=30000)],
        total_cost=30000,
    )
    res = classify_receipt(data, raw_ocr_text="SIEU THI TIEN LOI CIRCLE K\nTONG CONG 30.000")
    assert res.document_type_code == "retail_pos"
    assert res.business_domain_code == "supermarket_convenience"
    assert res.confidence >= 0.80


def test_classify_pharmacy_receipt():
    data = ReceiptData(
        seller_name="NHÀ THUỐC FPT LONG CHÂU",
        items=[ReceiptItem(item_name="Paracetamol 500mg", quantity=2, unit_price=15000, total_price=30000)],
        total_cost=30000,
    )
    res = classify_receipt(data, raw_ocr_text="NHA THUOC FPT LONG CHAU\nParacetamol 500mg")
    assert res.business_domain_code == "pharmacy_healthcare"
    assert "Nhà thuốc" in res.business_domain


def test_classify_fnb_service_bill():
    data = ReceiptData(
        seller_name="HIGHLANDS COFFEE",
        items=[ReceiptItem(item_name="Cà phê sữa đá", quantity=2, unit_price=39000, total_price=78000)],
        total_cost=78000,
    )
    res = classify_receipt(data, raw_ocr_text="HIGHLANDS COFFEE\nPHIẾU TÍNH TIỀN - Số bàn: 12")
    assert res.document_type_code == "service_bill"
    assert res.business_domain_code == "food_beverage"


def test_classify_vat_invoice_and_purchase_note():
    vat_data = ReceiptData(seller_name="QUÁN HƯƠNG GIANG TIẾN", tax_id="0101234567", total_cost=4052000)
    vat_res = classify_receipt(vat_data, raw_ocr_text="HÓA ĐƠN GIÁ TRỊ GIA TĂNG\nMẫu số: 01GTKT\nKý hiệu: AA/24E")
    assert vat_res.document_type_code == "vat_invoice"

    pn_data = ReceiptData(
        seller_name="Công ty Cổ phần Thương mại",
        items=[ReceiptItem(item_name="Article 26820224", quantity=1, unit_price=468319, total_price=468319)],
        total_cost=29253816,
    )
    pn_res = classify_receipt(pn_data, raw_ocr_text="PURCHASE NOTE\nOrder No 48619025\nSupplier Code 5778772\nTOTAL BF.TAX")
    assert pn_res.document_type_code == "purchase_note"
    assert pn_res.business_domain_code == "b2b_procurement"


def test_api_extract_returns_classification_field(monkeypatch):
    from receipt_extraction.ocr.dummy_ocr import DummyOCREngine

    monkeypatch.setattr(api_server, "get_ocr_engine", lambda *a, **kw: DummyOCREngine())
    img = np.full((400, 400, 3), 245, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    upload = UploadFile(filename="test_receipt.jpg", file=io.BytesIO(buf.tobytes()))
    res = api_server.extract_receipt(
        file=upload,
        ocr_engine="tesseract",
        extractor_mode="regex_b1",
        enable_lss_retry=False,
        use_layout=False,
        mode="baseline",
        enable_preprocessing=False,
        include_trace_images=False,
    )
    assert res["success"] is True
    assert "classification" in res
    assert "document_type" in res["classification"]
    assert "business_domain" in res["classification"]
    assert res["classification"]["confidence"] > 0.5

"""Bộ phân loại Loại Hóa đơn & Lĩnh vực Kinh doanh (Explainable Receipt Classifier).

Phân loại đa chiều (2 trục) dựa trên ngữ nghĩa từ `ReceiptData` (tên đơn vị bán, danh sách mặt hàng,
thuế VAT, mã số thuế) kết hợp văn bản OCR thô:
1. Trục 1 — Loại chứng từ (`document_type`):
   - Hóa đơn GTGT / Điện tử (VAT / A4)
   - Phiếu đặt hàng / Chứng từ ERP (Purchase Note)
   - Phiếu thanh toán / Biên lai dịch vụ
   - Hóa đơn bán lẻ (POS / In nhiệt)
2. Trục 2 — Lĩnh vực kinh doanh (`business_domain`):
   - Siêu thị & Cửa hàng tiện lợi
   - Ẩm thực, Nhà hàng & Đồ uống (F&B)
   - Nhà thuốc & Y tế
   - Thương mại B2B / Cung ứng & ERP
   - Bán lẻ & Dịch vụ tổng hợp

Chi phí: < 1 ms (chạy CPU thuần, 0 VRAM), trả kèm `matched_signals` để giải thích minh bạch (Explainable AI).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from receipt_extraction.schemas.receipt import ReceiptData


def _normalize(text: str) -> str:
    if not text:
        return ""
    s = str(text).replace("đ", "d").replace("Đ", "D")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", s.lower()).strip()


@dataclass
class ReceiptClassification:
    """Kết quả phân loại 2 trục cho một hóa đơn/chứng từ."""
    document_type_code: str
    document_type: str
    business_domain_code: str
    business_domain: str
    confidence: float
    matched_signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_type_code": self.document_type_code,
            "document_type": self.document_type,
            "business_domain_code": self.business_domain_code,
            "business_domain": self.business_domain,
            "confidence": round(float(self.confidence), 2),
            "matched_signals": list(self.matched_signals),
        }


# Bộ quy tắc nhận diện Lĩnh vực Kinh doanh (có trọng số để phân biệt rõ ràng)
_DOMAIN_RULES: List[Tuple[str, str, List[Tuple[str, float]]]] = [
    (
        "pharmacy_healthcare",
        "Nhà thuốc & Y tế",
        [
            ("nha thuoc", 3.5),
            ("long chau", 4.0),
            ("pharmacity", 4.0),
            ("an khang", 3.5),
            ("duoc pham", 3.0),
            ("benh vien", 3.5),
            ("phong kham", 3.5),
            ("pharmacy", 3.5),
            ("paracetamol", 2.5),
            ("panadol", 2.5),
            ("vitamin", 2.0),
            ("khau trang", 1.8),
            ("nuoc muoi sinh ly", 2.2),
            ("vien nen", 2.0),
            ("si ro", 1.8),
            ("thuoc ", 2.0),
        ],
    ),
    (
        "supermarket_convenience",
        "Siêu thị & Cửa hàng tiện lợi",
        [
            ("sieu thi", 3.5),
            ("cua hang tien loi", 3.5),
            ("winmart", 4.0),
            ("vinmart", 4.0),
            ("circle k", 4.0),
            ("co.opmart", 4.0),
            ("coopmart", 4.0),
            ("bach hoa xanh", 4.0),
            ("gs25", 4.0),
            ("familymart", 4.0),
            ("ministop", 4.0),
            ("7-eleven", 4.0),
            ("aeon", 3.5),
            ("big c", 3.5),
            ("lotte mart", 3.8),
            ("mega market", 3.5),
            ("emart", 3.5),
            ("minimart", 3.0),
            ("tap hoa", 2.8),
            ("dau an", 1.5),
            ("nuoc mam", 1.5),
            ("sua tuoi", 1.5),
            ("mi goi", 1.5),
        ],
    ),
    (
        "food_beverage",
        "Ẩm thực, Nhà hàng & Đồ uống (F&B)",
        [
            ("highlands coffee", 4.0),
            ("phuc long", 4.0),
            ("the coffee house", 4.0),
            ("starbucks", 4.0),
            ("katinat", 4.0),
            ("trung nguyen", 3.5),
            ("nha hang", 3.5),
            ("quan an", 3.5),
            ("quan ", 2.2),
            ("coffee", 2.8),
            ("ca phe", 2.8),
            ("tra sua", 2.8),
            ("pho ", 2.2),
            ("bun ", 2.0),
            ("lau ", 2.2),
            ("banh mi", 1.8),
            ("ban so", 2.2),
            ("so ban", 2.2),
            ("phuc vu", 1.5),
            ("mon an", 2.2),
            ("bia ", 1.5),
            ("sinh to", 2.0),
            ("com tam", 2.5),
            ("com rang", 2.2),
            ("bakery", 2.5),
        ],
    ),
    (
        "b2b_procurement",
        "Thương mại B2B / Cung ứng & ERP",
        [
            ("purchase note", 5.0),
            ("purchase order", 4.5),
            ("supplier code", 3.5),
            ("com. contract", 3.5),
            ("total bf.tax", 4.0),
            ("total af.tax", 4.0),
            ("delivered to", 3.0),
            ("ordered by", 3.0),
            ("article desc", 3.5),
            ("net purchase price", 3.5),
            ("hop dong", 2.0),
            ("don vi mua hang", 2.5),
            ("cong ty co phan", 1.5),
            ("cong ty tnhh", 1.5),
        ],
    ),
]


def classify_receipt(
    data: Optional[ReceiptData],
    raw_ocr_text: str = "",
) -> ReceiptClassification:
    """Phân loại Loại chứng từ & Lĩnh vực kinh doanh từ dữ liệu trích xuất và văn bản OCR."""
    seller_norm = _normalize(data.seller_name if data and data.seller_name else "")
    items_norm = _normalize(
        " ".join(it.item_name for it in (data.items if data and data.items else []) if it.item_name)
    )
    ocr_norm = _normalize(raw_ocr_text or "")
    combined = f"{seller_norm} {items_norm} {ocr_norm}".strip()

    matched_signals: List[str] = []

    # ------------------------------------------------------------------
    # TRỤC 1: PHÂN LOẠI LOẠI CHỨNG TỪ (Document Type)
    # ------------------------------------------------------------------
    doc_code = "retail_pos"
    doc_label = "Hóa đơn bán lẻ (POS / In nhiệt)"
    doc_conf = 0.80

    is_purchase_note = (
        "purchase note" in combined
        or "purchase order" in combined
        or ("supplier code" in combined and "order no" in combined)
        or (data is not None and any((it.item_name or "").startswith("Article ") for it in data.items))
    )
    is_vat_invoice = (
        "hoa don gia tri gia tang" in combined
        or "hoa don gtgt" in combined
        or "hoa don dien tu" in combined
        or ("ky hieu" in combined and "mau so" in combined)
        or ("don vi mua hang" in combined and "ma so thue" in combined)
        or ("hoa don ban hang" in combined and "nguoi mua hang" in combined)
    )
    is_service_bill = (
        "phieu tinh tien" in combined
        or "bien lai" in combined
        or "phieu thu" in combined
        or "phieu thanh toan" in combined
        or "so ban" in combined
    )

    if is_purchase_note:
        doc_code = "purchase_note"
        doc_label = "Phiếu đặt hàng / Chứng từ ERP (Purchase Note)"
        doc_conf = 0.96
        matched_signals.append("type:purchase_note_erp")
    elif is_vat_invoice:
        doc_code = "vat_invoice"
        doc_label = "Hóa đơn GTGT / Điện tử (VAT / A4)"
        doc_conf = 0.94
        matched_signals.append("type:vat_invoice")
    elif is_service_bill:
        doc_code = "service_bill"
        doc_label = "Phiếu thanh toán / Biên lai dịch vụ"
        doc_conf = 0.88
        matched_signals.append("type:service_bill")
    else:
        doc_code = "retail_pos"
        doc_label = "Hóa đơn bán lẻ (POS / In nhiệt)"
        doc_conf = 0.84 if combined else 0.60
        if data and data.total_cost:
            matched_signals.append("type:retail_pos")

    # ------------------------------------------------------------------
    # TRỤC 2: PHÂN LOẠI LĨNH VỰC KINH DOANH (Business Domain)
    # ------------------------------------------------------------------
    best_code = "general_retail"
    best_label = "Bán lẻ & Dịch vụ tổng hợp"
    best_score = 0.0
    best_hits: List[str] = []

    for dom_code, dom_label, kw_list in _DOMAIN_RULES:
        score = 0.0
        hits: List[str] = []
        for kw, weight in kw_list:
            # Ưu tiên trọng số cao hơn nếu khớp ngay trong tên cửa hàng
            if kw in seller_norm:
                score += weight * 1.4
                hits.append(f"seller:{kw.strip()}")
            elif kw in items_norm:
                score += weight * 1.1
                hits.append(f"item:{kw.strip()}")
            elif kw in ocr_norm:
                score += weight
                hits.append(f"ocr:{kw.strip()}")

        if score > best_score:
            best_score = score
            best_code = dom_code
            best_label = dom_label
            best_hits = hits

    if best_score < 2.0:
        best_code = "general_retail"
        best_label = "Bán lẻ & Dịch vụ tổng hợp"
        dom_conf = 0.65
    else:
        # Quy đổi score sang xác suất tin cậy mượt trong [0.75, 0.98]
        dom_conf = min(0.98, 0.72 + 0.045 * best_score)
        matched_signals.extend(best_hits[:4])

    overall_conf = round(0.45 * doc_conf + 0.55 * dom_conf, 2)
    return ReceiptClassification(
        document_type_code=doc_code,
        document_type=doc_label,
        business_domain_code=best_code,
        business_domain=best_label,
        confidence=overall_conf,
        matched_signals=matched_signals[:6],
    )

"""Gói phân loại loại chứng từ và lĩnh vực kinh doanh cho hóa đơn Việt Nam."""

from receipt_extraction.classification.receipt_classifier import (
    ReceiptClassification,
    classify_receipt,
)

__all__ = ["ReceiptClassification", "classify_receipt"]

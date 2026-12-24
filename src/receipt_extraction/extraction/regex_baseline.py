"""Baseline B1: Bộ trích xuất thông tin hóa đơn bằng biểu thức chính quy (Regex) và Heuristics.

Cải tiến chống nhiễu ký tự số OCR (OCR Numeric De-noising):
- Tự động khôi phục các ký tự chữ/ký hiệu bị Tesseract đọc nhầm trong trường số điện thoại và mã số thuế
  (ví dụ: '@' -> '0', 'O'/'o' -> '0', 'Q' -> '0', 'l'/'I'/'|' -> '1', 'S'/'s' -> '5', 'B' -> '8').
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from .base import BaseExtractor
from receipt_extraction.ocr.base import OCRResult
from receipt_extraction.schemas.receipt import ReceiptData, ReceiptItem


_OCR_DIGIT_CONFUSION_MAP = str.maketrans(
    {
        "@": "0",
        "O": "0",
        "o": "0",
        "Q": "0",
        "D": "0",
        "l": "1",
        "I": "1",
        "|": "1",
        "!": "1",
        "Z": "2",
        "z": "2",
        "S": "5",
        "s": "5",
        "G": "6",
        "B": "8",
    }
)


def strip_accents(text: str) -> str:
    """Loại bỏ dấu tiếng Việt để hỗ trợ so khớp từ khóa chịu lỗi OCR dấu (ví dụ: 'Tam tỉnh', 'Số HD')."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def normalize_ocr_digits(raw_token: str) -> str:
    """Khôi phục các ký tự bị OCR nhận dạng nhầm trong chuỗi số (SĐT, MST, tiền tệ)."""
    if not raw_token:
        return ""
    return raw_token.translate(_OCR_DIGIT_CONFUSION_MAP)


def clean_phone_candidate(raw_phone: str) -> Optional[str]:
    """Làm sạch và khôi phục số điện thoại cửa hàng bị nhiễu OCR."""
    if not raw_phone:
        return None
    # Cắt bỏ phần chữ phía sau nếu cùng dòng có MST hoặc nhãn khác
    cut = re.split(r"(?:mst|ma\s*so|tax|so\s*hd|ngay|email|web)", strip_accents(raw_phone), flags=re.IGNORECASE)[0]
    repaired = normalize_ocr_digits(cut)
    # Chỉ giữ lại chữ số, dấu +, khoảng trắng, dấu chấm và gạch ngang
    cleaned = re.sub(r"[^\d\+\s\.\-]", "", repaired)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")

    digits_only = re.sub(r"[^\d]", "", cleaned)
    if len(digits_only) < 8 or len(digits_only) > 12:
        return None

    # Khôi phục lỗi kinh điển của font Consolas / in nhiệt: số '0' ở đầu mã vùng (028, 024, 09x, 03x, 07x, 08x)
    if len(digits_only) == 10 and cleaned.startswith(("928", "628", "828", "924", "624", "824")):
        cleaned = "0" + cleaned[1:]

    return cleaned


def clean_tax_id_candidate(raw_tax: str) -> Optional[str]:
    """Làm sạch và khôi phục Mã số thuế (10 hoặc 13 chữ số) bị nhiễu OCR."""
    if not raw_tax:
        return None
    repaired = normalize_ocr_digits(raw_tax)
    # Tìm chuỗi 10 chữ số (có thể kèm -XXX)
    m = re.search(r"(\d{10}(?:-\d{3})?)", repaired)
    if not m:
        return None
    tax_str = m.group(1)
    # Mã số thuế doanh nghiệp Việt Nam luôn bắt đầu bằng '0' (ví dụ 01..., 03..., 04...).
    # Nếu chữ số đầu bị đọc nhầm thành 6, 8, 9 do gạch chéo trong số 0 của font in nhiệt -> khôi phục về '0'
    if tax_str[0] in ("6", "8", "9") and tax_str[1] in ("1", "2", "3", "4", "5"):
        tax_str = "0" + tax_str[1:]
    return tax_str


def parse_currency(val_str: Optional[str]) -> Optional[int]:
    """Chuẩn hóa chuỗi số tiền Việt Nam thành số nguyên VND.

    Hỗ trợ:
    - '86.400' -> 86400
    - '86,400 đ' -> 86400
    - '1.250.000 VND' -> 1250000
    - '295.000,00' hoặc '15.879,63' (dấu chấm phân cách nghìn, dấu phẩy thập phân) -> 295000 / 15880
    - '442,590.00' hoặc '24,099.00' (dấu phẩy phân cách nghìn, dấu chấm thập phân) -> 442590 / 24099
    - '25K' -> 25000
    - '-5.000' -> -5000
    """
    if not val_str:
        return None
    s = val_str.strip()
    is_negative = s.startswith("-") or ("(" in s and ")" in s)

    # Xóa ký hiệu tiền tệ ở cuối/đầu
    s = re.sub(r"[đĐvVnNdDsS\(\)\[\]\{\}\|]", "", s).strip()

    # Xử lý hậu tố K hoặc k (nghìn)
    if s.lower().endswith("k"):
        s = s[:-1].strip()
        s = normalize_ocr_digits(s)
        try:
            val = float(s.replace(",", "."))
            return int(val * 1000) * (-1 if is_negative else 1)
        except ValueError:
            return None

    # Khôi phục chữ O/@/l bị đọc nhầm trong phần số
    s = normalize_ocr_digits(s).strip(" .-")

    # Xử lý định dạng có phần thập phân 1-2 chữ số sau dấu phân cách hàng nghìn:
    # Ví dụ: '295.000,00' hoặc '15.879,63'
    m_vn_dec = re.match(r"^\-?(\d{1,3}(?:\.\d{3})+),(\d{1,2})$", s)
    if m_vn_dec:
        int_part = int(m_vn_dec.group(1).replace(".", ""))
        frac_part = int(m_vn_dec.group(2).ljust(2, "0"))
        val = int_part + (1 if frac_part >= 50 else 0)
        return -val if is_negative else val

    # Ví dụ: '442,590.00' hoặc '24,099.00'
    m_en_dec = re.match(r"^\-?(\d{1,3}(?:,\d{3})+)\.(\d{1,2})$", s)
    if m_en_dec:
        int_part = int(m_en_dec.group(1).replace(",", ""))
        frac_part = int(m_en_dec.group(2).ljust(2, "0"))
        val = int_part + (1 if frac_part >= 50 else 0)
        return -val if is_negative else val

    cleaned = re.sub(r"[\.,\s]", "", s)
    digits_only = re.sub(r"[^\d]", "", cleaned)
    if not digits_only:
        return None
    try:
        val = int(digits_only)
        return -val if is_negative else val
    except ValueError:
        return None


_UNIT_WORDS_SET = {
    "phan", "suat", "chai", "cha", "cai", "lon", "dia", "kg", "coc", "chiec",
    "hop", "goi", "ly", "bo", "am", "con", "thung", "vi", "tui", "lo",
    "quyen", "cuon", "to", "met", "m", "gam", "g", "lit", "l", "dv", "dvt",
    "bich", "doi", "cay", "tuyp", "hu", "loc", "bao", "can", "thanh", "vien",
    "gia ban", "gia dang ky", "don gia", "mat hang", "ten hang", "san pham",
}

_TWO_LINE_UNIT_PRICE_RE = re.compile(
    r"^(?:(?:gia\s*ban|don\s*gia)\s*[:\-]?\s*)?"
    r"(\d+(?:[\.,]\d+)?|[lIT])\s+"
    r"(?:goi|hop|cai|chai|cha|lon|bich|kg|gr|g|thung|vi|tui|ly|phan|bo|doi|cay|tuyp|lo|cuon|"
    r"chiec|quyen|cu|qua|trai|mieng|dia|to|bat|suat|cap|set|hu|loc|bao|can|thanh|vien|ong|"
    r"pcs|unit|ea|pkg|box|btl|bag|pack)\.?\s+"
    r"([\d\.,@OQlI]+[kK]?)\s+([\d\.,@OQlI]+[kK]?)$",
    flags=re.IGNORECASE,
)

# Mẫu mở rộng cho dòng "[nhiễu OCR đầu dòng tùy chọn] Giá bán: [SL] [ĐVT có thể bị lỗi OCR như HO2/Gor/GOT] [Đơn giá] [Thành tiền]"
_TWO_LINE_GIABAN_FLEX_RE = re.compile(
    r"^(?:.{0,14}?)?(?:gia\s*ban|don\s*gia)\s*[:\-]?\s*"
    r"(\d+(?:[\.,]\d+)?|[lIT|i!])\s+"
    r"(?:[A-Za-z][A-Za-z0-9\.]{0,5}\s+)?"
    r"([\d\.,@OQlI]+[kK]?)\s+([\d\.,@OQlI]+[kK]?)(?:\s*[^0-9\s]{1,3})?$",
    flags=re.IGNORECASE,
)

# Mẫu 2 dòng POS siêu thị chịu nhiễu OCR (có cột ĐVT kể cả bị lỗi OCR như TU1/CH4/HO2):
# Ví dụ: '1 TUI 32,000 32,000', '| 1 TU1 32,000 32,000', 'I CH4 225,000 225,000 ]'
_TWO_LINE_FLEX_QTY_UNIT_PRICE_RE = re.compile(
    r"^(?:[^A-Za-z0-9]{0,4})?"
    r"(\d+(?:[\.,]\d+)?|[lIT|i!])?\s*"
    r"[A-Za-z][A-Za-z0-9\.]{1,5}\s+"
    r"(\d{1,3}(?:[\.,]\d{3})+)\s+(\d{1,3}(?:[\.,]\d{3})+)"
    r"(?:\s*[^0-9\s]{1,3})?$",
    flags=re.IGNORECASE,
)

# Mẫu 2 dòng POS FPT / KiotViet / MiniMart: [Đơn giá] [SL] [ĐVT] [Thành tiền] (vd: '25.000  2  GOI  50.000')
_TWO_LINE_PRICE_QTY_UNIT_RE = re.compile(
    r"^([\d\.,@OQlI]+[kK]?)\s+"
    r"(\d+(?:[\.,]\d+)?|[lIT])\s+"
    r"(?:goi|hop|cai|chai|cha|lon|bich|kg|gr|g|thung|vi|tui|ly|phan|bo|doi|cay|tuyp|lo|cuon|"
    r"chiec|quyen|cu|qua|trai|mieng|dia|to|bat|suat|cap|set|hu|loc|bao|can|thanh|vien|ong|"
    r"pcs|unit|ea|pkg|box|btl|bag|pack)\.?\s+"
    r"([\d\.,@OQlI]+[kK]?)$",
    flags=re.IGNORECASE,
)


def _is_unit_or_label_only(name: str) -> bool:
    """Kiểm tra tên trích xuất có phải chỉ là ĐVT (GOI, HOP, CAI...), nhãn VAT (VAT10%, VAT05%) hoặc nhãn (Giá bán:, Mặt hàng) hay không."""
    raw_norm = strip_accents(name or "").lower().strip()
    if re.match(r"^vat\s*\d{1,2}\s*%?$", raw_norm):
        return True
    if re.search(r"\b(?:gia\s*ban|gia\s*dang\s*ky|gia\s*niem\s*yet)\b", raw_norm):
        return True
    norm = re.sub(r"[:\-\.,\d\s]+", " ", raw_norm).strip()
    if not norm:
        return True
    return norm in _UNIT_WORDS_SET


def _clean_item_name_tabular(raw_name: str) -> str:
    """Làm sạch tên mặt hàng từ hóa đơn bảng/cột và hóa đơn nhiệt (loại bỏ STT, mã SKU, cột ĐVT ở cuối)."""
    s = raw_name.strip()
    # Loại bỏ ký tự nhiễu đầu dòng và STT bảng: 'Ko 1 | ', '2] 2 | ', '({ 2 | ', '4 | 3. | ', '2 _ ', '4 — ', '6 __ ', '1 | ', '3. ', '4_ '
    s = re.sub(r"^[^A-Za-z0-9\u00C0-\u1EF9]+", "", s).strip()
    s = re.sub(r"^(?:[A-Za-z]{1,2}\s*[\|\]]\s*)?(?:\d{1,2}[\.\|\)\]_]*\s*\|\s*|\d{1,2}\s+\|\s*)", "", s).strip()
    s = re.sub(r"^(?:pl|stt)\s*\|\s*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^\d{1,2}\s*[\.\_\-\—\–\|]+\s*(?=[A-Za-z\u00C0-\u1EF9])", "", s).strip()
    s = re.sub(r"^\d{1,2}\s+(?=[A-Za-z\u00C0-\u1EF9])", "", s).strip()
    # Loại bỏ mã vạch / SKU 8-14 chữ số ở đầu tên món (ví dụ: '000000517201 | SÚP TÔM')
    s = re.sub(r"^\d{7,14}\s*[\|\]]?\s*", "", s).strip()
    s = re.sub(r"^(?:\d\)\s*)+", "", s).strip()
    s = re.sub(r"^[\|\-\_\—\–\.\s]+", "", s).strip()
    s = re.sub(r"[\|\-\_\—\–\s\:]+$", "", s).strip()

    # Loại bỏ từ chỉ Đơn vị tính (ĐVT: Phần, Suất, Chai, Cái, Đĩa, Kg, Lon, Mẫu/Miu...) dính ở cuối tên món
    # Lưu ý: giữ nguyên các từ hương vị có dấu khác như "bò" (Phở bò) tránh nhầm với ĐVT "bộ"/"bó"
    tokens = s.split()
    if len(tokens) >= 2:
        raw_last = tokens[-1].lower().strip(".,|)]}:")
        last_norm = strip_accents(raw_last)
        if raw_last != "bò" and (last_norm in _UNIT_WORDS_SET or last_norm in ("phin", "miu", "mau", "chi", "cu", "gp")):
            tokens = tokens[:-1]
            # Nếu trước 'gp' còn ký tự lẻ 'c' (do chữ 'Cái' bị tách thành 'c GP')
            if len(tokens) >= 2 and tokens[-1].lower() == "c":
                tokens = tokens[:-1]
            s = " ".join(tokens).strip(" |-_—–.:")
    # Bỏ ký hiệu thuế/nhãn POS ở cuối dòng (ví dụ 'NT', 'N0', 'NO')
    s = re.sub(r"\s+(?:NT|N0|NO)\s*$", "", s).strip(" |-_—–.:")
    return s


def _extract_tabular_or_thermal_item(line: str) -> Optional[ReceiptItem]:
    """Phân tích một dòng văn bản thành ReceiptItem (hỗ trợ cả hóa đơn in nhiệt 3-4 cột và hóa đơn GTGT/bán hàng 6-8 cột)."""
    s = line.strip()
    if not s or len(s) < 5:
        return None

    # Bước 1: Nếu là dòng bảng GTGT có cột Thuế suất (ví dụ: '8% | 561.600 7.581.600', '10%} 360.000', '§% 1.040')
    # Cắt phần từ cột thuế suất % trở về sau TRƯỚC để lộ ra 3 cột chuẩn: [Số lượng] [Đơn giá] [Thành tiền trước thuế]
    s_before_vat = re.split(r"\s+(?:\d{1,2}|[§sS])\s*%[\|\}\]\s\_]*", s)[0].strip(" |}]")

    # Bước 2: Dọn nhiễu viền ở cuối dòng nếu không có cột VAT (ví dụ: '| 2Ä', '5Ä', '] 3)', '| \.', '| ))', '| S', 'ay')
    s_before_vat = re.sub(
        r"(?:\s*\|\s*[^0-9\s]{1,4}|\s+[\)\]\}\\]{1,3}|\s+[A-Za-z\u00C0-\u1EF9]{1,2}[\)\]\}]?|\s+\d[A-Za-z\u00C0-\u1EF9])\s*$",
        "",
        s_before_vat,
    ).strip()
    # Nếu cuối dòng có 1 chữ số rác lẻ loi sau số tiền hàng nghìn (ví dụ: '295.000 5' hoặc '1.200.000] 4')
    s_before_vat = re.sub(r"(\d{1,3}(?:[\.,]\d{3})+(?:,\d{1,2})?)[\]\}\)]*\s+\d\s*$", r"\1", s_before_vat).strip()
    s_before_vat = re.sub(r"[\)\]\}\s\|\ˆ`'\~]+$", "", s_before_vat).strip()
    # Xóa dấu nháy/mũ rác (` ˆ ~ ') nằm xen giữa cột Đơn giá và Thành tiền (ví dụ: '250.000 ` 500.000', '400.000 ˆ 1.200.000')
    s_before_vat = re.sub(r"(?<=\d)\s*[\ˆ`'\~]+\s*(?=\d)", " ", s_before_vat)
    # Khôi phục dấu phẩy phân cách hàng nghìn bị OCR đọc nhầm thành dấu '/' (ví dụ: '2,356/649' -> '2,356,649', '28,554,364/731' -> '28,554,364,731')
    s_before_vat = re.sub(r"(?<=\d)/(?=\d{3}\b)", ",", s_before_vat)
    # Khôi phục dấu phẩy số lượng bị OCR đọc nhầm thành dấu '/' (ví dụ: '3/00-' -> '3,00')
    s_before_vat = re.sub(r"\b(\d{1,2})/00[\-\s]*", r"\1,00 ", s_before_vat)
    # Thay ký hiệu phân cách cột '|' giữa các cột số bằng khoảng trắng để khớp thống nhất
    s_before_vat = re.sub(r"\s*\|\s*(?=[\d\.,]+\s*$|\d+(?:[\.,]\d+)?\s*\|?\s*[\d\.,]+)", " ", s_before_vat)

    # Bước 2.5: Hỗ trợ bảng Purchase Note / ERP nhiều cột:
    # [Article ID] [Desc] [OU Type] [LV] [SKU/OU] [OU Qty] [Free Qty] [Net Purchase Price] [Unit (1-3 ký tự, kể cả '%', '[_')] [Total Net Purchase Price]
    m_erp = re.match(
        r"^(\d{2,12})[\.\s]+([A-Za-z0-9\u00C0-\u1EF9\.\>\]\_]{1,4}\s+[A-Za-z0-9\u00C0-\u1EF9\.\>\]\_]{1,4})\s+\d+\s+\d+\s+(\d+)\s+\d+\s+[\_\s]*([\d\.,/]+)\s+[^\s]{1,3}(?:\s+[\—\-\|\_\[])?\s*([\d\.,/]+)$",
        s.strip(" |}]"),
    )
    if m_erp:
        art_id, desc_tokens, ou_qty_str, net_price_str, tot_price_str = m_erp.groups()
        q_erp = float(ou_qty_str)
        u_erp = parse_currency(net_price_str.replace("/", ","))
        t_erp = parse_currency(tot_price_str.replace("/", ","))
        if u_erp is not None and t_erp is not None and q_erp > 0:
            clean_desc = re.sub(r"\s+", " ", desc_tokens).strip()
            return ReceiptItem(
                item_name=f"Article {art_id} ({clean_desc})",
                quantity=q_erp,
                unit_price=u_erp,
                total_price=t_erp,
            )

    # Bước 3: Thử khớp mẫu chuẩn: [Tên (+ Giá đăng ký/Giá bán)] [Số lượng] ([ĐVT tùy chọn]) [Đơn giá] [Thành tiền]
    m_std = re.match(
        r"^(.+?)\s+(\d+(?:[\.,]\d+)?|[lIT])[\;\:\]\}\)]?\s+"
        r"(?:(?:goi|hop|cai|chai|cha|lon|bich|kg|gr|g|thung|vi|tui|ly|phan|bo|doi|cay|tuyp|lo|cuon|"
        r"chiec|quyen|cu|qua|trai|mieng|dia|to|bat|suat|cap|set|hu|loc|bao|can|thanh|vien|ong)\.?\s+)?"
        r"([\d\.,@OQlI]+[kK]?)[\.\-\|\s]+([\d\.,@OQlI]+[kK]?)$",
        s_before_vat,
        flags=re.IGNORECASE,
    )
    if m_std:
        raw_name, qty_str, u_str, t_str = m_std.groups()
        # Làm sạch cụm 'Giá đăng ký: 6,000 Giá bán:' nếu VLM gộp chung dòng tên món và dòng giá bán
        raw_name = re.sub(
            r"(?:gi[áa]\s*(?:đ[ăa]ng\s*k[ýy]|ni[êe]m\s*y[ếe]t|g[ốo]c)\s*[:\-]?\s*[\d\.,]*\s*)?(?:gi[áa]\s*b[áa]n\s*[:\-]?\s*)?$",
            "",
            raw_name.strip(),
            flags=re.IGNORECASE,
        ).strip()
        u_val = parse_currency(u_str)
        t_val = parse_currency(t_str)
        if u_val is not None and t_val is not None and 500 <= u_val < 500_000_000 and 500 <= t_val < 500_000_000:
            if qty_str in ("l", "I", "T"):
                qty_val = 1.0
            else:
                try:
                    qty_val = float(qty_str.replace(",", "."))
                except ValueError:
                    qty_val = 1.0
            # Kiểm tra nếu qty_val vô lý (ví dụ dính mã số) thì suy luận từ t_val / u_val
            if qty_val <= 0 or (u_val > 0 and abs(qty_val * u_val - t_val) > max(2000, 0.25 * t_val)):
                if u_val > 0 and t_val >= u_val and (t_val % u_val == 0 or abs(round(t_val / u_val) * u_val - t_val) <= 1000):
                    inferred_q = round(t_val / u_val, 2)
                    if 0 < inferred_q <= 500:
                        qty_val = float(int(inferred_q)) if float(inferred_q).is_integer() else inferred_q
            clean_name = _clean_item_name_tabular(raw_name)
            if len(clean_name) >= 2 and any(c.isalpha() for c in clean_name) and not _is_unit_or_label_only(clean_name):
                return ReceiptItem(
                    item_name=clean_name,
                    quantity=qty_val,
                    unit_price=u_val,
                    total_price=t_val,
                )

    # Bước 4: Mẫu dòng có 2 số tiền ở cuối [Tên món (+ token SL bị lỗi OCR như 'ab', 'bì')] [Đơn giá] [Thành tiền]
    m_two_prices = re.match(
        r"^(.+?)\s+([\d\.,@OQlI]{4,}[kK]?)\s+([\d\.,@OQlI]{4,}[kK]?)$",
        s_before_vat,
    )
    if m_two_prices:
        raw_name, u_str, t_str = m_two_prices.groups()
        u_val = parse_currency(u_str)
        t_val = parse_currency(t_str)
        if u_val and t_val and 1000 <= u_val < 500_000_000 and u_val <= t_val < 500_000_000:
            ratio = t_val / float(u_val)
            rounded_q = round(ratio)
            if 1 <= rounded_q <= 200 and abs(rounded_q * u_val - t_val) <= max(1000, 0.05 * t_val):
                # Xóa token rác 1-2 ký tự ở cuối raw_name nếu là chữ số lượng bị OCR đọc nhầm (như 'ab', 'bì')
                tokens = raw_name.strip().split()
                if len(tokens) >= 3 and len(tokens[-1]) <= 2 and tokens[-1].lower() in ("ab", "bi", "bì", "l", "i", "t", "z"):
                    raw_name = " ".join(tokens[:-1])
                clean_name = _clean_item_name_tabular(raw_name)
                if len(clean_name) >= 2 and any(c.isalpha() for c in clean_name) and not _is_unit_or_label_only(clean_name):
                    return ReceiptItem(
                        item_name=clean_name,
                        quantity=float(rounded_q),
                        unit_price=u_val,
                        total_price=t_val,
                    )

    return None


class RegexBaselineExtractor(BaseExtractor):
    """Mô-đun trích xuất Baseline B1 sử dụng Regex kết hợp khử nhiễu ký tự số OCR."""

    def __init__(self, allow_advanced_multiline: bool = False):
        super().__init__(name="regex_baseline")
        self.allow_advanced_multiline = allow_advanced_multiline

    def extract(self, ocr_result: OCRResult) -> Tuple[ReceiptData, Dict[str, bool]]:
        raw_text = ocr_result.raw_text or ""
        lines = [line.strip() for line in raw_text.split("\n") if line.strip()]

        evidence: Dict[str, bool] = {}
        data = ReceiptData()

        if not lines:
            return data, evidence

        # Xác định ranh giới phân khu Người mua (Buyer) và Chân trang (Footer) trên hóa đơn bảng/nhiệt
        buyer_start_idx = len(lines)
        footer_start_idx = len(lines)
        for idx, line in enumerate(lines):
            nl = strip_accents(line).lower()
            if buyer_start_idx == len(lines) and idx >= 2:
                if re.search(
                    r"(?:ho\s*(?:va\s*)?ten\s*nguoi\s*(?:mua|mun|phuc)|nguoi\s*mua\s*\(buyer\)|ten\s*nguoi\s*mua|don\s*vi\s*mua\s*hang|ho\s*ten\s*khach\s*hang)",
                    nl,
                ):
                    buyer_start_idx = idx
            if footer_start_idx == len(lines) and idx >= 5:
                if re.search(
                    r"(?:so\s*tien\s*viet\s*bang\s*chu|nguoi\s*mua\s*hang.*nguoi\s*ban\s*hang|chuong\s*trinh\s*khuyen\s*mai|signature\s*valid|da\s*duoc\s*ky\s*dien\s*tu|phat\s*hanh\s*boi\s*phan\s*mem|giai\s*phap\s*hoa\s*don\s*dien\s*tu|don\s*vi\s*cung\s*cap\s*(?:giai\s*phap|hoa\s*don))",
                    nl,
                ):
                    footer_start_idx = idx

        seller_lines = lines[: min(buyer_start_idx, footer_start_idx)]

        # 1. Trích xuất Tên đơn vị bán hàng (seller_name)
        # 1a. Ưu tiên dòng có nhãn tường minh "Đơn vị bán hàng:" / "Đơn vị bán (Seller):"
        explicit_seller_re = re.compile(
            r"(?:don\s*vi\s*ban(?:\s*hang)?|bon\s*v\s*bin\s*kine)(?:\s*\(seller\))?\s*[:\.]?\s*(.+)",
            re.IGNORECASE,
        )
        for line in seller_lines:
            nl = strip_accents(line)
            m_sel = explicit_seller_re.search(nl)
            if m_sel:
                cand = line[m_sel.start(1) :].strip(" |:.-_)")
                if len(cand) >= 3 and any(c.isalpha() for c in cand):
                    data.seller_name = cand
                    evidence["seller_name"] = True

        # 1b. Nếu chưa có nhãn tường minh, tìm dòng chứa từ khóa tổ chức/cửa hàng trước khu vực Người mua
        if not data.seller_name:
            entity_anchor_re = re.compile(
                r"((?:CONG\s*TY|CHI\s*NHANH|HO\s*KINH\s*DOANH|DOANH\s*NGHIEP|VIEN\s+KIEM\s+NGHIEM|"
                r"NHA\s*HANG|SIEU\s*THI|CUA\s*HANG|NHA\s*THUOC|QUAN\s+|CO\.?OPMART|CIRCLE\s*K|"
                r"WINMART|HIGHLANDS|PHUC\s*LONG|BACH\s*HOA).+)",
                re.IGNORECASE,
            )
            for line in seller_lines[:10]:
                nl = strip_accents(line)
                if re.search(r"(?:dia\s*chi|ma\s*so\s*thue|\bmst\b|dien\s*thoai|\bsdt\b|ngay\s*\()", nl, re.IGNORECASE):
                    continue
                m_ent = entity_anchor_re.search(nl)
                if m_ent:
                    cand = line[m_ent.start(1) :].strip(" |:.-_()")
                    # Cắt bỏ tiêu đề "HÓA ĐƠN Ký hiệu..." hoặc dòng gộp 4 cột của bảng Purchase Note
                    cand = re.split(r"\s+(?:HOA\s*DON|HÓA\s*ĐƠN|Ky\s*hieu|Ký\s*hiệu|Mau\s*so|Mẫu\s*số)", cand, flags=re.IGNORECASE)[0].strip(" |:.-_()")
                    # Nếu là dòng 4 cột của bảng Purchase Note (có nhiều cụm Công ty / Doanh nghiệp trên cùng 1 dòng) -> lấy toàn bộ dòng từ đầu
                    if len(re.findall(r"(?:công\s*ty|cong\s*ty|céng\s*ty|doanh\s*nghiệp)", line, flags=re.IGNORECASE)) >= 2:
                        full_l = line.strip(" |:.-_()")
                        m_first_co = re.match(
                            r"^(.+?(?:Công\s*ty\s*(?:Cổ\s*phần|TNHH(?:\s*MTV)?|Hợp\s*danh|CỔ)|Doanh\s*nghiệp\s*tư\s*nhân|Tập\s*Đoàn))\s+",
                            full_l,
                            flags=re.IGNORECASE,
                        )
                        if m_first_co:
                            first_co = m_first_co.group(1).strip()
                            if first_co.endswith("CỔ"):
                                first_co += " Phần"
                            cand = first_co
                    if len(cand) >= 3:
                        data.seller_name = cand
                        evidence["seller_name"] = True
                        break

        # 1c. Fallback cho hóa đơn nhiệt truyền thống (dòng 1-4 không phải tiêu đề "HÓA ĐƠN GTGT / BÁN HÀNG")
        if not data.seller_name:
            skip_title_kws = [
                "dia chi", "d/c", "tel", "sdt", "dt:", "dien thoai", "hotline", "mst", "ma so thue",
                "ngay", "subtotal", "subttl", "total", "tong", "thanh toan", "hoa don gia tri gia tang",
                "hoa don ban hang", "vat invoice", "sales invoice", "ban the hien cua hoa don", "ma cqt", "ma cot",
            ]
            for line in seller_lines[:5]:
                norm_line = strip_accents(line).lower()
                if re.search(r"\b\d{1,3}(?:[\.,]\d{3})+\b", line) or re.search(r"\b\d+k\b", line, re.IGNORECASE) or re.search(r"^\d+\s+[A-Za-z]", line.strip()):
                    break
                if not any(k in norm_line for k in skip_title_kws):
                    # Bỏ qua dòng nhiễu viền có quá nhiều token ngắn rời rạc
                    words = [w for w in line.split() if any(c.isalpha() for c in w)]
                    if len(line) >= 3 and not line.isdigit() and words and (sum(len(w) for w in words) / len(words) >= 2.3):
                        data.seller_name = line.strip(" |().-_")
                        evidence["seller_name"] = True
                        break

        # 2. Trích xuất Địa chỉ đơn vị bán (ưu tiên vùng trước Người mua)
        addr_pattern = re.compile(r"(?:dia\s*chi|d/c|dc)(?:\s*\(address\))?\s*[:\.]?\s*(.+)", re.IGNORECASE)
        for line in (seller_lines if seller_lines else lines):
            m = addr_pattern.search(strip_accents(line))
            if m:
                if ":" in line:
                    cand_addr = line.split(":", 1)[1].strip()
                else:
                    cand_addr = line[m.start(1) :].strip()
                # Cắt nhiễu dòng kế hoặc tiêu đề dính ở cuối
                cand_addr = re.split(r"\s+(?:GIÁ\s*TRỊ\s*GIA\s*TĂNG|GIA\s*TRI\s*GIA\s*TANG|Im\s+rh|i\s+series|oA\b)", cand_addr)[0].strip(" |.,;-")
                if cand_addr:
                    data.seller_address = cand_addr
                    evidence["seller_address"] = True
                    break

        # 2a. Fallback địa chỉ không có nhãn "Địa chỉ:" ở 4 dòng đầu ngay dưới tên cửa hàng (vd: "Chợ Sủi Phú Thị Gia Lâm")
        if not data.seller_address:
            _addr_hint_re = re.compile(
                r"\b(?:cho|duong|pho|phuong|quan|huyen|tinh|tp\.?|thanh\s*pho|to\s*\d|khu\s+|ngo\s+|hem\s+|"
                r"xa\s+|thon\s+|thi\s*tran|vincom|trung\s*tam|gia\s*lam|ha\s*noi|ho\s*chi\s*minh|hcm|da\s*nang)\b",
                flags=re.IGNORECASE,
            )
            for line in (seller_lines[:5] if seller_lines else lines[:5]):
                if data.seller_name and line.strip().lower() == data.seller_name.strip().lower():
                    continue
                nl_a = strip_accents(line).lower()
                if any(sk in nl_a for sk in ("hoa don", "ten hang", "mst", "sdt", "tel", "ngay", "tong")):
                    continue
                if _addr_hint_re.search(nl_a) and len(line.strip()) >= 8 and not re.search(r"\b\d{1,3}[.,]\d{3}\b", line):
                    data.seller_address = line.strip(" |.,;-")
                    evidence["seller_address"] = True
                    break

        # 2b. Trích xuất Số điện thoại cửa hàng (seller_phone) - Chịu lỗi OCR và tránh nhặt hotline phần mềm ở chân trang
        phone_labeled_pattern = re.compile(
            r"(?:s\s*[\.\-_]*\s*d\s*[\.\-_]*\s*t|dien\s*thoai|\bdt|tel(?:ephone)?|hotline(?:\s*cskh)?|phone|cskh|lien\s*he)(?:\s*\(tel\.?\))?\s*[:\.\-]?\s*([\+@0-9OQlI\(][\d@OQlIsSB\s\.\-\(\)]{6,20})",
            re.IGNORECASE,
        )
        phone_standalone_pattern = re.compile(
            r"(?<!\d)((?:(?:\+84|0|@)(?:2\d|3\d|5\d|7\d|8\d|9\d)(?:[\s\.\-]?\d){7,8})|(?:1[89]00(?:[\s\.\-]?\d){4,6}))(?!\d)"
        )
        phone_search_lines = lines[: min(buyer_start_idx, footer_start_idx)]
        for line in phone_search_lines:
            norm_line = strip_accents(line)
            m = phone_labeled_pattern.search(norm_line)
            if m:
                cand = clean_phone_candidate(m.group(1))
                if cand:
                    data.seller_phone = cand
                    evidence["seller_phone"] = True
                    break
        if not data.seller_phone:
            for line in phone_search_lines:
                norm_line = strip_accents(line).lower()
                if any(skip in norm_line for skip in [
                    "mst", "ma so thue", "so hd", "hoa don", "so phieu", "ngay",
                    "stk", "so tai khoan", "tai khoan", "account", "cqt", "tra cuu",
                    "kg", "chai", "suat", "phan", "dia", "cai", "lon", "%",
                ]):
                    continue
                # Không lấy số điện thoại từ dòng mặt hàng có chứa số tiền
                if re.search(r"\b\d{1,3}(?:\.\d{3})+\b", line):
                    continue
                m = phone_standalone_pattern.search(normalize_ocr_digits(line))
                if m:
                    cand = clean_phone_candidate(m.group(1))
                    if cand:
                        data.seller_phone = cand
                        evidence["seller_phone"] = True
                        break

        # 3. Trích xuất Mã số thuế đơn vị bán (ưu tiên vùng trước Người mua, hỗ trợ "(Tax code)", khoảng trắng rời và bảng Supplier Code)
        tax_labeled_pattern = re.compile(
            r"(?:m\s*[\.\-_]*\s*s\s*[\.\-_]*\s*t|ma\s*s[o0eé]\s*thue|s[o0]\s*thue|tax\s*(?:id|code)?)(?:\s*\(tax\s*code\))?\s*[:\.\-]?\s*([0-9@OQlIsSB\-\s]{10,22})",
            re.IGNORECASE,
        )
        for line in (seller_lines if seller_lines else lines[:footer_start_idx]):
            m = tax_labeled_pattern.search(strip_accents(line))
            if m:
                raw_candidate = re.sub(r"\s+", "", m.group(1))
                tax_clean = clean_tax_id_candidate(raw_candidate)
                if tax_clean:
                    data.tax_id = tax_clean
                    evidence["tax_id"] = True
                    break

        # 3b. Hỗ trợ bảng tiêu đề Purchase Note ngang:
        # Dòng 1: "OrderNo OrderDate Supplier Code Com.Contract Ad.Ch"
        # Dòng 2: "46619025 _ 14/07/1976 5778772 R0490117 1"
        for idx_hdr, line_hdr in enumerate(lines[:6]):
            nl_hdr = strip_accents(line_hdr).lower()
            if "order" in nl_hdr and "supplier" in nl_hdr and idx_hdr + 1 < len(lines):
                val_line = lines[idx_hdr + 1].strip()
                m_pn = re.search(
                    r"^(\d{4,12})\s*[\_\-\|]*\s*(\d{1,2}/\d{1,2}/\d{4})\s+(\d{3,12})\b",
                    val_line,
                )
                if m_pn:
                    if not data.invoice_number:
                        data.invoice_number = m_pn.group(1).strip()
                        evidence["invoice_number"] = True
                    if not data.timestamp:
                        data.timestamp = m_pn.group(2).strip()
                        evidence["timestamp"] = True
                    if not data.tax_id:
                        data.tax_id = m_pn.group(3).strip()
                        evidence["tax_id"] = True
                # Trích xuất địa chỉ cột đầu tiên của bảng Ordered By / Delivered To
                for idx_ob in range(idx_hdr + 2, min(len(lines), idx_hdr + 10)):
                    l_ob = lines[idx_ob].strip()
                    if re.match(r"^\d{1,4}\s+[A-Za-zĐ\u00C0-\u1EF9]+,", l_ob):
                        addr_parts = re.split(r"\s+(?=\d{1,4}\s+(?:Hẻm|Hem|Ngõ|Ngo|Đường|Duong|Lang|Làng|Phố|Pho)\b)", l_ob)
                        if addr_parts and len(addr_parts[0].strip(" ,")) >= 6 and not data.seller_address:
                            data.seller_address = addr_parts[0].strip(" ,")
                            evidence["seller_address"] = True
                        break
                break

        # 4. Trích xuất Số hóa đơn (hỗ trợ cả So HD, So GD, So phieu, Ma GD, So ban VÀ "Số (No.): 00000229", "Số: 00000813")
        inv_pattern = re.compile(
            r"(?:so\s*(?:hd|gd|hoa\s*don|phieu|ban|ct)|hd\s*so|ma\s*(?:hd|gd|don)|invoice\s*(?:no\.?)?|\bso\s*\((?:invoice\s*)?no\.?\)|\bso)\s*[:\.]\s*[—\-]*\s*([A-Za-z0-9\-_]+(?:\s+\d+)*)",
            re.IGNORECASE,
        )
        for line in lines[:footer_start_idx]:
            nl = strip_accents(line)
            if any(skip in nl.lower() for skip in ["tong so", "so tai khoan", "so tham chieu", "so tham khao", "so tien", "so luong", "nghi quyet so", "website", "http", "tra cuu", "mau so"]):
                if not re.search(r"\bso\s*(?:\((?:invoice\s*)?no\.?\)|hoa\s*don|hd|gd)\s*[:\.]", nl, re.IGNORECASE):
                    continue
            # Tìm tất cả ứng viên trên dòng (vì dòng có thể có "Mẫu số: 1 ... Số (No): 00161142")
            for m in inv_pattern.finditer(nl):
                matched_prefix = m.group(0).lower()
                if "mau so" in matched_prefix or "tong so" in matched_prefix:
                    continue
                cand_inv = m.group(1).strip()
                # Nếu số hóa đơn bị tách khoảng trắng kiểu '3 97 767' -> '397767'
                if re.match(r"^\d+(?:\s+\d+)+$", cand_inv):
                    cand_inv = re.sub(r"\s+", "", cand_inv)
                else:
                    cand_inv = cand_inv.split()[0]
                if cand_inv and cand_inv.lower() not in ("vn", "tra", "cuu", "http", "https", "www") and (any(c.isdigit() for c in cand_inv) or len(cand_inv) >= 3):
                    data.invoice_number = cand_inv
                    evidence["invoice_number"] = True
                    break
            if data.invoice_number:
                break

        # 5. Trích xuất Ngày và giờ (hỗ trợ cả dd/mm/yyyy và "Ngày 28 tháng 09 năm 2024")
        datetime_pattern = re.compile(
            r"(\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\b)|"
            r"(\b\d{1,2}:\d{2}(?::\d{2})?\s+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b)|"
            r"(\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b)"
        )
        vn_text_date_pattern = re.compile(
            r"ngay(?:\s*\(?(?:date|day)\)?)?\s*(\d{1,2})\s*thang(?:\s*\(?month\)?)?\s*(\d{1,2})\s*nam(?:\s*\(?year\)?)?\s*(\d{4})",
            re.IGNORECASE,
        )
        for line in lines[:footer_start_idx]:
            m_vn = vn_text_date_pattern.search(strip_accents(line))
            if m_vn:
                dd, mm, yyyy = int(m_vn.group(1)), int(m_vn.group(2)), int(m_vn.group(3))
                if yyyy == 2042:
                    yyyy = 2024
                if 1 <= dd <= 31 and 1 <= mm <= 12:
                    data.timestamp = f"{dd:02d}/{mm:02d}/{yyyy:04d}"
                    evidence["timestamp"] = True
                    break
            m = datetime_pattern.search(line)
            if m:
                data.timestamp = m.group(0).strip()
                evidence["timestamp"] = True
                break
        if not data.timestamp:
            for line in lines:
                m = datetime_pattern.search(line)
                if m:
                    data.timestamp = m.group(0).strip()
                    evidence["timestamp"] = True
                    break

        # 6. Trích xuất Tạm tính (Subtotal - hỗ trợ cả TOTAL BF.TAX trên Purchase Note)
        subtotal_pattern = re.compile(
            r"(?:tam\s*tinh|cong\s*tien\s*hang|tien\s*hang|subtotal|subttl|total\s*bf\.?\s*tax)[^:\d\n]*[:\.]?\s*([\-]?[\d\.,/@OQlI]+(?:\s*[dDkKvVnN])?)",
            re.IGNORECASE,
        )
        for line in lines:
            m = subtotal_pattern.search(strip_accents(line))
            if m:
                val = parse_currency(m.group(1).replace("/", ","))
                if val is not None and val > 0:
                    data.subtotal = val
                    evidence["subtotal"] = True
                    break

        # 7. Trích xuất Giảm giá (Discount) - chỉ tìm trước chân trang quảng cáo, hỗ trợ "Đã giảm 37.200 đồng" và "TỔNG TIỀN ĐÃ GIẢM -8.800"
        discount_pattern = re.compile(
            r"(?:tong\s*tien\s*(?:da|a)\s*giam|giam\s*gia|chiet\s*khau|khuyen\s*mai|voucher|discount)[^:\d\n]*[:\.]?\s*([\-]?[\d\.,@OQlI]+(?:\s*[dDkKvVnN])?)",
            re.IGNORECASE,
        )
        nq_discount_pattern = re.compile(
            r"(?:da|ba)\s*giam\s+([\d\.,]+)\s*(?:dong|vnd|d\b)",
            re.IGNORECASE,
        )
        for line in lines[:footer_start_idx]:
            nl = strip_accents(line)
            if "chuong trinh khuyen mai" in nl.lower() or "tich diem" in nl.lower():
                continue
            m_nq = nq_discount_pattern.search(nl)
            if m_nq:
                val = parse_currency(m_nq.group(1))
                if val is not None and abs(val) >= 500:
                    data.discount = abs(val)
                    evidence["discount"] = True
                    break
            m = discount_pattern.search(nl)
            if m:
                val = parse_currency(m.group(1))
                if val is not None and abs(val) >= 500:
                    data.discount = abs(val)
                    evidence["discount"] = True
                    break

        # 8. Trích xuất VAT (tránh nhầm "(VAT INVOICE) Số (No.): 00000229", ưu tiên TOTAL VAT nếu có nhiều dòng VAT 5%/8%/10%)
        vat_pattern = re.compile(
            r"(?:total\s*vat|thue\s*vat|thue\s*gtgt|tien\s*thue|\bvat\b|\btax\b|\bpb1\b)(?:\s*\(?\s*\d+(?:[\.,]\d+)?\s*%\s*\)?)?\s*[:\.]?\s*([\-]?[\d\.,/@OQlI]+(?:\s*[dDkKvVnN])?)",
            re.IGNORECASE,
        )
        for line in lines[:footer_start_idx]:
            nl = strip_accents(line)
            if any(skip in nl.lower() for skip in ["vat invoice", "so (no", "ky hieu", "ma so thue", "tax code", "vat rate)", "bf.tax", "bftax", "af.tax", "aftax"]):
                continue
            m = vat_pattern.search(nl)
            if m:
                val = parse_currency(m.group(1).replace("/", ","))
                if val is not None and val >= 100:
                    data.vat_amount = val
                    evidence["vat_amount"] = True
                    if "total vat" in nl.lower():
                        break

        # 9. Trích xuất Tổng tiền thanh toán (TOTAL) & Dòng tổng hợp 3 cột GTGT (Subtotal + VAT = Total)
        if self.allow_advanced_multiline:
            total_pattern = re.compile(
                r"(?:tong\s*tien\s*phai\s*(?:t\.?\s*toan|thanh\s*toan|tra)|tong\s*cong\s*tien\s*thanh\s*toan|tong\s*cong\s*phai\s*thanh\s*toan|cong\s*tien\s*thanh\s*toan|cong\s*tien\s*ban\s*hang(?:\s*hoa)?(?:,\s*dich\s*vu)?|tong\s*thanh\s*toan|tong\s*cong|tong\s*tien|phai\s*t\.?\s*toan|thanh\s*toan|phai\s*tra|phai\s*tt|phai\s*thu|\btc\b|total\s*af\.?\s*tax|total\s*bf\.?\s*tax|total)[^:\d\n]*[:\.]?\s*([\-]?[\d\.,/@OQlI]+(?:\s*[dDkKvVnN])?)",
                re.IGNORECASE,
            )
        else:
            total_pattern = re.compile(
                r"(?:tong\s*tien\s*phai\s*(?:t\.?\s*toan|thanh\s*toan|tra)|tong\s*cong\s*tien\s*thanh\s*toan|tong\s*cong\s*phai\s*thanh\s*toan|cong\s*tien\s*thanh\s*toan|cong\s*tien\s*ban\s*hang(?:\s*hoa)?(?:,\s*dich\s*vu)?|tong\s*thanh\s*toan|tong\s*cong|tong\s*tien|phai\s*t\.?\s*toan|thanh\s*toan|phai\s*thu|total\s*af\.?\s*tax|total\s*bf\.?\s*tax|total)[^:\d\n]*[:\.]?\s*([\-]?[\d\.,/@OQlI]+(?:\s*[dDkKvVnN])?)",
                re.IGNORECASE,
            )
        for line in lines[:footer_start_idx]:
            norm_l = strip_accents(line)
            low_l = norm_l.lower()
            if any(
                skip in low_l
                for skip in [
                    "hinh thuc thanh toan",
                    "phuong thuc",
                    "thanh toan bang",
                    "dong tien thanh toan",
                    "tien khach dua",
                    "khach dua",
                    "khach tra",
                    "tien thua",
                    "tien thoi",
                    "tien tra lai",
                    "tra lai khach",
                    "cash tendered",
                    "total vat",
                    "total qty",
                    "total net",
                    "da giam",
                    "a giam",
                    "giam gia",
                    "chiet khau",
                    "khuyen mai",
                    "hotline",
                    "tong dai",
                    "sdt",
                    "dien thoai",
                    "website",
                    "ma so thue",
                    "mst",
                    "so tai khoan",
                    "stk",
                ]
            ):
                continue
            # Kiểm tra dòng tổng hợp 3 cột chuẩn Hóa đơn GTGT: [Tiền trước thuế] [Tiền thuế GTGT] [Tổng cộng thanh toán]
            line_nums = [
                parse_currency(m_n.group(0))
                for m_n in re.finditer(r"\b\d{1,3}(?:[\.,]\d{3})+\b", norm_l)
            ]
            line_nums = [x for x in line_nums if x is not None and x >= 500]
            if len(line_nums) >= 3:
                a_val, b_val, c_val = line_nums[-3], line_nums[-2], line_nums[-1]
                if abs((a_val + b_val) - c_val) <= 50 and ("tong" in low_l or "thue suat" in low_l or len(line_nums) == 3):
                    data.subtotal = a_val
                    data.vat_amount = b_val
                    data.total_cost = c_val
                    evidence["subtotal"] = True
                    evidence["vat_amount"] = True
                    evidence["total_cost"] = True
                    if "tong" in low_l:
                        break
                    continue

            m = total_pattern.search(norm_l)
            if m:
                raw_tot_tok = m.group(1).strip()
                # Chặn số bắt đầu bằng '0' (SĐT/Hotline như 02471066866) hoặc số định danh liền >= 8 chữ số không có dấu phân cách
                if raw_tot_tok.startswith("0"):
                    continue
                if "." not in raw_tot_tok and "," not in raw_tot_tok and "/" not in raw_tot_tok and len(re.sub(r"\D", "", raw_tot_tok)) >= 8:
                    continue
                val = parse_currency(raw_tot_tok.replace("/", ","))
                if val is not None and val >= 500:
                    id_digits = {
                        re.sub(r"\D", "", str(x)).lstrip("0")
                        for x in (data.seller_phone, data.tax_id, data.invoice_number)
                        if x and len(re.sub(r"\D", "", str(x))) >= 6
                    }
                    if str(val) in id_digits or re.match(r"^(?:1800|1900)\d{4,6}$", str(val)):
                        continue
                    data.total_cost = val
                    evidence["total_cost"] = True

        # 10. Trích xuất Phương thức thanh toán
        payment_pattern = re.compile(
            r"(?:hinh\s*thuc\s*thanh\s*toan|phuong\s*thuc\s*(?:tt|thanh\s*toan)|\bhttt\b|thanh\s*toan\s*bang)(?:\s*\([^\)]*\))?\s*[:\.]?\s*(.+)",
            re.IGNORECASE,
        )
        for line in lines[:footer_start_idx]:
            m = payment_pattern.search(strip_accents(line))
            if m:
                if ":" in line:
                    pm_cand = line.split(":", 1)[1].strip()
                else:
                    pm_cand = line[m.start(1) :].strip()
                pm_cand = re.split(r"\s+(?:Số\s*tài\s*khoản|So\s*tai\s*khoan|STK|Phương\s*thức)", pm_cand, flags=re.IGNORECASE)[0].strip(" |.,;-)")
                if pm_cand:
                    data.payment_method = pm_cand
                    evidence["payment_method"] = True
                    break
        if not data.payment_method:
            norm_raw = strip_accents(raw_text).lower()
            for kw, label in [
                ("tm/ck", "TM/CK"),
                ("tien mat/chuyen khoan", "Tiền mặt/Chuyển khoản"),
                ("tien mat", "Tiền mặt"),
                ("chuyen khoan", "Chuyển khoản"),
                ("the visa", "Thẻ Visa"),
                ("the master", "Thẻ Master"),
                ("momo", "MoMo"),
                ("vnpay", "VNPay"),
                ("zalopay", "ZaloPay"),
            ]:
                if kw in norm_raw:
                    data.payment_method = label
                    evidence["payment_method"] = True
                    break

        # 10.5. Trích xuất Tiền khách trả (cash_received) và Tiền thối lại / Tiền trả lại (change_returned)
        cash_in_pattern = re.compile(
            r"(?:tien\s*khach\s*(?:tra|dua)|khach\s*(?:tra|dua)|cash\s*tendered|tien\s*nhan)\s*[:\.\-]?\s*(?:vnd|vnđ|đ)?\s*[:\.\-]?\s*([\d\.,@OQlI]+(?:\s*[kK])?)",
            re.IGNORECASE,
        )
        change_out_pattern = re.compile(
            r"(?:(?:tien\s*)?(?:tra\s*lai|thoi\s*lai)|tien\s*thua|tra\s*lai\s*khach|change)\s*(?:vnd|vnđ|đ)?\s*[:\.\-]?\s*(?:vnd|vnđ|đ)?\s*[:\.\-]?\s*([\d\.,@OQlI]+(?:\s*[kK])?)",
            re.IGNORECASE,
        )
        cash_in_label_only = re.compile(
            r"(?:tien\s*khach\s*(?:tra|dua)|khach\s*(?:tra|dua)|cash\s*tendered|tien\s*nhan)\s*[:\.\-]?\s*$",
            re.IGNORECASE,
        )
        change_out_label_only = re.compile(
            r"(?:(?:tien\s*)?(?:tra\s*lai|thoi\s*lai)|tien\s*thua|tra\s*lai\s*khach|change)\s*(?:vnd|vnđ|đ)?\s*[:\.\-]?\s*$",
            re.IGNORECASE,
        )
        next_line_amount_re = re.compile(r"^(?:vnd|vnđ|đ)?\s*[:\.\-]?\s*([\d\.,@OQlI]+(?:\s*[kK])?)\s*(?:vnd|vnđ|đ)?$", re.IGNORECASE)
        scan_lines = lines[:footer_start_idx]
        for idx_c, line in enumerate(scan_lines):
            nl = strip_accents(line).strip()
            if data.cash_received is None:
                m_in = cash_in_pattern.search(nl)
                tok = m_in.group(1).strip() if m_in else None
                if tok is None and cash_in_label_only.search(nl) and idx_c + 1 < len(scan_lines):
                    m_next = next_line_amount_re.match(strip_accents(scan_lines[idx_c + 1]).strip())
                    if m_next:
                        tok = m_next.group(1).strip()
                if tok and not tok.startswith("0"):
                    v_in = parse_currency(tok)
                    if v_in is not None and 500 <= v_in < 500_000_000:
                        data.cash_received = v_in
                        evidence["cash_received"] = True
            if data.change_returned is None:
                m_ch = change_out_pattern.search(nl)
                tok = m_ch.group(1).strip() if m_ch else None
                if tok is None and change_out_label_only.search(nl) and idx_c + 1 < len(scan_lines):
                    m_next = next_line_amount_re.match(strip_accents(scan_lines[idx_c + 1]).strip())
                    if m_next:
                        tok = m_next.group(1).strip()
                if tok:
                    v_ch = 0 if tok == "0" else (None if tok.startswith("0") else parse_currency(tok))
                    if v_ch is not None and 0 <= v_ch < 500_000_000:
                        data.change_returned = v_ch
                        evidence["change_returned"] = True

        # 11. Bóc tách danh sách mặt hàng (hỗ trợ cả hóa đơn in nhiệt 1-2 dòng và hóa đơn bảng GTGT/Bán hàng nhiều cột)
        excluded_item_kw = [
            "tong cong", "tong thanh toan", "tong tien", "tong so", "tong sl", "tam tinh", "subtotal", "subttl",
            "total", "thue vat", "thue suat", "thue gtgt", "giam gia", "da giam", "cong tien", "tien thue",
            "hang hoa chiu thue", "hang hoa khong chiu thue",
            "tien khach tra", "tien khach dua", "khach tra", "khach dua", "tien mat", "tien thua", "tien thoi",
            "tien tra lai", "tra lai", "chuyen khoan", "thanh toan", "phai t.toan", "phai tra", "phai tt",
            "the visa", "the master", "momo", "vnpay", "zalopay", "cash", "change", "tendered",
            "bao gom thue", "gia da bao gom", "diem tich luy", "diem thuong", "tiet kiem",
            "sdt", "tel", "mst", "ma so thue", "ngay", "so hd", "dia chi", "service", "charge", "pb1",
            "so tai khoan", "stk", "chuong trinh khuyen mai", "voucher", "hotline", "nguoi mua", "nguoi ban",
        ]
        qty_only_line_re = re.compile(
            r"^(\d+(?:[\.,]\d+)?|[lIT])[\;\:\]\}\)]?\s+([\d\.,@OQlI]+[kK]?)\s+([\d\.,@OQlI]+[kK]?)$"
        )
        qty_first_pattern = re.compile(
            r"^(?:[\*ˆ\-\s]*)(?:(\d+(?:[\.,]\d+)?|[lI])\s+)?([A-Za-z\u00C0-\u1EF9\s\d\-\(\)\+/]+?)\s+([\d\.,@OQlI]+[kK]?)$"
        )

        pending_item_name: Optional[str] = None
        pending_original_price: Optional[int] = None
        pending_from_barcode: bool = False
        for line in lines[:footer_start_idx]:
            norm_l = strip_accents(line).lower()
            # Dừng quét mặt hàng ngay khi chạm khu vực tổng kết tiền / thanh toán cuối bảng
            if re.search(
                r"^(?:tam\s*tinh|cong\s*tien\s*ban\s*hang|tong\s*hop|thue\s*suat\s*\d+|tong\s*cong|tong\s*tien|tong\s*thanh\s*toan|tong\s*so|tien\s*khach\s*(?:tra|dua)|tien\s*mat|tien\s*(?:thua|thoi|tra\s*lai)|phai\s*(?:t\.?\s*toan|thanh\s*toan|tra)|hang\s*hoa\s*(?:khong\s*)?chiu\s*thue|chuong\s*trinh\s*khuyen\s*mai)\b",
                norm_l.strip(" |().-_"),
            ):
                break

            # Hỗ trợ định dạng key-value do VLM xuất ra (vd: "Tên hàng: 893456... Phở vifon bò NT" / "SL: 10 ĐVT: GOI Đơn giá: 5,100 Thành tiền: 51,000")
            m_vlm_name = re.match(r"^(?:ten\s*hang|san\s*pham|mat\s*hang)\s*[:\-]\s*(.+)$", norm_l.strip(), flags=re.IGNORECASE)
            if m_vlm_name:
                raw_after_colon = re.sub(r"^[^:]+:\s*", "", line.strip()).strip()
                raw_after_colon = re.sub(r"^[A-Za-z]?\d{8,14}\s+", "", raw_after_colon).strip()
                if len(raw_after_colon) >= 3 and not _is_unit_or_label_only(raw_after_colon):
                    pending_item_name = raw_after_colon
                    pending_original_price = None
                continue

            m_vlm_kv = re.search(
                r"(?:sl|so\s*luong)\s*[:\-]?\s*(\d+(?:[\.,]\d+)?).*?(?:don\s*gia|gia\s*ban)\s*[:\-]?\s*([\d\.,]+).*?(?:thanh\s*tien|tong)\s*[:\-]?\s*([\d\.,]+)",
                norm_l.strip(),
                flags=re.IGNORECASE,
            )
            if m_vlm_kv and pending_item_name:
                q_kv = float(m_vlm_kv.group(1).replace(",", "."))
                u_kv = parse_currency(m_vlm_kv.group(2))
                t_kv = parse_currency(m_vlm_kv.group(3))
                if u_kv and t_kv and 500 <= u_kv < 500_000_000 and 500 <= t_kv < 500_000_000:
                    data.items.append(
                        ReceiptItem(
                            item_name=_clean_item_name_tabular(pending_item_name),
                            quantity=q_kv,
                            original_price=pending_original_price,
                            unit_price=u_kv,
                            total_price=t_kv,
                        )
                    )
                    pending_item_name = None
                    pending_original_price = None
                    continue

            if any(k in norm_l for k in excluded_item_kw) or any(
                hdr in norm_l for hdr in ("hoa don ban hang", "hoa don thanh toan", "phieu thanh toan", "ten hang", "don gia", "thanh tien")
            ):
                pending_item_name = None
                pending_original_price = None
                pending_from_barcode = False
                continue

            # Trường hợp 2 dòng POS siêu thị Việt Nam:
            # Dòng trên: [Mã vạch] Tên sản phẩm (pending_item_name)
            # Dòng giữa (tùy chọn): Giá đăng ký / Giá gốc: 7,250 (pending_original_price)
            # Dòng dưới: [Giá bán:] [SL] [ĐVT: GOI/HOP/HO2/CAI/CHAI...] [Đơn giá] [Thành tiền]
            norm_strip_line = strip_accents(line.strip())
            m_unit_line = _TWO_LINE_UNIT_PRICE_RE.match(norm_strip_line) or _TWO_LINE_GIABAN_FLEX_RE.match(norm_strip_line)
            if m_unit_line:
                if pending_item_name:
                    q_s, u_s, t_s = m_unit_line.groups()
                    q_v = 1.0 if q_s in ("l", "I", "T", "|", "i", "!") else float(q_s.replace(",", "."))
                    u_v = parse_currency(u_s)
                    t_v = parse_currency(t_s)
                    if u_v and t_v and 500 <= u_v < 500_000_000 and 500 <= t_v < 500_000_000:
                        if abs(q_v * u_v - t_v) > max(100, 0.02 * t_v) and t_v >= u_v:
                            inf_q = round(float(t_v) / float(u_v))
                            if 1 <= inf_q <= 500 and abs(inf_q * u_v - t_v) <= 100:
                                q_v = float(inf_q)
                        data.items.append(
                            ReceiptItem(
                                item_name=_clean_item_name_tabular(pending_item_name),
                                quantity=q_v,
                                original_price=pending_original_price,
                                unit_price=u_v,
                                total_price=t_v,
                            )
                        )
                pending_item_name = None
                pending_original_price = None
                pending_from_barcode = False
                continue

            # Trường hợp 2 dòng chịu nhiễu OCR có cột ĐVT (vd: '| 1 TU1 32,000 32,000', 'I CH4 225,000 225,000 ]')
            # Chỉ chấp nhận khi đang có pending_item_name và thỏa điều kiện toán học SL * Đơn giá == Thành tiền
            if pending_item_name:
                m_flex_u = _TWO_LINE_FLEX_QTY_UNIT_PRICE_RE.match(norm_strip_line)
                if m_flex_u:
                    q_s, u_s, t_s = m_flex_u.groups()
                    u_v = parse_currency(u_s)
                    t_v = parse_currency(t_s)
                    if u_v and t_v and 500 <= u_v < 500_000_000 and 500 <= t_v < 500_000_000:
                        if not q_s or q_s in ("l", "I", "T", "|", "i", "!"):
                            q_v = round(float(t_v) / float(u_v), 2) if (u_v > 0 and t_v >= u_v) else 1.0
                            if abs(q_v - round(q_v)) < 0.02:
                                q_v = float(int(round(q_v)))
                        else:
                            try:
                                q_v = float(q_s.replace(",", "."))
                            except ValueError:
                                q_v = 1.0
                        if 0 < q_v <= 500 and abs(q_v * u_v - t_v) <= max(100, 0.02 * t_v):
                            data.items.append(
                                ReceiptItem(
                                    item_name=_clean_item_name_tabular(pending_item_name),
                                    quantity=q_v,
                                    original_price=pending_original_price,
                                    unit_price=u_v,
                                    total_price=t_v,
                                )
                            )
                            pending_item_name = None
                            pending_original_price = None
                            pending_from_barcode = False
                            continue

            # Trường hợp dòng trên là sản phẩm có mã vạch (pending_from_barcode=True) và dòng giá bị OCR làm hỏng nặng phần chữ đầu
            # (vd: 'là ------- 1B 19 5,100 51,000' hoặc '--- 30 3,167 95,010'), nhưng 2 số tiền cuối khớp bội số nguyên t_v == q * u_v
            if pending_item_name and pending_from_barcode:
                m_tail_2p = re.search(
                    r"(\d{1,3}(?:[\.,]\d{3})+)\s+(\d{1,3}(?:[\.,]\d{3})+)(?:\s*[^0-9\s]{1,3})?$",
                    norm_strip_line,
                )
                if m_tail_2p:
                    u_v = parse_currency(m_tail_2p.group(1))
                    t_v = parse_currency(m_tail_2p.group(2))
                    if u_v and t_v and 500 <= u_v <= t_v < 500_000_000:
                        inf_q = round(float(t_v) / float(u_v))
                        if 1 <= inf_q <= 500 and abs(inf_q * u_v - t_v) <= 100:
                            data.items.append(
                                ReceiptItem(
                                    item_name=_clean_item_name_tabular(pending_item_name),
                                    quantity=float(inf_q),
                                    original_price=pending_original_price,
                                    unit_price=u_v,
                                    total_price=t_v,
                                )
                            )
                            pending_item_name = None
                            pending_original_price = None
                            pending_from_barcode = False
                            continue

            # Trường hợp 2 dòng POS FPT / KiotViet / MiniMart:
            # Dòng trên (1-2 dòng): [STT] Tên sản phẩm (pending_item_name)
            # Dòng dưới: [Đơn giá] [SL] [ĐVT: GOI/HOP/CAI...] [Thành tiền]
            m_pqu_line = _TWO_LINE_PRICE_QTY_UNIT_RE.match(strip_accents(line.strip()))
            if m_pqu_line:
                if pending_item_name:
                    u_s, q_s, t_s = m_pqu_line.groups()
                    q_v = 1.0 if q_s in ("l", "I", "T") else float(q_s.replace(",", "."))
                    u_v = parse_currency(u_s)
                    t_v = parse_currency(t_s)
                    if u_v and t_v and 500 <= u_v < 500_000_000 and 500 <= t_v < 500_000_000 and 0 < q_v <= 500:
                        data.items.append(
                            ReceiptItem(
                                item_name=_clean_item_name_tabular(pending_item_name),
                                quantity=q_v,
                                unit_price=u_v,
                                total_price=t_v,
                            )
                        )
                pending_item_name = None
                continue

            # Trường hợp 2 dòng POS VinCommerce/WinMart:
            # Dòng trên: Tên sản phẩm (pending_item_name)
            # Dòng dưới: [Mã vạch 8-14 số] [Đơn giá] [SL] [Thành tiền]
            m_bc_line = re.match(
                r"^\d{8,14}\s+([\d\.,@OQlI]+)\s+(\d+(?:[\.,]\d+)?|[lIT])\s+([\d\.,@OQlI]+)$",
                strip_accents(line.strip()),
            )
            if m_bc_line:
                if pending_item_name:
                    u_s, q_s, t_s = m_bc_line.groups()
                    q_v = 1.0 if q_s in ("l", "I", "T") else float(q_s.replace(",", "."))
                    u_v = parse_currency(u_s)
                    t_v = parse_currency(t_s)
                    if u_v and t_v and 500 <= u_v < 500_000_000 and 500 <= t_v < 500_000_000 and 0 < q_v <= 500:
                        data.items.append(
                            ReceiptItem(
                                item_name=_clean_item_name_tabular(pending_item_name),
                                quantity=q_v,
                                unit_price=u_v,
                                total_price=t_v,
                            )
                        )
                pending_item_name = None
                continue

            # Trường hợp 2 dòng POS Co.op Mart:
            # Dòng trên: [Mã vạch 12-14 số] Tên sản phẩm (pending_item_name)
            # Dòng dưới: VAT10% [SL] [Đơn giá] [Thành tiền]  hoặc  VAT05% [Đơn giá] [Thành tiền]
            m_coop_vat = re.match(
                r"^VAT\s*\d{1,2}\s*%\s+(?:(\d+(?:[\.,]\d+)?)\s+)?([\d\.,@OQlI]+)\s+([\d\.,@OQlI]+)$",
                strip_accents(line.strip()),
                flags=re.IGNORECASE,
            )
            if m_coop_vat:
                if pending_item_name:
                    q_s, u_s, t_s = m_coop_vat.groups()
                    u_v = parse_currency(u_s)
                    t_v = parse_currency(t_s)
                    if u_v and t_v and 500 <= u_v < 500_000_000 and 500 <= t_v < 500_000_000:
                        if q_s:
                            q_v = float(q_s.replace(",", "."))
                        else:
                            q_v = round(float(t_v) / float(u_v), 3) if u_v > 0 else 1.0
                        if 0 < q_v <= 500:
                            data.items.append(
                                ReceiptItem(
                                    item_name=_clean_item_name_tabular(pending_item_name),
                                    quantity=q_v,
                                    unit_price=u_v,
                                    total_price=t_v,
                                )
                            )
                pending_item_name = None
                continue

            # Bắt Giá gốc / Giá đăng ký / Giá niêm yết (kể cả có nhiễu OCR đầu dòng như '| Giá đăng ký: 5,500') để gán vào mặt hàng kế tiếp
            m_orig = re.search(
                r"(?:gia\s*dang\s*ky|gia\s*niem\s*yet|gia\s*goc)\s*[:\.\-]?\s*([\d\.,@OQlI]+)",
                norm_l.strip(),
            )
            if m_orig:
                orig_v = parse_currency(m_orig.group(1))
                if orig_v is not None and 500 <= orig_v < 500_000_000:
                    if pending_item_name is None and data.items and data.items[-1].original_price is None and data.items[-1].unit_price:
                        if orig_v >= data.items[-1].unit_price and orig_v <= data.items[-1].unit_price * 2.5:
                            data.items[-1].original_price = orig_v
                            continue
                    pending_original_price = orig_v
                continue
            if re.match(r"^\d+(?:[\.,]\d+)?\s*(?:kg|g|gr|l|ml)\s*$", norm_l.strip(), flags=re.IGNORECASE):
                continue
            if re.match(
                r"^[\d\.,]+\s*/\s*(?:kg|g|gr|l|ml)\s*[x×\*]\s*[\d\.,]+\s*(?:kg|g|gr|l|ml)?\s*$",
                norm_l.strip(),
                flags=re.IGNORECASE,
            ):
                continue

            # Trường hợp 2 dòng (dòng trên là Tên món, dòng dưới chỉ có: [SL] [Đơn giá] [Thành tiền])
            m_qonly = qty_only_line_re.match(line.strip())
            if m_qonly:
                if self.allow_advanced_multiline and pending_item_name:
                    q_s, u_s, t_s = m_qonly.groups()
                    q_v = 1.0 if q_s in ("l", "I", "T") else float(q_s.replace(",", "."))
                    u_v = parse_currency(u_s)
                    t_v = parse_currency(t_s)
                    if u_v and t_v and 500 <= u_v < 500_000_000 and 500 <= t_v < 500_000_000:
                        data.items.append(
                            ReceiptItem(
                                item_name=_clean_item_name_tabular(pending_item_name),
                                quantity=q_v,
                                unit_price=u_v,
                                total_price=t_v,
                            )
                        )
                pending_item_name = None
                continue

            parsed_item = _extract_tabular_or_thermal_item(line)
            if parsed_item is not None:
                norm_name = strip_accents(parsed_item.item_name).lower()
                if not any(k in norm_name for k in excluded_item_kw) and not _is_unit_or_label_only(parsed_item.item_name):
                    data.items.append(parsed_item)
                    pending_item_name = None
                    continue

            # Thử mẫu POS rút gọn (SL Tên Thành_tiền)
            m_qty = qty_first_pattern.match(line)
            if m_qty:
                qty_str, name, total_str = m_qty.groups()
                qty_val = 1.0 if (not qty_str or qty_str in ("l", "I")) else float(qty_str.replace(",", "."))
                clean_n = _clean_item_name_tabular(name)
                norm_name = strip_accents(clean_n).lower()
                if (
                    len(clean_n) >= 2
                    and any(c.isalpha() for c in clean_n)
                    and not any(k in norm_name for k in excluded_item_kw)
                    and not _is_unit_or_label_only(clean_n)
                ):
                    p_val = parse_currency(total_str)
                    if p_val and 1000 <= p_val < 500_000_000 and qty_val <= 100:
                        data.items.append(
                            ReceiptItem(
                                item_name=clean_n,
                                quantity=qty_val,
                                unit_price=int(p_val / qty_val) if qty_val > 0 else p_val,
                                total_price=p_val,
                            )
                        )
                        pending_item_name = None
                        continue

            # Ghi nhận dòng tên sản phẩm cho mẫu 2 dòng (hỗ trợ cả dòng có mã vạch 8-14 số dù có nhiễu OCR phía trước như '5) ` ', '© <3 ', 'si) ')
            m_bc_prod = re.match(r"^.{0,12}?(\d{8,14})\s+([A-Za-z\u00C0-\u1EF9].+)$", line.strip())
            if m_bc_prod:
                stripped_for_name = m_bc_prod.group(2).rstrip(" :;|-_.\\/")
                is_barcode_product = True
            else:
                line_no_lead_noise = re.sub(r"^[^A-Za-z0-9\u00C0-\u1EF9]{1,3}\s*", "", line.strip())
                stripped_for_name = re.sub(r"^\d{8,14}\s+", "", line_no_lead_noise).rstrip(" :;|-_.\\/")
                is_barcode_product = False
            # Cắt ký tự rác 1-2 chữ cái bị OCR dính ở cuối sau NT/N0/NO (vd: 'Phổ vifon bò NT Ee' -> 'Phổ vifon bò')
            stripped_for_name = re.sub(r"\s+(?:NT|N0|NO)(?:\s+[A-Za-z]{1,2})?\s*$", "", stripped_for_name).strip(" :;|-_.\\/")
            has_trailing_price = bool(re.search(r"\d{1,3}(?:[\.,]\d{3})+\s*$", stripped_for_name))
            is_weighted_product = bool(re.search(r"/\s*(?:kg|g|gr|l|ml)\b", norm_l))
            if (
                len(stripped_for_name) >= 3
                and any(c.isalpha() for c in stripped_for_name)
                and not has_trailing_price
                and (is_barcode_product or ":" not in stripped_for_name)
                and (is_barcode_product or is_weighted_product or sum(c.isdigit() for c in stripped_for_name) <= 5)
                and not any(
                    w in norm_l
                    for w in [
                        "hoa don", "cong ty", "stt", "ten hang",
                        "don vi", "thanh tien", "don gia", "so gd", "thu ngan", "quay",
                        "cam on", "hen gap lai", "minimart", "sieu thi", "cho ", "phuong ",
                        "quan ", "tinh ", "thanh pho", "khach hang", "thoi gian",
                    ]
                )
            ):
                # Hỗ trợ tên mặt hàng bị xuống dòng 2 dòng (vd: '1 HAT NEM KNORR THIT THAN-XUONG' + 'ONG & TUY 350GR')
                starts_new_item = is_barcode_product or bool(re.match(r"^\d{1,2}\s+[A-Za-z\u00C0-\u1EF9]", line.strip()))
                cleaned_cand = _clean_item_name_tabular(stripped_for_name)
                if pending_item_name and not starts_new_item and len(pending_item_name) + len(cleaned_cand) <= 95:
                    pending_item_name = f"{pending_item_name} {cleaned_cand}".strip()
                else:
                    pending_item_name = cleaned_cand
                    pending_from_barcode = is_barcode_product
                    pending_original_price = None

        # 12. Đối chiếu Tổng tiền hàng & Giảm giá theo Nghị quyết (ví dụ: tổng các món 6.200.000 - giảm 37.200 = 6.162.800)
        if data.items:
            sum_items = sum(it.total_price for it in data.items if it.total_price and it.total_price > 0)
            if sum_items > 0:
                if data.subtotal is None and data.discount and data.total_cost:
                    if abs((sum_items - data.discount) - data.total_cost) <= 1000:
                        data.subtotal = sum_items
                        evidence["subtotal"] = True
                elif data.subtotal is None and data.vat_amount and data.total_cost:
                    if abs((sum_items + data.vat_amount) - data.total_cost) <= 1000:
                        data.subtotal = sum_items
                        evidence["subtotal"] = True

        return data, evidence

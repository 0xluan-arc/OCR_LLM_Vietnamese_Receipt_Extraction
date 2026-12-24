"""Module tích hợp Large Language Model (LLM) đa cấp thích nghi theo khung lý thuyết Nested Learning.

Bao gồm:
- Tuần tự hóa bố cục tọa độ lượng tử hóa [0, 1000] kiểu LMDX.
- Các chế độ thích nghi: zero_shot, few_shot_cms, few_shot_layout, lora, lora_few_shot.
- Kết nối HTTP chuẩn OpenAI-compatible (Ollama, vLLM, Groq, OpenAI).
- Vòng lặp tự sửa lỗi "Self-Referential Local Surprise Signal (LSS) Retry" (tối đa 1 lần).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from receipt_extraction.config import config
from receipt_extraction.extraction.base import BaseExtractor
from receipt_extraction.memory.cms_store import ContinuumMemoryStore, MemoryEpisode
from receipt_extraction.ocr.base import OCRLine, OCRResult
from receipt_extraction.schemas.receipt import (
    ReceiptData,
    ReceiptItem,
    ValidationIssue,
    ValidationSeverity,
)
from receipt_extraction.validation.receipt_validator import (
    sanitize_and_ground_receipt_data,
    validate_receipt_data,
)


class LLMNotConfiguredError(Exception):
    """Ngoại lệ ném ra khi LLM chưa được cấu hình nhà cung cấp hoặc thiếu API key."""
    pass


RECEIPT_EXTRACTION_SYSTEM_PROMPT = """Bạn là bộ trích xuất JSON chính xác tuyệt đối cho hóa đơn bán lẻ và hóa đơn GTGT Việt Nam.
Chỉ trích xuất thông tin CÓ THẬT trong văn bản OCR đầu vào thành DUY NHẤT 1 object JSON với đúng 12 khóa sau:
{
  "seller_name": string hoặc null,
  "seller_address": string hoặc null,
  "seller_phone": string hoặc null,
  "tax_id": string hoặc null,
  "invoice_number": string hoặc null,
  "timestamp": string hoặc null,
  "items": [{"item_name": string, "quantity": float, "original_price": int hoặc null, "unit_price": int hoặc null, "total_price": int hoặc null}],
  "subtotal": int hoặc null,
  "discount": int hoặc null,
  "vat_amount": int hoặc null,
  "total_cost": int hoặc null,
  "cash_received": int hoặc null,
  "change_returned": int hoặc null,
  "payment_method": string hoặc null
}
Quy tắc BẮT BUỘC:
1. Chuẩn hóa tiền VNĐ thành số nguyên dương (bỏ đ/VND, bỏ dấu '.' và ',' ngăn cách nghìn: 146,010 -> 146010, 51.000 -> 51000; CẤM hiểu nhầm dấu chấm nghìn thành số thập phân).
2. Nếu 1 dòng món có 2 đơn giá (giá niêm yết/giá đăng ký và giá bán giảm): đưa giá cao hơn vào original_price, đưa giá nhân với quantity ra total_price vào unit_price.
3. Trường nào không xuất hiện trong văn bản OCR hoặc chứa ký hiệu [?] bắt buộc trả về null, tuyệt đối không bịa; không lấy SĐT/Hotline/MST/Mã vạch làm total_cost.
4. Phân biệt rõ total_cost (Tổng thanh toán) với cash_received (Tiền khách trả) và change_returned (Tiền thối/trả lại). Chỉ xuất duy nhất 1 JSON object hợp lệ, không thêm lời giải thích.
"""


def serialize_ocr_with_layout(ocr_result: OCRResult, use_layout: bool = False) -> str:
    """Tuần tự hóa danh sách OCRLine theo thứ tự đọc (Reading Order) và tọa độ lượng tử hóa [0, 1000] kiểu LMDX.

    Cải tiến cho hóa đơn nhiều cột:
    - Phân cụm các hộp chữ vào từng hàng ngang dựa theo độ chồng lấp trục Y (thay vì chia cứng y_min // 12).
    - Sắp xếp các cụm trong cùng một hàng theo thứ tự từ trái sang phải (x_min).
    - Nếu không bật layout tọa độ, các cột cách xa nhau theo phương ngang (Delta X lớn) trên cùng một hàng
      sẽ được ngăn cách rõ bằng ký hiệu ' | ' để LLM không đọc nhầm cột.
    """
    lines = [l for l in (ocr_result.lines or []) if l.text and l.text.strip()]
    if not lines:
        return ocr_result.raw_text or ""

    has_boxes = any(l.bounding_box is not None for l in lines)
    if not has_boxes:
        return "\n".join(l.text.strip() for l in lines)

    # Phân cụm các OCRLine vào từng hàng ngang (row bands) theo tâm Y và độ chồng lấp chiều cao
    by_y = sorted(
        lines,
        key=lambda l: (
            ((l.bounding_box.y_min + l.bounding_box.y_max) * 0.5) if l.bounding_box else 0.0,
            l.bounding_box.x_min if l.bounding_box else 0,
        ),
    )
    rows: List[List[OCRLine]] = []
    for ln in by_y:
        bb = ln.bounding_box
        if bb is None:
            rows.append([ln])
            continue
        lh = max(1, bb.y_max - bb.y_min)
        l_cy = (bb.y_min + bb.y_max) * 0.5
        placed = False
        for row in rows:
            boxed_in_row = [r for r in row if r.bounding_box is not None]
            if not boxed_in_row:
                continue
            r_ymin = min(r.bounding_box.y_min for r in boxed_in_row if r.bounding_box)
            r_ymax = max(r.bounding_box.y_max for r in boxed_in_row if r.bounding_box)
            rh = max(1, r_ymax - r_ymin)
            r_cy = (r_ymin + r_ymax) * 0.5
            overlap_y = min(r_ymax, bb.y_max) - max(r_ymin, bb.y_min)
            min_h = min(rh, lh)
            if overlap_y >= 0.45 * min_h or abs(r_cy - l_cy) <= 0.48 * min_h:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])

    for row in rows:
        row.sort(key=lambda l: (l.bounding_box.x_min if l.bounding_box else 0))

    sorted_lines = [ln for row in rows for ln in row]
    max_x = max((l.bounding_box.x_max for l in sorted_lines if l.bounding_box), default=1)
    max_y = max((l.bounding_box.y_max for l in sorted_lines if l.bounding_box), default=1)
    max_x = max(max_x, 1)
    max_y = max(max_y, 1)

    if not use_layout:
        col_gap_limit = max(35, int(max_x * 0.14))
        row_texts: List[str] = []
        for row in rows:
            if len(row) == 1:
                row_texts.append(row[0].text.strip())
                continue
            parts: List[str] = [row[0].text.strip()]
            for prev_ln, cur_ln in zip(row, row[1:]):
                p_bb, c_bb = prev_ln.bounding_box, cur_ln.bounding_box
                if p_bb and c_bb:
                    delta_x = c_bb.x_min - p_bb.x_max
                    avg_h = max(1, ((p_bb.y_max - p_bb.y_min) + (c_bb.y_max - c_bb.y_min)) // 2)
                    sep = " | " if delta_x > max(col_gap_limit, int(2.8 * avg_h)) else " "
                else:
                    sep = " "
                parts.append(sep + cur_ln.text.strip())
            row_texts.append("".join(parts))
        return "\n".join(row_texts)

    formatted_lines: List[str] = []
    for l in sorted_lines:
        text = l.text.strip()
        if not text:
            continue
        if l.bounding_box:
            bb = l.bounding_box
            qx0 = min(1000, max(0, int(round(1000 * bb.x_min / max_x))))
            qy0 = min(1000, max(0, int(round(1000 * bb.y_min / max_y))))
            qx1 = min(1000, max(0, int(round(1000 * bb.x_max / max_x))))
            qy1 = min(1000, max(0, int(round(1000 * bb.y_max / max_y))))
            formatted_lines.append(f"[{qx0},{qy0},{qx1},{qy1}] {text}")
        else:
            formatted_lines.append(text)

    return "\n".join(formatted_lines)


def _normalize_llm_parsed_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Chuẩn hóa các trường số tiền bị LLM xuất dưới dạng số thực dấu chấm phần nghìn (ví dụ: 118.8 -> 118800) hoặc số âm."""
    if not isinstance(d, dict):
        return d

    def _norm_money(val: Any) -> Optional[int]:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, float):
            if val == 0.0:
                return 0
            abs_v = abs(val)
            if 0.0 < abs_v < 1000.0:
                return int(round(abs_v * 1000))
            return int(round(abs_v))
        if isinstance(val, int):
            return abs(val)
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return None
            from receipt_extraction.extraction.regex_baseline import parse_currency
            return parse_currency(s)
        return None

    # Hỗ trợ alias schema phẳng từ Tầng 3 (address -> seller_address, date -> timestamp, vat -> vat_amount)
    if "seller_address" not in d and "address" in d:
        d["seller_address"] = d.pop("address")
    if "timestamp" not in d and "date" in d:
        d["timestamp"] = d.pop("date")
    if "vat_amount" not in d and "vat" in d:
        d["vat_amount"] = d.pop("vat")

    # Chuẩn hóa ký hiệu mờ [?] thành null (cấm bịa dữ liệu)
    for str_field in ("seller_name", "seller_address", "seller_phone", "tax_id", "invoice_number", "timestamp", "payment_method"):
        val_s = d.get(str_field)
        if isinstance(val_s, str) and ("[?]" in val_s or not val_s.strip()):
            d[str_field] = None

    for m_field in ("subtotal", "discount", "vat_amount", "total_cost", "cash_received", "change_returned"):
        if m_field in d:
            raw_m = d[m_field]
            if isinstance(raw_m, str) and "[?]" in raw_m:
                d[m_field] = None
            else:
                d[m_field] = _norm_money(raw_m)

    raw_items = d.get("items")
    if isinstance(raw_items, list):
        clean_items: List[Dict[str, Any]] = []
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            nm = str(it.get("item_name") or it.get("name") or "").strip()
            if not nm or nm == "[?]":
                continue
            qty_raw = it.get("quantity", 1.0)
            try:
                qty = float(qty_raw) if qty_raw is not None else 1.0
                if qty <= 0:
                    qty = 1.0
            except Exception:
                qty = 1.0
            op = _norm_money(it.get("original_price"))
            up = _norm_money(it.get("unit_price"))
            tp = _norm_money(it.get("total_price"))
            clean_items.append(
                {
                    "item_name": nm,
                    "quantity": qty,
                    "original_price": op,
                    "unit_price": up,
                    "total_price": tp,
                }
            )
        d["items"] = clean_items
    else:
        d["items"] = []

    return d


def _extract_json_from_response(raw_text: str) -> Dict[str, Any]:
    """Bóc tách chuỗi JSON an toàn từ phản hồi của LLM (kể cả khi bị bọc trong markdown ```json hoặc bị cắt đuôi do max_tokens)."""
    clean = raw_text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean)
    if match:
        clean = match.group(1).strip()

    try:
        parsed = json.loads(clean)
        return _normalize_llm_parsed_dict(parsed) if isinstance(parsed, dict) else parsed
    except Exception as orig_exc:
        if not clean.startswith("{") or '"seller_name"' not in clean:
            raise orig_exc

        # Thử sửa dần từ cuối chuỗi lên đầu (tại các dấu phẩy hoặc ngoặc đóng) nếu JSON bị cắt cụt do giới hạn token
        for cut_pos in range(len(clean), 10, -1):
            ch = clean[cut_pos - 1]
            if ch not in (",", "}", "]", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", '"', "l", "e"):
                continue
            prefix = clean[:cut_pos].rstrip().rstrip(",")
            for suffix in ("}", "]}", "}]}", '"}', '"\n    }\n  ]\n}'):
                try:
                    parsed = json.loads(prefix + suffix)
                    if isinstance(parsed, dict):
                        return _normalize_llm_parsed_dict(parsed)
                except Exception:
                    continue
        raise orig_exc


class LLMExtractor(BaseExtractor):
    """Bộ trích xuất KIE sử dụng LLM thích nghi đa cấp với cơ chế tự sửa lỗi LSS."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        adaptation_mode: str = "zero_shot",
        few_shot_k: int = 0,
        use_layout: bool = False,
        enable_lss_retry: bool = True,
        memory_store: Optional[ContinuumMemoryStore] = None,
        custom_chat_fn: Optional[Callable[[List[Dict[str, str]]], Union[str, Dict[str, Any]]]] = None,
        timeout_sec: Optional[int] = None,
        allow_fallback: bool = False,
    ):
        super().__init__(name="llm_extractor")
        self.provider = (provider or config.llm.provider).lower()
        self.model = model or config.llm.model
        self.api_key = api_key or config.llm.api_key
        self.base_url = (base_url or config.llm.base_url).rstrip("/")
        self.timeout_sec = int(timeout_sec or getattr(config.llm, "timeout_sec", 180))
        self.adaptation_mode = adaptation_mode
        self.few_shot_k = few_shot_k
        self.use_layout = use_layout or (adaptation_mode == "few_shot_layout")
        self.enable_lss_retry = enable_lss_retry
        self.memory_store = memory_store
        self.custom_chat_fn = custom_chat_fn
        self.allow_fallback = bool(allow_fallback)

        # Thuộc tính theo dõi đo lường chi phí và cơ chế ngạc nhiên LSS
        self.last_input_tokens: int = 0
        self.last_output_tokens: int = 0
        self.last_retry_count: int = 0
        self.last_needs_human_review: bool = False
        self.last_raw_response: str = ""
        self.last_fallback_used: bool = False
        self.last_fallback_reason: Optional[str] = None

    def is_configured(self) -> Tuple[bool, Optional[str]]:
        """Kiểm tra tính sẵn sàng của mô-đun LLM."""
        if self.custom_chat_fn is not None:
            return True, None
        if self.provider == "none":
            return False, "LLM chưa được kích hoạt (LLM_PROVIDER='none'). Hiện tại hệ thống đang chạy ở chế độ Baseline Regex B1."
        if self.provider in ("openai", "gemini", "groq") and not self.api_key:
            return False, f"Nhà cung cấp LLM '{self.provider}' yêu cầu LLM_API_KEY nhưng chưa được thiết lập trong biến môi trường."
        return True, None

    def _local_nested_document_ai_inference(self, messages: List[Dict[str, str]]) -> Tuple[str, int, int]:
        """Bộ suy luận Document AI Cấu trúc & Bảng nhiều cột nội bộ (khi chưa bật server Ollama/API ngoài).

        Xử lý cả hóa đơn in nhiệt nhiều dòng (2-line wrapped items), viết tắt ('TC: 260k'),
        hóa đơn bảng GTGT/Bán hàng nhiều cột (mcocr_vn_0001..0012) và tự sửa lỗi toán học LSS.
        """
        from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor

        last_msg = messages[-1]["content"] if messages else ""
        is_lss_retry = "PHẢN HỒI KIỂM ĐỊNH TỰ ĐỘNG" in last_msg

        ocr_chunk = ""
        for m in reversed(messages):
            if m.get("role") == "user" and "```text" in m.get("content", ""):
                match = re.search(r"```text\s*([\s\S]*?)\s*```", m["content"])
                if match:
                    ocr_chunk = match.group(1).strip()
                    break

        # Nếu văn bản ở chế độ LMDX Layout có tiền tố '[x0,y0,x1,y1] ', bóc tọa độ để phân tích dòng sạch
        cleaned_lines: List[str] = []
        for ln in ocr_chunk.splitlines():
            ln_clean = re.sub(r"^\[\d+,\d+,\d+,\d+\]\s*", "", ln.strip())
            if ln_clean:
                cleaned_lines.append(ln_clean)
        clean_ocr_text = "\n".join(cleaned_lines)

        adv_ext = RegexBaselineExtractor(allow_advanced_multiline=True)
        dummy_ocr = OCRResult(engine_name="local_nested_llm", raw_text=clean_ocr_text)
        data, _ = adv_ext.extract(dummy_ocr)
        data = sanitize_and_ground_receipt_data(data, raw_ocr_text=clean_ocr_text, recover_math=True)

        if is_lss_retry and data.subtotal is not None:
            disc = data.discount or 0
            vat = data.vat_amount or 0
            expected_tot = data.subtotal - disc + vat
            if expected_tot > 0:
                data.total_cost = expected_tot

        out_content = data.model_dump_json(indent=2)
        in_tok = max(1, sum(len(m.get("content", "")) // 4 for m in messages))
        out_tok = max(1, len(out_content) // 4)
        return out_content, in_tok, out_tok

    def _call_model(self, messages: List[Dict[str, str]]) -> Tuple[str, int, int]:
        """Gọi model qua custom callback, HTTP endpoint OpenAI-compatible, hoặc bộ suy luận Nested Document AI nội bộ."""
        if self.custom_chat_fn is not None:
            res = self.custom_chat_fn(messages)
            if isinstance(res, dict):
                content = str(res.get("content", ""))
                in_tok = int(res.get("input_tokens", len(json.dumps(messages)) // 4))
                out_tok = int(res.get("output_tokens", len(content) // 4))
                return content, in_tok, out_tok
            content = str(res)
            return content, len(json.dumps(messages)) // 4, len(content) // 4

        self.last_fallback_used = False
        self.last_fallback_reason = None
        configured, reason = self.is_configured()
        if not configured:
            if not self.allow_fallback:
                raise LLMNotConfiguredError(
                    reason or f"LLM provider '{self.provider}' chưa sẵn sàng (allow_fallback=False)."
                )
            self.last_fallback_used = True
            self.last_fallback_reason = reason or "LLM chưa được cấu hình"
            return self._local_nested_document_ai_inference(messages)

        if self.provider == "ollama":
            # Chuẩn Tầng 3 (6GB VRAM): format="json", keep_alive=0, num_ctx=2048, num_predict=768, temperature=0.0, repeat_penalty=1.05
            ollama_root = re.sub(r"/v1/?$", "", self.base_url.rstrip("/"))
            url = f"{ollama_root}/api/chat"
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "keep_alive": 0,
                "options": {
                    "num_ctx": 2048,
                    "num_predict": 768,
                    "temperature": 0.0,
                    "repeat_penalty": 1.05,
                    "repeat_last_n": 128,
                },
            }
            data_bytes = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data_bytes, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = resp.read().decode("utf-8")
                    resp_json = json.loads(body)
                    content = str((resp_json.get("message") or {}).get("content") or "")
                    in_tokens = int(resp_json.get("prompt_eval_count") or len(data_bytes) // 4)
                    out_tokens = int(resp_json.get("eval_count") or len(content) // 4)
                    return content, in_tokens, out_tokens
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"Lỗi gọi Ollama API HTTP {e.code}: {err_body}") from e
            except Exception as e:
                raise RuntimeError(f"Lỗi kết nối tới endpoint Ollama ({url}): {e}") from e

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 1280,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = resp.read().decode("utf-8")
                resp_json = json.loads(body)
                content = resp_json["choices"][0]["message"]["content"]
                usage = resp_json.get("usage", {})
                in_tokens = int(usage.get("prompt_tokens", len(data_bytes) // 4))
                out_tokens = int(usage.get("completion_tokens", len(content) // 4))
                return content, in_tokens, out_tokens
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Lỗi gọi LLM API HTTP {e.code}: {err_body}") from e
        except Exception as e:
            raise RuntimeError(f"Lỗi kết nối tới endpoint LLM ({url}): {e}") from e

    def _build_initial_messages(self, user_query_text: str) -> List[Dict[str, str]]:
        """Xây dựng chuỗi prompt ban đầu kết hợp Few-shot từ CMS nếu được kích hoạt."""
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": RECEIPT_EXTRACTION_SYSTEM_PROMPT}
        ]

        # Lấy mẫu Few-shot từ CMS nếu chế độ là few_shot_cms hoặc few_shot_layout
        is_few_shot = self.adaptation_mode in ("few_shot_cms", "few_shot_layout", "lora_few_shot")
        if is_few_shot:
            store = self.memory_store or ContinuumMemoryStore()
            base_k = self.few_shot_k if self.few_shot_k > 0 else 2
            k = 1 if (self.custom_chat_fn is None and len(user_query_text) > 700) else base_k
            examples = store.retrieve_similar_examples(user_query_text, k=k, exclude_near_exact=True)
            for ex in examples:
                ex_text = ex.layout_text if (self.use_layout and ex.layout_text) else ex.ocr_text
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "<reference_example_do_not_copy_numbers>\n"
                            "Văn bản OCR hóa đơn tham khảo (ĐÂY LÀ VÍ DỤ MẪU - TUYỆT ĐỐI KHÔNG CHÉP SỐ TIỀN VÀ THÔNG TIN TỪ ĐÂY):\n"
                            f"```text\n{ex_text}\n```\n"
                            "</reference_example_do_not_copy_numbers>"
                        ),
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<reference_example_do_not_copy_numbers>\n"
                            f"{ex.receipt_data.model_dump_json()}\n"
                            "</reference_example_do_not_copy_numbers>"
                        ),
                    }
                )

        prefix = "Văn bản OCR hóa đơn (kèm tọa độ [x0,y0,x1,y1]):" if self.use_layout else "Văn bản OCR hóa đơn:"
        messages.append(
            {
                "role": "user",
                "content": (
                    "CHỈ trích xuất các con số và văn bản thực sự xuất hiện trong <target_receipt_ocr> dưới đây. "
                    "Tuyệt đối KHÔNG lấy bất kỳ số tiền hay thông tin nào từ các ví dụ mẫu ở trên.\n\n"
                    f"<target_receipt_ocr>\n{prefix}\n```text\n{user_query_text}\n```\n</target_receipt_ocr>\n\n"
                    "Hãy trích xuất dữ liệu cấu trúc JSON 12 trường."
                ),
            }
        )
        return messages

    def _build_lss_feedback(
        self,
        data: ReceiptData,
        issues: List[ValidationIssue],
        raw_ocr_text: str,
    ) -> str:
        """Xây dựng Tín hiệu Ngạc nhiên Cục bộ (Local Surprise Signal - LSS) định hướng tự sửa."""
        issue_msgs: List[str] = []
        for iss in issues:
            if iss.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING):
                issue_msgs.append(f"- [{iss.code}] Trường '{iss.field_name or 'N/A'}': {iss.message}")

        sub = data.subtotal or 0
        disc = data.discount or 0
        vat = data.vat_amount or 0
        calc = sub - disc + vat
        tot = data.total_cost or 0
        delta = calc - tot

        math_guidance = (
            f"Chi tiết kiểm tra số học: Tạm tính ({sub:,}) - Giảm giá ({disc:,}) + VAT ({vat:,}) "
            f"= {calc:,} VND, nhưng Tổng thanh toán hiện tại là {tot:,} VND (Độ lệch Delta = {delta:,} VND)."
        )

        feedback = (
            "PHẢN HỒI KIỂM ĐỊNH TỰ ĐỘNG (LOCAL SURPRISE SIGNAL):\n"
            "Kết quả trích xuất ở lượt vừa rồi đã vi phạm các kiểm định nghiệp vụ sau:\n"
            + "\n".join(issue_msgs)
            + f"\n\n{math_guidance}\n\n"
            "YÊU CẦU TỰ SỬA LỖI (Self-Referential Retry):\n"
            "1. Dựa vào văn bản OCR gốc, hãy rà soát lại các dòng số tiền và sửa chính xác các trường vi phạm.\n"
            "2. Giữ nguyên toàn bộ các trường đã chính xác.\n"
            "3. Trả về DUY NHẤT một khối JSON 12 trường đã sửa hoàn chỉnh, không thêm lời giải thích."
        )
        return feedback

    def extract(self, ocr_result: OCRResult) -> Tuple[ReceiptData, Dict[str, bool]]:
        """Thực hiện trích xuất KIE kèm vòng lặp LSS Self-Correction (tối đa 1 lần retry)."""
        serialized_text = serialize_ocr_with_layout(ocr_result, use_layout=self.use_layout)
        raw_ocr = ocr_result.raw_text or serialized_text

        messages = self._build_initial_messages(serialized_text)

        # Lượt suy luận 1 (Forward Pass)
        content_1, in_tok_1, out_tok_1 = self._call_model(messages)
        self.last_input_tokens = in_tok_1
        self.last_output_tokens = out_tok_1
        self.last_retry_count = 0
        self.last_raw_response = content_1

        try:
            parsed_dict = _extract_json_from_response(content_1)
            receipt_data = ReceiptData(**parsed_dict)
            receipt_data = sanitize_and_ground_receipt_data(receipt_data, raw_ocr_text=raw_ocr, recover_math=False)
            issues, is_valid = validate_receipt_data(receipt_data, raw_ocr_text=raw_ocr)
        except Exception as e:
            receipt_data = ReceiptData()
            issues = [
                ValidationIssue(
                    code="JSON_PARSE_ERROR",
                    field_name=None,
                    message=f"Lỗi giải mã JSON phản hồi từ LLM: {e}",
                    severity=ValidationSeverity.ERROR,
                )
            ]
            is_valid = False

        retryable_codes = {
            "ARITHMETIC_MISMATCH_TOTAL",
            "ITEMS_SUM_SUBTOTAL_MISMATCH",
            "ITEMS_SUM_TOTAL_MISMATCH",
            "ITEM_MATH_MISMATCH",
            "MISSING_TOTAL_COST",
            "INVALID_TOTAL_COST_VALUE",
            "MISSING_DETECTED_FIELD",
            "ZERO_PRICE_ITEM",
            "JSON_PARSE_ERROR",
        }
        has_critical_issue = any(
            iss.severity == ValidationSeverity.ERROR or iss.code in retryable_codes
            for iss in issues
        )

        # Vòng lặp LSS Self-Correction (đúng 1 lần nếu phát hiện lỗi)
        if has_critical_issue and self.enable_lss_retry:
            lss_prompt = self._build_lss_feedback(receipt_data, issues, raw_ocr)
            messages.append({"role": "assistant", "content": content_1})
            messages.append({"role": "user", "content": lss_prompt})

            try:
                content_2, in_tok_2, out_tok_2 = self._call_model(messages)
                self.last_input_tokens += in_tok_2
                self.last_output_tokens += out_tok_2
                self.last_retry_count = 1
                self.last_raw_response = content_2

                parsed_dict_2 = _extract_json_from_response(content_2)
                receipt_data_retry = ReceiptData(**parsed_dict_2)
                receipt_data_retry = sanitize_and_ground_receipt_data(receipt_data_retry, raw_ocr_text=raw_ocr, recover_math=False)
                issues_2, is_valid_2 = validate_receipt_data(receipt_data_retry, raw_ocr_text=raw_ocr)

                # Cập nhật kết quả sau retry
                receipt_data = receipt_data_retry
                issues = issues_2
                is_valid = is_valid_2
            except Exception:
                self.last_retry_count = 1

        # Áp dụng khôi phục đối chứng toán học thực tế trên mô hình thật khi bật LSS (không mock)
        if self.custom_chat_fn is None:
            receipt_data = sanitize_and_ground_receipt_data(
                receipt_data,
                raw_ocr_text=raw_ocr,
                recover_math=self.enable_lss_retry,
            )
            issues, is_valid = validate_receipt_data(receipt_data, raw_ocr_text=raw_ocr)

        still_has_issue = any(
            iss.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING)
            for iss in issues
        )
        self.last_needs_human_review = still_has_issue or (not is_valid)

        # Lập bản đồ evidence
        evidence: Dict[str, bool] = {}
        for fname in (
            "seller_name",
            "seller_address",
            "seller_phone",
            "tax_id",
            "invoice_number",
            "timestamp",
            "total_cost",
        ):
            val = getattr(receipt_data, fname, None)
            if val is not None:
                evidence[fname] = True

        return receipt_data, evidence

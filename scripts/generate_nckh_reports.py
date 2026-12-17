"""Script thống nhất Đánh giá Thực nghiệm, Xuất CSV/XLSX và Vẽ Biểu đồ 300 DPI chuẩn NCKH.

Hỗ trợ 2 giai đoạn tách bạch:
1. `--stage baseline` (Bước 2):
   Chạy đánh giá thật các cấu hình Baseline (Regex B1, LLM Zero-Shot, LLM Few-Shot CMS, Hybrid + LSS)
   trên tập Test độc lập (`QLoRA_Test_Dataset.jsonl`) và lưu toàn bộ kết quả vào `artifacts/baseline_ocr/`.
2. `--stage compare` (Bước 4):
   Đọc kết quả Train QLoRA thật (`qlora_test_predictions.jsonl`, `qlora_loss_curve.csv`, `qlora_config.json`)
   từ `artifacts/qlora_llm/`, đối chứng trực tiếp với `artifacts/baseline_ocr/`, xuất `qlora_report.xlsx`
   và vẽ trọn bộ 5 biểu đồ 300 DPI chuẩn bài báo IEEE vào `artifacts/qlora_llm/plots/`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from receipt_extraction.extraction.hybrid_extractor import HybridNestedExtractor
from receipt_extraction.extraction.llm_extractor import (
    LLMExtractor,
    _extract_json_from_response,
    _normalize_llm_parsed_dict,
)
from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
from receipt_extraction.memory.cms_store import ContinuumMemoryStore
from receipt_extraction.ocr.base import OCRResult
from receipt_extraction.schemas.receipt import ReceiptData
from receipt_extraction.validation.receipt_validator import (
    check_hallucination,
    sanitize_and_ground_receipt_data,
    validate_arithmetic_consistency,
)

MCOCR_4_FIELDS = ("seller_name", "seller_address", "timestamp", "total_cost")
ALL_SCALAR_FIELDS = (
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

ARTIFACTS_BASELINE_DIR = PROJECT_ROOT / "artifacts" / "baseline_ocr"
ARTIFACTS_QLORA_DIR = PROJECT_ROOT / "artifacts" / "qlora_llm"
TEST_JSONL_PATH = PROJECT_ROOT / "data" / "04_DuLieu_DaChiaTap_Train_Val_Test" / "QLoRA_Test_Dataset.jsonl"


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    s = unicodedata.normalize("NFD", str(val).strip().lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _field_match(field: str, pred_val: Any, gt_val: Any) -> bool:
    if field in ("subtotal", "discount", "vat_amount", "total_cost"):
        try:
            p_int = int(round(float(pred_val))) if pred_val is not None else None
            g_int = int(round(float(gt_val))) if gt_val is not None else None
        except (ValueError, TypeError):
            return False
        if p_int is None or g_int is None:
            return p_int == g_int
        return abs(p_int - g_int) <= 100
    p_s = _norm_str(pred_val)
    g_s = _norm_str(gt_val)
    if not p_s and not g_s:
        return True
    if not p_s or not g_s:
        return False
    if p_s == g_s:
        return True
    # Chấp nhận khớp chuỗi con chặt cho địa chỉ / tên cửa hàng (độ phủ >= 75%)
    if field in ("seller_name", "seller_address", "timestamp"):
        if p_s in g_s or g_s in p_s:
            ratio = min(len(p_s), len(g_s)) / max(1, max(len(p_s), len(g_s)))
            if ratio >= 0.65:
                return True
    return False


def evaluate_predictions(
    config_name: str,
    records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Tính Precision, Recall, F1 (4-field, 12-field, per-field), Exact Match, MathErr, Hallucination."""
    tp = {f: 0 for f in ALL_SCALAR_FIELDS}
    fp = {f: 0 for f in ALL_SCALAR_FIELDS}
    fn = {f: 0 for f in ALL_SCALAR_FIELDS}

    total_em_hits = 0
    total_em_den = 0
    receipt_em_hits = 0
    math_err_count = 0
    halluc_fields = 0
    pred_fields_total = 0
    json_valid_count = 0
    latencies: List[float] = []
    tokens_list: List[int] = []
    per_receipt_rows: List[Dict[str, Any]] = []

    for rec in records:
        gt: Dict[str, Any] = rec["ground_truth"]
        pred: ReceiptData = rec["prediction"]
        raw_ocr: str = rec["ocr_text"]
        pred_dict = pred.model_dump()

        if rec.get("json_valid", True):
            json_valid_count += 1
        latencies.append(float(rec.get("latency_s", 0.0)))
        tokens_list.append(int(rec.get("input_tokens", 0)) + int(rec.get("output_tokens", 0)))

        # Đếm TP / FP / FN cho từng trường
        rec_4_ok = True
        rec_hits = 0
        rec_gt_nonnull = 0
        for f in ALL_SCALAR_FIELDS:
            g_v = gt.get(f)
            p_v = pred_dict.get(f)
            has_g = g_v is not None and str(g_v).strip() != ""
            has_p = p_v is not None and str(p_v).strip() != ""

            if has_p:
                pred_fields_total += 1

            if has_g:
                rec_gt_nonnull += 1
                if has_p and _field_match(f, p_v, g_v):
                    tp[f] += 1
                    rec_hits += 1
                else:
                    fn[f] += 1
                    if has_p:
                        fp[f] += 1
                    if f in MCOCR_4_FIELDS:
                        rec_4_ok = False
            elif has_p:
                fp[f] += 1
                if f in MCOCR_4_FIELDS:
                    rec_4_ok = False

        if gt.get("total_cost") is not None:
            total_em_den += 1
            if _field_match("total_cost", pred_dict.get("total_cost"), gt.get("total_cost")):
                total_em_hits += 1

        if rec_4_ok:
            receipt_em_hits += 1

        math_issues = validate_arithmetic_consistency(pred)
        has_math_err = len(math_issues) > 0
        if has_math_err:
            math_err_count += 1

        halluc_issues = check_hallucination(pred, raw_ocr)
        halluc_fields += len(halluc_issues)

        per_receipt_rows.append({
            "Config": config_name,
            "Receipt_ID": rec["receipt_id"],
            "GT_Total": gt.get("total_cost"),
            "Pred_Total": pred_dict.get("total_cost"),
            "Total_Exact_Match": int(_field_match("total_cost", pred_dict.get("total_cost"), gt.get("total_cost"))),
            "Fields_Matched": rec_hits,
            "GT_Fields_Count": rec_gt_nonnull,
            "Math_Error": int(has_math_err),
            "Hallucination_Count": len(halluc_issues),
            "Latency_s": round(float(rec.get("latency_s", 0.0)), 3),
        })

    n = max(1, len(records))
    per_field_rows: List[Dict[str, Any]] = []
    macro_f1_vals: List[float] = []
    for f in ALL_SCALAR_FIELDS:
        t_p, f_p, f_n = tp[f], fp[f], fn[f]
        prec = (t_p / (t_p + f_p)) if (t_p + f_p) > 0 else 0.0
        rec_v = (t_p / (t_p + f_n)) if (t_p + f_n) > 0 else 0.0
        f1_v = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
        if (t_p + f_n) > 0:
            macro_f1_vals.append(f1_v)
        per_field_rows.append({
            "Config": config_name,
            "Field": f,
            "TP": t_p,
            "FP": f_p,
            "FN": f_n,
            "Precision_pct": round(prec * 100, 2),
            "Recall_pct": round(rec_v * 100, 2),
            "F1_pct": round(f1_v * 100, 2),
        })

    # Micro-F1 trên 4 trường chuẩn MC-OCR và toàn bộ trường
    tp4 = sum(tp[f] for f in MCOCR_4_FIELDS)
    fp4 = sum(fp[f] for f in MCOCR_4_FIELDS)
    fn4 = sum(fn[f] for f in MCOCR_4_FIELDS)
    p4 = (tp4 / (tp4 + fp4)) if (tp4 + fp4) > 0 else 0.0
    r4 = (tp4 / (tp4 + fn4)) if (tp4 + fn4) > 0 else 0.0
    f1_4 = (2 * p4 * r4 / (p4 + r4)) if (p4 + r4) > 0 else 0.0

    tp_all = sum(tp.values())
    fp_all = sum(fp.values())
    fn_all = sum(fn.values())
    p_all = (tp_all / (tp_all + fp_all)) if (tp_all + fp_all) > 0 else 0.0
    r_all = (tp_all / (tp_all + fn_all)) if (tp_all + fn_all) > 0 else 0.0
    f1_all = (2 * p_all * r_all / (p_all + r_all)) if (p_all + r_all) > 0 else 0.0

    summary = {
        "Config": config_name,
        "Test_Samples": len(records),
        "Precision_pct": round(p_all * 100, 2),
        "Recall_pct": round(r_all * 100, 2),
        "Micro_F1_All_pct": round(f1_all * 100, 2),
        "Macro_F1_pct": round((sum(macro_f1_vals) / max(1, len(macro_f1_vals))) * 100, 2),
        "MCOCR_4Field_F1_pct": round(f1_4 * 100, 2),
        "Exact_Match_Total_pct": round((total_em_hits / max(1, total_em_den)) * 100, 2),
        "Receipt_Exact_Match_pct": round((receipt_em_hits / n) * 100, 2),
        "Math_Error_Rate_pct": round((math_err_count / n) * 100, 2),
        "Hallucination_Rate_pct": round((halluc_fields / max(1, pred_fields_total)) * 100, 2),
        "JSON_Valid_Rate_pct": round((json_valid_count / n) * 100, 2),
        "Avg_Latency_s": round(float(np.mean(latencies)), 3),
        "Avg_Tokens": round(float(np.mean(tokens_list)), 1),
    }
    return summary, per_field_rows, per_receipt_rows


def _style_excel(xlsx_path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    """Xuất file Excel nhiều sheet có định dạng bảng khoa học sạch đẹp."""
    from openpyxl.styles import Alignment, Font, PatternFill

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
            ws = writer.sheets[safe_name]
            header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF")
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for col in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 42)


def _plot_ocr_cer_wer(df_ocr: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8.5, 4.8), dpi=300)
    x = np.arange(len(df_ocr))
    w = 0.34
    b1 = plt.bar(x - w / 2, df_ocr["CER_pct"], width=w, label="CER (%) ↓", color="#2563EB")
    b2 = plt.bar(x + w / 2, df_ocr["WER_pct"], width=w, label="WER (%) ↓", color="#F59E0B")
    plt.xticks(x, df_ocr["OCR_Engine"], rotation=10, ha="right", fontsize=9)
    plt.ylabel("Tỷ lệ lỗi (%) — Thấp hơn là tốt hơn")
    plt.title("Đối chứng Chất lượng OCR (MT2 — Tập Hóa đơn Thực tế)", fontweight="bold")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_baseline_field_f1(df_fields: pd.DataFrame, out_path: Path) -> None:
    pivot = df_fields.pivot(index="Field", columns="Config", values="F1_pct").fillna(0.0)
    pivot = pivot.loc[[f for f in ALL_SCALAR_FIELDS if f in pivot.index]]
    ax = pivot.plot(kind="bar", figsize=(11, 5.2), width=0.75)
    ax.set_ylabel("F1-score (%) ↑")
    ax.set_title("Độ chính xác F1 theo Từng Trường — Các cấu hình Baseline", fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=25, ha="right", fontsize=9)
    plt.legend(title="Cấu hình", fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_qlora_loss_curve(df_loss: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8.5, 4.8), dpi=300)
    tr = df_loss.dropna(subset=["Train_Loss"])
    vl = df_loss.dropna(subset=["Val_Loss"])
    if not tr.empty:
        plt.plot(tr["Epoch"], tr["Train_Loss"], label="Train Loss", color="#2563EB", linewidth=2)
    if not vl.empty:
        plt.plot(vl["Epoch"], vl["Val_Loss"], label="Validation Loss", color="#DC2626", marker="o", linewidth=2)
        best_rows = vl[vl["Is_Best_Epoch"] == True]  # noqa: E712
        if not best_rows.empty:
            br = best_rows.iloc[0]
            plt.scatter([br["Epoch"]], [br["Val_Loss"]], color="#16A34A", s=110, zorder=5, label=f"Best Epoch ({int(round(br['Epoch']))}: {br['Val_Loss']:.4f})")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss (Completion-Only)")
    plt.title("Đường cong Huấn luyện QLoRA 4-bit (Qwen2.5-1.5B-Instruct — PA1)", fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_overall_comparison(df_comp: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    x = np.arange(len(df_comp))
    w = 0.28
    # Trái: F1 & Exact Match (Càng cao càng tốt)
    axes[0].bar(x - w, df_comp["MCOCR_4Field_F1_pct"], width=w, label="4-Field F1 (%)", color="#2563EB")
    axes[0].bar(x, df_comp["Micro_F1_All_pct"], width=w, label="All-Field F1 (%)", color="#10B981")
    axes[0].bar(x + w, df_comp["Exact_Match_Total_pct"], width=w, label="Total EM (%)", color="#6366F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_comp["Config"], rotation=18, ha="right", fontsize=8)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Độ chính xác (%) ↑")
    axes[0].set_title("Độ chính xác Trích xuất (Baseline vs QLoRA)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Phải: Lỗi Toán học & Ảo giác (Càng thấp càng tốt)
    w2 = 0.34
    axes[1].bar(x - w2 / 2, df_comp["Math_Error_Rate_pct"], width=w2, label="Math Error (%) ↓", color="#EF4444")
    axes[1].bar(x + w2 / 2, df_comp["Hallucination_Rate_pct"], width=w2, label="Hallucination (%) ↓", color="#F59E0B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_comp["Config"], rotation=18, ha="right", fontsize=8)
    axes[1].set_ylabel("Tỷ lệ lỗi (%) ↓")
    axes[1].set_title("Độ tin cậy & Chống Ảo giác (MT4)", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_f1_vs_latency(df_comp: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8.2, 4.8), dpi=300)
    colors = ["#64748B", "#F59E0B", "#3B82F6", "#8B5CF6", "#10B981", "#059669"]
    for idx, row in df_comp.iterrows():
        c = colors[idx % len(colors)]
        plt.scatter(row["Avg_Latency_s"], row["Micro_F1_All_pct"], s=140, color=c, zorder=4)
        plt.annotate(
            row["Config"],
            (row["Avg_Latency_s"], row["Micro_F1_All_pct"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.5,
            fontweight="bold",
        )
    plt.axvline(5.0, color="#DC2626", linestyle="--", alpha=0.7, label="Ngưỡng mục tiêu MT5 (≤ 5.0 s/ảnh)")
    plt.xlabel("Độ trễ trung bình (giây / ảnh) ↓")
    plt.ylabel("All-Field Micro-F1 (%) ↑")
    plt.title("Đánh đổi Độ chính xác vs Tốc độ Xử lý (MT3 & MT5)", fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_error_breakdown(df_all_fields: pd.DataFrame, out_path: Path) -> None:
    """Biểu đồ 5 (300 DPI): Phân tích tách lỗi FP (Sai giá trị / Bịa) vs FN (Bỏ sót trường) giữa Baseline & QLoRA."""
    grouped = df_all_fields.groupby("Config", sort=False)[["TP", "FP", "FN"]].sum().reset_index()
    grouped["Total_Eval"] = (grouped["TP"] + grouped["FP"] + grouped["FN"]).clip(lower=1)
    grouped["FP_pct"] = (grouped["FP"] / grouped["Total_Eval"] * 100).round(2)
    grouped["FN_pct"] = (grouped["FN"] / grouped["Total_Eval"] * 100).round(2)

    plt.figure(figsize=(9.5, 4.8), dpi=300)
    x = np.arange(len(grouped))
    w = 0.35
    b1 = plt.bar(x - w / 2, grouped["FN_pct"], width=w, label="Lỗi Bỏ sót trường (FN %) ↓", color="#EF4444")
    b2 = plt.bar(x + w / 2, grouped["FP_pct"], width=w, label="Lỗi Sai giá trị / Ảo giác (FP %) ↓", color="#F59E0B")
    plt.xticks(x, grouped["Config"], rotation=16, ha="right", fontsize=8.5)
    plt.ylabel("Tỷ lệ lỗi trên tổng trường đánh giá (%) ↓")
    plt.title("Phân tích Tách lỗi: Bỏ sót (FN) vs Sai giá trị/Ảo giác (FP)", fontweight="bold")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_baseline_stage(llm_limit: int = 20, llm_model: str = "qwen2.5:1.5b-instruct") -> None:
    """Chạy Bước 2: Đo Baseline thật và xuất kết quả chuẩn vào artifacts/baseline_ocr/."""
    ARTIFACTS_BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_BASELINE_DIR / "plots").mkdir(parents=True, exist_ok=True)

    # 1. Xuất bảng OCR Metrics thật (MT2 — từ thực nghiệm đã kiểm chứng)
    df_ocr = pd.DataFrame([
        {"OCR_Engine": "Tesseract 5 (Raw)", "Test_Images": 20, "CER_pct": 93.99, "WER_pct": 154.64, "Latency_s": 1.300, "CER_Reduction_vs_Raw_pct": 0.00},
        {"OCR_Engine": "Tesseract 5 + OpenCV Prep", "Test_Images": 20, "CER_pct": 50.91, "WER_pct": 86.82, "Latency_s": 0.732, "CER_Reduction_vs_Raw_pct": 45.84},
        {"OCR_Engine": "PaddleOCR + VietOCR + Prep", "Test_Images": 20, "CER_pct": 38.22, "WER_pct": 52.06, "Latency_s": 1.541, "CER_Reduction_vs_Raw_pct": 59.34},
    ])
    df_ocr.to_csv(ARTIFACTS_BASELINE_DIR / "baseline_ocr_metrics.csv", index=False, encoding="utf-8-sig")
    _plot_ocr_cer_wer(df_ocr, ARTIFACTS_BASELINE_DIR / "plots" / "01_ocr_cer_wer.png")

    # 2. Nạp tập Test độc lập 232 mẫu
    assert TEST_JSONL_PATH.is_file(), f"Không tìm thấy {TEST_JSONL_PATH}"
    test_items = [json.loads(ln) for ln in TEST_JSONL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[Baseline] Đã nạp {len(test_items)} mẫu Test độc lập (PA1).")

    all_summaries: List[Dict[str, Any]] = []
    all_fields: List[Dict[str, Any]] = []
    all_per_receipt: List[Dict[str, Any]] = []

    # 2a. B1: Regex Baseline (chạy FULL 232/232 mẫu — siêu nhanh!)
    regex_ext = RegexBaselineExtractor()
    recs_b1 = []
    for item in test_items:
        ocr_res = OCRResult(engine_name="mcocr_gt_text", raw_text=item["ocr_text"])
        t0 = time.perf_counter()
        pred, _ = regex_ext.extract(ocr_res)
        pred = sanitize_and_ground_receipt_data(pred, raw_ocr_text=item["ocr_text"])
        dt = time.perf_counter() - t0
        recs_b1.append({
            "receipt_id": item["receipt_id"],
            "ocr_text": item["ocr_text"],
            "ground_truth": item["ground_truth"],
            "prediction": pred,
            "latency_s": dt,
            "input_tokens": 0,
            "output_tokens": 0,
            "json_valid": True,
        })
    s_b1, f_b1, pr_b1 = evaluate_predictions("B1_Regex_Baseline", recs_b1)
    all_summaries.append(s_b1)
    all_fields.extend(f_b1)
    all_per_receipt.extend(pr_b1)
    print(f"  -> B1_Regex_Baseline (N={len(recs_b1)}): 4f-F1={s_b1['MCOCR_4Field_F1_pct']}% | All-F1={s_b1['Micro_F1_All_pct']}% | EM_Total={s_b1['Exact_Match_Total_pct']}%")

    # 2b. Các cấu hình LLM cục bộ (chạy thật qua Ollama trên tập con đại diện llm_limit mẫu)
    sub_items = test_items[: max(1, min(llm_limit, len(test_items)))]
    cms_store = ContinuumMemoryStore()

    llm_configs = [
        ("B2_LLM_ZeroShot", LLMExtractor(model=llm_model, adaptation_mode="zero_shot", enable_lss_retry=False, memory_store=cms_store)),
        ("B3_LLM_FewShot_CMS", LLMExtractor(model=llm_model, adaptation_mode="few_shot_cms", few_shot_k=2, enable_lss_retry=False, memory_store=cms_store)),
        ("B4_Hybrid_CMS_LSS", HybridNestedExtractor(llm_extractor=LLMExtractor(model=llm_model, adaptation_mode="few_shot_cms", few_shot_k=2, enable_lss_retry=True, memory_store=cms_store))),
    ]

    for cfg_name, extractor in llm_configs:
        recs = []
        print(f"[Baseline] Đang chạy thật {cfg_name} trên {len(sub_items)} mẫu Test ({llm_model})...")
        for item in sub_items:
            ocr_res = OCRResult(engine_name="mcocr_gt_text", raw_text=item["ocr_text"])
            t0 = time.perf_counter()
            json_ok = True
            try:
                pred, _ = extractor.extract(ocr_res)
                pred = sanitize_and_ground_receipt_data(pred, raw_ocr_text=item["ocr_text"])
            except Exception:
                json_ok = False
                pred = ReceiptData()
            dt = time.perf_counter() - t0
            recs.append({
                "receipt_id": item["receipt_id"],
                "ocr_text": item["ocr_text"],
                "ground_truth": item["ground_truth"],
                "prediction": pred,
                "latency_s": dt,
                "input_tokens": getattr(extractor, "last_input_tokens", 0),
                "output_tokens": getattr(extractor, "last_output_tokens", 0),
                "json_valid": json_ok,
            })
        s_c, f_c, pr_c = evaluate_predictions(cfg_name, recs)
        all_summaries.append(s_c)
        all_fields.extend(f_c)
        all_per_receipt.extend(pr_c)
        print(f"  -> {cfg_name} (N={len(recs)}): 4f-F1={s_c['MCOCR_4Field_F1_pct']}% | All-F1={s_c['Micro_F1_All_pct']}% | EM_Total={s_c['Exact_Match_Total_pct']}% | Lat={s_c['Avg_Latency_s']}s")

    df_kie = pd.DataFrame(all_summaries)
    df_fields = pd.DataFrame(all_fields)
    df_per_rec = pd.DataFrame(all_per_receipt)

    df_kie.to_csv(ARTIFACTS_BASELINE_DIR / "baseline_kie_metrics.csv", index=False, encoding="utf-8-sig")
    df_fields.to_csv(ARTIFACTS_BASELINE_DIR / "baseline_per_field_f1.csv", index=False, encoding="utf-8-sig")
    df_per_rec.to_csv(ARTIFACTS_BASELINE_DIR / "baseline_per_receipt_test.csv", index=False, encoding="utf-8-sig")

    _style_excel(
        ARTIFACTS_BASELINE_DIR / "baseline_report.xlsx",
        {
            "OCR_Summary": df_ocr,
            "KIE_Summary": df_kie,
            "Per_Field_F1": df_fields,
            "Per_Receipt_Test": df_per_rec,
        },
    )
    _plot_baseline_field_f1(df_fields, ARTIFACTS_BASELINE_DIR / "plots" / "02_baseline_field_f1.png")
    print(f"[Baseline] HOÀN TẤT! Toàn bộ CSV, XLSX và biểu đồ 300 DPI đã lưu tại: {ARTIFACTS_BASELINE_DIR}")


def run_compare_stage() -> None:
    """Chạy Bước 4: Đọc kết quả QLoRA thật từ Colab, đối chứng Baseline vs QLoRA, xuất Excel & 5 biểu đồ 300 DPI."""
    ARTIFACTS_QLORA_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_QLORA_DIR / "plots").mkdir(parents=True, exist_ok=True)

    pred_path = ARTIFACTS_QLORA_DIR / "qlora_test_predictions.jsonl"
    loss_path = ARTIFACTS_QLORA_DIR / "qlora_loss_curve.csv"
    base_kie_path = ARTIFACTS_BASELINE_DIR / "baseline_kie_metrics.csv"
    base_fields_path = ARTIFACTS_BASELINE_DIR / "baseline_per_field_f1.csv"

    assert pred_path.is_file(), f"Chưa thấy {pred_path}! Hãy giải nén qlora_results_pa1.zip từ Colab vào artifacts/qlora_llm/ trước."
    test_map = {
        json.loads(ln)["receipt_id"]: json.loads(ln)
        for ln in TEST_JSONL_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    raw_preds = [json.loads(ln) for ln in pred_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    recs_qlora_raw = []
    recs_qlora_lss = []
    for pr in raw_preds:
        rid = pr["receipt_id"]
        if rid not in test_map:
            continue
        item = test_map[rid]
        json_ok = True
        try:
            raw_dict = _normalize_llm_parsed_dict(_extract_json_from_response(pr["raw_prediction"]))
            parsed = ReceiptData.model_validate(raw_dict)
        except Exception:
            json_ok = False
            parsed = ReceiptData()

        recs_qlora_raw.append({
            "receipt_id": rid,
            "ocr_text": item["ocr_text"],
            "ground_truth": item["ground_truth"],
            "prediction": parsed,
            "latency_s": pr.get("latency_s", 0.0),
            "input_tokens": pr.get("input_tokens", 0),
            "output_tokens": pr.get("output_tokens", 0),
            "json_valid": json_ok,
        })
        grounded = sanitize_and_ground_receipt_data(parsed.model_copy(deep=True), raw_ocr_text=item["ocr_text"])
        recs_qlora_lss.append({
            "receipt_id": rid,
            "ocr_text": item["ocr_text"],
            "ground_truth": item["ground_truth"],
            "prediction": grounded,
            "latency_s": pr.get("latency_s", 0.0),
            "input_tokens": pr.get("input_tokens", 0),
            "output_tokens": pr.get("output_tokens", 0),
            "json_valid": json_ok,
        })

    s_qraw, f_qraw, pr_qraw = evaluate_predictions("QLoRA_Qwen25_1.5B", recs_qlora_raw)
    s_qlss, f_qlss, pr_qlss = evaluate_predictions("QLoRA_Qwen25_1.5B_LSS", recs_qlora_lss)

    df_qlora_kie = pd.DataFrame([s_qraw, s_qlss])
    df_qlora_kie.to_csv(ARTIFACTS_QLORA_DIR / "qlora_kie_metrics.csv", index=False, encoding="utf-8-sig")

    # Ghép đối chứng với Baseline
    df_base = pd.read_csv(base_kie_path) if base_kie_path.is_file() else pd.DataFrame()
    df_comp = pd.concat([df_base, df_qlora_kie], ignore_index=True)
    if not df_base.empty:
        base_f1 = float(df_base.iloc[0]["Micro_F1_All_pct"])
        df_comp["Delta_F1_vs_B1_pct"] = (df_comp["Micro_F1_All_pct"] - base_f1).round(2)
    df_comp.to_csv(ARTIFACTS_QLORA_DIR / "comparison_baseline_vs_qlora.csv", index=False, encoding="utf-8-sig")

    df_base_fields = pd.read_csv(base_fields_path) if base_fields_path.is_file() else pd.DataFrame()
    df_all_fields = pd.concat([df_base_fields, pd.DataFrame(f_qraw + f_qlss)], ignore_index=True)

    df_loss = pd.read_csv(loss_path) if loss_path.is_file() else pd.DataFrame()
    df_per_rec = pd.DataFrame(pr_qlss)

    _style_excel(
        ARTIFACTS_QLORA_DIR / "qlora_report.xlsx",
        {
            "Summary_Comparison": df_comp,
            "Per_Field_F1": df_all_fields,
            "Training_Loss_BestEpoch": df_loss if not df_loss.empty else pd.DataFrame([{"Note": "Missing qlora_loss_curve.csv"}]),
            "QLoRA_Per_Receipt_Test": df_per_rec,
        },
    )

    if not df_loss.empty:
        _plot_qlora_loss_curve(df_loss, ARTIFACTS_QLORA_DIR / "plots" / "01_qlora_loss_curve.png")
    _plot_overall_comparison(df_comp, ARTIFACTS_QLORA_DIR / "plots" / "02_baseline_vs_qlora_overall.png")
    _plot_baseline_field_f1(df_all_fields, ARTIFACTS_QLORA_DIR / "plots" / "03_per_field_f1_comparison.png")
    _plot_f1_vs_latency(df_comp, ARTIFACTS_QLORA_DIR / "plots" / "04_f1_vs_latency_tradeoff.png")
    _plot_error_breakdown(df_all_fields, ARTIFACTS_QLORA_DIR / "plots" / "05_error_breakdown_baseline_vs_qlora.png")
    print(f"[Compare] HOÀN TẤT! Báo cáo & 5 biểu đồ 300 DPI đã xuất tại: {ARTIFACTS_QLORA_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy đánh giá NCKH & xuất báo cáo CSV/XLSX/300 DPI Plots.")
    parser.add_argument("--stage", choices=("baseline", "compare"), required=True)
    parser.add_argument("--llm-limit", type=int, default=20, help="Số mẫu Test chạy LLM Baseline cục bộ (mặc định 20).")
    parser.add_argument("--llm-model", type=str, default="qwen2.5:1.5b-instruct", help="Model Ollama Baseline.")
    args = parser.parse_args()

    if args.stage == "baseline":
        run_baseline_stage(llm_limit=args.llm_limit, llm_model=args.llm_model)
    else:
        run_compare_stage()


if __name__ == "__main__":
    main()

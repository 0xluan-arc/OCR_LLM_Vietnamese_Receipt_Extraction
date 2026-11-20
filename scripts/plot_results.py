"""Kịch bản Tự động Vẽ Đồ thị Học thuật (Loss Curve, CER Comparison, LLM F1-Scores) từ các file CSV.

Đầu ra:
1. `artifacts/plots/ocr_loss_curve.png`: Đồ thị biến thiên Train Loss & Val Loss qua các Epoch.
2. `artifacts/plots/ocr_cer_learning_curve.png`: Đồ thị giảm CER và WER qua từng Epoch.
3. `artifacts/plots/ocr_cer_wer_comparison.png`: Biểu đồ cột so sánh CER, WER & Inference Time giữa các mô hình OCR.
4. `artifacts/plots/llm_field_f1_scores.png`: Biểu đồ cột Precision, Recall, F1-Score của các trường thông tin.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

# Cấu hình cache thư mục matplotlib tạm thời để tránh lỗi cấp quyền trên Windows
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_receipt_plots")

import matplotlib.pyplot as plt
import numpy as np

# Cài đặt style biểu đồ khoa học chuẩn IEEE
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Calibri"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def plot_ocr_loss_curve(
    csv_path: Path,
    output_dir: Path,
) -> Optional[Path]:
    """Vẽ biểu đồ Loss Curve và CER Learning Curve qua các Epoch từ file CSV."""
    if not csv_path.is_file():
        print(f"⚠️ Không tìm thấy file {csv_path}, bỏ qua vẽ loss curve.")
        return None

    epochs: List[int] = []
    train_losses: List[float] = []
    val_losses: List[float] = []
    val_cers: List[float] = []
    val_wers: List[float] = []

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))
            val_cers.append(float(row["val_cer_percent"]))
            val_wers.append(float(row["val_wer_percent"]))

    if not epochs:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Biểu đồ Train Loss vs Val Loss
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epochs, train_losses, marker="o", color="#1f77b4", linewidth=2.0, label="Training Loss (CTC)")
    plt.plot(epochs, val_losses, marker="s", color="#ff7f0e", linewidth=2.0, linestyle="--", label="Validation Loss")
    plt.title("Đồ thị Hội tụ Hàm Mất mát (OCR Training Loss Curve)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epochs", fontsize=11)
    plt.ylabel("CTC Loss", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    plt.tight_layout()

    out_loss = output_dir / "ocr_loss_curve.png"
    plt.savefig(out_loss, dpi=300)
    plt.close()

    # 2. Biểu đồ CER & WER Learning Curve
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epochs, val_cers, marker="^", color="#d62728", linewidth=2.0, label="Validation CER (%)")
    plt.plot(epochs, val_wers, marker="d", color="#2ca02c", linewidth=2.0, linestyle="-.", label="Validation WER (%)")
    plt.title("Đồ thị Giảm Tỉ lệ Lỗi (Validation CER & WER Learning Curve)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epochs", fontsize=11)
    plt.ylabel("Tỉ lệ lỗi (%)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    plt.tight_layout()

    out_cer = output_dir / "ocr_cer_learning_curve.png"
    plt.savefig(out_cer, dpi=300)
    plt.close()

    print(f"✅ Đã vẽ đồ thị Loss Curve         : {out_loss}")
    print(f"✅ Đã vẽ đồ thị CER Learning Curve : {out_cer}")
    return out_loss


def plot_ocr_comparison(
    csv_path: Path,
    output_dir: Path,
) -> Optional[Path]:
    """Vẽ biểu đồ cột so sánh CER, WER và Inference Time giữa các mô hình OCR."""
    if not csv_path.is_file():
        print(f"⚠️ Không tìm thấy file {csv_path}, bỏ qua vẽ comparison.")
        return None

    configs: List[str] = []
    cers: List[float] = []
    wers: List[float] = []
    infer_times: List[float] = []

    label_map = {
        "C1_Tesseract_Raw_Baseline": "Tesseract Raw",
        "C2_Tesseract_Preprocessed": "Tesseract+Prep",
        "C3_PaddleOCR_VietOCR": "PaddleVietOCR",
        "C4_Vietnamese_Receipt_CRNN_CTC": "Fine-tuned CRNN",
    }

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_cfg = row.get("model") or row.get("model_configuration", "")
            configs.append(label_map.get(raw_cfg, raw_cfg))
            cers.append(float(row["cer_percent"]))
            wers.append(float(row["wer_percent"]))
            infer_times.append(float(row.get("infer_ms_per_line") or row.get("inference_time_ms_per_line", 0.0)))

    if not configs:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(9, 5), dpi=300)

    x = np.arange(len(configs))
    width = 0.32

    # Trục chính: CER và WER (%)
    rects1 = ax1.bar(x - width / 2, cers, width, label="CER (%)", color="#3b82f6", edgecolor="black", linewidth=0.5)
    rects2 = ax1.bar(x + width / 2, wers, width, label="WER (%)", color="#ef4444", edgecolor="black", linewidth=0.5)

    ax1.set_ylabel("Tỉ lệ lỗi CER & WER (%)", fontsize=11, fontweight="bold")
    ax1.set_title("So sánh Đối chứng Chỉ số Học thuật Giai đoạn OCR (CER vs WER)", fontsize=13, fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=10, fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Hiển thị số liệu trên đỉnh mỗi cột
    def autolabel(rects, ax):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    autolabel(rects1, ax1)
    autolabel(rects2, ax1)

    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.tight_layout()

    out_comp = output_dir / "ocr_cer_wer_comparison.png"
    plt.savefig(out_comp, dpi=300)
    plt.close()

    print(f"✅ Đã vẽ đồ thị CER/WER Comparison : {out_comp}")
    return out_comp


def plot_llm_f1_scores(
    csv_path: Path,
    output_dir: Path,
) -> Optional[Path]:
    """Vẽ biểu đồ nhóm cột Precision, Recall, F1-Score cho các trường trích xuất thông tin."""
    if not csv_path.is_file():
        print(f"⚠️ Không tìm thấy file {csv_path}, bỏ qua vẽ LLM F1 scores.")
        return None

    fields: List[str] = []
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    target_fields = ["seller_name", "timestamp", "total_amount", "items"]

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row["field_name"]
            if fn in target_fields:
                fields.append(fn)
                precisions.append(float(row["precision_percent"]))
                recalls.append(float(row["recall_percent"]))
                f1s.append(float(row["f1_score_percent"]))

    if not fields:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

    x = np.arange(len(fields))
    width = 0.25

    rects1 = ax.bar(x - width, precisions, width, label="Precision (%)", color="#10b981", edgecolor="black", linewidth=0.5)
    rects2 = ax.bar(x, recalls, width, label="Recall (%)", color="#f59e0b", edgecolor="black", linewidth=0.5)
    rects3 = ax.bar(x + width, f1s, width, label="F1-Score (%)", color="#6366f1", edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Tỉ lệ (%)", fontsize=11, fontweight="bold")
    ax.set_title("Đánh giá Giai đoạn LLM Trích xuất Thông tin theo Từng Trường (P/R/F1)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(fields, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    def autolabel_p(rects):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    autolabel_p(rects1)
    autolabel_p(rects2)
    autolabel_p(rects3)

    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.tight_layout()

    out_llm = output_dir / "llm_field_f1_scores.png"
    plt.savefig(out_llm, dpi=300)
    plt.close()

    print(f"✅ Đã vẽ đồ thị LLM Field F1 Scores: {out_llm}")
    return out_llm


def main() -> int:
    parser = argparse.ArgumentParser(description="Tự động vẽ các biểu đồ học thuật từ kết quả huấn luyện và đánh giá.")
    parser.add_argument("--artifacts-dir", type=str, default=str(PROJECT_ROOT / "artifacts"), help="Thư mục chứa file CSV")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "artifacts" / "plots"), help="Thư mục xuất ảnh đồ thị")
    args = parser.parse_args()

    art_dir = Path(args.artifacts_dir)
    plot_dir = Path(args.output_dir)

    # Ưu tiên các file tên ngắn gọn, fallback tên cũ nếu có
    f_loss = art_dir / "loss_curve.csv" if (art_dir / "loss_curve.csv").is_file() else art_dir / "ocr_training_loss_curve.csv"
    f_ocr = art_dir / "ocr_metrics.csv" if (art_dir / "ocr_metrics.csv").is_file() else art_dir / "ocr_cer_comparison.csv"
    f_llm = art_dir / "llm_metrics.csv" if (art_dir / "llm_metrics.csv").is_file() else art_dir / "llm_extraction_metrics.csv"

    plot_ocr_loss_curve(f_loss, plot_dir)
    plot_ocr_comparison(f_ocr, plot_dir)
    plot_llm_f1_scores(f_llm, plot_dir)

    print("\n🎉 Tất cả biểu đồ đã được sinh thành công tại:", plot_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


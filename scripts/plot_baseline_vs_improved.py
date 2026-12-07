"""Tạo bộ 4 biểu đồ cột đồ họa hiện đại (300 DPI — Modern Editorial / DeepMind Style).

Nâng cấp đồ họa:
- Thanh cột bo góc mềm (Rounded Bars bằng FancyBboxPatch), loại bỏ hoàn toàn kiểu hộp cứng.
- Biểu đồ ngang (Horizontal Bar) cho danh sách nhiều mô hình -> 0 chữ xoay chéo, đọc siêu thoáng.
- Hệ màu hiện đại có phân cấp thị giác rõ ràng (Muted Slate cho gốc, Indigo cho bài báo gốc, Emerald/Teal cho cải tiến).
- Hộp KPI Callout nổi bật mức cải tiến (-59.3%, +29.0%, -89.9%, 3.2×) & chân trang trích dẫn chính xác DOI/Table/Page.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "experiments" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#e2e8f0",
    "text.color": "#0f172a",
    "axes.labelcolor": "#334155",
    "xtick.color": "#475569",
    "ytick.color": "#1e293b",
})

# Modern Editorial Palette
C_MUTED = "#cbd5e1"      # Baseline gốc yếu / cũ
C_SLATE = "#64748b"      # Baseline nội bộ khá
C_INDIGO = "#4f46e5"     # Bài báo gốc quốc tế (MC-OCR / LMDX / NeurIPS)
C_INDIGO_L = "#818cf8"   # Bài báo gốc phụ
C_TEAL = "#0ea5e9"       # Cải tiến trung gian
C_EMERALD = "#10b981"    # Cải tiến chính của dự án
C_EMERALD_D = "#047857"  # Đỉnh hiệu năng dự án
C_AMBER = "#f59e0b"      # Math Error / Forgetting
C_ROSE = "#f43f5e"       # Lỗi cao / Hallucination


def _draw_rounded_vbar(
    ax: plt.Axes,
    x: float,
    height: float,
    width: float,
    color: str,
    radius_x: float = 0.08,
    radius_y: float = 1.5,
    alpha: float = 1.0,
    zorder: int = 3,
) -> None:
    """Vẽ cột đứng bo tròn góc trên mềm mại."""
    if height <= 0:
        return
    pad = min(radius_x, width * 0.25)
    patch = FancyBboxPatch(
        (x - width / 2.0 + pad, 0.0),
        max(width - 2 * pad, 0.01),
        max(height - radius_y * 0.15, 0.01),
        boxstyle=f"round,pad={pad},rounding_size={pad * 1.4}",
        facecolor=color,
        edgecolor="none",
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _draw_rounded_hbar(
    ax: plt.Axes,
    y: float,
    width: float,
    height: float,
    color: str,
    alpha: float = 1.0,
    zorder: int = 3,
) -> None:
    """Vẽ cột ngang bo tròn mềm mại."""
    if width <= 0:
        return
    pad_y = height * 0.14
    patch = FancyBboxPatch(
        (0.0, y - height / 2.0 + pad_y),
        width,
        height - 2 * pad_y,
        boxstyle=f"round,pad={pad_y},rounding_size={pad_y * 1.6}",
        facecolor=color,
        edgecolor="none",
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _clean_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis == "x":
        ax.spines["bottom"].set_color("#e2e8f0")
        ax.spines["left"].set_color("#cbd5e1")
        ax.xaxis.grid(True, linestyle="--", alpha=0.55, color="#e2e8f0", zorder=0)
        ax.yaxis.grid(False)
    else:
        ax.spines["left"].set_color("#e2e8f0")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.yaxis.grid(True, linestyle="--", alpha=0.55, color="#e2e8f0", zorder=0)
        ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.035, 0.945, title, fontsize=14.5, fontweight="bold", color="#0f172a", ha="left", va="top")
    fig.text(0.035, 0.900, subtitle, fontsize=9.8, color="#64748b", ha="left", va="top")


def _footer(fig: plt.Figure, line1: str, line2: str) -> None:
    fig.text(
        0.035,
        0.022,
        f"{line1}\n{line2}",
        fontsize=8.2,
        color="#475569",
        ha="left",
        va="bottom",
        linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#e2e8f0", lw=0.9),
    )


def plot_chart_1_ocr_cer() -> Path:
    """Biểu đồ 1 (Horizontal Modern Bars): Khâu OCR CER (%) ↓ vs. MC-OCR 2021."""
    items: List[Tuple[str, float, str, str]] = [
        ("Tesseract 5 Raw (Gốc nội bộ — Chưa tiền xử lý)", 93.99, C_ROSE, "Baseline nội bộ"),
        ("Tesseract 5 + Tiền xử lý (Dự án — MT2)", 50.91, C_TEAL, "-45.8% vs Raw"),
        ("CRAFT + VietOCR + Rule  [MC-OCR 2021]", 39.00, C_INDIGO_L, "Bài báo gốc"),
        ("PaddleOCR + VietOCR + Prep (Dự án — 20 ảnh)", 38.22, C_EMERALD, "-59.3% vs Raw"),
        ("Faster R-CNN + TrOCR  [Baseline BTC MC-OCR]", 32.19, C_INDIGO_L, "Bài báo gốc"),
        ("U²-Net + CRAFT + GNN  [Pham et al., 2022]", 25.00, C_INDIGO, "Bài báo gốc"),
        ("PaddleOCR + MobileNetV3 + PICK  [MC-OCR Top 2]", 23.00, C_INDIGO, "Bài báo gốc"),
        ("YOLOv5 + TransformerOCR  [MC-OCR Top 1]", 22.00, C_INDIGO, "SOTA MC-OCR"),
        ("Dự án trên 15/20 ảnh thường (không xoay ngược)", 18.79, C_EMERALD_D, "Vượt mốc 22%"),
    ]
    items.reverse()  # Đưa tốt nhất lên trên cùng

    fig, ax = plt.subplots(figsize=(13.5, 7.2), dpi=300)
    y = np.arange(len(items))

    for yi, (lbl, val, col, tag) in enumerate(items):
        _draw_rounded_hbar(ax, yi, val, height=0.62, color=col)
        is_proj = ("Dự án" in lbl) or ("Raw" in lbl)
        ax.text(
            val + 1.4,
            yi,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold",
            color="#0f172a" if is_proj else "#334155",
        )
        ax.text(
            val + 10.5,
            yi,
            f"•  {tag}",
            va="center",
            ha="left",
            fontsize=8.2,
            color=col if col != C_INDIGO_L else "#6366f1",
            fontweight="semibold",
        )

    # Đường tham chiếu Top 1 MC-OCR
    ax.axvline(22.0, color=C_INDIGO, linestyle=":", linewidth=1.4, zorder=2)
    ax.text(
        23.2,
        7.35,
        "Mốc Top 1 MC-OCR 2021 (22.0%)",
        fontsize=8.2,
        color=C_INDIGO,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef2ff", edgecolor="#c7d2fe", lw=0.7),
    )

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=9.3)
    ax.set_ylim(-0.65, len(items) - 0.35)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Character Error Rate — CER (%) ↓   (Giá trị càng thấp càng chính xác)", fontsize=9.8, fontweight="bold", labelpad=8)
    _clean_axes(ax, "x")

    # KPI Callout Pill góc phải dưới
    ax.text(
        114,
        1.1,
        "Giảm -59.34% lỗi CER\n(93.99% → 38.22%)\nchưa cần fine-tune OCR",
        ha="right",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.2),
    )

    ax.legend(
        handles=[
            Patch(facecolor=C_EMERALD_D, label="Dự án — 15/20 ảnh không xoay ngược (18.79%)"),
            Patch(facecolor=C_EMERALD, label="Dự án — Toàn bộ 20 ảnh di động (38.22%)"),
            Patch(facecolor=C_INDIGO, label="Bài báo gốc MC-OCR 2021 (Fine-tune chuyên biệt)"),
            Patch(facecolor=C_ROSE, label="Baseline gốc nội bộ chưa tiền xử lý (93.99%)"),
        ],
        loc="lower right",
        bbox_to_anchor=(0.99, 0.25),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=8.4,
    )

    _header(
        fig,
        "Biểu đồ 1: Đối chiếu Hiệu năng Nhận dạng OCR (CER ↓) — Dự án vs. MC-OCR 2021",
        "So sánh tỷ lệ lỗi ký tự (CER) giữa pipeline tiền xử lý không phá hủy nét chữ của dự án và các đội thi MC-OCR 2021",
    )
    _footer(
        fig,
        "Nguồn bài báo gốc [IEEE-PUBLISHED]: Vu et al. (IEEE-RIVF 2021, DOI: 10.1109/RIVF51545.2021.9642077) & Pham et al. (IEEE-GTSD 2022, Table II, DOI: 10.1109/GTSD54989.2022.9989111).",
        "Nguồn thực nghiệm dự án [PROJECT-MEASURED]: experiments/ocr_engine_benchmark_mt2.md (N=20 ảnh chụp di động; 5 ảnh xoay/mờ kéo TB từ 18.79% lên 38.22%).",
    )
    plt.subplots_adjust(left=0.33, right=0.97, top=0.84, bottom=0.17)
    out_path = OUT_DIR / "01_ocr_cer_vs_mcocr2021.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_chart_2_kie_and_errors() -> Path:
    """Biểu đồ 2: Panel trái Horizontal KIE Micro-F1 ↑ vs LMDX (ACL 2024); Panel phải Giảm Lỗi Toán & Ảo giác ↓."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel A: Horizontal Bars Micro-F1 ---
    kie_items = [
        ("LLM Zero-shot (Dự án — Gốc)", 63.75, C_MUTED),
        ("LMDX PaLM 2-S Zero-shot [ACL'24]*", 66.95, C_INDIGO_L),
        ("LLM + Delta-Rule CMS (Dự án)", 72.85, C_TEAL),
        ("Regex Baseline B1 (Gốc nội bộ)", 87.61, C_SLATE),
        ("LMDX PaLM 2-S 10-doc FT [ACL'24]*", 90.02, C_INDIGO),
        ("LLM + CMS + LSS (Dự án — 1.5B)", 90.31, "#34d399"),
        ("LMDX PaLM 2-S 10-ICL NN [ACL'24]*", 90.33, C_INDIGO),
        ("Full Nested-KIE (Dự án — 1.5B, 0 FT)", 92.72, C_EMERALD_D),
    ]
    y1 = np.arange(len(kie_items))
    for yi, (lbl, val, col) in enumerate(kie_items):
        _draw_rounded_hbar(ax1, yi, val, height=0.60, color=col)
        ax1.text(val + 1.3, yi, f"{val:.2f}%", va="center", ha="left", fontsize=9.2, fontweight="bold", color="#0f172a")

    ax1.set_yticks(y1)
    ax1.set_yticklabels([it[0] for it in kie_items], fontsize=8.8)
    ax1.set_ylim(-0.65, len(kie_items) - 0.25)
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Micro-F1 (%) ↑   (Càng cao càng tốt)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(A) Trích xuất KIE (Micro-F1 ↑) vs. LMDX (ACL 2024)", fontsize=11.2, fontweight="bold", pad=26, loc="left")
    _clean_axes(ax1, "x")

    ax1.legend(
        handles=[
            Patch(facecolor=C_EMERALD_D, label="Dự án: Qwen2.5-1.5B (0 FT)"),
            Patch(facecolor=C_INDIGO, label="LMDX: PaLM 2-S (CORD*)"),
            Patch(facecolor=C_SLATE, label="Baseline nội bộ"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=3,
        frameon=False,
        fontsize=8.0,
    )

    # --- Panel B: Vertical Rounded Grouped Bars (Math Error & Hallucination) ---
    err_labels = ["LLM Zero-shot\n(Gốc)", "LLM + CMS\n(Tắt LSS)", "LLM + CMS\n+ LSS", "Full\nNested-KIE"]
    math_errs = [80.0, 50.0, 25.0, 20.0]
    halluc = [11.98, 5.29, 2.86, 1.44]
    x2 = np.arange(len(err_labels))
    w = 0.34

    for xi, (mv, hv) in enumerate(zip(math_errs, halluc)):
        _draw_rounded_vbar(ax2, xi - w / 2 - 0.02, mv, w, C_AMBER)
        _draw_rounded_vbar(ax2, xi + w / 2 + 0.02, hv, w, C_ROSE)
        ax2.text(xi - w / 2 - 0.02, mv + 1.8, f"{mv:.0f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#b45309")
        ax2.text(xi + w / 2 + 0.02, hv + 1.8, f"{hv:.2f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#be123c")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(err_labels, fontsize=8.8, fontweight="medium")
    ax2.set_ylim(0, 96)
    ax2.set_xlim(-0.6, len(err_labels) - 0.4)
    ax2.set_ylabel("Tỷ lệ lỗi (%) ↓", fontsize=9.5, fontweight="bold")
    ax2.set_title("(B) Kiểm định LSS: Giảm Lỗi Toán học & Ảo giác", fontsize=11.2, fontweight="bold", pad=10, loc="left")
    _clean_axes(ax2, "y")

    ax2.legend(
        handles=[
            Patch(facecolor=C_AMBER, label="Lỗi Toán học — Math Error (%) ↓"),
            Patch(facecolor=C_ROSE, label="Tỷ lệ Ảo giác — Hallucination (%) ↓"),
        ],
        loc="upper right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=8.3,
    )
    ax2.text(
        2.95,
        52,
        "4 trường tiền tệ đạt\n100.00% F1\n(Giảm 4× lỗi toán)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
    )

    _header(
        fig,
        "Biểu đồ 2: Hiệu năng Trích xuất KIE 12 Trường & Kiểm định LSS (Nested-KIE vs. LMDX)",
        "Mô hình nhỏ 1.5B cục bộ nhảy +28.97% Micro-F1 không cần fine-tune, đồng thời giảm 4× lỗi toán học & 8× ảo giác",
    )
    _footer(
        fig,
        "Nguồn bài báo gốc [PDF-VERIFIED]: Perot et al. (Google Research, Findings of ACL 2024, Table 3 tr.15146 & Sec 4.4 tr.15148, Perot2024_LMDX_ACL2024.pdf).",
        "Nguồn thực nghiệm dự án [PROJECT-MEASURED]: experiments/end_to_end_real_receipts_mt3_mt4.md (N=20 hóa đơn VN, Qwen2.5-1.5B). *Lưu ý: LMDX đo trên tập CORD (30 trường), dự án đo trên hóa đơn VN (12 trường).",
    )
    plt.subplots_adjust(left=0.22, right=0.97, top=0.81, bottom=0.17, wspace=0.24)
    out_path = OUT_DIR / "02_kie_f1_math_hallucination_vs_lmdx.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_chart_3_nested_learning_theory() -> Path:
    """Biểu đồ 3: Kiểm chứng Lý thuyết Nested Learning (NeurIPS 2025) — Bộ nhớ CMS & Học Liên tục M3."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), dpi=300)

    # Panel A: Memory MSE & Top-1 Retrieval
    mem_labels = ["Hebbian Rule\n(Gốc Eq.64)", "Delta Rule\n(Cải tiến Eq.65)", "Delta + Omega\n(Cải tiến Eq.68)"]
    mse_vals = [2.6396, 0.2837, 0.2656]
    top1_vals = [15.6, 55.6, 58.9]
    x1 = np.arange(len(mem_labels))
    w = 0.34
    ax1_r = ax1.twinx()

    for xi, (mv, tv) in enumerate(zip(mse_vals, top1_vals)):
        _draw_rounded_vbar(ax1, xi - w / 2 - 0.02, mv, w, C_ROSE)
        _draw_rounded_vbar(ax1_r, xi + w / 2 + 0.02, tv, w, C_EMERALD)
        ax1.text(xi - w / 2 - 0.02, mv + 0.08, f"{mv:.4f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#be123c")
        ax1_r.text(xi + w / 2 + 0.02, tv + 1.8, f"{tv:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#047857")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(mem_labels, fontsize=9.2, fontweight="medium")
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, 3.25)
    ax1_r.set_ylim(0, 78)
    ax1.set_ylabel("MSE Tái tạo bộ nhớ ↓", fontsize=9.5, fontweight="bold", color="#be123c")
    ax1_r.set_ylabel("Truy xuất Top-1 dưới nhiễu (σ=0.05) ↑ (%)", fontsize=9.5, fontweight="bold", color="#047857")
    ax1.set_title("(A) Khử nhiễu Ma trận Bộ nhớ CMS (N=30, d=128)", fontsize=11.2, fontweight="bold", pad=10, loc="left")
    _clean_axes(ax1, "y")
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color("#cbd5e1")

    ax1.legend(
        handles=[
            Patch(facecolor=C_ROSE, label="MSE Hồi quy bộ nhớ ↓ (-89.94%)"),
            Patch(facecolor=C_EMERALD, label="Top-1 Truy xuất dưới nhiễu ↑ (+43.3 pp)"),
        ],
        loc="upper right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=8.2,
    )

    # Panel B: Continual Learning (Forgetting vs Avg Acc)
    cl_labels = ["Standard SGD\n(Gốc)", "Momentum\n(Gốc)", "DGD\n(1 tầng)", "MultiScale M3\n(Cải tiến)"]
    forgetting = [50.0, 70.0, 70.0, 30.0]
    avg_acc = [66.7, 53.3, 53.3, 60.0]
    x2 = np.arange(len(cl_labels))

    for xi, (fv, av) in enumerate(zip(forgetting, avg_acc)):
        _draw_rounded_vbar(ax2, xi - w / 2 - 0.02, fv, w, C_AMBER)
        _draw_rounded_vbar(ax2, xi + w / 2 + 0.02, av, w, C_INDIGO)
        ax2.text(xi - w / 2 - 0.02, fv + 1.8, f"{fv:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#b45309")
        ax2.text(xi + w / 2 + 0.02, av + 1.8, f"{av:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#4338ca")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cl_labels, fontsize=9.0, fontweight="medium")
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Tỷ lệ (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(B) Học Liên tục 3 Miền (T1→T2→T3): Chống Quên nhờ M3", fontsize=11.2, fontweight="bold", pad=10, loc="left")
    _clean_axes(ax2, "y")

    ax2.legend(
        handles=[
            Patch(facecolor=C_AMBER, label="Tỷ lệ Quên — Forgetting (%) ↓"),
            Patch(facecolor=C_INDIGO, label="Độ chính xác TB 3 miền (%) ↑"),
        ],
        loc="upper right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=8.2,
    )

    _header(
        fig,
        "Biểu đồ 3: Kiểm chứng Lý thuyết Nested Learning (NeurIPS 2025) trên Hóa đơn Việt Nam",
        "Delta + Omega Rule giảm -89.94% sai số giao thoa bộ nhớ; bộ tối ưu đa thang M3 giảm tỷ lệ quên từ 50% xuống 30%",
    )
    _footer(
        fig,
        "Nguồn bài báo gốc [PDF-VERIFIED]: Behrouz et al. (NeurIPS 2025, arXiv:2512.24695v1, Table 2 tr.37: RetNet 52.60% -> HOPE 58.04%; Table 6 tr.39: bỏ CMS -0.8%, bỏ DGD -1.6%).",
        "Nguồn thực nghiệm dự án [PROJECT-MEASURED]: experiments/nested_learning_theoretical_proof.md (Khớp đánh đổi Stability–Plasticity được nêu tại Mục 10 bài báo gốc).",
    )
    plt.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.17, wspace=0.25)
    out_path = OUT_DIR / "03_nested_learning_memory_and_m3.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_chart_4_agentic_vlm_2026() -> Path:
    """Biểu đồ 4: Thực nghiệm đo thật Agentic Self-Correcting VLM (qwen2.5vl:3b, allow_fallback=False)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), dpi=300)

    configs = [
        "Baseline\n(Tesseract)",
        "Wild+VLM\n(Trước v1)",
        "Agentic Zoom\n(Trước v1)",
        "Wild+VLM\n(Sau v2)",
        "Agentic Zoom\n(Sau v2)",
    ]
    f1_vals = [100.0, 80.0, 78.95, 100.0, 100.0]
    em_vals = [100.0, 40.0, 60.0, 100.0, 100.0]
    lat_vals = [2.596, 52.780, 80.070, 17.761, 24.733]
    x = np.arange(len(configs))
    w = 0.34

    for xi, (fv, ev) in enumerate(zip(f1_vals, em_vals)):
        _draw_rounded_vbar(ax1, xi - w / 2 - 0.02, fv, w, C_TEAL)
        _draw_rounded_vbar(ax1, xi + w / 2 + 0.02, ev, w, C_EMERALD)
        ax1.text(xi - w / 2 - 0.02, fv + 1.8, f"{fv:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0369a1")
        ax1.text(xi + w / 2 + 0.02, ev + 1.8, f"{ev:.0f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#047857")

    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=8.8, fontweight="medium")
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Độ chính xác (%) ↑", fontsize=9.5, fontweight="bold")
    ax1.set_title("(A) Độ chính xác Trước & Sau Tối ưu Prompt + Agentic Zoom", fontsize=11.2, fontweight="bold", pad=10, loc="left")
    ax1.legend(
        handles=[
            Patch(facecolor=C_TEAL, label="Field F1 (%) ↑"),
            Patch(facecolor=C_EMERALD, label="Exact Match TOTAL_COST (%) ↑"),
        ],
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=8.5,
    )
    _clean_axes(ax1, "y")

    lat_cols = [C_SLATE, C_ROSE, C_ROSE, C_TEAL, C_EMERALD_D]
    for xi, (lv, lc) in enumerate(zip(lat_vals, lat_cols)):
        _draw_rounded_vbar(ax2, xi, lv, 0.54, lc)
        ax2.text(xi, lv + 2.0, f"{lv:.2f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0f172a")

    ax2.annotate(
        "Nhanh gấp 3.2×\n(80.07s → 24.73s)",
        xy=(4, 31.0),
        xytext=(2.65, 58),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD_D, lw=1.8),
        fontsize=9.2,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=8.8, fontweight="medium")
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Độ trễ trung bình (giây / ảnh) ↓", fontsize=9.5, fontweight="bold")
    ax2.set_title("(B) Tốc độ Suy luận Thực tế (GPU 6GB VRAM + unload)", fontsize=11.2, fontweight="bold", pad=10, loc="left")
    _clean_axes(ax2, "y")

    _header(
        fig,
        "Biểu đồ 4: Thực nghiệm Đo thật Agentic Self-Correcting VLM (qwen2.5vl:3b)",
        "Đánh giá nghiêm ngặt allow_fallback=False trên 5 ảnh kiểm thử: đạt 100% Exact Match TOTAL_COST và tăng tốc 3.0×–3.2×",
    )
    _footer(
        fig,
        "Nguồn đo thật [PROJECT-MEASURED]: experiments/ablation_vlm_real/ (v1) & experiments/ablation_vlm_real_v2/ (v2) — chạy thực tế trên Ollama qwen2.5vl:3b.",
        "Tham chiếu kiến trúc 2026: Small Document VLM (OmniDocBench v1.6) & AgenticOCR (2026). Ở v1, Agentic Zoom cứu WinMart 270.000 (EM 40%→60%); v2 đạt 100% EM.",
    )
    plt.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.17, wspace=0.18)
    out_path = OUT_DIR / "04_agentic_vlm_optimization_2026.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    paths = [
        plot_chart_1_ocr_cer(),
        plot_chart_2_kie_and_errors(),
        plot_chart_3_nested_learning_theory(),
        plot_chart_4_agentic_vlm_2026(),
    ]
    print("Đã xuất thành công 4 biểu đồ hiện đại 300 DPI:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()

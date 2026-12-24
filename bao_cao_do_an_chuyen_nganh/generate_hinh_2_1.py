"""Tạo Hình 2.1 chuẩn 300 DPI minh họa quy trình thật của WildReceiptEnhancer & CoordinateMapper
trên ảnh hóa đơn thực địa Bách Hóa Xanh (nắn phối cảnh Homography + khử bóng LAB-CLAHE + ánh xạ ngược H⁻¹).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from receipt_extraction.preprocess.wild_enhancer import (
    CoordinateMapper,
    remove_shadow_and_glare,
)

INPUT_IMG = Path(
    r"C:/Users/LENOVO/.gemini/antigravity/brain/84611999-3096-439d-ac64-af05d89c320e/.user_uploaded/media_1798009933407_6c08b2a4.jpg"
)
OUT_PATH = Path(__file__).resolve().parent / "hinh_2_1_wild_enhancer_coordinate_mapper.png"
ARTIFACT_OUT = Path(
    r"C:/Users/LENOVO/.gemini/antigravity/brain/84611999-3096-439d-ac64-af05d89c320e/hinh_2_1_wild_enhancer_coordinate_mapper.png"
)


def main() -> None:
    orig_bgr = cv2.imread(str(INPUT_IMG))
    if orig_bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {INPUT_IMG}")
    oh, ow = orig_bgr.shape[:2]

    # 1. Nắn phối cảnh 4 góc bằng Homography H (3x3) + ghi vết vào CoordinateMapper
    # 4 đỉnh thực tế của tờ hóa đơn Bách Hóa Xanh trên ảnh gốc 768x1024
    src_quad = np.array(
        [
            [122.0, 18.0],    # Top-Left
            [508.0, 2.0],     # Top-Right
            [582.0, 938.0],   # Bottom-Right
            [48.0, 1018.0],   # Bottom-Left
        ],
        dtype=np.float32,
    )
    pw, ph = 520, 980
    dst_quad = np.array(
        [
            [0.0, 0.0],
            [float(pw - 1), 0.0],
            [float(pw - 1), float(ph - 1)],
            [0.0, float(ph - 1)],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped_bgr = cv2.warpPerspective(orig_bgr, H, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    mapper = CoordinateMapper(orig_width=ow, orig_height=oh)
    mapper.add_perspective(H, src_size=(ow, oh), dst_size=(pw, ph))

    # 2. Khử bóng đổ & cân bằng sáng bảo toàn nét chữ LAB-CLAHE (hàm thật trong wild_enhancer.py)
    proc_bgr = remove_shadow_and_glare(warped_bgr, clahe_clip_limit=2.2)

    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    proc_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)

    # 3. Khung bao vùng 'Thanh toán: 86,000' trên ảnh đã nắn thẳng (Panel 2)
    px0, py0, px1, py1 = int(pw * 0.16), int(ph * 0.595), int(pw * 0.94), int(ph * 0.668)

    # 4. Ánh xạ ngược 4 đỉnh đa giác & khung bao về ảnh gốc bằng CoordinateMapper (H⁻¹)
    proc_corners = [(px0, py0), (px1, py0), (px1, py1), (px0, py1)]
    orig_poly = mapper.map_polygon_to_original(proc_corners)
    mx0, my0, mx1, my1 = mapper.map_bbox_to_original((px0, py0, px1, py1))

    # Mở rộng lề đệm +12% (padding) rồi cắt từ ảnh gốc -> phóng đại 2x + làm nét
    bw, bh = mx1 - mx0, my1 - my0
    pad_x = int(round(bw * 0.12))
    pad_y = int(round(bh * 0.12))
    cx0 = max(0, mx0 - pad_x)
    cy0 = max(0, my0 - pad_y)
    cx1 = min(ow, mx1 + pad_x)
    cy1 = min(oh, my1 + pad_y)

    crop_orig = orig_bgr[cy0:cy1, cx0:cx1].copy()
    up_bgr = cv2.resize(crop_orig, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up_bgr, (0, 0), 1.1)
    sharp_bgr = cv2.addWeighted(up_bgr, 1.45, blur, -0.45, 0)
    zoom_rgb = cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2RGB)

    # --- Vẽ sơ đồ 3 chặng 300 DPI ---
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "figure.facecolor": "#ffffff",
    })
    fig = plt.figure(figsize=(14.5, 6.8), dpi=300)

    fig.text(
        0.5, 0.968,
        "Quy trình tiền xử lý WildReceiptEnhancer và ánh xạ ngược tọa độ CoordinateMapper",
        ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    ax1 = fig.add_axes([0.03, 0.19, 0.255, 0.66])   # (1) Ảnh gốc thực địa
    ax2 = fig.add_axes([0.385, 0.19, 0.205, 0.66])  # (2) Ảnh đã nắn thẳng + khử bóng
    ax3 = fig.add_axes([0.695, 0.39, 0.28, 0.32])   # (3) Vùng cắt phóng 2x

    # Panel 1: Ảnh gốc + khung đa giác ánh xạ ngược & khung cắt padding
    ax1.imshow(orig_rgb)
    ax1.add_patch(
        Polygon(orig_poly, closed=True, linewidth=1.8, edgecolor="#0284c7", facecolor="none", linestyle="-")
    )
    ax1.add_patch(
        Rectangle(
            (cx0, cy0), cx1 - cx0, cy1 - cy0,
            linewidth=2.2, edgecolor="#dc2626", facecolor="none", linestyle="--",
        )
    )
    ax1.text(
        cx0, max(20, cy0 - 14),
        f"Ánh xạ ngược +12% [{cx0},{cy0},{cx1},{cy1}]",
        fontsize=6.9, fontweight="bold", color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#dc2626", edgecolor="none"),
    )
    ax1.set_title("(1) Ảnh hóa đơn gốc thực địa\n(Nghiêng phối cảnh, nhăn, đổ bóng)", fontsize=9.6, fontweight="bold", color="#1e293b", pad=8)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(1.2)

    # Panel 2: Ảnh sau WildReceiptEnhancer
    ax2.imshow(proc_rgb)
    ax2.add_patch(
        Rectangle(
            (px0, py0), px1 - px0, py1 - py0,
            linewidth=2.2, edgecolor="#0284c7", facecolor="none",
        )
    )
    ax2.text(
        px0, max(22, py0 - 16),
        f"BBox nghi vấn [{px0},{py0},{px1},{py1}]",
        fontsize=6.6, fontweight="bold", color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#0284c7", edgecolor="none"),
    )
    ax2.set_title("(2) Sau WildReceiptEnhancer\n(Nắn Homography + LAB-CLAHE)", fontsize=9.6, fontweight="bold", color="#1e293b", pad=8)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#0284c7"); sp.set_linewidth(1.4)

    # Panel 3: Mảnh cắt phóng đại 2x từ ảnh gốc
    ax3.imshow(zoom_rgb)
    ax3.set_title("(3) Vùng Tổng tiền cắt từ ảnh gốc\n(Padding +12%, Phóng đại 2× & Làm nét)", fontsize=9.6, fontweight="bold", color="#065f46", pad=8)
    ax3.set_xticks([]); ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_edgecolor("#059669"); sp.set_linewidth(1.8)

    fig.text(
        0.835, 0.265,
        "Đầu ra Agentic Zoom:\n• Đọc lại riêng vùng mờ/nếp gấp\n• Bảo toàn điểm ảnh gốc độ phân giải cao\n• Khôi phục rõ: \"Thanh toán: 86,000\"",
        ha="center", va="center", fontsize=8.3, color="#064e3b", linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
    )

    # Mũi tên 1 -> 2
    fig.patches.append(
        FancyArrowPatch(
            (0.292, 0.53), (0.376, 0.53),
            transform=fig.transFigure, arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.0, color="#0284c7",
        )
    )
    fig.text(
        0.334, 0.575,
        "WildReceipt\nEnhancer\n(H, LAB-CLAHE)",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f0f9ff", edgecolor="#7dd3fc", lw=0.9),
    )

    # Mũi tên 2 -> 3
    fig.patches.append(
        FancyArrowPatch(
            (0.598, 0.53), (0.686, 0.53),
            transform=fig.transFigure, arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.0, color="#059669",
        )
    )
    fig.text(
        0.642, 0.575,
        "Crop +12%\nUpscale 2×\n& Sharpen",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#6ee7b7", lw=0.9),
    )

    # Mũi tên vòng DƯỚI 2 -> 1 (cong xuống gọn gàng, hoàn toàn tách khỏi ảnh)
    fig.patches.append(
        FancyArrowPatch(
            (0.487, 0.178), (0.158, 0.178),
            transform=fig.transFigure,
            connectionstyle="arc3,rad=-0.16",
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.0, color="#dc2626", linestyle="--",
        )
    )
    fig.text(
        0.323, 0.052,
        "CoordinateMapper.map_bbox_to_original() — Ánh xạ ngược (H⁻¹, M⁻¹, +Δy) & Clamping về ảnh gốc",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#fca5a5", lw=1.0),
    )

    fig.savefig(OUT_PATH, dpi=300)
    fig.savefig(ARTIFACT_OUT, dpi=300)
    plt.close(fig)
    print(f"Saved clean Figure 2.1 -> {OUT_PATH}")


if __name__ == "__main__":
    main()

"""Module tiền xử lý ảnh thực địa (In-the-Wild CV Preprocessing) & CoordinateMapper.

Đóng gói độc lập theo Strategy Pattern, bật/tắt qua cờ `enable_wild_preprocessing`:
1. Orientation Correction (EXIF + xoay 90° tự động).
2. 4-Point Perspective Correction (chỉnh phối cảnh ảnh chụp nghiêng/xiên).
3. Basic Polynomial Dewarping (làm phẳng hóa đơn cong/nhăn nhẹ qua cv2.remap).
4. Non-Destructive Shadow & Glare Removal (khử bóng đổ & lóa sáng cho mực in nhiệt).
5. `CoordinateMapper`: Ánh xạ ngược chính xác (Homography + Dewarping + Rotation + Scale)
   từ tọa độ trên ảnh đã tiền xử lý về đúng ảnh gốc độ phân giải cao (luôn clamp an toàn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from receipt_extraction.preprocess.preprocessor import (
    _decode_image_with_exif,
    auto_orient_coarse_90,
)


@dataclass
class WildPreprocessOptions:
    """Cấu hình cho module tiền xử lý ảnh thực địa (In-the-Wild)."""
    enable_wild_preprocessing: bool = True
    enable_orientation: bool = True
    enable_perspective: bool = True
    enable_dewarp: bool = True
    enable_shadow_glare_removal: bool = True
    clahe_clip_limit: float = 2.2
    glare_percentile: float = 99.0


@dataclass
class _TransformStep:
    """Mô tả một bước biến đổi hình học có khả năng ánh xạ xuôi và ngược."""
    kind: str  # "rotate_90_cw" | "perspective" | "dewarp_y" | "scale" | "affine"
    src_size: Tuple[int, int]  # (width, height) trước biến đổi
    dst_size: Tuple[int, int]  # (width, height) sau biến đổi
    matrix: Optional[np.ndarray] = None  # H (3x3) hoặc M (2x3)
    inv_matrix: Optional[np.ndarray] = None  # H_inv (3x3) hoặc M_inv (2x3)
    y_offset_curve: Optional[np.ndarray] = None  # 1D float32 độ dài dst_width: src_y = dst_y + y_offset[x]


class CoordinateMapper:
    """Ánh xạ tọa độ 2 chiều giữa ảnh gốc (Original) và ảnh đã tiền xử lý (Processed).

    Hỗ trợ đầy đủ:
    - Xoay rời rạc 90° (`rotate_90_cw`)
    - Phép chiếu phối cảnh Homography (`perspective`, 3x3)
    - Làm phẳng trang cong (`dewarp_y`, `cv2.remap` với đường cong `y_offset_curve`)
    - Phép biến đổi Affine (`affine`, 2x3) & Tỷ lệ (`scale`)

    Mọi tọa độ ánh xạ ngược đều được clamp nghiêm ngặt trong `[0, orig_width]` và `[0, orig_height]`.
    """

    def __init__(self, orig_width: int, orig_height: int):
        self.orig_width = max(1, int(orig_width))
        self.orig_height = max(1, int(orig_height))
        self.steps: List[_TransformStep] = []

    def add_rotate_90_cw(self, src_w: int, src_h: int) -> None:
        self.steps.append(
            _TransformStep(
                kind="rotate_90_cw",
                src_size=(src_w, src_h),
                dst_size=(src_h, src_w),
            )
        )

    def add_perspective(
        self,
        H: np.ndarray,
        src_size: Tuple[int, int],
        dst_size: Tuple[int, int],
    ) -> None:
        H64 = np.asarray(H, dtype=np.float64)
        H_inv = np.linalg.inv(H64)
        self.steps.append(
            _TransformStep(
                kind="perspective",
                src_size=src_size,
                dst_size=dst_size,
                matrix=H64,
                inv_matrix=H_inv,
            )
        )

    def add_dewarp_y(self, y_offset_curve: np.ndarray, width: int, height: int) -> None:
        """Ghi nhận phép làm phẳng dọc `dst[y, x] = src[y + y_offset_curve[x], x]`."""
        curve = np.asarray(y_offset_curve, dtype=np.float64).reshape(-1)
        self.steps.append(
            _TransformStep(
                kind="dewarp_y",
                src_size=(width, height),
                dst_size=(width, height),
                y_offset_curve=curve,
            )
        )

    def add_scale(self, src_size: Tuple[int, int], dst_size: Tuple[int, int]) -> None:
        self.steps.append(
            _TransformStep(
                kind="scale",
                src_size=src_size,
                dst_size=dst_size,
            )
        )

    def add_affine(
        self,
        M: np.ndarray,
        src_size: Tuple[int, int],
        dst_size: Tuple[int, int],
    ) -> None:
        M64 = np.asarray(M, dtype=np.float64)
        # Chuyển sang 3x3 để nghịch đảo chính xác
        M3 = np.vstack([M64, [0.0, 0.0, 1.0]])
        M_inv = np.linalg.inv(M3)[:2, :]
        self.steps.append(
            _TransformStep(
                kind="affine",
                src_size=src_size,
                dst_size=dst_size,
                matrix=M64,
                inv_matrix=M_inv,
            )
        )

    def _clamp_point(self, x: float, y: float, w: int, h: int) -> Tuple[float, float]:
        cx = min(max(float(x), 0.0), float(max(0, w - 1)))
        cy = min(max(float(y), 0.0), float(max(0, h - 1)))
        return cx, cy

    def map_point_to_original(self, x: float, y: float) -> Tuple[float, float]:
        """Ánh xạ ngược 1 điểm `(x, y)` từ ảnh đã tiền xử lý về ảnh gốc (có clamp)."""
        px, py = float(x), float(y)
        for step in reversed(self.steps):
            src_w, src_h = step.src_size
            dst_w, dst_h = step.dst_size
            if step.kind == "rotate_90_cw":
                # Forward: x_dst = src_h - 1 - y_src, y_dst = x_src
                # Inverse: x_src = y_dst, y_src = src_h - 1 - x_dst
                px, py = py, float(src_h - 1) - px
            elif step.kind == "perspective" and step.inv_matrix is not None:
                vec = step.inv_matrix @ np.array([px, py, 1.0], dtype=np.float64)
                denom = vec[2] if abs(vec[2]) > 1e-12 else 1e-12
                px, py = float(vec[0] / denom), float(vec[1] / denom)
            elif step.kind == "dewarp_y" and step.y_offset_curve is not None:
                curve = step.y_offset_curve
                idx = int(round(min(max(px, 0.0), float(len(curve) - 1))))
                py = py + float(curve[idx])
            elif step.kind == "scale":
                sx = float(dst_w) / float(max(1, src_w))
                sy = float(dst_h) / float(max(1, src_h))
                px = px / max(sx, 1e-9)
                py = py / max(sy, 1e-9)
            elif step.kind == "affine" and step.inv_matrix is not None:
                M_inv = step.inv_matrix
                nx = M_inv[0, 0] * px + M_inv[0, 1] * py + M_inv[0, 2]
                ny = M_inv[1, 0] * px + M_inv[1, 1] * py + M_inv[1, 2]
                px, py = float(nx), float(ny)

        return self._clamp_point(px, py, self.orig_width, self.orig_height)

    def map_point_to_processed(self, x: float, y: float) -> Tuple[float, float]:
        """Ánh xạ xuôi 1 điểm `(x, y)` từ ảnh gốc sang ảnh đã tiền xử lý (dùng cho kiểm chứng round-trip)."""
        px, py = float(x), float(y)
        for step in self.steps:
            src_w, src_h = step.src_size
            dst_w, dst_h = step.dst_size
            if step.kind == "rotate_90_cw":
                px, py = float(src_h - 1) - py, px
            elif step.kind == "perspective" and step.matrix is not None:
                vec = step.matrix @ np.array([px, py, 1.0], dtype=np.float64)
                denom = vec[2] if abs(vec[2]) > 1e-12 else 1e-12
                px, py = float(vec[0] / denom), float(vec[1] / denom)
            elif step.kind == "dewarp_y" and step.y_offset_curve is not None:
                curve = step.y_offset_curve
                idx = int(round(min(max(px, 0.0), float(len(curve) - 1))))
                py = py - float(curve[idx])
            elif step.kind == "scale":
                sx = float(dst_w) / float(max(1, src_w))
                sy = float(dst_h) / float(max(1, src_h))
                px = px * sx
                py = py * sy
            elif step.kind == "affine" and step.matrix is not None:
                M = step.matrix
                nx = M[0, 0] * px + M[0, 1] * py + M[0, 2]
                ny = M[1, 0] * px + M[1, 1] * py + M[1, 2]
                px, py = float(nx), float(ny)
        return px, py

    def map_polygon_to_original(self, polygon: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Ánh xạ ngược một đa giác về tọa độ nguyên trên ảnh gốc (đã clamp)."""
        out: List[Tuple[int, int]] = []
        for x, y in polygon:
            ox, oy = self.map_point_to_original(x, y)
            out.append((int(round(ox)), int(round(oy))))
        return out

    def map_bbox_to_original(
        self,
        bbox: Tuple[int, int, int, int],
        padding_ratio: float = 0.0,
    ) -> Tuple[int, int, int, int]:
        """Ánh xạ ngược hộp bao `(x_min, y_min, x_max, y_max)` về ảnh gốc.

        Lấy mẫu 8 điểm (4 góc + 4 trung điểm cạnh) để không bị cắt xén chữ khi có méo phối cảnh hoặc cong.
        Luôn clamp trong `[0, orig_width]` x `[0, orig_height]` và đảm bảo `x0 < x1, y0 < y1`.
        """
        x0, y0, x1, y1 = [float(v) for v in bbox]
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0

        xm = 0.5 * (x0 + x1)
        ym = 0.5 * (y0 + y1)
        sample_pts = [
            (x0, y0), (xm, y0), (x1, y0),
            (x1, ym), (x1, y1), (xm, y1),
            (x0, y1), (x0, ym),
        ]
        mapped = [self.map_point_to_original(px, py) for px, py in sample_pts]
        xs = [p[0] for p in mapped]
        ys = [p[1] for p in mapped]

        ox0, ox1 = min(xs), max(xs)
        oy0, oy1 = min(ys), max(ys)

        if padding_ratio > 0.0:
            bw = max(4.0, ox1 - ox0)
            bh = max(4.0, oy1 - oy0)
            pad_x = bw * padding_ratio
            pad_y = bh * padding_ratio
            ox0 -= pad_x
            ox1 += pad_x
            oy0 -= pad_y
            oy1 += pad_y

        ix0 = int(max(0, min(self.orig_width - 1, np.floor(ox0))))
        iy0 = int(max(0, min(self.orig_height - 1, np.floor(oy0))))
        ix1 = int(max(ix0 + 1, min(self.orig_width, np.ceil(ox1))))
        iy1 = int(max(iy0 + 1, min(self.orig_height, np.ceil(oy1))))

        # Nếu ix1 chạm biên và ix0 == orig_width - 1 vẫn hợp lệ; đảm bảo không vượt biên
        ix0 = min(ix0, max(0, self.orig_width - 1))
        iy0 = min(iy0, max(0, self.orig_height - 1))
        ix1 = min(max(ix0 + 1, ix1), self.orig_width)
        iy1 = min(max(iy0 + 1, iy1), self.orig_height)
        return (ix0, iy0, ix1, iy1)

    def crop_from_original(
        self,
        original_img: np.ndarray,
        bbox_in_processed: Tuple[int, int, int, int],
        padding_ratio: float = 0.20,
        upscale_factor: float = 2.0,
        sharpen: bool = True,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Cắt đúng vùng lỗi từ ảnh gốc độ phân giải cao, phóng to 2x nếu cao < 120px rồi chạy LAB + CLAHE nhẹ."""
        orig_bbox = self.map_bbox_to_original(bbox_in_processed, padding_ratio=padding_ratio)
        x0, y0, x1, y1 = orig_bbox
        crop = original_img[y0:y1, x0:x1].copy()

        if CV2_AVAILABLE and crop.size > 0:
            ch, cw = crop.shape[:2]
            if upscale_factor > 1.0 and ch < 120:
                new_w = max(16, int(round(cw * upscale_factor)))
                new_h = max(16, int(round(ch * upscale_factor)))
                crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            if sharpen:
                crop = remove_shadow_and_glare(crop, clahe_clip_limit=1.5)

        return crop, orig_bbox


@dataclass
class WildEnhanceResult:
    """Kết quả trả về của WildReceiptEnhancer."""
    image: np.ndarray
    original_image: np.ndarray
    mapper: CoordinateMapper
    applied_transforms: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 đỉnh tứ giác theo thứ tự: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def _quad_internal_angles_deg(quad: np.ndarray) -> List[float]:
    """Tính 4 góc trong (độ) của tứ giác đã sắp xếp (tl, tr, br, bl)."""
    angles: List[float] = []
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            angles.append(0.0)
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_a))))
    return angles


def _expand_quad_safely(quad: np.ndarray, img_w: int, img_h: int, margin_ratio: float = 0.035) -> np.ndarray:
    """Mở rộng nhẹ 4 đỉnh tứ giác ra ngoài quanh tâm để KHÔNG BAO GIỜ cắt mất chữ/giá tiền sát mép hóa đơn."""
    center = np.mean(quad, axis=0)
    expanded = center + (quad - center) * (1.0 + float(margin_ratio))
    expanded[:, 0] = np.clip(expanded[:, 0], 0.0, float(max(0, img_w - 1)))
    expanded[:, 1] = np.clip(expanded[:, 1], 0.0, float(max(0, img_h - 1)))
    return expanded.astype(np.float32)


def detect_receipt_quad(img: np.ndarray) -> Optional[np.ndarray]:
    """Phát hiện 4 góc của tờ hóa đơn trên nền tương phản (trả về mảng (4, 2) float32 hoặc None).

    Áp dụng các bộ lọc hình học nghiêm ngặt (góc trong, tỷ lệ cạnh đối, độ bao phủ contour,
    và loại bỏ trường hợp ảnh đã gần thẳng) để tuyệt đối không cắt xén góc/dòng Tổng tiền.
    """
    if not CV2_AVAILABLE or img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    if min(h, w) < 120:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Kết hợp Otsu threshold để bắt viền giấy hóa đơn trên nền bàn tối/nhiễu
    otsu_val, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < 20:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_area = float(w * h)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        area = float(cv2.contourArea(cnt))
        # Chỉ chỉnh phối cảnh khi vùng hóa đơn chiếm >= 40% diện tích ảnh và không tràn sát khung
        if area < 0.40 * img_area or area > 0.88 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        # Dùng epsilon chặt hơn (0.02 * peri) để tránh approxPolyDP cắt chéo qua góc giấy hóa đơn
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        quad = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
        tl, tr, br, bl = quad
        top_w = float(np.linalg.norm(tr - tl))
        bot_w = float(np.linalg.norm(br - bl))
        left_h = float(np.linalg.norm(bl - tl))
        right_h = float(np.linalg.norm(br - tr))
        if min(top_w, bot_w, left_h, right_h) < 60.0:
            continue

        # 1. Kiểm tra tính đối xứng cạnh đối: tránh đỉnh bị trượt vào giữa cạnh làm cắt vát góc dưới-phải
        w_ratio = min(top_w, bot_w) / max(top_w, bot_w, 1e-6)
        h_ratio = min(left_h, right_h) / max(left_h, right_h, 1e-6)
        if w_ratio < 0.68 or h_ratio < 0.68:
            continue

        # 2. Kiểm tra 4 góc trong phải gần góc vuông (65°..115°), loại bỏ tứ giác méo/cắt xéo giấy
        angles = _quad_internal_angles_deg(quad)
        if min(angles) < 65.0 or max(angles) > 115.0:
            continue

        # 3. Kiểm tra diện tích tứ giác bao phủ đủ >= 90% contour giấy gốc (không cắt hụt mảng giấy)
        quad_area = float(cv2.contourArea(quad.reshape(-1, 1, 2)))
        if quad_area < 0.90 * area:
            continue

        # 4. Nếu hóa đơn đã chiếm phần lớn khung hình (>= 65%) và gần thẳng -> KHÔNG cần warp (tránh cắt chữ sát mép)
        top_angle = abs(float(np.degrees(np.arctan2(tr[1] - tl[1], max(1.0, tr[0] - tl[0])))))
        bot_angle = abs(float(np.degrees(np.arctan2(br[1] - bl[1], max(1.0, br[0] - bl[0])))))
        max_tilt = max(top_angle, bot_angle)
        w_diff_ratio = abs(top_w - bot_w) / max(top_w, bot_w, 1e-6)
        h_diff_ratio = abs(left_h - right_h) / max(left_h, right_h, 1e-6)
        if area >= 0.65 * img_area and max_tilt < 4.0 and w_diff_ratio < 0.06 and h_diff_ratio < 0.06:
            continue

        # 5. Kiểm tra hóa đơn quá dài/hẹp đã chạm mép trên & dưới ảnh -> không warp vì dễ cắt dòng đầu/Tổng tiền
        if (tl[1] < 8 or tr[1] < 8) and (bl[1] > h - 9 or br[1] > h - 9):
            continue

        # 6. Mở rộng lề an toàn 3.5% ra ngoài 4 góc để tuyệt đối bảo toàn các ký tự sát mép phải/đáy
        safe_quad = _expand_quad_safely(quad, img_w=w, img_h=h, margin_ratio=0.035)
        return safe_quad
    return None


def apply_perspective_correction(
    img: np.ndarray,
    quad: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Chỉnh phối cảnh 4 điểm (Homography) cho hóa đơn chụp nghiêng/xiên.

    Returns:
        `(warped_img, H)` với `H` là ma trận 3x3 (`src -> dst`), hoặc `(img, None)` nếu không cần warp.
    """
    if not CV2_AVAILABLE:
        return img, None
    pts = quad if quad is not None else detect_receipt_quad(img)
    if pts is None:
        return img, None

    tl, tr, br, bl = _order_quad_points(np.asarray(pts, dtype=np.float32))
    width_top = float(np.linalg.norm(tr - tl))
    width_bot = float(np.linalg.norm(br - bl))
    max_w = max(64, int(round(max(width_top, width_bot))))

    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))
    max_h = max(64, int(round(max(height_left, height_right))))

    dst = np.array(
        [[0.0, 0.0], [max_w - 1.0, 0.0], [max_w - 1.0, max_h - 1.0], [0.0, max_h - 1.0]],
        dtype=np.float32,
    )
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        img,
        H,
        (max_w, max_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, H


def smart_margin_crop(
    img: np.ndarray,
    pad_x_ratio: float = 0.04,
    pad_y_ratio: float = 0.03,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Cắt sát an toàn phần nền thừa xung quanh hóa đơn dài/thẳng (axis-aligned bounding box).

    - Chỉ cắt bỏ khoảng nền bàn thừa hai bên/trên-dưới khi tiết kiệm >= 14% chiều rộng hoặc chiều cao.
    - Luôn chừa lề an toàn (+4% ngang, +3% dọc) và KHÔNG cắt mép trên/dưới nếu giấy nằm gần biên ảnh,
      tuyệt đối bảo toàn 100% tên cửa hàng và dòng Tổng thanh toán.
    - Trả về `(cropped_img, M_affine_2x3)` hoặc `(img, None)` nếu không cần cắt.
    """
    if not CV2_AVAILABLE or img is None or img.size == 0:
        return img, None
    h, w = img.shape[:2]
    if min(h, w) < 160:
        return img, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_val, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < 25:
        return img, None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, None

    img_area = float(w * h)
    # Gộp tất cả các mảng giấy sáng chính (>= 5% diện tích ảnh) để không cắt đứt hóa đơn dài bị gấp nếp
    major_boxes = []
    total_paper_area = 0.0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        c_area = float(cv2.contourArea(cnt))
        if c_area >= 0.05 * img_area:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            # Bỏ qua mảng lóa sáng nhỏ nằm hoàn toàn sát góc không chạm vùng trung tâm
            cx, cy = rx + rw * 0.5, ry + rh * 0.5
            if c_area < 0.15 * img_area and (cx < 0.15 * w or cx > 0.85 * w) and (cy < 0.15 * h or cy > 0.85 * h):
                continue
            major_boxes.append((rx, ry, rx + rw, ry + rh))
            total_paper_area += c_area

    if not major_boxes or total_paper_area < 0.18 * img_area or total_paper_area > 0.88 * img_area:
        return img, None

    x0 = min(b[0] for b in major_boxes)
    y0 = min(b[1] for b in major_boxes)
    x1 = max(b[2] for b in major_boxes)
    y1 = max(b[3] for b in major_boxes)

    bw = x1 - x0
    bh = y1 - y0
    if bw < 80 or bh < 100 or (bw * bh) < 0.25 * img_area:
        return img, None

    # Mở rộng lề an toàn để không bao giờ cắt chữ sát biên
    pad_x = max(14, int(round(bw * pad_x_ratio)))
    pad_y = max(16, int(round(bh * pad_y_ratio)))
    cx0 = max(0, x0 - pad_x)
    cx1 = min(w, x1 + pad_x)
    cy0 = 0 if y0 < int(0.08 * h) else max(0, y0 - pad_y)
    cy1 = h if y1 > int(0.92 * h) else min(h, y1 + pad_y)

    new_w = cx1 - cx0
    new_h = cy1 - cy0
    # Chỉ cắt nếu thực sự loại bỏ được >= 14% nền thừa theo bề ngang hoặc bề dọc
    if new_w > int(0.86 * w) and new_h > int(0.86 * h):
        return img, None

    cropped = img[cy0:cy1, cx0:cx1].copy()
    M = np.array([[1.0, 0.0, -float(cx0)], [0.0, 1.0, -float(cy0)]], dtype=np.float64)
    return cropped, M


def estimate_and_dewarp_vertical(
    img: np.ndarray,
    y_offset_curve: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Làm phẳng độ cong dọc cơ bản (Basic Polynomial Dewarping) bằng `cv2.remap`.

    Nếu truyền `y_offset_curve` (mảng 1D độ dài `w`), hàm áp dụng trực tiếp `dst[y, x] = src[y + curve[x], x]`.
    Nếu không truyền, hàm ước lượng độ cong bậc 2 từ các dải chữ ngang trên hóa đơn (chỉ áp dụng khi
    biên độ cong thực tế nằm trong `[3px, 0.08 * h]`).
    """
    if not CV2_AVAILABLE or img is None or img.size == 0:
        return img, None

    h, w = img.shape[:2]
    if min(h, w) < 80:
        return img, None

    curve = y_offset_curve
    if curve is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        if float(np.std(gray)) < 5.0:
            return img, None
        # Bắt nét chữ tối trên nền sáng
        bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        # Nối các ký tự thành dải ngang
        kw = max(11, w // 25)
        horiz = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3)))
        contours, _ = cv2.findContours(horiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Thu thập các đường cong tương đối của những dòng chữ dài (> 45% chiều rộng ảnh)
        sample_xs: List[float] = []
        sample_dys: List[float] = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if rw < int(0.45 * w) or rh > int(0.18 * h) or rh < 4:
                continue
            mask = np.zeros((rh, rw), dtype=np.uint8)
            shifted = cnt - np.array([[[rx, ry]]])
            cv2.drawContours(mask, [shifted], -1, 255, thickness=-1)
            cols = np.linspace(0, rw - 1, num=12, dtype=int)
            col_ys: List[float] = []
            col_xs: List[float] = []
            for cx in cols:
                ys = np.where(mask[:, cx] > 0)[0]
                if len(ys) > 0:
                    col_xs.append(float(rx + cx))
                    col_ys.append(float(ry + np.mean(ys)))
            if len(col_xs) >= 6:
                mean_y = float(np.mean(col_ys))
                for cx_v, cy_v in zip(col_xs, col_ys):
                    sample_xs.append(cx_v)
                    sample_dys.append(cy_v - mean_y)

        if len(sample_xs) < 18:
            return img, None

        # Khớp đa thức bậc 2 theo tọa độ chuẩn hóa u in [-1, 1]
        xs_arr = np.asarray(sample_xs, dtype=np.float64)
        dys_arr = np.asarray(sample_dys, dtype=np.float64)
        u = (xs_arr / float(max(1, w - 1))) * 2.0 - 1.0
        coeffs = np.polyfit(u, dys_arr, deg=2)
        u_grid = np.linspace(-1.0, 1.0, w, dtype=np.float64)
        est_curve = np.polyval(coeffs, u_grid)
        est_curve = est_curve - float(np.mean(est_curve))

        amp = float(np.max(est_curve) - np.min(est_curve))
        if amp < 3.0 or amp > 0.08 * float(h):
            return img, None
        curve = est_curve

    curve_arr = np.asarray(curve, dtype=np.float32).reshape(-1)
    if len(curve_arr) != w:
        curve_arr = cv2.resize(curve_arr.reshape(1, -1), (w, 1), interpolation=cv2.INTER_LINEAR).reshape(-1)

    grid_x = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    grid_y = np.tile(np.arange(h, dtype=np.float32).reshape(-1, 1), (1, w)) + curve_arr.reshape(1, -1)

    dewarped = cv2.remap(
        img,
        grid_x,
        grid_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return dewarped, curve_arr.astype(np.float64)


def remove_shadow_and_glare(
    img: np.ndarray,
    clahe_clip_limit: float = 1.5,
    glare_percentile: float = 99.0,
) -> np.ndarray:
    """Khử bóng đổ & làm rõ chữ mờ trên kênh sáng L của LAB (giữ nguyên ảnh màu/xám, cấm nhị phân hóa Otsu).

    Chuỗi chuẩn Tầng 1:
    1. Chia nền khử bóng: bg = GaussianBlur(L, (51, 51), 0) -> L_flat = divide(L, bg, scale=255)
    2. CLAHE nhẹ: clipLimit=1.5, tileGridSize=(8, 8)
    3. Unsharp Mask nhẹ: 1.25 * L_clahe - 0.25 * GaussianBlur(L_clahe, (0, 0), 1.5)
    """
    if not CV2_AVAILABLE or img is None or img.size == 0:
        return img

    is_color = len(img.shape) == 3
    if is_color:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        gray = l_chan
    else:
        gray = img

    h, w = gray.shape[:2]
    if min(h, w) < 32 or float(np.std(gray)) < 1.5:
        return img

    # 1. Chia nền khử bóng đổ (GaussianBlur 51x51)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    bg = np.clip(bg, 1, 255)
    l_flat = cv2.divide(gray, bg, scale=255)

    # 2. CLAHE nhẹ (clipLimit=1.5, tileGridSize=(8, 8))
    clahe = cv2.createCLAHE(clipLimit=float(min(clahe_clip_limit, 1.8)), tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_flat)

    # 3. Unsharp Mask nhẹ (alpha=1.25, cấm > 1.3 để tránh viền nhiễu quanh số tiền)
    l_blur = cv2.GaussianBlur(l_clahe, (0, 0), 1.5)
    l_sharp = cv2.addWeighted(l_clahe, 1.25, l_blur, -0.25, 0)

    if is_color:
        return cv2.cvtColor(cv2.merge((l_sharp, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return l_sharp


def auto_orient_upright(img: np.ndarray) -> Tuple[np.ndarray, int]:
    """Tự động dựng thẳng ảnh hóa đơn nằm ngang/ngược (0° / 90° / 180° / 270°) không phụ thuộc duy nhất vào EXIF.

    - Ưu tiên kiểm tra Tesseract OSD (--psm 0) nếu khả dụng và độ tin cậy đủ cao.
    - Fallback bằng phân tích phương sai hình chiếu ngang/dọc & tỷ lệ khung hình khi `width > height`.
    Returns:
        `(rotated_img, cw_degrees)` với `cw_degrees` thuộc `{0, 90, 180, 270}`.
    """
    if not CV2_AVAILABLE or img is None or img.size == 0:
        return img, 0

    h, w = img.shape[:2]
    cw_deg = 0

    # 1. Thử Tesseract OSD (--psm 0) trên ảnh thu gọn để phát hiện cả 90°/180°/270°
    if w > h * 1.15 or min(h, w) >= 240:
        try:
            import re as _re
            import pytesseract
            from receipt_extraction.ocr.tesseract_ocr import resolve_tesseract_cmd

            tess_path = resolve_tesseract_cmd()
            if tess_path:
                pytesseract.pytesseract.tesseract_cmd = str(tess_path)
            scale = min(1.0, 900.0 / float(max(h, w)))
            probe = cv2.resize(img, (max(64, int(w * scale)), max(64, int(h * scale)))) if scale < 1.0 else img
            osd = pytesseract.image_to_osd(probe, config="--psm 0")
            m_rot = _re.search(r"Rotate:\s*(\d+)", osd)
            m_conf = _re.search(r"Orientation confidence:\s*([\d\.]+)", osd)
            if m_rot and m_conf and float(m_conf.group(1)) >= 2.0:
                deg = int(m_rot.group(1)) % 360
                if deg in (90, 180, 270):
                    cw_deg = deg
        except Exception:
            cw_deg = 0

    # 2. Nếu OSD không kết luận được mà ảnh nằm ngang (width > height) hoặc dòng chữ chạy dọc -> dùng projection variance
    if cw_deg == 0 and w > h:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        edges = cv2.Sobel(gray, cv2.CV_32F, 1, 1, ksize=3)
        abs_e = np.abs(edges)
        row_var = float(np.var(np.mean(abs_e, axis=1)))
        col_var = float(np.var(np.mean(abs_e, axis=0)))
        if col_var > row_var * 1.15 or w > int(h * 1.2):
            cw_deg = 90

    if cw_deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 90
    if cw_deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180), 180
    if cw_deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), 270
    return img, 0


def prepare_global_vlm_image_bytes(img: np.ndarray, quality: int = 88) -> bytes:
    """Tạo Bản 2 gửi Global VLM: max_side=1024 (hóa đơn dài h/w > 2.2 cho max_side=1280, w <= 640), JPEG quality=88."""
    if not CV2_AVAILABLE or img is None or img.size == 0:
        return b""
    h, w = img.shape[:2]
    aspect = float(h) / float(max(1, w))
    if aspect > 2.2:
        max_side = 1280
        scale = min(1.0, float(max_side) / float(max(h, w)), 640.0 / float(max(1, w)))
    else:
        max_side = 1024
        scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = img
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


class WildReceiptEnhancer:
    """Pipeline tiền xử lý ảnh hóa đơn thực địa (In-the-Wild) kèm CoordinateMapper chuẩn."""

    def __init__(self, options: Optional[WildPreprocessOptions] = None):
        self.options = options or WildPreprocessOptions()

    def enhance(self, image_input: Union[str, Path, bytes, np.ndarray]) -> WildEnhanceResult:
        """Thực thi tiền xử lý thực địa và trả về ảnh đã xử lý + ảnh gốc + CoordinateMapper."""
        if isinstance(image_input, np.ndarray):
            orig_img = image_input.copy()
        else:
            decoded = _decode_image_with_exif(image_input)
            if decoded is None:
                raise ValueError("Không thể giải mã ảnh đầu vào trong WildReceiptEnhancer.")
            orig_img = decoded

        orig_h, orig_w = orig_img.shape[:2]
        mapper = CoordinateMapper(orig_width=orig_w, orig_height=orig_h)
        applied: List[str] = []
        meta: Dict[str, Any] = {
            "original_size": (orig_w, orig_h),
            "wild_enabled": self.options.enable_wild_preprocessing,
        }

        if not self.options.enable_wild_preprocessing or not CV2_AVAILABLE:
            meta["final_size"] = (orig_w, orig_h)
            return WildEnhanceResult(
                image=orig_img.copy(),
                original_image=orig_img,
                mapper=mapper,
                applied_transforms=applied,
                metadata=meta,
            )

        img = orig_img.copy()

        # 1. Tự động dựng thẳng ảnh nằm ngang/ngược (0° / 90° / 180° / 270°)
        if self.options.enable_orientation:
            img, rot_deg = auto_orient_upright(img)
            if rot_deg in (90, 180, 270):
                steps_90 = rot_deg // 90
                rw_cur, rh_cur = orig_w, orig_h
                for _ in range(steps_90):
                    mapper.add_rotate_90_cw(rw_cur, rh_cur)
                    rw_cur, rh_cur = rh_cur, rw_cur
                applied.append(f"orientation_{rot_deg}cw")
                meta["orientation_rotated_deg"] = rot_deg

        # 2. Chỉnh phối cảnh 4 điểm (Homography) hoặc cắt sát nền thừa an toàn cho hóa đơn dài/thẳng
        if self.options.enable_perspective:
            cur_h, cur_w = img.shape[:2]
            warped, H = apply_perspective_correction(img)
            if H is not None:
                nh, nw = warped.shape[:2]
                mapper.add_perspective(H, src_size=(cur_w, cur_h), dst_size=(nw, nh))
                img = warped
                applied.append(f"perspective_{nw}x{nh}")
                meta["perspective_applied"] = True
            else:
                cropped, M_crop = smart_margin_crop(img)
                if M_crop is not None:
                    nh, nw = cropped.shape[:2]
                    mapper.add_affine(M_crop, src_size=(cur_w, cur_h), dst_size=(nw, nh))
                    img = cropped
                    applied.append(f"smart_crop_{nw}x{nh}")
                    meta["smart_crop_applied"] = True

        # 3. Làm phẳng trang cong (Basic Polynomial Dewarping)
        if self.options.enable_dewarp:
            cur_h, cur_w = img.shape[:2]
            dewarped, curve = estimate_and_dewarp_vertical(img)
            if curve is not None:
                mapper.add_dewarp_y(curve, width=cur_w, height=cur_h)
                img = dewarped
                applied.append("dewarp_vertical")
                meta["dewarp_amplitude_px"] = round(float(np.max(curve) - np.min(curve)), 2)

        # 4. Khử bóng đổ & lóa sáng cục bộ (không làm thay đổi hệ tọa độ)
        if self.options.enable_shadow_glare_removal:
            img = remove_shadow_and_glare(
                img,
                clahe_clip_limit=self.options.clahe_clip_limit,
                glare_percentile=self.options.glare_percentile,
            )
            applied.append("shadow_glare_removal")

        fh, fw = img.shape[:2]
        meta["final_size"] = (fw, fh)
        return WildEnhanceResult(
            image=img,
            original_image=orig_img,
            mapper=mapper,
            applied_transforms=applied,
            metadata=meta,
        )

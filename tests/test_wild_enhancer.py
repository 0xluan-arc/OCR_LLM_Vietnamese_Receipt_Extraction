"""Unit tests cho Bước 3.1: WildReceiptEnhancer & CoordinateMapper (round-trip Homography + Dewarp + Clamping)."""

import cv2
import numpy as np
import pytest

from receipt_extraction.preprocess.wild_enhancer import (
    CoordinateMapper,
    WildPreprocessOptions,
    WildReceiptEnhancer,
    apply_perspective_correction,
    estimate_and_dewarp_vertical,
)


def _create_synthetic_receipt(width: int = 500, height: int = 700) -> np.ndarray:
    """Tạo ảnh hóa đơn trắng có dòng chữ rõ ràng và 1 khung mốc màu đỏ ở vị trí biết trước."""
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    lines = [
        ("SIEU THI WINMART", (60, 80)),
        ("123 NGUYEN THI MINH KHAI", (40, 140)),
        ("Ca phe sua da      2 x 25.000   50.000", (40, 260)),
        ("Banh mi pate       1 x 20.000   20.000", (40, 320)),
        ("Nuoc suoi Lavie    2 x 10.000   20.000", (40, 380)),
        ("TONG CONG:                      90.000", (40, 500)),
    ]
    for text, org in lines:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def test_coordinate_mapper_clamps_out_of_bounds():
    mapper = CoordinateMapper(orig_width=400, orig_height=600)
    # Tọa độ âm và vượt biên phải được clamp nghiêm ngặt vào [0, 400] x [0, 600]
    ox0, oy0, ox1, oy1 = mapper.map_bbox_to_original((-50, -30, 550, 800), padding_ratio=0.15)
    assert ox0 == 0
    assert oy0 == 0
    assert ox1 == 400
    assert oy1 == 600
    assert ox0 < ox1 and oy0 < oy1


def test_coordinate_mapper_homography_round_trip():
    """Kiểm chứng ánh xạ ngược Homography đạt độ chính xác sub-pixel (< 1.5px)."""
    orig_w, orig_h = 800, 1000
    # Giả lập tứ giác hóa đơn bị chụp nghiêng/xiên phối cảnh trên nền bàn tối
    src_quad = np.array(
        [[140, 110], [660, 150], [720, 890], [90, 850]],
        dtype=np.float32,
    )
    receipt_canvas = np.full((orig_h, orig_w, 3), 30, dtype=np.uint8)
    cv2.fillConvexPoly(receipt_canvas, src_quad.astype(np.int32), (245, 245, 245))

    warped, H = apply_perspective_correction(receipt_canvas, quad=src_quad)
    assert H is not None
    wh, ww = warped.shape[:2]

    mapper = CoordinateMapper(orig_width=orig_w, orig_height=orig_h)
    mapper.add_perspective(H, src_size=(orig_w, orig_h), dst_size=(ww, wh))

    # Chọn điểm nằm bên trong hóa đơn gốc -> ánh xạ xuôi sang warped -> ánh xạ ngược về gốc
    test_points = [(250.0, 300.0), (500.0, 450.0), (420.0, 720.0), (310.0, 210.0)]
    for orig_x, orig_y in test_points:
        proc_x, proc_y = mapper.map_point_to_processed(orig_x, orig_y)
        rec_x, rec_y = mapper.map_point_to_original(proc_x, proc_y)
        assert abs(rec_x - orig_x) < 1.0
        assert abs(rec_y - orig_y) < 1.0


def test_coordinate_mapper_dewarp_and_combined_round_trip():
    """Kiểm chứng ánh xạ ngược kết hợp cả Rotation 90° + Homography + Dewarping."""
    orig_w, orig_h = 900, 600
    mapper = CoordinateMapper(orig_width=orig_w, orig_height=orig_h)
    # 1. Xoay 90° CW -> (600, 900)
    mapper.add_rotate_90_cw(orig_w, orig_h)
    # 2. Homography (600, 900) -> (500, 750)
    src_q = np.array([[50, 60], [550, 90], [570, 840], [30, 810]], dtype=np.float32)
    dst_q = np.array([[0, 0], [499, 0], [499, 749], [0, 749]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_q, dst_q)
    mapper.add_perspective(H, src_size=(600, 900), dst_size=(500, 750))
    # 3. Dewarp parabol biên độ 16px theo chiều ngang
    u = np.linspace(-1.0, 1.0, 500)
    curve = 16.0 * (u ** 2 - np.mean(u ** 2))
    mapper.add_dewarp_y(curve, width=500, height=750)

    # Kiểm chứng round-trip trên nhiều điểm giữa hóa đơn
    for ox, oy in [(450.0, 300.0), (300.0, 250.0), (620.0, 380.0)]:
        px, py = mapper.map_point_to_processed(ox, oy)
        rx, ry = mapper.map_point_to_original(px, py)
        assert abs(rx - ox) < 1.5
        assert abs(ry - oy) < 1.5


def test_agentic_zoom_crop_hits_target_on_tilted_curved_receipt():
    """Kiểm chứng Agentic Zoom cắt ĐÚNG vùng số tiền '90.000' từ ảnh gốc bị chụp nghiêng + cong."""
    flat_receipt = _create_synthetic_receipt(width=500, height=700)
    # Đánh dấu màu xanh dương đặc trưng quanh dòng 'TONG CONG: 90.000' tại y in [470..520], x in [30..460]
    cv2.rectangle(flat_receipt, (330, 475), (455, 515), (255, 0, 0), thickness=3)

    # Bước A: Tạo biến dạng cong parabol (curved paper)
    h, w = flat_receipt.shape[:2]
    u = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    true_curve = 18.0 * (u ** 2 - float(np.mean(u ** 2)))  # cong 18px
    # Làm cong ảnh phẳng -> ảnh cong: curved[y, x] = flat[y - true_curve[x], x]
    gx = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    gy = np.tile(np.arange(h, dtype=np.float32).reshape(-1, 1), (1, w)) - true_curve.reshape(1, -1)
    curved = cv2.remap(flat_receipt, gx, gy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Bước B: Đặt ảnh cong vào khung nền bàn tối với góc nghiêng phối cảnh (tilted)
    canvas_w, canvas_h = 800, 960
    canvas = np.full((canvas_h, canvas_w, 3), 25, dtype=np.uint8)
    src_rect = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    tilted_quad = np.array([[155, 110], [655, 145], [705, 845], [105, 815]], dtype=np.float32)
    H_tilt = cv2.getPerspectiveTransform(src_rect, tilted_quad)
    warped_into_canvas = cv2.warpPerspective(curved, H_tilt, (canvas_w, canvas_h))
    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, tilted_quad.astype(np.int32), 255)
    canvas[mask > 0] = warped_into_canvas[mask > 0]

    # Chạy perspective correction + dewarp với mapper
    rectified, H_rect = apply_perspective_correction(canvas)
    assert H_rect is not None
    rh, rw = rectified.shape[:2]

    dewarped, applied_curve = estimate_and_dewarp_vertical(rectified, y_offset_curve=true_curve)
    assert applied_curve is not None

    mapper = CoordinateMapper(orig_width=canvas_w, orig_height=canvas_h)
    mapper.add_perspective(H_rect, src_size=(canvas_w, canvas_h), dst_size=(rw, rh))
    mapper.add_dewarp_y(applied_curve, width=rw, height=rh)

    # Giả sử OCR phát hiện dòng '90.000' ở vùng màu xanh trên ảnh dewarped
    blue_mask = (dewarped[:, :, 0] > 180) & (dewarped[:, :, 2] < 80)
    ys, xs = np.where(blue_mask)
    assert len(xs) > 30, "Vùng đánh dấu số tiền phải còn nguyên sau perspective + dewarp"
    proc_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    # Crop ngược từ ảnh GỐC (canvas bị nghiêng & cong) bằng CoordinateMapper
    crop_orig, orig_bbox = mapper.crop_from_original(canvas, proc_bbox, padding_ratio=0.12, upscale_factor=2.0)
    assert crop_orig.size > 0
    assert 0 <= orig_bbox[0] < orig_bbox[2] <= canvas_w
    assert 0 <= orig_bbox[1] < orig_bbox[3] <= canvas_h

    # Xác nhận vùng crop từ ảnh gốc CHỨA đúng pixel màu xanh của khung số tiền '90.000'
    crop_blue = (crop_orig[:, :, 0] > 170) & (crop_orig[:, :, 2] < 90)
    assert int(np.count_nonzero(crop_blue)) > 50, "Agentic Zoom phải cắt trúng vùng số tiền trên ảnh gốc!"


def test_wild_enhancer_toggle_off_is_identity():
    """Khi enable_wild_preprocessing=False, ảnh & tọa độ phải giữ nguyên 100% (tương thích ngược)."""
    img = _create_synthetic_receipt(400, 600)
    enhancer = WildReceiptEnhancer(WildPreprocessOptions(enable_wild_preprocessing=False))
    res = enhancer.enhance(img)
    assert res.applied_transforms == []
    assert res.image.shape == img.shape
    assert res.mapper.map_bbox_to_original((50, 100, 200, 150)) == (50, 100, 200, 150)


def test_wild_enhancer_shadow_glare_preserves_text():
    """Khử bóng đổ & lóa sáng phải làm đều độ sáng nhưng không tẩy trắng mất chữ."""
    img = _create_synthetic_receipt(420, 620)
    # Tạo bóng đổ mạnh bên phải ảnh
    gradient = np.linspace(1.0, 0.35, 420, dtype=np.float32).reshape(1, -1, 1)
    shadowed = np.clip(img.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    enhancer = WildReceiptEnhancer(
        WildPreprocessOptions(
            enable_wild_preprocessing=True,
            enable_orientation=False,
            enable_perspective=False,
            enable_dewarp=False,
            enable_shadow_glare_removal=True,
        )
    )
    res = enhancer.enhance(shadowed)
    assert "shadow_glare_removal" in res.applied_transforms
    # Độ lệch độ sáng trung bình giữa nửa trái và nửa phải phải giảm rõ rệt
    left_before = float(np.mean(shadowed[:, :180]))
    right_before = float(np.mean(shadowed[:, 240:]))
    left_after = float(np.mean(res.image[:, :180]))
    right_after = float(np.mean(res.image[:, 240:]))
    assert abs(left_after - right_after) < abs(left_before - right_before) * 0.45
    # Nét chữ tối vẫn phải được bảo toàn (không bị tẩy trắng toàn bộ)
    assert int(np.count_nonzero(cv2.cvtColor(res.image, cv2.COLOR_BGR2GRAY) < 120)) > 500


def test_detect_receipt_quad_rejects_straight_or_corner_clipped_receipt():
    """Hóa đơn đã gần thẳng hoặc có góc dưới-phải bị bóng/vát KHÔNG được warp làm cắt mất dòng Tổng tiền."""
    from receipt_extraction.preprocess.wild_enhancer import detect_receipt_quad

    # 1. Hóa đơn chụp gần thẳng trên nền gỗ tối -> không cần warp
    canvas = np.full((1000, 760, 3), 45, dtype=np.uint8)
    cv2.rectangle(canvas, (70, 60), (690, 940), (245, 245, 245), thickness=-1)
    assert detect_receipt_quad(canvas) is None

    # 2. Hóa đơn bị bóng đổ che vát chéo góc dưới-phải (tạo đa giác 5 cạnh/méo) -> phải từ chối warp để bảo toàn góc
    shadow_clipped = canvas.copy()
    cv2.fillConvexPoly(
        shadow_clipped,
        np.array([[450, 940], [690, 940], [690, 620]], dtype=np.int32),
        (45, 45, 45),
    )
    assert detect_receipt_quad(shadow_clipped) is None

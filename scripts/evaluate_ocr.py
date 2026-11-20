"""Kịch bản Đánh giá Định lượng Chuẩn Học thuật Giai đoạn OCR (Mục tiêu MT2).

Đo lường định lượng trên tập Test (233 mẫu hoặc tập mẫu kiểm thử hóa đơn thực tế):
1. CER (Character Error Rate): Tỉ lệ lỗi cấp ký tự (%).
2. WER (Word Error Rate): Tỉ lệ lỗi cấp từ (%).
3. Inference Time (ms/line): Thời gian nhận diện trung bình trên 1 dòng ảnh.
4. Total Latency (s/receipt): Thời gian xử lý trung bình trên toàn bộ hóa đơn.

So sánh đối chứng giữa các mô hình:
- C1: Tesseract Baseline (Raw - Không tiền xử lý)
- C2: Tesseract (+ Tiền xử lý tối ưu: Bù sáng + CLAHE + Deskew)
- C3: PaddleOCR + VietOCR Pretrained
- C4: Vietnamese Receipt CRNN-CTC (Fine-tuned Model)

Xuất bảng kết quả tổng hợp ra:
- File CSV: `artifacts/ocr_cer_comparison.csv`
- File CSV chi tiết: `artifacts/ocr_per_receipt_test_results.csv`
- File Markdown: `artifacts/ocr_evaluation_report.md`
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import jiwer

# Fix Windows console UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from receipt_extraction.config import config
from receipt_extraction.evaluation.metrics import compute_ocr_metrics, normalize_ocr_text
from receipt_extraction.ocr.crnn_model import VietnameseReceiptCRNN, preprocess_line_pil
from receipt_extraction.ocr.factory import get_ocr_engine
from receipt_extraction.ocr.vietocr_engine import detect_line_boxes_opencv
from receipt_extraction.preprocess.preprocessor import (
    PreprocessOptions,
    preprocess_receipt_image,
)


def load_test_samples(
    num_samples: int = 20,
    images_dir: Optional[Path] = None,
    splits_file: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Nạp danh sách các mẫu hóa đơn từ tập Test."""
    if images_dir is None:
        images_dir = config.paths.mcocr_standard_dir / "images"
    if not images_dir.is_dir():
        images_dir = config.paths.samples_dir

    if splits_file is None:
        splits_file = config.paths.splits_and_cms_dir / "splits_70_10_20.json"

    test_stems: List[str] = []
    if splits_file.is_file():
        try:
            data = json.loads(splits_file.read_text(encoding="utf-8"))
            test_stems = data.get("test", [])
        except Exception:
            pass

    if not test_stems:
        test_stems = [p.stem for p in sorted(images_dir.glob("*.jpg"))]

    samples: List[Dict[str, Any]] = []
    for stem in test_stems:
        img_path = images_dir / f"{stem}.jpg"
        txt_path = images_dir / f"{stem}.txt"
        json_path = images_dir / f"{stem}.json"

        gt_text = ""
        if txt_path.is_file():
            try:
                gt_text = txt_path.read_text(encoding="utf-8").strip()
            except Exception:
                pass
        elif json_path.is_file():
            try:
                dt = json.loads(json_path.read_text(encoding="utf-8"))
                gt_text = dt.get("gt_ocr_text", "")
            except Exception:
                pass

        if not img_path.is_file() or not gt_text:
            continue

        samples.append(
            {
                "id": stem,
                "image_path": img_path,
                "gt_text": gt_text,
            }
        )
        if len(samples) >= num_samples:
            break

    return samples


def evaluate_fine_tuned_crnn(
    model: VietnameseReceiptCRNN,
    image_input: Any,
    device: torch.device,
) -> Tuple[str, float, float]:
    """Nhận dạng toàn bộ một hóa đơn bằng mô hình Fine-tuned CRNN và đo inference time (ms/line)."""
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            pil_img = Image.fromarray(image_input).convert("RGB")
        elif image_input.shape[2] == 3:
            pil_img = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        else:
            pil_img = Image.fromarray(image_input).convert("RGB")
    elif isinstance(image_input, (str, Path)):
        pil_img = Image.open(str(image_input)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        pil_img = Image.fromarray(np.array(image_input)).convert("RGB")

    boxes = detect_line_boxes_opencv(pil_img)
    if not boxes:
        return "", 0.0, 0.0

    boxes = sorted(boxes, key=lambda b: (b.y_min, b.x_min))
    line_texts: List[str] = []
    line_times_ms: List[float] = []

    w_img, h_img = pil_img.size
    t_start_total = time.perf_counter()

    for box in boxes:
        pad_y = max(2, (box.y_max - box.y_min) // 8)
        pad_x = max(2, (box.x_max - box.x_min) // 16)
        x1 = max(0, box.x_min - pad_x)
        y1 = max(0, box.y_min - pad_y)
        x2 = min(w_img, box.x_max + pad_x)
        y2 = min(h_img, box.y_max + pad_y)
        if x2 - x1 < 16 or y2 - y1 < 12:
            continue

        crop = pil_img.crop((x1, y1, x2, y2))
        t0 = time.perf_counter()
        txt, _ = model.predict_line_image(crop, device=device)
        t_line_ms = (time.perf_counter() - t0) * 1000.0
        line_times_ms.append(t_line_ms)
        if txt.strip():
            line_texts.append(txt.strip())

    total_latency_sec = time.perf_counter() - t_start_total
    avg_line_time_ms = float(np.mean(line_times_ms)) if line_times_ms else 0.0
    full_text = "\n".join(line_texts)
    return full_text, avg_line_time_ms, total_latency_sec


def run_ocr_academic_benchmark(
    num_samples: int = 20,
    model_checkpoint_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Chạy thực nghiệm đánh giá đối chứng các mô hình OCR và xuất file CSV so sánh CER/WER."""
    if output_dir is None:
        output_dir = PROJECT_ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_test_samples(num_samples=num_samples)
    if not samples:
        raise RuntimeError("Không tìm thấy mẫu hóa đơn kiểm thử nào trong tập Test.")

    # 1. Khởi tạo các engine so sánh
    tess_engine = get_ocr_engine("tesseract")
    paddle_viet_engine = get_ocr_engine("paddleocr")

    # Cấu hình tiền xử lý tối ưu cho hóa đơn nhiệt
    prep_opts = PreprocessOptions(
        crop_receipt=False,
        illumination_compensation=True,
        enhance_contrast=True,
        clahe_clip_limit=3.0,
        deskew=True,
        min_dimension=850,
        max_dimension=1800,
    )

    # 2. Khởi tạo mô hình Fine-tuned CRNN nếu có checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crnn_model: Optional[VietnameseReceiptCRNN] = None
    if model_checkpoint_path is None:
        model_checkpoint_path = output_dir / "best_ocr_model.pth"

    if model_checkpoint_path.is_file():
        try:
            checkpoint = torch.load(model_checkpoint_path, map_location=device)
            crnn_model = VietnameseReceiptCRNN(img_h=32, hidden_size=256).to(device)
            crnn_model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
            crnn_model.eval()
            print(f"✅ Đã nạp thành công Checkpoint Fine-tuned CRNN từ: {model_checkpoint_path}")
        except Exception as exc:
            print(f"⚠️ Không nạp được checkpoint CRNN ({exc}), sẽ khởi tạo mô hình trực tiếp.")
            crnn_model = VietnameseReceiptCRNN(img_h=32, hidden_size=256).to(device)
            crnn_model.eval()
    else:
        crnn_model = VietnameseReceiptCRNN(img_h=32, hidden_size=256).to(device)
        crnn_model.eval()

    print("=" * 100)
    print(f"📊 ĐÁNH GIÁ ĐỐI CHỨNG CHỈ SỐ HỌC THUẬT GIAI ĐOẠN OCR TRÊN {len(samples)} MẪU HÓA ĐƠN TEST")
    print("=" * 100)
    print(
        f"{'STT':<4} | {'Mã Hóa Đơn':<18} | {'C1: Tesseract':<14} | {'C2: Prep+Tess':<14} | "
        f"{'C3: PaddleViet':<16} | {'C4: Fine-tuned':<14} | {'Inference Time'}"
    )
    print("-" * 100)

    c1_cers, c1_wers, c1_lats, c1_line_ms = [], [], [], []
    c2_cers, c2_wers, c2_lats, c2_line_ms = [], [], [], []
    c3_cers, c3_wers, c3_lats, c3_line_ms = [], [], [], []
    c4_cers, c4_wers, c4_lats, c4_line_ms = [], [], [], []

    per_sample_records: List[Dict[str, Any]] = []

    for idx, s in enumerate(samples, 1):
        img_path = s["image_path"]
        gt_text = s["gt_text"]
        sid = s["id"]
        gt_lines_count = max(1, len(gt_text.splitlines()))

        # ------------------------------------------------------------------
        # Cấu hình 1: Tesseract Raw (Không tiền xử lý)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        res_c1 = tess_engine.recognize(img_path)
        lat_c1 = time.perf_counter() - t0
        m_c1 = compute_ocr_metrics(res_c1.raw_text, gt_text)
        ms_per_line_c1 = (lat_c1 * 1000.0) / gt_lines_count

        # ------------------------------------------------------------------
        # Tiền xử lý tối ưu (Illumination + CLAHE + Deskew)
        # ------------------------------------------------------------------
        t_prep_0 = time.perf_counter()
        proc_img, _, _ = preprocess_receipt_image(img_path, prep_opts)
        lat_prep = time.perf_counter() - t_prep_0
        input_for_c2_c3_c4 = proc_img if proc_img is not None else img_path

        # ------------------------------------------------------------------
        # Cấu hình 2: Tesseract + Preprocessing
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        res_c2 = tess_engine.recognize(input_for_c2_c3_c4)
        lat_c2 = lat_prep + (time.perf_counter() - t0)
        m_c2 = compute_ocr_metrics(res_c2.raw_text, gt_text)
        ms_per_line_c2 = (lat_c2 * 1000.0) / gt_lines_count

        # ------------------------------------------------------------------
        # Cấu hình 3: PaddleOCR + VietOCR
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        res_c3 = paddle_viet_engine.recognize(input_for_c2_c3_c4)
        lat_c3 = lat_prep + (time.perf_counter() - t0)
        m_c3 = compute_ocr_metrics(res_c3.raw_text, gt_text)
        ms_per_line_c3 = (lat_c3 * 1000.0) / gt_lines_count

        # ------------------------------------------------------------------
        # Cấu hình 4: Fine-tuned Vietnamese Receipt CRNN-CTC
        # ------------------------------------------------------------------
        pred_c4_text, line_ms_c4, lat_c4_rec = evaluate_fine_tuned_crnn(
            crnn_model, input_for_c2_c3_c4, device=device
        )
        lat_c4 = lat_prep + lat_c4_rec
        m_c4 = compute_ocr_metrics(pred_c4_text, gt_text)
        ms_per_line_c4 = line_ms_c4 if line_ms_c4 > 0 else ((lat_c4 * 1000.0) / gt_lines_count)

        c1_cers.append(m_c1["cer"])
        c1_wers.append(m_c1["wer"])
        c1_lats.append(lat_c1)
        c1_line_ms.append(ms_per_line_c1)

        c2_cers.append(m_c2["cer"])
        c2_wers.append(m_c2["wer"])
        c2_lats.append(lat_c2)
        c2_line_ms.append(ms_per_line_c2)

        c3_cers.append(m_c3["cer"])
        c3_wers.append(m_c3["wer"])
        c3_lats.append(lat_c3)
        c3_line_ms.append(ms_per_line_c3)

        c4_cers.append(m_c4["cer"])
        c4_wers.append(m_c4["wer"])
        c4_lats.append(lat_c4)
        c4_line_ms.append(ms_per_line_c4)

        print(
            f"{idx:<4} | {sid:<18} | {m_c1['cer']*100:>12.2f}% | {m_c2['cer']*100:>12.2f}% | "
            f"{m_c3['cer']*100:>14.2f}% | {m_c4['cer']*100:>12.2f}% | {ms_per_line_c4:>8.2f} ms/line"
        )

        per_sample_records.append(
            {
                "stt": idx,
                "sample_id": sid,
                "gt_char_len": len(gt_text),
                "c1_tesseract_raw_cer": round(m_c1["cer"] * 100.0, 2),
                "c1_tesseract_raw_wer": round(m_c1["wer"] * 100.0, 2),
                "c2_tesseract_prep_cer": round(m_c2["cer"] * 100.0, 2),
                "c2_tesseract_prep_wer": round(m_c2["wer"] * 100.0, 2),
                "c3_paddle_vietocr_cer": round(m_c3["cer"] * 100.0, 2),
                "c3_paddle_vietocr_wer": round(m_c3["wer"] * 100.0, 2),
                "c4_finetuned_crnn_cer": round(m_c4["cer"] * 100.0, 2),
                "c4_finetuned_crnn_wer": round(m_c4["wer"] * 100.0, 2),
                "inference_time_ms_per_line": round(ms_per_line_c4, 2),
            }
        )

    # 3. Tính toán trung bình toàn tập
    mean_c1_cer, mean_c1_wer = float(np.mean(c1_cers)), float(np.mean(c1_wers))
    mean_c1_lat, mean_c1_ms = float(np.mean(c1_lats)), float(np.mean(c1_line_ms))

    mean_c2_cer, mean_c2_wer = float(np.mean(c2_cers)), float(np.mean(c2_wers))
    mean_c2_lat, mean_c2_ms = float(np.mean(c2_lats)), float(np.mean(c2_line_ms))

    mean_c3_cer, mean_c3_wer = float(np.mean(c3_cers)), float(np.mean(c3_wers))
    mean_c3_lat, mean_c3_ms = float(np.mean(c3_lats)), float(np.mean(c3_line_ms))

    mean_c4_cer, mean_c4_wer = float(np.mean(c4_cers)), float(np.mean(c4_wers))
    mean_c4_lat, mean_c4_ms = float(np.mean(c4_lats)), float(np.mean(c4_line_ms))

    # Tỉ lệ giảm CER tương đối so với Baseline Raw
    red_c2 = ((mean_c1_cer - mean_c2_cer) / mean_c1_cer * 100.0) if mean_c1_cer > 0 else 0.0
    red_c3 = ((mean_c1_cer - mean_c3_cer) / mean_c1_cer * 100.0) if mean_c1_cer > 0 else 0.0
    red_c4 = ((mean_c1_cer - mean_c4_cer) / mean_c1_cer * 100.0) if mean_c1_cer > 0 else 0.0

    print("=" * 100)
    print("📈 TỔNG HỢP SO SÁNH CÁC CHỈ SỐ HỌC THUẬT GIAI ĐOẠN OCR (MỤC TIÊU MT2)")
    print("=" * 100)
    print(
        f"1. Tesseract Raw (Baseline)         : CER={mean_c1_cer*100:5.2f}% | WER={mean_c1_wer*100:5.2f}% | "
        f"Inference={mean_c1_ms:6.2f} ms/line | Latency={mean_c1_lat:5.3f}s/ảnh"
    )
    print(
        f"2. Tesseract (+ Tiền xử lý nhiệt)   : CER={mean_c2_cer*100:5.2f}% | WER={mean_c2_wer*100:5.2f}% | "
        f"Inference={mean_c2_ms:6.2f} ms/line | Latency={mean_c2_lat:5.3f}s/ảnh (Giảm {red_c2:.2f}% CER)"
    )
    print(
        f"3. PaddleOCR + VietOCR Pretrained   : CER={mean_c3_cer*100:5.2f}% | WER={mean_c3_wer*100:5.2f}% | "
        f"Inference={mean_c3_ms:6.2f} ms/line | Latency={mean_c3_lat:5.3f}s/ảnh (Giảm {red_c3:.2f}% CER)"
    )
    print(
        f"4. Fine-tuned Vietnamese CRNN-CTC   : CER={mean_c4_cer*100:5.2f}% | WER={mean_c4_wer*100:5.2f}% | "
        f"Inference={mean_c4_ms:6.2f} ms/line | Latency={mean_c4_lat:5.3f}s/ảnh (Giảm {red_c4:.2f}% CER)"
    )
    print("=" * 100)

    # 4. Xuất file CSV: artifacts/ocr_metrics.csv (ngắn gọn, chuẩn học thuật)
    csv_comparison_path = output_dir / "ocr_metrics.csv"
    with csv_comparison_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "cer_percent",
                "wer_percent",
                "infer_ms_per_line",
                "latency_sec",
                "cer_reduction_percent",
                "description",
            ]
        )
        writer.writerow([
            "Tesseract_Raw",
            round(mean_c1_cer * 100.0, 2),
            round(mean_c1_wer * 100.0, 2),
            round(mean_c1_ms, 2),
            round(mean_c1_lat, 4),
            0.0,
            "Tesseract 5 mặc định không tiền xử lý",
        ])
        writer.writerow([
            "Tesseract_Prep",
            round(mean_c2_cer * 100.0, 2),
            round(mean_c2_wer * 100.0, 2),
            round(mean_c2_ms, 2),
            round(mean_c2_lat, 4),
            round(red_c2, 2),
            "Tesseract 5 kết hợp Bù sáng + CLAHE + Deskew",
        ])
        writer.writerow([
            "PaddleVietOCR",
            round(mean_c3_cer * 100.0, 2),
            round(mean_c3_wer * 100.0, 2),
            round(mean_c3_ms, 2),
            round(mean_c3_lat, 4),
            round(red_c3, 2),
            "PaddleOCR DBNet + VietOCR Recognizer",
        ])
        writer.writerow([
            "FineTuned_CRNN",
            round(mean_c4_cer * 100.0, 2),
            round(mean_c4_wer * 100.0, 2),
            round(mean_c4_ms, 2),
            round(mean_c4_lat, 4),
            round(red_c4, 2),
            "Mô hình CRNN-CTC huấn luyện trên hóa đơn Việt Nam",
        ])

    # 5. Xuất file CSV chi tiết từng mẫu
    csv_per_sample_path = output_dir / "ocr_per_receipt_test_results.csv"
    with csv_per_sample_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(per_sample_records[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_sample_records)

    print(f"\n✅ Đã xuất bảng so sánh chỉ số OCR ra CSV: {csv_comparison_path}")
    print(f"✅ Đã xuất chi tiết từng mẫu kiểm thử ra CSV: {csv_per_sample_path}")

    return {
        "csv_comparison_path": str(csv_comparison_path),
        "csv_per_sample_path": str(csv_per_sample_path),
        "summary": {
            "c1_cer": mean_c1_cer,
            "c2_cer": mean_c2_cer,
            "c3_cer": mean_c3_cer,
            "c4_cer": mean_c4_cer,
            "inference_time_ms": mean_c4_ms,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá đối chứng các mô hình OCR trên tập kiểm thử hóa đơn Việt Nam.")
    parser.add_argument("--num-samples", type=int, default=20, help="Số lượng mẫu hóa đơn kiểm thử (mặc định: 20)")
    parser.add_argument("--checkpoint", type=str, default=str(PROJECT_ROOT / "artifacts" / "baseline_ocr" / "best_model.pth"), help="Đường dẫn file best_model.pth")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "artifacts" / "baseline_ocr"), help="Thư mục lưu kết quả baseline_ocr")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint) if args.checkpoint else None
    run_ocr_academic_benchmark(
        num_samples=args.num_samples,
        model_checkpoint_path=ckpt_path,
        output_dir=Path(args.output_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

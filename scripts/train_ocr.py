"""Kịch bản Huấn luyện Mô hình OCR Nhận diện Dòng chữ Tiếng Việt (Vietnamese Receipt CRNN-CTC)
cho Đề tài: "Ứng dụng OCR kết hợp mô hình ngôn ngữ lớn để trích xuất thông tin trên ảnh hóa đơn bán lẻ Việt Nam".

Quy trình:
1. Nạp tập dữ liệu phân tách chuẩn từ `splits_70_10_20.json` hoặc thư mục ảnh `data/01_MC_OCR_2021_Chuan_CuocThi/images/`.
2. Trích xuất các dòng chữ (Line-level text boxes) và văn bản nhãn tiếng Việt có dấu tương ứng.
3. Huấn luyện mô hình CRNN-CTC (VGG19 Backbone + BiLSTM + CTC Loss) bằng PyTorch (hỗ trợ NVIDIA RTX 3050 CUDA / CPU).
4. Tự động theo dõi và lưu lại mô hình có CER nhỏ nhất tại `artifacts/best_ocr_model.pth`.
5. Xuất bảng kết quả và file CSV:
   - `artifacts/ocr_training_loss_curve.csv`: Dữ liệu lịch sử Train Loss, Val Loss, Val CER, Val WER qua các Epoch
     để vẽ đồ thị Loss Curve và CER Learning Curve cho báo cáo học thuật.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import jiwer

# Fix bảng mã trên Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from receipt_extraction.config import config
from receipt_extraction.evaluation.metrics import normalize_ocr_text
from receipt_extraction.ocr.crnn_model import (
    LabelConverter,
    VietnameseReceiptCRNN,
    preprocess_line_pil,
)
from receipt_extraction.ocr.vietocr_engine import detect_line_boxes_opencv


class LineSample:
    """Đại diện cho 1 mẫu dòng ảnh và nhãn văn bản."""

    def __init__(self, image: Image.Image, text: str, source_id: str = ""):
        self.image = image
        self.text = text
        self.source_id = source_id


def extract_lines_from_receipt(
    img_path: Path,
    gt_text: str,
    max_lines_per_receipt: int = 15,
) -> List[LineSample]:
    """Cắt các dòng chữ từ ảnh hóa đơn bằng OpenCV Morphology và ghép với các dòng nhãn ground-truth."""
    try:
        pil_img = Image.open(str(img_path)).convert("RGB")
    except Exception:
        return []

    gt_lines = [normalize_ocr_text(line) for line in gt_text.splitlines() if normalize_ocr_text(line)]
    if not gt_lines:
        return []

    # Phát hiện các hộp bao dòng chữ từ trên xuống dưới
    boxes = detect_line_boxes_opencv(pil_img)
    if not boxes:
        # Fallback: Nếu không phát hiện được hộp bao, lấy toàn bộ chiều rộng ảnh chia thành các dải
        h_total = pil_img.height
        step = max(24, h_total // max(len(gt_lines), 1))
        samples: List[LineSample] = []
        for i, text in enumerate(gt_lines[:max_lines_per_receipt]):
            y1 = min(i * step, h_total - 24)
            y2 = min((i + 1) * step, h_total)
            if y2 - y1 >= 16:
                crop = pil_img.crop((0, y1, pil_img.width, y2))
                samples.append(LineSample(image=crop, text=text, source_id=img_path.stem))
        return samples

    # Sắp xếp các hộp bao theo thứ tự đọc từ trên xuống dưới (y_min)
    boxes = sorted(boxes, key=lambda b: (b.y_min, b.x_min))

    samples: List[LineSample] = []
    num_to_pair = min(len(boxes), len(gt_lines), max_lines_per_receipt)

    w_img, h_img = pil_img.size
    for i in range(num_to_pair):
        box = boxes[i]
        # Thêm padding an toàn quanh hộp bao dòng chữ
        pad_y = max(2, (box.y_max - box.y_min) // 8)
        pad_x = max(2, (box.x_max - box.x_min) // 16)
        x1 = max(0, box.x_min - pad_x)
        y1 = max(0, box.y_min - pad_y)
        x2 = min(w_img, box.x_max + pad_x)
        y2 = min(h_img, box.y_max + pad_y)

        if x2 - x1 < 16 or y2 - y1 < 12:
            continue

        crop = pil_img.crop((x1, y1, x2, y2))
        lbl = gt_lines[i]
        if lbl:
            samples.append(LineSample(image=crop, text=lbl, source_id=img_path.stem))

    return samples


class VietnameseLineDataset(Dataset):
    """PyTorch Dataset nạp ảnh dòng chữ hóa đơn tiếng Việt."""

    def __init__(
        self,
        samples: List[LineSample],
        target_h: int = 32,
        augment: bool = False,
    ):
        self.samples = samples
        self.target_h = target_h
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        s = self.samples[idx]
        img = s.image

        if self.augment:
            # Data augmentation nhẹ nhàng cho giấy in nhiệt
            if random.random() < 0.3:
                # Điều chỉnh độ sáng
                factor = random.uniform(0.8, 1.2)
                img = transforms.functional.adjust_brightness(img, factor)
            if random.random() < 0.3:
                # Điều chỉnh độ tương phản
                factor = random.uniform(0.8, 1.2)
                img = transforms.functional.adjust_contrast(img, factor)

        tensor = preprocess_line_pil(img, target_h=self.target_h)
        return tensor, s.text


def ocr_collate_fn(batch: List[Tuple[torch.Tensor, str]]) -> Tuple[torch.Tensor, List[str]]:
    """Gộp các tensor ảnh dòng chữ có chiều rộng khác nhau thành một batch tensor có padding."""
    tensors, texts = zip(*batch)
    max_w = max(t.size(2) for t in tensors)
    # Đảm bảo max_w chia hết cho 4 để khớp các lớp Pooling của CNN
    if max_w % 4 != 0:
        max_w = max_w + (4 - (max_w % 4))

    batch_size = len(tensors)
    c, h = tensors[0].size(0), tensors[0].size(1)
    padded = torch.full((batch_size, c, h, max_w), -1.0, dtype=torch.float32)

    for i, t in enumerate(tensors):
        w = t.size(2)
        padded[i, :, :, :w] = t

    return padded, list(texts)


def build_line_samples_from_split(
    receipt_stems: List[str],
    images_dir: Path,
    max_receipts: Optional[int] = None,
    max_lines_per_receipt: int = 15,
) -> List[LineSample]:
    """Tải và trích xuất các mẫu dòng chữ từ danh sách mã hóa đơn."""
    samples: List[LineSample] = []
    stems = receipt_stems[:max_receipts] if max_receipts else receipt_stems

    for stem in stems:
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
                data = json.loads(json_path.read_text(encoding="utf-8"))
                gt_text = data.get("gt_ocr_text", "")
            except Exception:
                pass

        if not img_path.is_file() or not gt_text:
            continue

        extracted = extract_lines_from_receipt(
            img_path,
            gt_text,
            max_lines_per_receipt=max_lines_per_receipt,
        )
        samples.extend(extracted)

    return samples


def evaluate_ocr_dataset(
    model: VietnameseReceiptCRNN,
    dataloader: DataLoader,
    criterion: nn.CTCLoss,
    converter: LabelConverter,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Đánh giá mô hình trên tập kiểm thử / validation: trả về (loss, CER, WER)."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds: List[str] = []
    all_gts: List[str] = []

    with torch.no_grad():
        for images, texts in dataloader:
            if not texts:
                continue
            images = images.to(device)
            targets, target_lengths = converter.encode(texts)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            log_probs = model(images)  # (T, B, C)
            T, B, _ = log_probs.size()
            input_lengths = torch.full((B,), T, dtype=torch.long, device=device)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if not torch.isnan(loss) and not torch.isinf(loss):
                total_loss += loss.item()
                num_batches += 1

            preds = converter.decode_greedy(log_probs)
            all_preds.extend(preds)
            all_gts.extend(texts)

    avg_loss = total_loss / max(num_batches, 1)

    # Tính CER và WER qua jiwer
    norm_preds = [normalize_ocr_text(p) for p in all_preds]
    norm_gts = [normalize_ocr_text(g) for g in all_gts]

    valid_pairs = [(p, g) for p, g in zip(norm_preds, norm_gts) if g]
    if not valid_pairs:
        return avg_loss, 1.0, 1.0

    eval_preds, eval_gts = zip(*valid_pairs)
    cer_val = float(jiwer.cer(list(eval_gts), list(eval_preds)))
    wer_val = float(jiwer.wer(list(eval_gts), list(eval_preds)))

    return avg_loss, cer_val, wer_val


def train_ocr_model(
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 5e-4,
    device_name: Optional[str] = None,
    max_train_receipts: Optional[int] = None,
    max_val_receipts: Optional[int] = None,
    output_dir: Optional[Path] = None,
) -> Path:
    """Thực thi toàn diện quy trình huấn luyện mô hình OCR tiếng Việt và xuất file CSV lịch sử Loss Curve."""
    if output_dir is None:
        output_dir = PROJECT_ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Xác định thiết bị tính toán: ưu tiên CUDA GPU (NVIDIA RTX 3050 Laptop GPU)
    if device_name:
        device = torch.device(device_name)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("🚀 BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH OCR NHẬN DIỆN HÓA ĐƠN BÁN LẺ VIỆT NAM (CRNN-CTC)")
    print("=" * 80)
    print(f"- Thiết bị tính toán (Device)  : {device}")
    if device.type == "cuda":
        print(f"  + Tên GPU                     : {torch.cuda.get_device_name(0)}")
        print(f"  + VRAM khả dụng               : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print(f"- Số Epoch                    : {epochs}")
    print(f"- Kích thước Batch (Batch Size): {batch_size}")
    print(f"- Tốc độ học (Learning Rate)  : {lr}")
    print("=" * 80)

    # 1. Nạp danh sách phân chia dữ liệu
    splits_file = config.paths.splits_and_cms_dir / "splits_70_10_20.json"
    images_dir = config.paths.mcocr_standard_dir / "images"

    if not images_dir.is_dir():
        # Fallback thư mục samples
        images_dir = config.paths.samples_dir

    train_stems: List[str] = []
    val_stems: List[str] = []
    test_stems: List[str] = []

    if splits_file.is_file():
        try:
            data = json.loads(splits_file.read_text(encoding="utf-8"))
            train_stems = data.get("train", [])
            val_stems = data.get("val", [])
            test_stems = data.get("test", [])
        except Exception:
            pass

    if not train_stems:
        # Tự động gom toàn bộ ảnh .jpg trong images_dir
        all_jpgs = [p.stem for p in images_dir.glob("*.jpg")]
        random.seed(42)
        random.shuffle(all_jpgs)
        n = len(all_jpgs)
        n_train = int(n * 0.7)
        n_val = int(n * 0.1)
        train_stems = all_jpgs[:n_train]
        val_stems = all_jpgs[n_train : n_train + n_val]
        test_stems = all_jpgs[n_train + n_val :]

    print(f"📂 Nạp dữ liệu từ: {images_dir}")
    print(f"- Tổng số hóa đơn khả dụng: Train={len(train_stems)}, Val={len(val_stems)}, Test={len(test_stems)}")

    # 2. Trích xuất các dòng chữ làm Line Dataset
    print("\n⏳ Đang trích xuất các dòng chữ và căn chỉnh nhãn tiếng Việt...")
    train_samples = build_line_samples_from_split(
        train_stems,
        images_dir,
        max_receipts=max_train_receipts,
        max_lines_per_receipt=15,
    )
    val_samples = build_line_samples_from_split(
        val_stems,
        images_dir,
        max_receipts=max_val_receipts,
        max_lines_per_receipt=15,
    )

    if not train_samples:
        raise RuntimeError("Không trích xuất được mẫu dòng chữ nào từ tập Train. Vui lòng kiểm tra lại data!")

    print(f"✅ Đã tạo thành công bộ dữ liệu dòng chữ OCR:")
    print(f"   + Tập Train: {len(train_samples)} dòng chữ")
    print(f"   + Tập Val  : {len(val_samples)} dòng chữ")

    # 3. Tạo DataLoader
    train_dataset = VietnameseLineDataset(train_samples, target_h=32, augment=True)
    val_dataset = VietnameseLineDataset(val_samples, target_h=32, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=ocr_collate_fn,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ocr_collate_fn,
        num_workers=0,
    )

    # 4. Khởi tạo Mô hình & Loss Function
    model = VietnameseReceiptCRNN(img_h=32, hidden_size=256).to(device)
    converter = model.converter
    criterion = nn.CTCLoss(blank=converter.blank_idx, zero_infinity=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_cer = float("inf")
    best_model_path = output_dir / "best_ocr_model.pth"
    csv_loss_curve_path = output_dir / "ocr_training_loss_curve.csv"

    # Chuẩn bị file CSV lưu Loss Curve
    loss_curve_records: List[Dict[str, Any]] = []

    print("\n" + "=" * 80)
    print(f"{'Epoch':<6} | {'Train Loss':<12} | {'Val Loss':<12} | {'Val CER (%)':<14} | {'Val WER (%)':<14} | {'Thời gian'}")
    print("-" * 80)

    total_start_time = time.time()

    # 5. Vòng lặp huấn luyện từng Epoch
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_total = 0.0
        train_batches = 0

        for batch_idx, (images, texts) in enumerate(train_loader):
            if not texts:
                continue
            images = images.to(device)
            targets, target_lengths = converter.encode(texts)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad()
            log_probs = model(images)  # (T, B, C)
            T, B, _ = log_probs.size()
            input_lengths = torch.full((B,), T, dtype=torch.long, device=device)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss_total += loss.item()
            train_batches += 1

        scheduler.step()
        train_loss_epoch = train_loss_total / max(train_batches, 1)

        # Đánh giá trên tập Validation
        val_loss, val_cer, val_wer = evaluate_ocr_dataset(
            model, val_loader, criterion, converter, device
        )
        epoch_elapsed = time.time() - epoch_start
        current_lr = scheduler.get_last_lr()[0]

        is_best = False
        if val_cer < best_val_cer:
            best_val_cer = val_cer
            is_best = True
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_cer": val_cer,
                    "val_wer": val_wer,
                    "vocab": model.vocab,
                },
                best_model_path,
            )

        best_mark = " ⭐ [BEST MODEL]" if is_best else ""
        print(
            f"{epoch:<6} | {train_loss_epoch:<12.4f} | {val_loss:<12.4f} | "
            f"{val_cer*100:<14.2f} | {val_wer*100:<14.2f} | {epoch_elapsed:.1f}s{best_mark}"
        )

        loss_curve_records.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss_epoch, 6),
                "val_loss": round(val_loss, 6),
                "val_cer_percent": round(val_cer * 100.0, 2),
                "val_wer_percent": round(val_wer * 100.0, 2),
                "learning_rate": round(current_lr, 8),
                "epoch_time_sec": round(epoch_elapsed, 2),
            }
        )

    total_training_time = time.time() - total_start_time

    # 6. Xuất file CSV Loss Curve
    with csv_loss_curve_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "val_cer_percent",
                "val_wer_percent",
                "learning_rate",
                "epoch_time_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(loss_curve_records)

    print("=" * 80)
    print("🎉 HOÀN THÀNH HUẤN LUYỆN MÔ HÌNH OCR")
    print(f"- Tổng thời gian huấn luyện  : {total_training_time:.2f} giây")
    print(f"- Validation CER tốt nhất    : {best_val_cer * 100.0:.2f}%")
    print(f"- Checkpoint mô hình tốt nhất: {best_model_path}")
    print(f"- File CSV Lịch sử Loss Curve: {csv_loss_curve_path}")
    print("=" * 80)

    return csv_loss_curve_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình OCR nhận diện dòng chữ hóa đơn tiếng Việt.")
    parser.add_argument("--epochs", type=int, default=5, help="Số epoch huấn luyện (mặc định: 5)")
    parser.add_argument("--batch-size", type=int, default=16, help="Kích thước batch (mặc định: 16)")
    parser.add_argument("--lr", type=float, default=5e-4, help="Tốc độ học Learning Rate (mặc định: 0.0005)")
    parser.add_argument("--device", type=str, default=None, help="cuda hoặc cpu (mặc định: tự động chọn)")
    parser.add_argument("--max-train-receipts", type=int, default=None, help="Giới hạn số hóa đơn để train nhanh")
    parser.add_argument("--max-val-receipts", type=int, default=None, help="Giới hạn số hóa đơn validation")
    parser.add_argument("--quick-run", action="store_true", help="Chạy thử nhanh 2 epoch trên tập mẫu nhỏ để kiểm thử pipeline")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "artifacts"), help="Thư mục xuất kết quả")
    args = parser.parse_args()

    epochs = 2 if args.quick_run else args.epochs
    max_train = 30 if args.quick_run else args.max_train_receipts
    max_val = 10 if args.quick_run else args.max_val_receipts

    train_ocr_model(
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_name=args.device,
        max_train_receipts=max_train,
        max_val_receipts=max_val,
        output_dir=Path(args.output_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


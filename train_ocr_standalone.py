"""Kịch bản Huấn luyện Mô hình OCR Độc lập (Standalone OCR Training Script)
Dành cho Đề tài: "Ứng dụng OCR kết hợp mô hình ngôn ngữ lớn để trích xuất thông tin trên ảnh hóa đơn bán lẻ Việt Nam"

Đặc điểm nổi bật:
1. Độc lập hoàn toàn (Standalone): Không phụ thuộc mã nguồn ngoài, bạn có thể tái sử dụng cho bất kỳ mô hình hay tập dữ liệu nào.
2. Đa năng dữ liệu: Nhận trực tiếp tham số `--data-dir` (ảnh JPG/PNG kèm nhãn TXT hoặc JSON) cho phép bạn train các tập dữ liệu khác nhau dễ dàng.
3. Hiển thị tiến trình trực tiếp ra Terminal: Cập nhật liên tục từng Step/Batch (Loss, Tốc độ, ETA) giúp theo dõi huấn luyện dài nhiều Epoch.
4. Tên file kết quả ngắn gọn, rõ ràng:
   - Checkpoint: `artifacts/best_model.pth`
   - File CSV lịch sử: `artifacts/loss_curve.csv` (dùng vẽ đồ thị Loss & CER)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import jiwer

# Cấu hình encoding trên console Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ==============================================================================
# 1. BẢNG TỪ VỰNG TIẾNG VIỆT & BỘ MÃ HÓA CTC
# ==============================================================================
VIETNAMESE_VOCAB = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆ"
    "fFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuU"
    "ùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)


class LabelConverter:
    """Bộ mã hóa chuỗi ký tự tiếng Việt sang CTC Token IDs và giải mã ngược lại."""

    def __init__(self, vocab: str = VIETNAMESE_VOCAB):
        self.vocab = vocab
        self.blank_idx = 0  # 0 là token CTC Blank
        self.char2idx = {char: idx + 1 for idx, char in enumerate(vocab)}
        self.idx2char = {idx + 1: char for idx, char in enumerate(vocab)}
        self.num_classes = len(vocab) + 1

    def encode(self, texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        lengths = [len(unicodedata.normalize("NFC", t)) for t in texts]
        flat_targets: List[int] = []
        for text in texts:
            norm_text = unicodedata.normalize("NFC", text)
            for char in norm_text:
                flat_targets.append(self.char2idx.get(char, self.char2idx.get(" ", 1)))
        return (
            torch.tensor(flat_targets, dtype=torch.long),
            torch.tensor(lengths, dtype=torch.long),
        )

    def decode_greedy(self, preds: torch.Tensor) -> List[str]:
        if preds.dim() == 3:
            preds = preds.argmax(dim=2)
        T, B = preds.shape
        decoded: List[str] = []
        for b in range(B):
            seq = preds[:, b]
            chars: List[str] = []
            prev_idx = self.blank_idx
            for t in range(T):
                idx = int(seq[t].item())
                if idx != self.blank_idx and idx != prev_idx:
                    ch = self.idx2char.get(idx, "")
                    if ch:
                        chars.append(ch)
                prev_idx = idx
            decoded.append("".join(chars))
        return decoded


# ==============================================================================
# 2. KIẾN TRÚC MÔ HÌNH OCR DEEP LEARNING (VGG-BiLSTM-CTC)
# ==============================================================================
class StandaloneReceiptCRNN(nn.Module):
    """Mô hình CRNN (VGG Backbone + BiLSTM 2 tầng + CTC Loss) cho chữ in nhiệt tiếng Việt."""

    def __init__(self, img_h: int = 32, hidden_size: int = 256, vocab: str = VIETNAMESE_VOCAB):
        super().__init__()
        self.img_h = img_h
        self.vocab = vocab
        self.converter = LabelConverter(vocab=vocab)
        self.num_classes = self.converter.num_classes

        # CNN Feature Extractor
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # (B, 64, 16, W/2)

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # (B, 128, 8, W/4)

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # (B, 256, 4, W/4)

            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # (B, 512, 2, W/4)

            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),  # (B, 512, 1, W/4 - 1)
        )

        # 2 tầng BiLSTM
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.25,
        )

        # Phân loại CTC Token
        self.fc = nn.Linear(hidden_size * 2, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.cnn(x)
        conv = conv.squeeze(2)          # (B, 512, W')
        conv = conv.permute(2, 0, 1)    # (W', B, 512)
        recurrent, _ = self.rnn(conv)   # (W', B, hidden*2)
        t, b, _ = recurrent.size()
        logits = self.fc(recurrent.view(t * b, -1)).view(t, b, -1)
        return F.log_softmax(logits, dim=2)


# ==============================================================================
# 3. TRÍCH XUẤT VÀ XỬ LÝ DỮ LIỆU DÒNG CHỮ (LINE EXTRACTION & DATASET)
# ==============================================================================
def detect_line_boxes(pil_img: Image.Image) -> List[Tuple[int, int, int, int]]:
    """Phát hiện tọa độ (x1, y1, x2, y2) của các dòng chữ trên hóa đơn bằng OpenCV."""
    rgb = np.array(pil_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h_img, w_img = gray.shape[:2]

    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )
    kernel_w = max(15, w_img // 25)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int]] = []
    min_box_w = max(25, int(w_img * 0.05))
    min_box_h = 10
    max_box_h = int(h_img * 0.15)

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= min_box_w and min_box_h <= h <= max_box_h:
            boxes.append((x, y, x + w, y + h))

    # Sắp xếp từ trên xuống dưới theo y
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def preprocess_line_image(pil_img: Image.Image, target_h: int = 32, max_w: int = 512) -> torch.Tensor:
    """Chuẩn hóa ảnh dòng chữ sang Grayscale tensor (1, 32, W)."""
    gray = pil_img.convert("L")
    w, h = gray.size
    new_w = max(16, int(round(w * (target_h / float(max(h, 1))))))
    new_w = min(max_w, new_w)
    resized = gray.resize((new_w, target_h), Image.Resampling.BILINEAR)

    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return t(resized)


class LineReceiptDataset(Dataset):
    """Dataset quản lý các mẫu dòng chữ ảnh và nhãn text."""

    def __init__(self, samples: List[Tuple[Image.Image, str]], target_h: int = 32, augment: bool = False):
        self.samples = samples
        self.target_h = target_h
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img, text = self.samples[idx]
        if self.augment:
            if random.random() < 0.3:
                img = transforms.functional.adjust_brightness(img, random.uniform(0.85, 1.15))
            if random.random() < 0.3:
                img = transforms.functional.adjust_contrast(img, random.uniform(0.85, 1.15))
        return preprocess_line_image(img, target_h=self.target_h), text


def collate_line_batch(batch: List[Tuple[torch.Tensor, str]]) -> Tuple[torch.Tensor, List[str]]:
    """Gộp các ảnh có width khác nhau vào cùng 1 tensor batch bằng padding."""
    tensors, texts = zip(*batch)
    max_w = max(t.size(2) for t in tensors)
    if max_w % 4 != 0:
        max_w = max_w + (4 - (max_w % 4))
    b = len(tensors)
    c, h = tensors[0].size(0), tensors[0].size(1)
    padded = torch.full((b, c, h, max_w), -1.0, dtype=torch.float32)
    for i, t in enumerate(tensors):
        padded[i, :, :, : t.size(2)] = t
    return padded, list(texts)


def load_dataset_samples(
    data_dir: Path,
    splits_file: Optional[Path] = None,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    val_ratio: float = 0.15,
) -> Tuple[List[Tuple[Image.Image, str]], List[Tuple[Image.Image, str]]]:
    """Tải và cắt dòng từ thư mục dữ liệu bất kỳ do người dùng truyền vào."""
    # Tìm tất cả file ảnh trong data_dir (hỗ trợ cả lồng thư mục)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = [p for p in data_dir.rglob("*") if p.suffix.lower() in valid_exts]
    if not img_files:
        raise FileNotFoundError(f"Không tìm thấy file ảnh nào trong thư mục: {data_dir}")

    # Gom cặp (img_path, gt_text)
    pairs: List[Tuple[Path, str]] = []
    for img_p in img_files:
        txt_p = img_p.with_suffix(".txt")
        json_p = img_p.with_suffix(".json")
        gt = ""
        if txt_p.is_file():
            try:
                gt = txt_p.read_text(encoding="utf-8").strip()
            except Exception:
                pass
        elif json_p.is_file():
            try:
                data = json.loads(json_p.read_text(encoding="utf-8"))
                gt = data.get("gt_ocr_text", "")
            except Exception:
                pass
        if gt:
            pairs.append((img_p, gt))

    if not pairs:
        raise RuntimeError(f"Tìm thấy {len(img_files)} ảnh nhưng không tìm thấy file nhãn (.txt/.json) tương ứng!")

    # Nếu có file splits.json thì nạp theo danh sách
    train_pairs: List[Tuple[Path, str]] = []
    val_pairs: List[Tuple[Path, str]] = []

    if splits_file and splits_file.is_file():
        try:
            s_data = json.loads(splits_file.read_text(encoding="utf-8"))
            train_stems = set(s_data.get("train", []))
            val_stems = set(s_data.get("val", []))
            for p, gt in pairs:
                if p.stem in train_stems:
                    train_pairs.append((p, gt))
                elif p.stem in val_stems:
                    val_pairs.append((p, gt))
        except Exception:
            pass

    if not train_pairs:
        random.seed(42)
        random.shuffle(pairs)
        n_val = max(1, int(len(pairs) * val_ratio))
        val_pairs = pairs[:n_val]
        train_pairs = pairs[n_val:]

    if max_train:
        train_pairs = train_pairs[:max_train]
    if max_val:
        val_pairs = val_pairs[:max_val]

    def extract_from_pairs(file_pairs: List[Tuple[Path, str]]) -> List[Tuple[Image.Image, str]]:
        samples: List[Tuple[Image.Image, str]] = []
        for img_p, gt_text in file_pairs:
            try:
                pil_img = Image.open(str(img_p)).convert("RGB")
            except Exception:
                continue
            lines = [l.strip() for l in gt_text.splitlines() if l.strip()]
            if not lines:
                continue
            boxes = detect_line_boxes(pil_img)
            num = min(len(boxes), len(lines), 15)
            w_i, h_i = pil_img.size
            for i in range(num):
                x1, y1, x2, y2 = boxes[i]
                pad_y = max(2, (y2 - y1) // 8)
                pad_x = max(2, (x2 - x1) // 16)
                crop = pil_img.crop((max(0, x1 - pad_x), max(0, y1 - pad_y), min(w_i, x2 + pad_x), min(h_i, y2 + pad_y)))
                samples.append((crop, lines[i]))
        return samples

    print("⏳ Đang chuẩn bị dữ liệu dòng chữ...")
    train_samples = extract_from_pairs(train_pairs)
    val_samples = extract_from_pairs(val_pairs)
    return train_samples, val_samples


# ==============================================================================
# 4. HÀM ĐÁNH GIÁ (VALIDATION)
# ==============================================================================
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.CTCLoss,
    converter: LabelConverter,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds: List[str] = []
    all_gts: List[str] = []

    with torch.no_grad():
        for images, texts in val_loader:
            if not texts:
                continue
            images = images.to(device)
            targets, target_lengths = converter.encode(texts)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            log_probs = model(images)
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

    # Chuẩn hóa tính CER, WER qua jiwer
    valid = [(unicodedata.normalize("NFC", p), unicodedata.normalize("NFC", g)) for p, g in zip(all_preds, all_gts) if g.strip()]
    if not valid:
        return avg_loss, 1.0, 1.0
    preds_clean, gts_clean = zip(*valid)
    cer = float(jiwer.cer(list(gts_clean), list(preds_clean)))
    wer = float(jiwer.wer(list(gts_clean), list(preds_clean)))
    return avg_loss, cer, wer


# ==============================================================================
# 5. VÒNG LẶP HUẤN LUYỆN CHÍNH (TRAINING LOOP VỚI TERMINAL PROGRESS)
# ==============================================================================
def train_pipeline(
    data_dir: Path,
    splits_file: Optional[Path] = None,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 5e-4,
    save_model: Path = Path("artifacts/baseline_ocr/best_model.pth"),
    save_csv: Path = Path("artifacts/baseline_ocr/loss_curve.csv"),
    log_interval: int = 10,
    early_stopping_patience: int = 10,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 80)
    print("🚀 BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH OCR TIẾNG VIỆT ĐỘC LẬP (STANDALONE OCR TRAINER)")
    print("=" * 80)
    print(f"- Nguồn dữ liệu (Data Dir)   : {data_dir}")
    print(f"- Thiết bị tính toán (Device) : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"- Số Epoch tối đa             : {epochs}")
    print(f"- Batch Size                  : {batch_size}")
    print(f"- Tốc độ học (Learning Rate) : {lr}")
    print(f"- File lưu mô hình tốt nhất   : {save_model}")
    print(f"- File CSV lưu lịch sử loss   : {save_csv}")
    print("=" * 80 + "\n", flush=True)

    # Nạp dữ liệu
    train_samples, val_samples = load_dataset_samples(
        data_dir=data_dir,
        splits_file=splits_file,
        max_train=max_train,
        max_val=max_val,
    )
    print(f"✅ Dữ liệu sẵn sàng: Tập Train={len(train_samples)} dòng | Tập Val={len(val_samples)} dòng\n", flush=True)

    train_loader = DataLoader(
        LineReceiptDataset(train_samples, target_h=32, augment=True),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_line_batch,
        num_workers=0,
    )
    val_loader = DataLoader(
        LineReceiptDataset(val_samples, target_h=32, augment=False),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_line_batch,
        num_workers=0,
    )

    # Khởi tạo mô hình & optimizer
    model = StandaloneReceiptCRNN(img_h=32, hidden_size=256).to(device)
    converter = model.converter
    criterion = nn.CTCLoss(blank=converter.blank_idx, zero_infinity=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    save_model.parent.mkdir(parents=True, exist_ok=True)
    save_csv.parent.mkdir(parents=True, exist_ok=True)

    best_val_cer = float("inf")
    patience_counter = 0
    history: List[Dict[str, Any]] = []

    total_start = time.time()
    num_batches = len(train_loader)

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_total = 0.0
        train_batches = 0

        print(f"--- [EPOCH {epoch:02d}/{epochs:02d}] ---", flush=True)

        for step, (images, texts) in enumerate(train_loader, 1):
            if not texts:
                continue
            images = images.to(device)
            targets, target_lengths = converter.encode(texts)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad()
            log_probs = model(images)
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

            # In tiến trình từng step ra terminal theo thời gian thực
            if step % log_interval == 0 or step == num_batches:
                avg_current = train_loss_total / train_batches
                current_lr = scheduler.get_last_lr()[0]
                percent = (step / num_batches) * 100.0
                print(
                    f"\r   Batch [{step:3d}/{num_batches:3d}] ({percent:5.1f}%) | "
                    f"Step Loss: {loss.item():7.4f} | Avg Loss: {avg_current:7.4f} | "
                    f"LR: {current_lr:.6f}",
                    end="",
                    flush=True,
                )

        scheduler.step()
        epoch_train_loss = train_loss_total / max(train_batches, 1)
        epoch_time = time.time() - epoch_start

        # Đánh giá trên tập Validation
        val_loss, val_cer, val_wer = evaluate(model, val_loader, criterion, converter, device)

        is_best = False
        if val_cer < best_val_cer:
            best_val_cer = val_cer
            patience_counter = 0
            is_best = True
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_cer": val_cer,
                    "val_wer": val_wer,
                    "vocab": model.vocab,
                },
                save_model,
            )
        else:
            patience_counter += 1

        best_tag = " ⭐ [ĐÃ LƯU BEST MODEL]" if is_best else ""
        print(
            f"\n>>> KẾT QUẢ EPOCH {epoch:02d}: "
            f"Train Loss = {epoch_train_loss:.4f} | Val Loss = {val_loss:.4f} | "
            f"Val CER = {val_cer * 100.0:6.2f}% | Val WER = {val_wer * 100.0:6.2f}% | "
            f"Thời gian: {epoch_time:.1f}s{best_tag}\n",
            flush=True,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(epoch_train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_cer_percent": round(val_cer * 100.0, 2),
                "val_wer_percent": round(val_wer * 100.0, 2),
                "learning_rate": round(scheduler.get_last_lr()[0], 8),
                "epoch_time_sec": round(epoch_time, 2),
            }
        )

        # Cập nhật file CSV sau mỗi Epoch (phòng trường hợp dừng đột ngột)
        with save_csv.open("w", encoding="utf-8-sig", newline="") as f:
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
            writer.writerows(history)

        # Kiểm tra Early Stopping
        if patience_counter >= early_stopping_patience:
            print(
                f"\n⚠️ Kích hoạt Early Stopping: Val CER không giảm liên tiếp trong {early_stopping_patience} Epochs. "
                "Dừng huấn luyện để tránh quá khớp (Overfitting).\n",
                flush=True,
            )
            break

    total_time = time.time() - total_start
    print("=" * 80)
    print("🎉 HOÀN THÀNH QUÁ TRÌNH HUẤN LUYỆN!")
    print(f"- Tổng thời gian       : {total_time:.1f} giây ({total_time / 60:.2f} phút)")
    print(f"- Val CER tốt nhất     : {best_val_cer * 100.0:.2f}%")
    print(f"- Checkpoint đã lưu tại: {save_model}")
    print(f"- Lịch sử Loss lưu tại : {save_csv}")
    print("=" * 80 + "\n", flush=True)


# ==============================================================================
# 6. GIAO DIỆN DÒNG LỆNH (CLI)
# ==============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình OCR Tiếng Việt độc lập trên bất kỳ tập dữ liệu nào."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/01_MC_OCR_2021_Chuan_CuocThi/images",
        help="Đường dẫn thư mục chứa ảnh hóa đơn và nhãn (.txt/.json).",
    )
    parser.add_argument(
        "--splits-file",
        type=str,
        default="data/04_DuLieu_DaChiaTap_Train_Val_Test/splits_70_10_20.json",
        help="Đường dẫn file splits.json phân tập (nếu có).",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Số epoch huấn luyện (mặc định: 30).")
    parser.add_argument("--batch-size", type=int, default=16, help="Kích thước batch (mặc định: 16).")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate (mặc định: 0.0005).")
    parser.add_argument("--save-model", type=str, default="artifacts/baseline_ocr/best_model.pth", help="Tên file lưu model baseline.")
    parser.add_argument("--save-csv", type=str, default="artifacts/baseline_ocr/loss_curve.csv", help="Tên file CSV lưu loss baseline.")
    parser.add_argument("--log-interval", type=int, default=5, help="Tần suất in log step ra terminal.")
    parser.add_argument("--patience", type=int, default=8, help="Số epoch chờ cho early stopping.")
    parser.add_argument("--max-train", type=int, default=None, help="Giới hạn số ảnh train (nếu muốn test nhanh).")
    parser.add_argument("--max-val", type=int, default=None, help="Giới hạn số ảnh val.")
    args = parser.parse_args()

    data_dir_path = Path(args.data_dir)
    splits_path = Path(args.splits_file) if args.splits_file else None

    train_pipeline(
        data_dir=data_dir_path,
        splits_file=splits_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_model=Path(args.save_model),
        save_csv=Path(args.save_csv),
        log_interval=args.log_interval,
        early_stopping_patience=args.patience,
        max_train=args.max_train,
        max_val=args.max_val,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


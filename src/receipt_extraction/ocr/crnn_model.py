"""Mô hình Nhận dạng Dòng chữ Tiếng Việt (Vietnamese Receipt CRNN-CTC) cho Đề tài NCKH Hóa đơn Bán lẻ.

Kiến trúc:
1. Backbone CNN: Trích xuất đặc trưng hình ảnh từ ảnh dòng chữ hóa đơn (H=32, W biến thiên).
2. Sequence Modeling: 2 tầng Bidirectional LSTM (BiLSTM) học ngữ cảnh ký tự tiếng Việt có dấu.
3. Linear Projection & CTC Loss (PyTorch CTCLoss): Căn chỉnh chuỗi không cần nhãn vị trí từng ký tự.
4. Bảng từ vựng (Vocabulary): Bao phủ 220+ ký tự tiếng Việt hoa/thường, số, dấu câu và ký hiệu tiền tệ.
"""

from __future__ import annotations

import math
import unicodedata
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms


# Bảng từ vựng tiếng Việt đầy đủ cho hóa đơn bán lẻ
VIETNAMESE_RECEIPT_VOCAB: str = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆ"
    "fFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuU"
    "ùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)


class LabelConverter:
    """Bộ mã hóa và giải mã chuỗi văn bản tiếng Việt sang CTC token IDs."""

    def __init__(self, vocab: str = VIETNAMESE_RECEIPT_VOCAB):
        # 0 dành riêng cho CTC Blank token
        self.vocab = vocab
        self.char2idx = {char: idx + 1 for idx, char in enumerate(vocab)}
        self.idx2char = {idx + 1: char for idx, char in enumerate(vocab)}
        self.blank_idx = 0
        self.num_classes = len(vocab) + 1

    def encode(self, texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chuyển danh sách chuỗi văn bản thành (targets_1D, target_lengths)."""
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

    def decode_greedy(
        self,
        preds: torch.Tensor,
        raw_lengths: Optional[torch.Tensor] = None,
    ) -> List[str]:
        """Giải mã tham lam (CTC Greedy Decode) từ ma trận logits/log_probs (T, B, C)."""
        # preds: (T, B, C) hoặc (T, B)
        if preds.dim() == 3:
            preds = preds.argmax(dim=2)  # (T, B)
        T, B = preds.shape
        decoded_texts: List[str] = []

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
            decoded_texts.append("".join(chars))
        return decoded_texts


class VietnameseReceiptCRNN(nn.Module):
    """Mô hình CRNN (VGG-BiLSTM-CTC) chuyên dụng cho dòng chữ hóa đơn in nhiệt tiếng Việt."""

    def __init__(
        self,
        img_h: int = 32,
        num_channels: int = 1,
        num_classes: Optional[int] = None,
        hidden_size: int = 256,
        vocab: str = VIETNAMESE_RECEIPT_VOCAB,
    ):
        super().__init__()
        self.img_h = img_h
        self.num_channels = num_channels
        self.vocab = vocab
        self.converter = LabelConverter(vocab=vocab)
        self.num_classes = num_classes or self.converter.num_classes

        # ----------------------------------------------------------------------
        # 1. Backbone CNN: VGG-style 7 Conv Layers
        # ----------------------------------------------------------------------
        # Đầu vào: (B, 1, 32, W) -> Đặc trưng: (B, 512, 1, W/4)
        self.cnn = nn.Sequential(
            # Conv1: 32 -> 16
            nn.Conv2d(num_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # (B, 64, 16, W/2)
            # Conv2: 16 -> 8
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # (B, 128, 8, W/4)
            # Conv3 & Conv4: 8 -> 4
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # (B, 256, 4, W/4)
            # Conv5 & Conv6: 4 -> 2
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # (B, 512, 2, W/4)
            # Conv7: 2 -> 1
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),  # (B, 512, 1, W/4 - 1)
        )

        # ----------------------------------------------------------------------
        # 2. Sequence Modeling: 2 tầng BiLSTM
        # ----------------------------------------------------------------------
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.25,
        )

        # ----------------------------------------------------------------------
        # 3. Linear Projection: (hidden_size * 2) -> num_classes (CTC vocab + blank)
        # ----------------------------------------------------------------------
        self.fc = nn.Linear(hidden_size * 2, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Đầu vào: tensor ảnh (B, 1, 32, W)
        Đầu ra: log_probs có kích thước (T, B, num_classes) cho CTCLoss."""
        # CNN: (B, C_in, H, W) -> (B, 512, 1, W')
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        assert h == 1, f"Chiều cao đặc trưng CNN sau Conv7 phải bằng 1, nhận được {h}"

        # Chuyển đổi sang chuỗi thời gian: (W', B, C)
        conv = conv.squeeze(2)  # (B, 512, W')
        conv = conv.permute(2, 0, 1)  # (W', B, 512) -> Sequence length = W'

        # BiLSTM: (W', B, 512) -> (W', B, hidden_size * 2)
        recurrent, _ = self.rnn(conv)

        # Phân loại: (W', B, num_classes)
        t, b_size, _ = recurrent.size()
        logits = self.fc(recurrent.view(t * b_size, -1))
        logits = logits.view(t, b_size, -1)

        # Log Softmax dọc theo chiều số lớp
        log_probs = F.log_softmax(logits, dim=2)
        return log_probs

    @torch.no_grad()
    def predict_line_image(
        self,
        line_image: Union[Image.Image, torch.Tensor],
        device: Optional[torch.device] = None,
    ) -> Tuple[str, float]:
        """Nhận dạng 1 ảnh dòng chữ PIL và trả về (văn bản tiếng Việt, độ tin cậy trung bình)."""
        self.eval()
        if device is None:
            device = next(self.parameters()).device

        if isinstance(line_image, Image.Image):
            tensor = preprocess_line_pil(line_image, target_h=self.img_h).unsqueeze(0).to(device)
        else:
            tensor = line_image.to(device)
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)

        log_probs = self.forward(tensor)  # (T, 1, num_classes)
        probs = torch.exp(log_probs)
        max_probs, max_indices = probs.max(dim=2)  # (T, 1)

        decoded = self.converter.decode_greedy(max_indices)
        text = decoded[0] if decoded else ""

        # Tính độ tin cậy trung bình của các ký tự không phải blank
        non_blank_mask = max_indices.squeeze(1) != self.converter.blank_idx
        if non_blank_mask.any():
            conf = float(max_probs.squeeze(1)[non_blank_mask].mean().item())
        else:
            conf = 0.5
        return text, conf


def preprocess_line_pil(
    pil_img: Image.Image,
    target_h: int = 32,
    max_w: int = 512,
) -> torch.Tensor:
    """Chuẩn hóa ảnh dòng chữ PIL sang tensor Grayscale (1, 32, W)."""
    gray = pil_img.convert("L")
    w, h = gray.size
    new_w = max(16, int(round(w * (target_h / float(h)))))
    new_w = min(max_w, new_w)

    resized = gray.resize((new_w, target_h), Image.Resampling.BILINEAR)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return transform(resized)


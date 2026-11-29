# Dàn Ý Bài Báo Khoa Học (Paper Outline v1)

## Tiêu đề đề xuất (Proposed Title)
**Nested-KIE: A Multi-Timescale Hybrid OCR-LLM Framework with Continuum Memory and Arithmetic Surprise Self-Correction for Vietnamese Retail Receipt Extraction**

*(Mục tiêu hội nghị / tạp chí: RIVF, KSE, SOICT, ACIIDS, IEEE Access, hoặc ICDAR Workshop)*

---

## 1. Abstract (~200–250 từ)
- **Bài toán**: Trích xuất thông tin có cấu trúc (KIE) từ ảnh hóa đơn bán lẻ tiếng Việt (giấy nhiệt mờ, ảnh xoay/nghiêng, bố cục đa dạng, tiếng Việt có dấu/viết tắt) gặp 3 nút thắt: (i) nhiễu OCR lan truyền sang tầng trích xuất, (ii) LLM cỡ nhỏ dễ ảo giác và sai số học kế toán, (iii) chi phí suy luận cao và quên lãng khi mở rộng sang miền hóa đơn mới.
- **Đề xuất**: Khung kiến trúc **Nested-KIE** lấy cảm hứng từ **Nested Learning** (Behrouz, Razaviyayn, Zhong, & Mirrokni, NeurIPS 2025, `arXiv:2512.24695v1`), thống nhất 3 thang tần số cập nhật:
  1. **Tầng cực nhanh ($f_{\text{fast}}$)**: Bộ định tuyến lai *Regex Fast-Path* + *Verified Anchor Fusion*.
  2. **Tầng trung gian ($f_{\text{mid}}$)**: *Continuum Memory System (CMS)* dùng *Delta-Rule Associative Memory* (Eq. 65) / *Omega Rule* (Eq. 68) để truy xuất ví dụ thích nghi (Non-Parametric Direct Connection, Eq. 27) kết hợp vòng tự sửa lỗi bằng **Local Surprise Signal (LSS)** từ bộ kiểm định kế toán.
  3. **Tầng chậm ($f_{\text{slow}}$)**: Tinh chỉnh *QLoRA* trên Qwen2.5 (Ad-hoc Level Stacking, Section 7.3) với tối ưu hóa đa thang *Multi-scale Momentum Muon (M3)* (Algorithm 1).
- **Kết quả chính**: Tóm tắt định lượng trên 2 benchmark: (1) `MC-OCR 2021` ($N=230$ hóa đơn thực tế held-out, 4 trường chuẩn), (2) `VN-Receipt-12F` (50–100 hóa đơn thực tế gán nhãn đầy đủ 12 trường + mặt hàng).

---

## 2. Introduction
- **Động lực thực tế**: Số hóa hóa đơn bán lẻ tiếng Việt (siêu thị, F&B, nhà thuốc, GTGT).
- **Khoảng trống nghiên cứu (Research Gaps)**:
  - OCR truyền thống (Tesseract) đạt CER cao trên ảnh chụp điện thoại bị xoay/mờ.
  - Rule-based/Regex nhanh nhưng gãy với bố cục mới và dòng mặt hàng xuống dòng.
  - LLM thuần tốn token, dễ sai số học và ảo giác số tiền trên mô hình nhẹ cục bộ (1.5B–7B).
  - Thiếu cơ chế học thích nghi liên tục theo chuỗi cửa hàng mà không bị *Catastrophic Forgetting*.
- **3 Đóng góp chính (Contributions)**:
  1. Pipeline tiền xử lý bảo toàn nét in nhiệt (EXIF + Auto-Orient 90° + Non-Destructive LAB Illumination Compensation + PaddleOCR/VietOCR).
  2. Kiến trúc **Nested-KIE** ánh xạ minh bạch khung *Nested Learning* (Behrouz et al., NeurIPS 2025) sang hệ thống KIE hóa đơn: *Hybrid Router + Anchor Fusion*, *Delta-Rule CMS*, và *Arithmetic LSS Self-Correction*.
  3. Đánh giá thực nghiệm toàn diện trên tập hóa đơn Việt Nam thực tế (`MC-OCR 2021` + `VN-Receipt-12F`), kèm phân tích tách lỗi (Oracle vs E2E) và Ablation Study chuẩn mực.

---

## 3. Related Work
- **Document AI & Vietnamese Receipt OCR/KIE**: MC-OCR 2021, VietOCR, PaddleOCR, LayoutLM, và phương pháp tuần tự hóa tọa độ lượng tử hóa 2D kiểu **LMDX** (Perot et al., 2023).
- **LLM-based Structured Extraction, Hybrid Routing & Self-Correction**:
  - Định tuyến lai tiết kiệm chi phí (*Cascade Routing: Regex Fast-Path + LLM Escalation*) và cổng kiểm định tất định (*Deterministic Guardrails*) theo nguyên lý **AI Engineering** (Chip Huyen, 2025).
  - Kết hợp suy luận và hành động theo hướng **Chain-of-Thought (CoT)** (Wei et al., NeurIPS 2022) và **ReAct** (Yao et al., ICLR 2023), được tối ưu hóa thành vòng lặp phản hồi tự sửa lỗi 1 bước dựa trên tín hiệu môi trường tương tự **Reflexion** (Shinn et al., NeurIPS 2023) nhưng thay thế bằng *Arithmetic Local Surprise Signal (LSS)* chính xác tới từng đồng VNĐ.
  - Truy xuất mẫu Few-shot động theo ngữ cảnh cửa hàng dựa trên khung **Retrieval-Augmented Generation (RAG)** (Gao et al., 2024).
- **Continual Learning, Nested Learning & Parameter-Efficient Fine-Tuning**:
  - Associative Memory (Hebbian vs. Delta Rule & Omega Rule), Continuum Memory Systems (CMS), Ad-hoc Level Stacking, và bộ tối ưu hóa trực giao đa thang **M3** (Behrouz et al., NeurIPS 2025).
  - Tinh chỉnh trọng số tần số thấp bằng **QLoRA** 4-bit NF4 (Dettmers et al., NeurIPS 2023) kết hợp kỹ thuật *Completion-Only Loss Masking* (Iusztin & Labonne, 2024).

---

## 4. Methodology: The Nested-KIE Architecture
- **4.1. Orientation-Aware Non-Destructive Preprocessing & Two-Stage Vietnamese OCR**
  - EXIF transpose + Coarse 90° orientation detection + Hough Deskew + LAB Illumination Compensation + DBNet/VietOCR.
  - Gom cụm hàng ngang theo tỷ lệ chồng lấp trục dọc ($\text{overlap}_y \ge 0.45 \min(h_1, h_2)$), tự động chèn vạch ngăn cột `' | '` khi $\Delta x$ lớn và lượng tử hóa tọa độ $[0, 1000]^4$ kiểu LMDX.
- **4.2. Formalizing Hybrid KIE under Nested Learning (NSAM, Eq. 20 & Eq. 27)**
  - Trình bày minh bạch ranh giới giữa **Non-Parametric System-Level NL** (Fast Regex + Unextracted Evidence Scan, CMS Dynamic Few-shot RAG, Reflexion-style LSS Retry) và **Parametric NL** (Delta-Rule Matrix, M3/DGD, QLoRA Completion-Only SFT).
- **4.3. Delta-Rule & Omega-Rule Continuum Memory System (CMS)**
  - Ma trận $M_t = M_{t-1}(I - \eta_t k_t k_t^\top) + \eta_t v_t k_t^\top$ (Eq. 65) và mở rộng cửa sổ cục bộ *Omega Rule* (Eq. 68) cho lô hóa đơn cùng chuỗi cửa hàng, kết hợp tìm kiếm lai $0.70 \times \text{Cosine}(\text{3-gram}) + 0.30 \times \langle M_t k_q, v_{\text{ep}} \rangle$ kèm khóa chống rò rỉ `exclude_near_exact=True`.
- **4.4. Arithmetic Local Surprise Signal (LSS) & Verified Anchor Fusion**
  - Định nghĩa hàm kiểm định kế toán: $\sum \text{item\_total} = \text{subtotal}$, $\text{subtotal} - \text{discount} + \text{VAT} = \text{total\_cost}$, và *Unextracted Evidence Scan* (`MISSING_DETECTED_FIELD`).
  - Cơ chế tự sửa lỗi 1 bước (*Zero-Overhead Deterministic Reflexion*) và cổng chống ảo giác 3 lớp (*XML Context Isolation*, *OCR-Grounding Gate*, *Verified Anchor Fusion* từ Regex vào đầu ra LLM).
- **4.5. Slow-Level Parametric Consolidation (QLoRA + Completion-Only Masking + M3)**
  - Khởi tạo từ Qwen2.5 pre-trained (*Ad-hoc Level Stacking*, Section 7.3) với 4-bit NF4 QLoRA trên đủ 7 module (`q/k/v/o/gate/up/down_proj`), áp dụng *Completion-Only Loss Masking* (`label = -100` trên toàn bộ User OCR Prompt) và chuẩn hóa số nguyên VNĐ tuyệt đối.

---

## 5. Experimental Setup & Benchmarks
- **Benchmark 1 — `MC-OCR 2021` (Held-out Test, $N=230$ ảnh thực tế, loại 19 mẫu rỗng)**: Đánh giá 4 trường chuẩn (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`), CER/WER, độ trễ & token.
- **Benchmark 2 — `VN-Receipt-12F` ($N \ge 50$ hóa đơn thực tế gán nhãn đủ 12 trường)**: Đánh giá `12-Field Micro/Macro F1`, `Item Line-F1`, `Math Error Rate`, `Hallucination Rate`.
- **Benchmark 3 — Continual Domain Adaptation ($T_1 \to T_2 \to T_3$)**: Đánh giá `Avg Acc`, `Forgetting`, `BWT` giữa SGD, Momentum, DGD, M3 (đã chuẩn hóa `m3_lr`).

---

## 6. Results & Ablation Study (Khuôn mẫu bảng chuẩn IEEE/NeurIPS)
- **Table 1**: OCR & Preprocessing Benchmark (Tesseract Raw vs +Prep vs +AutoOrient vs PaddleOCR+VietOCR).
- **Table 2**: Main KIE Comparison trên `MC-OCR 2021` ($N=230$) và `VN-Receipt-12F` (Regex B1, LLM Zero-shot, LLM CMS Few-shot, LLM CMS+LSS, Hybrid Nested-KIE, QLoRA).
- **Table 3**: Component Ablation (theo mẫu Table 6 của Behrouz et al., 2025): `Full Nested-KIE`, `w/o Auto-Orient`, `w/o CMS`, `w/o LSS`, `w/o Anchor Fusion`, `w/o Hybrid Router`.
- **Table 4**: Error Analysis (Oracle vs E2E — tách rõ `OCR_CORRUPTION`, `EXTRACTOR_MISS`, `EXTRACTOR_WRONG_VALUE`, `HALLUCINATION`).

---

## 7. Discussion, Limitations & Conclusion
- Thảo luận thẳng thắn về giới hạn: phụ thuộc chất lượng OCR ở ảnh nhòe nặng, đánh đổi *Stability–Plasticity* của M3, và hướng mở rộng sang VLM (Qwen2.5-VL) kết hợp CMS.

---

## Trích dẫn chuẩn (BibTeX)
```bibtex
@inproceedings{behrouz2025nested,
  title     = {Nested Learning: The Illusion of Deep Learning Architecture},
  author    = {Behrouz, Ali and Razaviyayn, Meisam and Zhong, Peilin and Mirrokni, Vahab},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  note      = {arXiv:2512.24695v1}
}

@inproceedings{shinn2023reflexion,
  title     = {Reflexion: Language Agents with Verbal Reinforcement Learning},
  author    = {Shinn, Noah and Cassano, Federico and Gopinath, Ashwin and Narasimhan, Karthik and Yao, Shunyu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  year      = {2023}
}

@article{gao2024ragsurvey,
  title     = {Retrieval-Augmented Generation for Large Language Models: A Survey},
  author    = {Gao, Yunfan and Xiong, Yun and Gao, Xinyu and Jia, Kangxiang and Pan, Jinliu and Bi, Yuxi and Dai, Yi and Sun, Jiawei and Wang, Meng and Wang, Haofen},
  journal   = {arXiv preprint arXiv:2312.10997},
  year      = {2024}
}

@inproceedings{yao2023react,
  title     = {{ReAct}: Synergizing Reasoning and Acting in Language Models},
  author    = {Yao, Shunyu and Zhao, Jeffrey and Yu, Dian and Du, Nan and Shafran, Izhak and Narasimhan, Karthik and Cao, Yuan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023}
}

@inproceedings{wei2022cot,
  title     = {Chain-of-Thought Prompting Elicits Reasoning in Large Language Models},
  author    = {Wei, Jason and Wang, Xuezhi and Schuurmans, Dale and Bosma, Maarten and Ichter, Brian and Xia, Fei and Chi, Ed and Le, Quoc and Zhou, Denny},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  pages     = {24824--24837},
  year      = {2022}
}

@inproceedings{dettmers2023qlora,
  title     = {{QLoRA}: Efficient Finetuning of Quantized {LLMs}},
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  year      = {2023}
}

@article{perot2023lmdx,
  title     = {{LMDX}: Language Model-based Document Information Extraction and Localization},
  author    = {Perot, Vincent and Kang, Kai and Luisier, Florian and Su, Guolong and Sun, Xiaoyu and Boppana, Ramya Sree and Wang, Zilong and Mu, Jiaqi and Zhang, Hao and Hua, Nan},
  journal   = {arXiv preprint arXiv:2309.10952},
  year      = {2023}
}

@book{huyen2025aiengineering,
  title     = {AI Engineering: Building Applications with Foundation Models},
  author    = {Huyen, Chip},
  publisher = {O'Reilly Media},
  year      = {2025},
  isbn      = {9781098166298}
}

@book{iusztin2024llmhandbook,
  title     = {LLM Engineer's Handbook: Master the Art of Engineering Large Language Models from Concept to Production},
  author    = {Iusztin, Paul and Labonne, Maxime},
  publisher = {Packt Publishing},
  year      = {2024}
}
```

# Báo Cáo Nghiên Cứu Khoa Học: Thực Nghiệm Chứng Minh Khung Lý Thuyết Nested Learning

> **Bài báo tham chiếu**: Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025). *Nested Learning: The Illusion of Deep Learning Architecture*. Thirty-Ninth Conference on Neural Information Processing Systems (**NeurIPS 2025**, `arXiv:2512.24695v1`).  
> **Đối tượng thực nghiệm**: Bộ nhớ liên tục (CMS) và thuật toán tối ưu hóa đa thang tần số (M3/DGD) trên dữ liệu hóa đơn bán lẻ Việt Nam.  

---

## 1. Cơ sở Lý thuyết & Động lực Nghiên cứu

Theo Behrouz et al. (NeurIPS 2025), kiến trúc học sâu không phải là một khối hộp đen tĩnh, mà thực chất là **hệ thống bộ nhớ liên kết lồng nhau (Nested Continuum Associative Memories)** vận hành trên nhiều thang tần số thời gian $\mathcal{C}^{(1)} \le \mathcal{C}^{(2)} \le \dots \le \mathcal{C}^{(L)}$.

1. **Cơ chế Khử nhiễu Liên kết (Associative Denoising)**:
   - **Quy tắc Hebbian cổ điển** (Phương trình 64):
     $$M_t = \alpha_t M_{t-1} + \eta_t v_t k_t^\top$$
     Do không có phản hồi triệt tiêu sai số cục bộ, khi các vector đầu vào $k_t$ có độ tương đồng cosine lớn (từ vựng tiếng Việt trùng lặp), ma trận Hebbian gặp hiện tượng nhiễu xuyên âm nghiêm trọng (crosstalk interference), khiến sai số hồi quy $\|M_t k_t - v_t\|_2^2$ tăng mất kiểm soát.
   - **Quy tắc Delta khử nhiễu** (Phương trình 65):
     $$M_t = M_{t-1}(I - \eta_t k_t k_t^\top) + \eta_t v_t k_t^\top$$
     Thành phần $(I - \eta_t k_t k_t^\top)$ thực hiện phép chiếu trực giao trừ đi dự đoán cũ của ma trận, đảm bảo sai số giảm đơn điệu theo cấp số nhân $\mathcal{O}((1-\eta_t)^{2})$ tại mỗi bước cập nhật.

2. **Cơ chế Triệt tiêu Quên lãng Thảm họa (Mitigating Catastrophic Forgetting)**:
   - **Multi-scale Momentum Muon (M3 - Algorithm 1)** tích hợp hai thang tần số: bộ nhớ nhanh $\mathcal{C}^{(1)}=1$ và bộ nhớ chậm $\mathcal{C}^{(2)}=f$, kết hợp với phép trực giao hóa ma trận đa thức Newton-Schulz (Phương trình 44) để giữ gradient trên đa tạp trực giao Stiefel, ngăn chặn sự dịch chuyển làm phá hủy tri thức của các miền hóa đơn đã học.

---

## 2. Kết quả Thực nghiệm 1: Dung lượng Bộ nhớ & Khả năng Khử nhiễu Truy xuất

- **Số lượng mẫu lưu trữ ($N$)**: 30 mẫu hóa đơn (Thực tế và Phỏng thực).
- **Chiều không gian vector ($d$)**: 128.
- **Số vòng cập nhật lặp (Epochs)**: 5.
- **MSE Hồi quy Hebbian cuối cùng**: `2.63959`.
- **MSE Hồi quy Delta Rule cuối cùng**: `0.283675`.
- **MSE Hồi quy Omega Rule (Cửa sổ trượt Eq. 68) cuối cùng**: `0.265565`.
- **Tỷ lệ Giảm Sai số Hồi quy (Delta vs Hebbian)**: **`89.25%`**.
- **Tỷ lệ Giảm Sai số Hồi quy (Omega vs Hebbian)**: **`89.94%`**.

### Bảng Đánh giá Truy xuất Dưới Nhiễu Gaussian (Retrieval Accuracy vs Noise)

| Độ lệch chuẩn Nhiễu ($\sigma$) | Hebbian Top-1 | Hebbian Top-3 | Delta Rule Top-1 | Delta Rule Top-3 | **Delta+Omega Top-1** | **Delta+Omega Top-3** | Cải thiện Top-1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\sigma = 0.0$ | 13.3% | 33.3% | 60.0% | 70.0% | **60.0%** | **70.0%** | **+46.7%** |
| $\sigma = 0.05$ | 15.6% | 26.7% | 55.6% | 66.7% | **58.9%** | **66.7%** | **+43.3%** |
| $\sigma = 0.1$ | 22.2% | 31.1% | 58.9% | 70.0% | **58.9%** | **70.0%** | **+36.7%** |
| $\sigma = 0.2$ | 18.9% | 30.0% | 56.7% | 73.3% | **57.8%** | **73.3%** | **+38.9%** |
| $\sigma = 0.3$ | 15.6% | 25.6% | 50.0% | 65.6% | **48.9%** | **65.6%** | **+34.4%** |

> [!NOTE]
> **Nhận xét Thực nghiệm 1**: Khi không có nhiễu ($\sigma=0$), Delta Rule đạt độ chính xác truy xuất Top-1 60.0%, vượt trội so với Hebbian (13.3%) do Hebbian bị nhiễu xuyên âm giữa các mẫu hóa đơn có từ vựng tương đồng. Khi mức nhiễu tăng đến $\sigma=0.3$, Delta Rule vẫn duy trì Top-3 vượt trội, chứng minh đặc tính kháng nhiễu lý thuyết của Phương trình 65.

---

## 3. Kết quả Thực nghiệm 2: Học Thích nghi Liên tục & Triệt tiêu Quên lãng Thảm họa

- **Chuỗi miền hóa đơn**: Siêu thị ($T_1$) $\longrightarrow$ Nhà hàng/F&B ($T_2$) $\longrightarrow$ Hiệu thuốc ($T_3$).
- **Số epoch trên mỗi nhiệm vụ**: 15.

### Bảng Tổng hợp Chỉ số Continual Learning

| Thuật toán Tối ưu | Acc Miền 1 ($T_1$) | Acc Miền 2 ($T_2$) | Acc Miền 3 ($T_3$) | **Acc Trung bình ($\bar{A}$)** | **Tỷ lệ Quên (Forgetting $\downarrow$)** | **Backward Transfer (BWT $\uparrow$)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard_SGD | 40.0% | 60.0% | 100.0% | 66.7% | 50.0% | -50.0% |
| Standard_Momentum | 40.0% | 20.0% | 100.0% | 53.3% | 70.0% | -70.0% |
| Delta_Gradient_Descent | 40.0% | 20.0% | 100.0% | 53.3% | 70.0% | -70.0% |
| **MultiScale_Muon_M3** | 80.0% | 20.0% | 80.0% | **60.0%** | **30.0%** | **-30.0%** |

> [!IMPORTANT]
> **Kết luận Khoa học Thực nghiệm 2 (Tự động đối chiếu từ bảng số liệu)**:
> 1. **Độ chính xác trung bình cao nhất ($\bar{A}$)**: `Standard_SGD` đạt **66.7%**.
> 2. **Tỷ lệ quên thấp nhất (Forgetting $\downarrow$)**: `MultiScale_Muon_M3` đạt **30.0%** (so với `Standard_SGD`: 50.0%).
> 3. **Đánh giá M3 & DGD**: `MultiScale_Muon_M3` đạt $\bar{A} = 60.0\%$, Forgetting $= 30.0\%$; `Delta_Gradient_Descent` đạt $\bar{A} = 53.3\%$, Forgetting $= 70.0\%$. Kết quả thể hiện rõ sự đánh đổi *Stability–Plasticity* khi điều chỉnh tốc độ học nội tại giữa bộ nhớ nhanh và bộ nhớ chậm.

---
*Báo cáo được khởi tạo tự động bởi `scripts/run_nested_learning_experiments.py`.*
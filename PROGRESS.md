# NHẬT KÝ TIẾN ĐỘ DỰ ÁN (PROGRESS)

**Ngày hoàn thành:** 2026-11-27  
**Môi trường kiểm chứng hiện tại:** Windows 64-bit, AMD Ryzen 5 7535HS (12 luồng), khoảng 7,3 GiB RAM khả dụng, NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB VRAM), Python 3.11.9, PyTorch 2.6.0+cu124.

---

## Trạng thái tổng thể: HOÀN THÀNH 14/14 GIAI ĐOẠN ✅

---

## Nhật ký chi tiết từng giai đoạn

### Giai đoạn 1: Phân tích yêu cầu và thiết kế kiến trúc ✅
- **Hoàn thành:** Khảo sát phần cứng & Python 3.10, cài đặt toàn bộ thư viện khoa học dữ liệu và PyTorch CUDA 12.4, khởi tạo cấu trúc thư mục module chuẩn, viết `configs/config.yaml`, `requirements.txt`, `.gitignore`, `src/utils/*`, `main.py`, `ROADMAP.md`, `PROGRESS.md`.
- **Kiểm thử:** Import toàn bộ 15+ thư viện thành công, xác nhận `torch.cuda.is_available() == True` (RTX 3050).

### Giai đoạn 2: Thu thập, kiểm tra và phân tích dữ liệu (EDA) ✅
- **Hoàn thành:** Tải trực tiếp Dry Bean Dataset từ UCI (ID 602), tạo `src/preprocessing/loader.py` và `src/preprocessing/eda.py`.
- **Phát hiện thực nghiệm quan trọng:**
  - Tổng 13.611 mẫu × 17 cột, **0 giá trị thiếu**, **0 xung đột nhãn**, nhưng tồn tại **68 bản ghi trùng lặp hoàn toàn**.
  - Mất cân bằng lớp tỷ lệ **6.79:1** (`DERMASON` 3.546 vs `BOMBAY` 522) → xác nhận chọn **Macro-F1** làm độ đo ưu tiên.
  - **Kiểm chứng toán học trực tiếp công thức UCI:** phát hiện `ShapeFactor2 = Area / MajorAxisLength³` (sai số cực đại `1.006e-16`), sửa đồng bộ trong tài liệu metadata và bộ trích xuất OpenCV.
- **Sản phẩm:** 7 biểu đồ EDA 300 DPI (`results/figures/eda_*.png`), `results/metrics/eda_summary.json`, bảng thống kê mô tả & tương quan `results/tables/eda_*.csv`.

### Giai đoạn 3: Tiền xử lý dữ liệu ✅
- **Hoàn thành:** `src/preprocessing/pipeline.py` (`DataPreprocessor`). Loại 68 dòng trùng lặp trước khi chia còn 13.543 mẫu duy nhất → Stratified 80/20 Split (`10.834` Train / `2.709` Test, `seed=42`) → sinh cố định `data/processed/cv_folds.json` (Stratified 5-Fold) → fit `StandardScaler` duy nhất trên tập Train và lưu `saved_models/preprocessor.joblib`.
- **Kiểm thử:** Unit test `test_processed_splits_no_leakage_and_stratification` xác nhận 0 mẫu chung giữa Train/Test, tỷ lệ phân tầng sai lệch <0.3%, `mean(X_train_scaled) ≈ 0`, `std ≈ 1`.

### Giai đoạn 4–8: Tự cài đặt 4 thuật toán ML & xây dựng PyTorch MLP ✅
- **Các file đã tạo:** `src/algorithms/base.py`, `knn.py`, `svm.py`, `decision_tree.py`, `random_forest.py`, `mlp.py`, `src/feature_extraction/bean_extractor.py`, `src/evaluation/metrics.py`.
- **Sự cố thực tế phát hiện và xử lý trung thực:**
  1. `pytest 9.x` gặp lỗi tương thích `NodeId._str_cache` trên CPython `3.10.0` → ghim `pytest==8.3.5` trong `requirements.txt`, toàn bộ unit test chạy sạch.
  2. Trong lần chạy SVM đầu tiên (`max_iter=1500`, `coef0=0.0`), SMO trên Linear Kernel ở `C=10, 100` bị dao động bước lớn chưa hội tụ (CV F1 tụt xuống 55% và 15%). Nguyên nhân được chẩn đoán định lượng (hạt nhân tuyến tính không bị chặn gây bước nhảy $\alpha$ chạm trần $C=100$). Đã nâng cấp nhánh Linear Kernel bằng bộ giải **SciPy L-BFGS-B vector hóa** (bài toán gốc L2-SVM kèm khôi phục KKT dual $\alpha_i$, Support Vectors và lề hình học), đặt `coef0=1.0` cho Polynomial Kernel và nâng `max_iter=3000` cho SMO phi tuyến. Sau nâng cấp, Linear Kernel `C=0.1..100` hội tụ trong `<0.55s/fold` đạt `92.94%–93.51%` CV Macro-F1 và Polynomial `deg=3` đạt `94.38%` CV Macro-F1.

### Giai đoạn 9: Kiểm thử và đối chiếu Scikit-learn ✅
- **Unit Test:** `python -m pytest -v tests/` → **15/15 PASSED** (thời gian phụ thuộc phần cứng).
- **Đối chiếu Scikit-learn (`results/tables/sklearn_verification.csv`):**
  - KNN: trùng khớp **100.00%** (`92.66%` Acc / `93.80%` F1).
  - SVM (RBF OvR vs SVC): trùng khớp **98.66%** (`93.31%` vs `93.35%` Acc; `94.60%` vs `94.43%` F1).
  - Decision Tree: trùng khớp **99.26%** (`90.86%` vs `90.91%` Acc).
  - Random Forest: trùng khớp **97.78%** (`92.62%` vs `92.89%` Acc).

### Giai đoạn 10 & 11: Thực nghiệm 5-Fold CV, đánh giá Test & trực quan hóa 300 DPI ✅
- **Tổng số cấu hình thực nghiệm:** **168 cấu hình** × 5 folds = **840 lượt huấn luyện CV** (`KNN: 35`, `SVM: 33`, `DT: 43`, `RF: 29`, `MLP: 28`).
- **Quy trình MLP được siết chặt:** Mỗi outer fold giữ riêng để chấm điểm; MLP tạo validation phân tầng nội bộ trong phần train của fold để Early Stopping. Thống kê loss/accuracy trên CUDA được cộng dồn trên thiết bị và chỉ chuyển về CPU mỗi epoch.
- **Kết quả cuối cùng trên tập Test độc lập (`N = 2.709`):**
  - **MLP (PyTorch CUDA):** **Acc `92.62%`, Macro-F1 `93.63%` (cao nhất)**, **ROC-AUC `0.9953` (cao nhất)**, CV Macro-F1 `94.30% ± 0.35%`, **Infer `0.00174 ms/mẫu` (nhanh nhất)**.
  - **SVM:** Acc `92.14%`, Macro-F1 `93.13%`, ROC-AUC `0.9932`, **CV Macro-F1 `94.38% ± 0.49%` (cao nhất)**.
  - **Random Forest:** Acc `92.06%`, Macro-F1 `93.21%`, ROC-AUC `0.9934`, OOB `92.42%`.
  - **KNN:** Acc `91.92%`, Macro-F1 `93.09%`, ROC-AUC `0.9912` (ablation không chuẩn hóa tụt -20.67% Macro-F1).
  - **Decision Tree:** Acc `90.22%`, Macro-F1 `91.32%`, ROC-AUC `0.9745` (kiểm chứng bất biến chuẩn hóa khớp chính xác tới 16 chữ số).
- **Trực quan hóa:** Xuất đủ **25 biểu đồ PNG độ phân giải 300 DPI** (7 EDA + 18 thực nghiệm/so sánh) trong `results/figures/`.

### Giai đoạn 12, 13 & 14: Ứng dụng Streamlit, 8 Notebooks, Báo cáo Word & Nghiệm thu ✅
- **Ứng dụng minh họa:** `app/app.py` (6 trang tiếng Việt, dự đoán 1 mẫu/CSV, so sánh 5 mô hình, trích xuất ảnh OpenCV kèm cảnh báo tương thích tỷ lệ UCI).
- **8 Jupyter Notebooks:** Đã xây dựng và thực thi trực tiếp thành công toàn bộ 8 notebook (`notebooks/01_*.ipynb` → `08_*.ipynb`).
- **Báo cáo khoa học Word & Tài liệu bảo vệ:** `reports/Bao_Cao_Khoa_Hoc_Phan_Loai_Giong_Dau.docx` (6 chương chuẩn khoa học, 100% số liệu & biểu đồ trích trực tiếp từ thực nghiệm), `docs/ALGORITHM_PRINCIPLES.md`, `docs/DEFENSE_QA.md`, `README.md`.
- **Lỗi tồn tại:** Không còn lỗi chặn nghiệm thu. Ghi nhận minh bạch hạn chế miền ảnh thực tế của OpenCV (chưa đánh giá định lượng trên tập ảnh thực địa riêng).

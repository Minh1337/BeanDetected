# NHẬT KÝ TIẾN ĐỘ DỰ ÁN (PROGRESS)

**Ngày cập nhật & tái lập toàn diện:** 2026-12-30  
**Môi trường kiểm chứng hiện tại:** Google Colab (All-in-One Notebook hỗ trợ CPU/T4 GPU) & Windows 64-bit, CPU 12 luồng (AMD Ryzen 5 7535HS), Python 3.12.10 (`.venv`, đồng bộ với GitHub Actions CI), PyTorch 2.15.0+cpu, Scikit-learn 1.7.2, Streamlit 1.67.0.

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

### Giai đoạn 4–8: Tự cài đặt 3 thuật toán ML (KNN, SVM, Random Forest) & xây dựng PyTorch MLP ✅
- **Các file đã tạo:** `src/algorithms/base.py`, `knn.py`, `svm.py`, `decision_tree.py` *(bộ học cơ sở CART nội bộ cho Random Forest)*, `random_forest.py`, `mlp.py`, `src/feature_extraction/bean_extractor.py`, `src/evaluation/metrics.py`.
- **Sự cố thực tế phát hiện và xử lý trung thực:**
  1. `pytest 9.x` gặp lỗi tương thích `NodeId._str_cache` trên CPython `3.10.0` → ghim `pytest==8.3.5` trong `requirements.txt`, toàn bộ unit test chạy sạch.
  2. Trong lần chạy SVM đầu tiên (`max_iter=1500`, `coef0=0.0`), SMO trên Linear Kernel ở `C=10, 100` bị dao động bước lớn chưa hội tụ (CV F1 tụt xuống 55% và 15%). Nguyên nhân được chẩn đoán định lượng (hạt nhân tuyến tính không bị chặn gây bước nhảy $\alpha$ chạm trần $C=100$). Đã nâng cấp nhánh Linear Kernel bằng bộ giải **SciPy L-BFGS-B vector hóa** (bài toán gốc L2-SVM kèm khôi phục KKT dual $\alpha_i$, Support Vectors và lề hình học), đặt `coef0=1.0` cho Polynomial Kernel và nâng `max_iter=3000` cho SMO phi tuyến. Sau nâng cấp, Linear Kernel `C=0.1..100` hội tụ trong `<0.55s/fold` đạt `92.94%–93.51%` CV Macro-F1 và Polynomial `deg=3` đạt `94.38%` CV Macro-F1.

### Giai đoạn 9: Kiểm thử và đối chiếu Scikit-learn ✅
- **Unit Test:** `python -m pytest -v tests/` → **16/16 PASSED** (bổ sung kiểm thử batch rỗng, chẩn đoán hội tụ SVM, tải an toàn `weights_only=True` cho MLP, và đa dạng Feature Importance của Random Forest).
- **Đối chiếu Scikit-learn (`results/tables/sklearn_verification.csv`):**
  - KNN: trùng khớp **100.00%** (`92.66%` Acc / `93.80%` F1).
  - SVM (RBF OvR vs SVC): trùng khớp **98.66%** (`93.31%` vs `93.35%` Acc; `94.60%` vs `94.43%` F1).
  - Random Forest: trùng khớp **97.78%** (`92.62%` vs `92.89%` Acc).

### Giai đoạn 10 & 11: Thực nghiệm 5-Fold CV (4 mô hình), đánh giá Test & trực quan hóa 300 DPI ✅
- **Tổng số cấu hình thực nghiệm duy nhất (đã khử lặp lưới tuning):** **117 cấu hình duy nhất** × 5 folds = **585 lượt huấn luyện CV** (`KNN: 35`, `SVM: 33`, `RF: 26`, `MLP: 23`, chạy tái lập `random_seed = 42`).
- **Cải tiến kỹ thuật trong đợt tái lập toàn diện:**
  - **SVM:** Theo dõi `cv_converged_rate` trong 5-Fold CV, ưu tiên cấu hình hội tụ >= 95% và đặt `max_iter=15000` cho mô hình cuối → `RBF (C=10, gamma='scale')` hội tụ **100% (7/7 lớp OvR)**, vượt baseline trên Test và khôi phục `BOMBAY = 100.00%`.
  - **Random Forest:** Bỏ `log2` bị trùng `sqrt=4` trên 16 đặc trưng, khảo sát `max_features ∈ {sqrt, 6, 8}` đối chiếu với Bagging thuần (`all=16`), giữ nguyên tắc Random Feature Selection (`max_features=8`) → toàn bộ 16/16 đặc trưng có MDI Feature Importance dương (hết hiện tượng 3 đặc trưng bằng 0).
  - **MLP:** Tối ưu mini-batch trực tiếp bằng tensor indexing cho cả CPU/GPU (tương thích T4 GPU trên Google Colab), khử lặp 6 lần cấu hình baseline bằng cache CV, truyền đúng `patience` & `weight_decay`, dùng `weights_only=True` khi tải checkpoint.
  - **Đo kích thước mô hình công bằng:** Thay chỉ số process RSS bằng `Model Size (MB)` đo trực tiếp trên artifact đã lưu (`0.055 MB` đến `13.698 MB`), kiểm chứng trực tiếp bảng độ phức tạp bộ nhớ lý thuyết.
- **Kết quả cuối cùng của 4 mô hình trên tập Test độc lập (`N = 2.709`):**
  - **SVM (RBF OvR, 7/7 hội tụ):** **Acc `92.40%` (đồng hạng 1), Macro-F1 `93.48%` (cao nhất)**, ROC-AUC `0.9928`, CV Macro-F1 `94.35% ± 0.43%`, Size `1.143 MB`.
  - **MLP (PyTorch):** **Acc `92.40%` (đồng hạng 1)**, Macro-F1 `93.38%`, **ROC-AUC `0.9952` (cao nhất)**, **CV Macro-F1 `94.36% ± 0.56%` (cao nhất)**, **Infer `0.00068 ms/mẫu` (nhanh nhất)**, **Size `0.055 MB` (nhỏ nhất)**.
  - **KNN (NumPy):** Acc `91.92%`, Macro-F1 `93.09%`, ROC-AUC `0.9912`, **Train `0.002 s` (nhanh nhất)** (ablation không chuẩn hóa tụt -20.67% Macro-F1).
  - **Random Forest (OOB):** Acc `91.73%`, Macro-F1 `92.93%`, ROC-AUC `0.9911`, CV Macro-F1 `93.89% ± 0.51%`, OOB Train `92.49%`, Size `13.698 MB`.
- **Trực quan hóa:** Xuất đủ **23 biểu đồ PNG độ phân giải 300 DPI** (7 EDA + 16 biểu đồ 4 mô hình lưới `2×2` tối ưu A4) trong `results/figures/`.

### Giai đoạn 12, 13 & 14: Google Colab All-in-One, Ứng dụng Streamlit, Notebooks & Báo cáo Word ✅
- **Google Colab All-in-One:** `notebooks/Dry_Bean_Classification_Google_Colab.ipynb` chứa toàn bộ mã nguồn 4 mô hình + tiền xử lý + EDA + kiểm chứng Sklearn + 5-Fold CV + đánh giá Test + OpenCV, tự tải dataset UCI ID 602, chạy độc lập bằng 1 cú bấm *Run All* trên Colab (CPU/GPU).
- **7 Notebooks chuyên đề:** `notebooks/01_data_analysis.ipynb` → `07_model_comparison.ipynb` (đã thực thi có đầu ra, tích hợp tự động clone repo khi mở trên Colab).
- **Ứng dụng minh họa:** `app/app.py` (6 trang tiếng Việt, 4 mô hình, Streamlit 1.67+, OpenCV + Watershed kèm cảnh báo tỷ lệ UCI).
- **Báo cáo khoa học Word & Tài liệu bảo vệ:** `reports/Bao_Cao.docx` (chuẩn mẫu Google Docs `ML - Report Outline`, 6 mục + Phụ lục, A4, Times New Roman `12 pt`, dãn dòng `1.5`, 23 biểu đồ toàn khổ `16,0 cm`, đính kèm link Google Colab & GitHub), `docs/ALGORITHM_PRINCIPLES.md`, `docs/DEFENSE_QA.md`, `README.md`.
- **Lỗi tồn tại:** Không còn lỗi chặn nghiệm thu. Đã xóa `data/images/Microsoft.Services.Store.winmd` và thêm `*.lnk` vào `.gitignore`. Ghi nhận minh bạch hạn chế miền ảnh thực tế của OpenCV (chưa đánh giá định lượng trên tập ảnh thực địa riêng).

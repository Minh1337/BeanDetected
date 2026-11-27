# PHÂN LOẠI CÁC GIỐNG ĐẬU BẰNG ĐẶC TRƯNG HÌNH ẢNH (DRY BEAN CLASSIFICATION)

[![Tests](https://github.com/Minh1337/BeanDetected/actions/workflows/tests.yml/badge.svg)](https://github.com/Minh1337/BeanDetected/actions/workflows/tests.yml)

Dự án nghiên cứu khoa học cấp đại học triển khai hoàn chỉnh **4 thuật toán Machine Learning tự cài đặt từ đầu** (`KNN`, `SVM`, `Decision Tree`, `Random Forest`) và **1 mô hình Deep Learning (`MLP` với PyTorch)** trên bộ dữ liệu chính thức **Dry Bean Dataset – UCI Machine Learning Repository (ID: 602)**.

---

## 1. Tổng quan kết quả thực nghiệm (Tập Test độc lập, `N = 2.709`, Zero Data Leakage)

| Thuật toán | Accuracy | Precision Macro | Recall Macro | Macro-F1 | Weighted-F1 | ROC-AUC (OvR) | 5-Fold CV Macro-F1 | Train Time | Infer Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **KNN** *(tự code NumPy)* | 91.92% | 93.34% | 92.94% | 93.09% | 91.93% | 0.9912 | 93.74% ± 0.42% | **0.001 s** | 0.492 s |
| **SVM** *(tự code SMO/L-BFGS OvR)* | 92.14% | 93.32% | 92.96% | 93.13% | 92.16% | 0.9932 | **94.38% ± 0.49%** | 8.361 s | 0.201 s |
| **Decision Tree** *(tự code CART)* | 90.22% | 91.41% | 91.26% | 91.32% | 90.21% | 0.9745 | 92.65% ± 0.75% | 0.427 s | **0.001 s** |
| **Random Forest** *(tự code OOB)* | 92.06% | 93.31% | 93.12% | 93.21% | 92.07% | 0.9934 | 93.84% ± 0.66% | 46.817 s | 0.149 s |
| **MLP** *(Deep Learning PyTorch)* | **92.62%** | **93.62%** | **93.65%** | **93.63%** | **92.63%** | **0.9953** | 94.30% ± 0.35% | 8.127 s | 0.005 s |

### Kiểm chứng tính đúng đắn với Scikit-learn (trên cùng Fold 0 tập Train)
- **KNN:** Trùng khớp dự đoán **100.00%** (`92.66%` vs `92.66%`).
- **SVM (RBF OvR vs Sklearn SVC):** Trùng khớp **98.66%** (`94.60%` vs `94.43%` Macro-F1; sai khác tự nhiên giữa OvR 7 bộ và OvO 21 bộ).
- **Decision Tree:** Trùng khớp **99.26%** (`90.86%` vs `90.91%`).
- **Random Forest:** Trùng khớp **97.78%** (`92.62%` vs `92.89%`).
- **Unit Test (Pytest):** **15/15** ca kiểm thử vượt qua (`tests/`).

Trong 5-Fold CV, MLP tách thêm một tập validation phân tầng từ phần train của từng fold để Early Stopping và chọn checkpoint. Fold validation bên ngoài chỉ dùng để chấm điểm cấu hình, tránh dùng cùng dữ liệu vừa chọn epoch vừa báo cáo điểm CV. Sau khi chọn siêu tham số bằng CV, mô hình cuối được đánh giá một lần trên tập Test độc lập.

Điểm đầu ra SVM được chuẩn hóa softmax từ decision margin để xếp hạng lớp; chúng không phải xác suất đã hiệu chuẩn. ROC-AUC của SVM vì vậy được tính từ các score xếp hạng này.

---

## 2. Cấu trúc thư mục dự án

```text
BeanDetected/
├── .github/workflows/tests.yml       # CI chạy Pytest trên Windows
├── configs/config.yaml              # Cấu hình toàn dự án (seed, đường dẫn, lưới tham số)
├── data/
│   ├── raw/                         # Dữ liệu gốc UCI (Dry_Bean_Dataset.xlsx & .csv)
│   ├── processed/                   # train/test raw & scaled, cv_folds.json, preprocessor.joblib
│   └── images/                      # Ảnh kiểm chuẩn minh họa OpenCV
├── src/
│   ├── preprocessing/               # loader.py, eda.py, pipeline.py (chống Data Leakage)
│   ├── algorithms/                  # base.py, knn.py, svm.py, decision_tree.py, random_forest.py, mlp.py
│   ├── feature_extraction/          # bean_extractor.py (phân đoạn & 16 đặc trưng OpenCV)
│   ├── training/                    # experiment_runner.py (Stratified 5-Fold CV + Learning Curves)
│   ├── evaluation/                  # metrics.py (Accuracy, Macro-F1, CM, ROC-AUC OvR)
│   ├── visualization/               # plots.py (xuất 18+ biểu đồ 300 DPI)
│   └── utils/                       # config.py, logger.py, seed.py, io_utils.py
├── experiments/                     # Kết quả 5-Fold CV thô của 168 cấu hình (*.csv)
├── saved_models/                    # 5 mô hình tốt nhất + preprocessor.joblib
├── results/
│   ├── metrics/                     # JSON kết quả EDA, tiền xử lý, Test, ROC, Learning Curves
│   ├── tables/                      # Bảng tổng hợp CSV phục vụ báo cáo
│   ├── figures/                     # 25 biểu đồ khoa học PNG 300 DPI (7 EDA + 18 thực nghiệm)
│   └── logs/                        # Nhật ký chạy pipeline
├── notebooks/                       # 8 Jupyter Notebooks đã thực thi có đầy đủ đầu ra
├── app/app.py                       # Ứng dụng minh họa tiếng Việt Streamlit + OpenCV
├── reports/                         # Báo cáo khoa học Word (.docx) đầy đủ 6 chương
├── docs/                            # ALGORITHM_PRINCIPLES.md & DEFENSE_QA.md
├── tests/                           # 15 Unit Tests bằng Pytest
├── scripts/                         # Script làm mới MLP, sinh notebooks và báo cáo Word
├── main.py                          # CLI chạy toàn bộ hoặc từng giai đoạn pipeline
├── requirements.txt
├── ROADMAP.md
└── PROGRESS.md
```

---

## 3. Hướng dẫn cài đặt và chạy dự án

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```
*(Khuyến nghị cài PyTorch hỗ trợ CUDA nếu có GPU NVIDIA; mã nguồn tự động chọn GPU nếu sẵn sàng và lùi về CPU an toàn.)*

### Bước 2: Chạy kiểm thử đơn vị (Unit Tests)
```bash
python -m pytest -v tests/
```

### Bước 3: Tái lập toàn bộ pipeline thực nghiệm (`random_seed = 42`)
```bash
# Chạy từng giai đoạn riêng lẻ:
python main.py --stage eda          # Khám phá dữ liệu & 7 biểu đồ EDA (300 DPI)
python main.py --stage preprocess   # Tiền xử lý chống Leakage, 80/20 split & 5-Fold CV
python main.py --stage verify       # Đối chiếu 4 thuật toán tự code với Scikit-learn
python main.py --stage train        # 5-Fold CV tuning (168 cấu hình) + đánh giá Test
python main.py --stage visualize    # Xuất 18 biểu đồ thực nghiệm 300 DPI

# Hoặc chạy toàn bộ đầu-cuối:
python main.py --stage all
```

### Bước 4: Khởi chạy ứng dụng minh họa Streamlit (tiếng Việt)
```bash
python -m streamlit run app/app.py
```

### Bước 5: Xuất lại báo cáo khoa học Word (`.docx`) và Jupyter Notebooks
```bash
python scripts/build_notebooks.py
python scripts/execute_notebooks.py
python scripts/build_word_report.py
```

Để chỉ làm mới thí nghiệm MLP sau khi thay đổi quy trình huấn luyện, chạy `python scripts/rerun_mlp_and_refresh.py`; lệnh này cập nhật kết quả CV, đánh giá Test, learning curves, bảng và biểu đồ liên quan.

---

## 4. Sản phẩm bàn giao chính
1. **Báo cáo khoa học Word 6 chương:** `reports/Bao_Cao_Khoa_Hoc_Phan_Loai_Giong_Dau.docx`
2. **Tài liệu nguyên lý toán học 5 thuật toán:** `docs/ALGORITHM_PRINCIPLES.md`
3. **Bộ 13 câu hỏi & trả lời bảo vệ:** `docs/DEFENSE_QA.md`
4. **8 Jupyter Notebooks đã chạy:** `notebooks/01_data_analysis.ipynb` → `08_model_comparison.ipynb`
5. **25 biểu đồ khoa học 300 DPI:** `results/figures/`
6. **Ứng dụng Streamlit tiếng Việt tích hợp OpenCV:** `app/app.py`
7. **Bộ Unit Test Pytest:** `tests/`

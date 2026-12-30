# PHÂN LOẠI 7 GIỐNG ĐẬU KHÔ BẰNG ĐẶC TRƯNG HÌNH ẢNH (DRY BEAN CLASSIFICATION)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Minh1337/BeanDetected/blob/main/Dry_Bean_CoBan_Colab.ipynb)

Bài tập lớn môn **Học máy và Học sâu** — Khoa Công nghệ Thông tin, Trường Đại học Sư phạm Hà Nội.

- **Nhóm thành viên:** Nguyễn Công Minh (`735105069`), Tống Văn Huy (`735105044`), Nguyễn Bá Lương (`735105062`), Nguyễn Duy Lương (`735105063`).
- **Bộ dữ liệu:** Dry Bean Dataset – UCI Machine Learning Repository (`ID: 602`, `13.611` mẫu gốc / `13.543` mẫu sau xóa trùng lặp, `16` đặc trưng hình học, `7` giống đậu).
- **Cách tiếp cận:** Đơn giản, dễ hiểu, sử dụng 100% các thuật toán có sẵn từ thư viện chuẩn **`scikit-learn`**:
  1. **KNN** (`KNeighborsClassifier`)
  2. **SVM** (`SVC`)
  3. **Random Forest** (`RandomForestClassifier`)
  4. **MLP – Mạng nơ-ron đa tầng** (`MLPClassifier`)

---

## 1. Chạy nhanh trên Google Colab (1-click)

1. Nhấn vào nút **Open in Colab** ở đầu trang (hoặc mở trực tiếp [Dry_Bean_CoBan_Colab.ipynb](https://colab.research.google.com/github/Minh1337/BeanDetected/blob/main/Dry_Bean_CoBan_Colab.ipynb)).
2. Chọn **Runtime → Run all** để chạy trọn gói từ tải dữ liệu UCI, khám phá dữ liệu (EDA + PCA 2D), tiền xử lý, thử nghiệm tham số bằng 5-Fold CV đến đánh giá và vẽ biểu đồ (chỉ mất ~1 phút trên CPU thông thường).

---

## 2. Chạy ứng dụng Demo trình diễn trên Localhost (Streamlit)

Ứng dụng demo tách riêng trong `demo_app.py` (không làm thay đổi notebook), gồm 5 màn hình: Tổng quan, EDA tương tác (Plotly), So sánh 4 mô hình, Dự đoán 1 mẫu / file CSV, và Minh họa tách hạt nhận diện ảnh bằng OpenCV.

```bash
pip install -r requirements.txt
python -m streamlit run demo_app.py
```
Sau khi chạy, mở trình duyệt tại **`http://localhost:8501`** *(tự động tải dữ liệu UCI nếu chưa có file CSV cục bộ)*.

---

## 3. Kết quả thực nghiệm (Tập Test độc lập, `N = 2.709`, `random_state = 42`)

| Mô hình (`scikit-learn`) | Tham số tốt nhất (5-Fold CV) | Accuracy | Precision | Recall | Macro-F1 | Train | Dự đoán |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | `n_neighbors=15, weights='distance'` | 91,55% | 93,02% | 92,65% | 92,79% | **0,001 s** | 0,0284 s |
| **SVM** | `kernel='rbf', C=10` | **92,36%** | **93,56%** | 93,40% | **93,47%** | 0,280 s | 0,2475 s |
| **Random Forest** | `n_estimators=100, max_depth=20` | 91,92% | 93,09% | 92,86% | 92,96% | 0,882 s | 0,0237 s |
| **MLP** | `hidden_layer_sizes=(64, 32), relu, adam` | 92,28% | 93,37% | **93,44%** | 93,39% | 1,016 s | **0,0011 s** |

- **Tiền xử lý:** Loại bỏ `68` dòng trùng lặp, chia `80/20` giữ tỷ lệ lớp (`stratify=y`), chuẩn hóa `StandardScaler` (chỉ `fit` trên tập Train). Thử nghiệm bỏ chuẩn hóa trên KNN (`K = 7`) làm Macro-F1 tụt từ `93,61%` xuống `73,33%`.
- **Phân tích lỗi:** Giống `BOMBAY` đạt `100%` F1 trên cả 4 mô hình; lỗi nhầm tập trung ở cặp `SIRA ↔ DERMASON` và `BARBUNYA ↔ CALI` do hình dáng gần giống nhau và dữ liệu chưa có thông tin màu sắc vỏ hạt.

---

## 4. Cấu trúc kho mã nguồn

```text
BeanDetected/
├── Dry_Bean_CoBan_Colab.ipynb   # Sổ tay Google Colab hoàn chỉnh (100% Scikit-learn, đã chạy sẵn)
├── demo_app.py                  # Ứng dụng demo trình diễn localhost (Streamlit + Plotly + OpenCV)
├── bean_opencv.py               # Module hỗ trợ tách hạt & trích xuất 16 đặc trưng ảnh OpenCV cho demo
├── Bao_Cao_CoBan.docx           # Báo cáo bài tập lớn (15 trang chuẩn bìa ĐH Sư phạm Hà Nội + Mục lục)
├── figures/                     # 5 biểu đồ 300 DPI phục vụ báo cáo & thuyết trình
├── results_basic.json           # Kết quả thực nghiệm tái lập (seed = 42)
├── build_basic_colab.py         # Script tạo lại sổ tay Colab
├── build_basic_report.py        # Script tạo lại báo cáo Word từ kết quả thực tế
├── requirements.txt             # Thư viện Python cần thiết
└── README.md
```

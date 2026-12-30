# LỘ TRÌNH THỰC HIỆN DỰ ÁN (ROADMAP)

**Đề tài:** Phân loại các giống đậu bằng đặc trưng hình ảnh (Dry Bean Classification)  
**Bộ dữ liệu:** Dry Bean Dataset – UCI Machine Learning Repository (ID: 602)

---

## Tổng quan 14 giai đoạn triển khai

| Giai đoạn | Tên giai đoạn | Mục tiêu & Sản phẩm chính | Trạng thái |
|---|---|---|---|
| **Giai đoạn 1** | Phân tích yêu cầu và thiết kế kiến trúc | Cấu trúc thư mục module, `configs/config.yaml`, `requirements.txt`, `ROADMAP.md`, `PROGRESS.md`, tiện ích `src/utils/` | ✅ Hoàn thành |
| **Giai đoạn 2** | Thu thập, kiểm tra và phân tích dữ liệu (EDA) | Tải dữ liệu UCI chính thức, kiểm chứng công thức `ShapeFactor2 = A/L³`, phát hiện 68 trùng lặp, xuất 7 biểu đồ EDA 300 DPI | ✅ Hoàn thành |
| **Giai đoạn 3** | Tiền xử lý dữ liệu | Pipeline chống Data Leakage (`DataPreprocessor`), loại 68 trùng lặp, Stratified 80/20 Split, 5-Fold CV cố định, `preprocessor.joblib` | ✅ Hoàn thành |
| **Giai đoạn 4** | Tự cài đặt thuật toán KNN | `src/algorithms/knn.py` thuần NumPy (Euclidean, Manhattan, Majority & Distance Voting, tie-breaking, batched distance) | ✅ Hoàn thành |
| **Giai đoạn 5** | Tự cài đặt thuật toán SVM | `src/algorithms/svm.py` (SMO WSS2 + LRU Kernel Cache cho RBF/Poly, L-BFGS-B Primal + KKT cho Linear, Soft Margin, Hinge Loss, OvR) | ✅ Hoàn thành |
| **Giai đoạn 6** | Tự cài đặt bộ học cơ sở CART (lõi Random Forest) | `src/algorithms/decision_tree.py` (Node/Leaf, Gini, Entropy, Information Gain, vector hóa ngưỡng, MDI Feature Importance phục vụ xây dựng Random Forest) | ✅ Hoàn thành |
| **Giai đoạn 7** | Tự cài đặt thuật toán Random Forest | `src/algorithms/random_forest.py` trên bộ học cơ sở CART tự cài đặt (Bootstrap, Bagging, Random Feature Selection, OOB Evaluation, đa luồng) | ✅ Hoàn thành |
| **Giai đoạn 8** | Xây dựng mô hình Deep Learning – MLP | `src/algorithms/mlp.py` bằng PyTorch CUDA/CPU (MLP-1..4, ReLU/Tanh/LeakyReLU, Dropout, Adam/SGD/AdamW, Early Stopping, LR Scheduler, Checkpoint) | ✅ Hoàn thành |
| **Giai đoạn 9** | Kiểm thử và đối chiếu thuật toán | 16/16 Unit Tests (Pytest) vượt qua; đối chiếu 3 thuật toán tự cài đặt (KNN, SVM, Random Forest) với Scikit-learn đạt trùng khớp 97.78%–100.00% | ✅ Hoàn thành |
| **Giai đoạn 10** | Thực nghiệm và tối ưu tham số (4 mô hình) | Chạy 117 cấu hình duy nhất Stratified 5-Fold CV cho KNN, SVM, Random Forest, MLP (585 lượt fit), đánh giá Baseline vs Tuned trên tập Test (`N=2.709`) | ✅ Hoàn thành |
| **Giai đoạn 11** | So sánh, đánh giá và trực quan hóa | Tổng hợp đầy đủ các bảng CSV/JSON, Learning Curves, ROC-AUC OvR và xuất 23 biểu đồ PNG 300 DPI tối ưu A4 | ✅ Hoàn thành |
| **Giai đoạn 12** | Xây dựng Google Colab All-in-One & Ứng dụng Streamlit | Notebook Google Colab All-in-One (`notebooks/Dry_Bean_Classification_Google_Colab.ipynb`) chạy toàn bộ mã nguồn 4 mô hình + Ứng dụng tiếng Việt `app/app.py` (6 phân hệ, OpenCV Watershed) | ✅ Hoàn thành |
| **Giai đoạn 13** | Hoàn thiện Notebooks, báo cáo khoa học & tài liệu bảo vệ | 1 Colab All-in-One + 7 Jupyter Notebooks chuyên đề đã thực thi, Báo cáo Word chuẩn mẫu (`reports/Bao_Cao.docx`), `docs/ALGORITHM_PRINCIPLES.md`, `docs/DEFENSE_QA.md` | ✅ Hoàn thành |
| **Giai đoạn 14** | Kiểm thử toàn bộ hệ thống và nghiệm thu | Kiểm thử đầu-cuối (Pytest, kiểm tra app Streamlit, kiểm tra Word report & hình ảnh 300 DPI), hoàn thiện `README.md` & `PROGRESS.md` | ✅ Hoàn thành |

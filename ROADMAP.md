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
| **Giai đoạn 6** | Tự cài đặt thuật toán Decision Tree | `src/algorithms/decision_tree.py` (CART: Node/Leaf, Gini, Entropy, Information Gain, vector hóa ngưỡng, MDI Feature Importance, export cây) | ✅ Hoàn thành |
| **Giai đoạn 7** | Tự cài đặt thuật toán Random Forest | `src/algorithms/random_forest.py` trên Decision Tree tự cài đặt (Bootstrap, Bagging, Random Feature Selection, OOB Evaluation, đa luồng) | ✅ Hoàn thành |
| **Giai đoạn 8** | Xây dựng mô hình Deep Learning – MLP | `src/algorithms/mlp.py` bằng PyTorch CUDA (MLP-1..4, ReLU/Tanh/LeakyReLU, Dropout, Adam/SGD/AdamW, Early Stopping, LR Scheduler, Checkpoint) | ✅ Hoàn thành |
| **Giai đoạn 9** | Kiểm thử và đối chiếu thuật toán | 16/16 Unit Tests (Pytest) vượt qua; đối chiếu 4 thuật toán với Scikit-learn đạt trùng khớp 97.78%–100.00% | ✅ Hoàn thành |
| **Giai đoạn 10** | Thực nghiệm và tối ưu tham số | Chạy 150 cấu hình duy nhất Stratified 5-Fold CV (kiểm soát hội tụ SVM, RF đúng tập con đặc trưng), đánh giá Baseline vs Tuned trên tập Test (`N=2.709`) | ✅ Hoàn thành |
| **Giai đoạn 11** | So sánh, đánh giá và trực quan hóa | Tổng hợp đầy đủ các bảng CSV/JSON, Learning Curves, ROC-AUC OvR và xuất 25 biểu đồ PNG 300 DPI | ✅ Hoàn thành |
| **Giai đoạn 12** | Xây dựng giao diện ứng dụng Streamlit & OpenCV | Ứng dụng tiếng Việt `app/app.py` (6 phân hệ, dự đoán 1 mẫu/CSV/so sánh 5 mô hình, trích xuất 16 đặc trưng OpenCV kèm cảnh báo miền dữ liệu) | ✅ Hoàn thành |
| **Giai đoạn 13** | Hoàn thiện Notebooks, báo cáo khoa học & tài liệu bảo vệ | 8 Jupyter Notebooks thực thi có đầu ra, Báo cáo Word 6 chương (`reports/`), `docs/ALGORITHM_PRINCIPLES.md`, `docs/DEFENSE_QA.md` | ✅ Hoàn thành |
| **Giai đoạn 14** | Kiểm thử toàn bộ hệ thống và nghiệm thu | Kiểm thử đầu-cuối (Pytest, kiểm tra app Streamlit, kiểm tra Word report & hình ảnh 300 DPI), hoàn thiện `README.md` & `PROGRESS.md` | ✅ Hoàn thành |

# BỘ CÂU HỎI VÀ CÂU TRẢ LỜI PHỤC VỤ BẢO VỆ BÀI TẬP LỚN

**Đề tài:** Phân loại các giống đậu bằng đặc trưng hình ảnh (Dry Bean Classification)

---

## Phần A: Dữ liệu, Đặc trưng và Tiền xử lý

### Câu 1: Tại sao đề tài ghi "bằng đặc trưng hình ảnh" nhưng lại dùng dữ liệu bảng 16 cột thay vì huấn luyện CNN trên ảnh thô?
**Trả lời:**  
Bộ dữ liệu chính thức **Dry Bean Dataset – UCI (Koklu & Ozkan, 2020)** là bộ dữ liệu dạng bảng gồm 13.611 mẫu, trong đó 16 đặc trưng hình học (12 đặc trưng kích thước/hình học và 4 hệ số hình dạng `ShapeFactor1–4`) đã được trích xuất sẵn từ ảnh chụp độ phân giải cao của 7 giống đậu bằng hệ thống thị giác máy tính. Do đầu vào là 16 đặc trưng số dạng bảng chứ không phải tensor ảnh 2D, các thuật toán phân loại trên dữ liệu bảng như KNN, SVM, Decision Tree, Random Forest và mạng nơ-ron MLP là lựa chọn phù hợp nhất về mặt khoa học. Ngoài ra, dự án có xây dựng thêm module mở rộng dùng OpenCV để phân đoạn hạt đậu từ ảnh và trích xuất lại đúng 16 đặc trưng này.

### Câu 2: Trong quá trình kiểm tra dữ liệu thực tế, nhóm có phát hiện điều gì bất thường mà mô tả UCI không nhắc rõ không?
**Trả lời:**  
Có 3 phát hiện thực nghiệm quan trọng khi kiểm định trực tiếp tệp Excel UCI:
1. **Dữ liệu trùng lặp:** Dù không có giá trị thiếu (`missing = 0`) và không có xung đột nhãn (`conflicting labels = 0`), tập gốc có **68 dòng trùng lặp hoàn toàn**. Nếu không loại bỏ trước khi chia Train/Test, cùng một mẫu sẽ xuất hiện ở cả tập huấn luyện và tập kiểm tra gây **Data Leakage** và làm tăng giả tạo độ chính xác (đặc biệt với KNN $K=1$ và cây quyết định sâu). Vì vậy nhóm đã loại 68 dòng trùng còn `13.543` mẫu duy nhất trước khi chia phân tầng 80/20 (`10.834` Train / `2.709` Test).
2. **Mất cân bằng lớp:** Giống `DERMASON` chiếm `26,05%` (`3.546` mẫu) trong khi `BOMBAY` chỉ chiếm `3,84%` (`522` mẫu) – tỷ lệ lệch `6,79:1`. Do đó nhóm dùng **Stratified Split**, **Stratified 5-Fold CV** và lấy **Macro-F1** làm tiêu chí chọn mô hình thay vì chỉ nhìn Accuracy.
3. **Kiểm chứng công thức đặc trưng:** Khi đối chiếu số học trực tiếp 16 cột, nhóm xác minh 9 công thức khớp tới sai số máy (`~1e-16` đến `1e-13`) và phát hiện **`ShapeFactor2 = Area / MajorAxisLength³`** (sai số `1.006e-16`), không phải `l / A` như một số tài liệu thứ cấp nhầm lẫn.

### Câu 3: Tại sao phải chuẩn hóa dữ liệu cho KNN, SVM, MLP nhưng lại không cần cho Decision Tree và Random Forest?
**Trả lời:**  
- **KNN** dựa trên khoảng cách $L_2$/$L_1$, **SVM** dựa trên tích vô hướng và khoảng cách bình phương trong kernel RBF/Poly, còn **MLP** tối ưu hàm mất mát bằng Gradient Descent. Trong dữ liệu gốc, `Area` có độ lớn ~$10^4 - 10^5$ còn `ShapeFactor2` chỉ cỡ $10^{-3}$; không chuẩn hóa sẽ làm một vài đặc trưng lớn lấn át hoàn toàn khoảng cách và khiến mặt loss của MLP bị kéo dẹt, khó hội tụ. Thực nghiệm ablation trên KNN của nhóm chứng minh bỏ chuẩn hóa làm Macro-F1 giảm mạnh (hơn 20 điểm phần trăm).
- **Decision Tree và Random Forest** tìm điểm cắt theo quan hệ thứ tự $x_j \le \theta$. Phép chuẩn hóa `StandardScaler` là phép biến đổi tuyến tính đồng biến ($\sigma_j > 0$), giữ nguyên hoàn toàn thứ tự xếp hạng các mẫu trên mọi đặc trưng nên kết quả phân chia và hiệu suất cây bất biến (đã kiểm chứng thực nghiệm trong file `decision_tree_cv_results.csv`).

### Câu 4: Nhóm đảm bảo chống Data Leakage bằng cách nào?
**Trả lời:**  
Nhóm áp dụng 4 hàng rào kỹ thuật chặt chẽ (có cả Unit Test tự động kiểm chứng):
1. Loại bỏ 68 bản ghi trùng lặp trước khi chia Train/Test.
2. Chia tập Test độc lập (`20%`, `2.709` mẫu) ngay từ đầu và **khóa kín** trong suốt quá trình EDA mô hình hóa và tối ưu siêu tham số.
3. Trong **Stratified 5-Fold CV**, mỗi fold tạo một `StandardScaler` mới và chỉ gọi `.fit_transform()` trên 4 fold huấn luyện, `.transform()` trên fold validation tương ứng.
4. `StandardScaler` cuối cùng (`saved_models/preprocessor.joblib`) chỉ `fit` trên tập Train (`10.834` mẫu), rồi mới biến đổi tập Test khi đánh giá cuối cùng.

---

## Phần B: Thuật toán tự cài đặt và Deep Learning

### Câu 5: Nhóm tự cài đặt KNN như thế nào để vừa chính xác vừa đủ nhanh trên hơn 10.000 mẫu?
**Trả lời:**  
`CustomKNNClassifier` viết hoàn toàn bằng NumPy:
- Tính khoảng cách theo lô (`batch_size=256`) để tránh cấp phát ma trận khoảng cách khổng lồ.
- Khoảng cách Euclidean khai triển thành $\sqrt{\max(0, \|a\|^2 + \|b\|^2 - 2 a b^T)}$ tận dụng phép nhân ma trận BLAS.
- Tìm $K$ điểm gần nhất bằng `np.argpartition` độ phức tạp $O(N)$ thay vì sắp xếp toàn mảng $O(N \log N)$, sau đó chỉ sắp xếp $K$ láng giềng đã chọn.
- Hỗ trợ cả Euclidean & Manhattan, Uniform & Distance-Weighted Voting ($w=1/d$), xử lý trường hợp $d=0$ và cơ chế phá hòa tất định khi bằng phiếu. Đối chiếu với `sklearn.neighbors.KNeighborsClassifier` đạt mức trùng khớp dự đoán **100,00%**.

### Câu 6: Thuật toán SVM tự cài đặt giải bài toán tối ưu bằng phương pháp gì? Tại sao chọn phương pháp đó?
**Trả lời:**  
Nhóm giải bài toán **đối ngẫu (Dual Soft-Margin SVM)** bằng thuật toán **SMO (Sequential Minimal Optimization) với chiến lược chọn cặp biến bậc hai WSS2** (Fan, Chen & Lin, 2005) kết hợp **LRU Kernel Row Cache** (2.048 hàng) và chiến lược đa lớp **One-vs-Rest (7 bộ SVM nhị phân)**:
- **Lý do chọn:** Bộ giải QP tổng quát (như `scipy.optimize.minimize` hay `cvxopt`) cần lưu ma trận Gram $N \times N$ (~930 MB RAM cho $N=10.834$) và tốn độ phức tạp $O(N^3)$, không khả thi khi chạy 5-Fold CV hàng chục cấu hình. SMO phân rã bài toán thành các bước giải tích 2 biến $\alpha_i, \alpha_j$ liên tiếp, cập nhật vector gradient bằng 1 phép toán NumPy và chỉ tính từng hàng kernel khi cần kết hợp LRU Cache.
- Nhờ đó mỗi bộ SVM 7 lớp hội tụ trong ~1–2 giây, đồng thời đạt độ trùng khớp **~98,66%** với `sklearn.svm.SVC` (sai khác nhỏ ~1,3% là do `SVC` mặc định dùng One-vs-One với 21 bộ nhị phân còn cài đặt của nhóm dùng One-vs-Rest 7 bộ theo đúng yêu cầu đề bài).

### Câu 7: Decision Tree tự cài đặt làm thế nào để tìm ngưỡng tốt nhất nhanh trên dữ liệu liên tục?
**Trả lời:**  
Thay vì duyệt vòng lặp Python qua hàng nghìn ngưỡng ứng viên, `CustomDecisionTreeClassifier` sắp xếp từng cột đặc trưng theo thứ tự tăng dần, biểu diễn nhãn dưới dạng ma trận one-hot và dùng `np.cumsum` tính đồng thời phân bố lớp bên trái/bên phải tại mọi điểm cắt hợp lệ giữa hai giá trị liên tiếp khác nhau. Sau đó công thức Gini hoặc Entropy được tính vector hóa trên toàn mảng ứng viên trong một phép tính NumPy. Nhờ đó một cây độ sâu 10 trên ~8.700 mẫu huấn luyện chỉ mất **~0,28 giây** và đạt mức trùng khớp **99,26%** với `sklearn.tree.DecisionTreeClassifier`.

### Câu 8: Sự khác biệt cốt lõi giữa Decision Tree và Random Forest thể hiện thế nào trong thực nghiệm?
**Trả lời:**  
- **Decision Tree** khi tăng `max_depth` lên `20` hoặc `None` đạt Train Macro-F1 gần 100% nhưng CV Macro-F1 giảm rõ rệt — minh chứng điển hình của **Overfitting** (phương sai cao). Khi giới hạn `max_depth` hoặc tăng `min_samples_leaf`, cây tổng quát hóa tốt hơn nhưng vẫn bị giới hạn bởi biên quyết định hình bậc thang (song song trục tọa độ).
- **Random Forest** kết hợp Bootstrap Sampling (Bagging) và chọn ngẫu nhiên tập con đặc trưng tại mỗi nút (`max_features ∈ {sqrt=4, 6, 8}`, tối ưu ở `max_features=8`, đối chiếu với Bagging thuần `all=16`) giúp giảm tương quan giữa các cây, làm mượt biên quyết định, đảm bảo cả 16/16 đặc trưng đều có Feature Importance dương và triệt tiêu đáng kể phương sai. Kết quả là Random Forest vượt rõ rệt Decision Tree cả về Accuracy lẫn Macro-F1 và giữ ổn định khi tăng độ sâu cây, đồng thời có đánh giá **OOB Accuracy (`92,49%`)** nhất quán rất sát với 5-Fold CV.

### Câu 9: Vì sao dùng Cross-Entropy Loss với Softmax cho MLP chứ không dùng MSE? Vai trò của Dropout và Early Stopping là gì?
**Trả lời:**  
- **Cross-Entropy Loss** tối đa hóa hợp lý log (Negative Log-Likelihood) cho phân phối đa thức 7 lớp, cho gradient tuyến tính theo sai số $\hat{p} - y$, tránh hiện tượng triệt tiêu đạo hàm (vanishing gradient) ở vùng bão hòa Softmax như MSE.
- **Dropout** tắt ngẫu nhiên một tỷ lệ neuron ở mỗi bước mini-batch, buộc mạng học các biểu diễn đặc trưng phân tán, có tác dụng tương đương ensemble ngầm giúp giảm overfitting.
- **Early Stopping + Model Checkpoint + ReduceLROnPlateau** tự động giảm learning rate khi `val_loss` chững lại và khôi phục trọng số tại epoch có `val_loss` tối ưu nhất, đảm bảo mạng không học thuộc nhiễu ở các epoch muộn.

---

## Phần C: Đánh giá, Phân tích sai số và Ứng dụng thực tế

### Câu 10: Tại sao không dùng MSE, RMSE, MAE để đánh giá bài toán này? Vì sao ưu tiên Macro-F1?
**Trả lời:**  
MSE/RMSE/MAE đo khoảng cách số học trên biến đích liên tục của bài toán hồi quy. Ở bài toán phân loại 7 giống đậu, nhãn `0..6` chỉ là mã định danh rời rạc không có thứ tự khoảng cách (nhầm `BARBUNYA=0` sang `SIRA=6` không "nặng gấp 6 lần" nhầm sang `BOMBAY=1`).  
Nhóm ưu tiên **Macro-F1** vì đây là trung bình cộng không trọng số F1-score của cả 7 giống đậu — đánh giá công bằng cho cả giống ít mẫu (`BOMBAY`, 3,84%) và giống nhiều mẫu (`DERMASON`, 26,05%), đồng thời cân bằng giữa Precision và Recall.

### Câu 11: Giống đậu nào dễ phân loại nhất và cặp giống đậu nào hay bị nhầm lẫn nhất? Giải thích nguyên nhân sinh học/hình học.
**Trả lời:**  
Quan sát Confusion Matrix và F1 từng lớp trên cả 5 mô hình:
- **Dễ phân loại nhất:** `BOMBAY` (F1 đạt gần **99,5% – 100%** trên các mô hình mạnh) do kích thước hạt vượt trội hoàn toàn (`Area` trung bình > 173.000 px², tách biệt rõ trong không gian PCA và Scatter Plot); tiếp theo là `SEKER` (hạt rất tròn, `roundness` và `Compactness` cao nhất) và `HOROZ` (hạt thon dài nhất, `AspectRation` ~2,0).
- **Hay nhầm lẫn nhất:** Cặp **`SIRA` ↔ `DERMASON`** và cặp **`BARBUNYA` ↔ `CALI`**. Nguyên nhân trực tiếp nằm ở bản chất hình học: các cặp giống này có vùng phân bố kích thước và tỷ lệ trục giao nhau trong không gian 16 đặc trưng hình dạng (đặc biệt khi chỉ dùng thông tin hình học mà không có thông tin màu sắc hay vân vỏ hạt — ví dụ hạt `BARBUNYA` ngoài thực tế có vân đốm đỏ rất dễ phân biệt bằng mắt thường nhưng đặc trưng UCI hoàn toàn không chứa thông tin màu sắc!).

### Câu 12: Nếu triển khai thực tế vào dây chuyền phân loại hạt nông sản, nhóm đề xuất chọn mô hình nào?
**Trả lời:**  
Không chỉ chọn theo Accuracy cao nhất mà xét tổng thể đánh đổi:
- **Ưu tiên độ chính xác & ổn định cao nhất trên dữ liệu hình dạng:** **SVM (RBF Kernel, `C=10, gamma='scale'`, hội tụ 7/7 lớp OvR)** đạt Test Macro-F1 cao nhất (`93,48%`, Test Acc `92,40%`), còn **MLP (PyTorch)** đồng hạng nhất Test Accuracy (`92,40%`), dẫn đầu 5-Fold CV Macro-F1 (`94,36%`) và ROC-AUC (`0,9952`) với kích thước mô hình nhỏ nhất (`0,055 MB`) và độ trễ suy luận siêu thấp (`0,00068 ms/mẫu`, dễ xuất sang ONNX/TensorRT cho dây chuyền tốc độ cao và mở rộng dữ liệu lớn).
- **Ưu tiên khả năng giải thích cho chuyên gia nông nghiệp:** **Random Forest** (`max_features=8`, 16/16 đặc trưng đều có Feature Importance dương) hoặc **Decision Tree** độ sâu 10 (suy luận nhanh nhất `0,00065 ms/mẫu`) giúp truy vết rõ ngưỡng kích thước/độ tròn nào quyết định giống đậu.
- **Không nên dùng KNN cho dây chuyền thời gian thực lớn** vì chi phí suy luận tăng tuyến tính theo kích thước tập Train ($O(N \cdot d)$) và tốn bộ nhớ lưu toàn bộ dữ liệu.

### Câu 13: Chức năng nhận diện từ ảnh bằng OpenCV trong Streamlit có đạt độ chính xác ngang kết quả Test trên UCI không?
**Trả lời:**  
**Không khẳng định độ chính xác tương đương**, và ứng dụng đã hiển thị cảnh báo khoa học minh bạch về điều này. Nguyên nhân:
1. Tập UCI chụp trong buồng sáng chuẩn cố định (khoảng cách camera, độ phân giải và ánh sáng đồng nhất), khiến 8 đặc trưng phụ thuộc kích thước (`Area`, `Perimeter`, `MajorAxisLength`, ..., `ShapeFactor1–2`) có thang đo pixel riêng (`Area` ~20.000–255.000 px²).
2. Khi người dùng tải ảnh chụp thực tế từ điện thoại ở khoảng cách bất kỳ, diện tích pixel thay đổi theo bình phương tỷ lệ phóng đại (domain shift).
3. Do đó, hệ thống cung cấp tham số hiệu chuẩn `pixel_scale_factor`, cảnh báo tự động khi `Area` ngoài dải UCI, và hướng phát triển thực tế là hiệu chuẩn bằng vật chuẩn (ví dụ đồng xu/thước chuẩn để đổi pixel sang mm) hoặc huấn luyện thêm nhánh đặc trưng bất biến tỷ lệ kết hợp màu sắc/CNN.

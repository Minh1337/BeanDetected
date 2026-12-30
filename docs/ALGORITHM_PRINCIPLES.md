# TÀI LIỆU GIẢI THÍCH NGUYÊN LÝ CÁC THUẬT TOÁN TRONG DỰ ÁN

**Đề tài:** Phân loại các giống đậu bằng đặc trưng hình ảnh (Dry Bean Classification)  
**Phạm vi:** 4 mô hình phân loại gồm **3 thuật toán Machine Learning tự cài đặt từ đầu** (`KNN`, `SVM`, `Random Forest` xây dựng trên bộ học cơ sở CART tự cài đặt) và **1 mô hình Deep Learning (`MLP`)**.

---

## 1. K-Nearest Neighbors (KNN) – Tự cài đặt bằng NumPy

### 1.1. Nguyên lý hoạt động
KNN là thuật toán học có giám sát thuộc nhóm **học lười (lazy learning)** và **phi tham số (non-parametric)**. Trong giai đoạn huấn luyện (`fit`), mô hình không xây dựng hàm phân tách tường minh mà chỉ lưu lại tập huấn luyện $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$. Khi dự đoán một mẫu mới $x$, KNN tính khoảng cách từ $x$ tới mọi điểm huấn luyện, chọn $K$ điểm gần nhất $\mathcal{N}_K(x)$, rồi suy luận nhãn bằng biểu quyết.

### 1.2. Công thức toán học
- **Khoảng cách Euclidean ($L_2$):**
  $$d_2(x, z) = \sqrt{\sum_{j=1}^{d} (x_j - z_j)^2} = \sqrt{\|x\|_2^2 + \|z\|_2^2 - 2 x^T z}$$
- **Khoảng cách Manhattan ($L_1$):**
  $$d_1(x, z) = \sum_{j=1}^{d} |x_j - z_j|$$
- **Biểu quyết đa số (Uniform Weights):**
  $$\hat{y}(x) = \arg\max_{c \in \{1,\dots,C\}} \sum_{i \in \mathcal{N}_K(x)} \mathbb{I}(y_i = c)$$
- **Biểu quyết có trọng số khoảng cách (Distance Weights):**
  $$w_i = \frac{1}{d(x, x_i) + \varepsilon}, \qquad \hat{y}(x) = \arg\max_{c} \sum_{i \in \mathcal{N}_K(x)} w_i \cdot \mathbb{I}(y_i = c)$$
  *(Nếu tồn tại láng giềng trùng hoàn toàn $d=0$, ưu tiên tuyệt đối cho nhóm điểm $d=0$.)*
- **Ước lượng xác suất lớp:**
  $$P(y = c \mid x) = \frac{\sum_{i \in \mathcal{N}_K(x)} w_i \cdot \mathbb{I}(y_i = c)}{\sum_{i \in \mathcal{N}_K(x)} w_i}$$
- **Cơ chế xử lý bằng phiếu (Tie-Breaking):** Khi nhiều lớp có tổng phiếu bằng nhau, thuật toán tự cài đặt phá hòa theo thứ tự tất định: (1) tổng trọng số nghịch đảo khoảng cách $1/d$ cao hơn; (2) khoảng cách tới láng giềng gần nhất của lớp đó nhỏ hơn; (3) chỉ số lớp nhỏ nhất.

### 1.3. Kỹ thuật tối ưu cài đặt & Độ phức tạp
- Tính khoảng cách theo lô (`batch_size=256`) kết hợp khai triển ma trận BLAS `X1 @ X2.T` cho Euclidean và `np.argpartition` ($O(N)$) để tìm $K$ điểm nhỏ nhất thay vì sắp xếp toàn bộ ($O(N \log N)$).
- **Thời gian huấn luyện:** $O(N \cdot d)$ (chỉ lưu dữ liệu và bình phương chuẩn).
- **Thời gian dự đoán:** $O(M \cdot N \cdot d)$ với $M$ mẫu kiểm tra.
- **Bộ nhớ:** $O(N \cdot d)$ lưu trữ toàn bộ tập huấn luyện.
- **Vai trò chuẩn hóa:** Vì `Area` có độ lớn hàng chục nghìn trong khi `ShapeFactor2` chỉ cỡ $10^{-3}$, nếu không chuẩn hóa (`StandardScaler`), khoảng cách bị chi phối gần như hoàn toàn bởi `Area` và `ConvexArea`, làm giảm mạnh chất lượng phân loại.

---

## 2. Support Vector Machine (SVM) – Tự cài đặt bằng Đối ngẫu SMO + Kernel Cache + OvR

### 2.1. Bài toán gốc (Primal) với Soft Margin và Hinge Loss
Với bài toán phân loại nhị phân $y_i \in \{-1, +1\}$, SVM tìm siêu phẳng $w^T \phi(x) + b = 0$ sao cho lề hình học $\gamma = \frac{2}{\|w\|}$ là lớn nhất, đồng thời cho phép sai số mềm qua biến bù $\xi_i \ge 0$:
$$\min_{w, b, \xi} \; \frac{1}{2} \|w\|_2^2 + C \sum_{i=1}^{N} \xi_i \quad \text{s.t. } y_i (w^T \phi(x_i) + b) \ge 1 - \xi_i, \; \xi_i \ge 0$$
Tương đương tối thiểu hóa hàm mất mát **Hinge Loss** có điều chuẩn $L_2$:
$$\mathcal{L}(w, b) = \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^{N} \max\big(0,\; 1 - y_i (w^T \phi(x_i) + b)\big)$$
- Tham số $C > 0$ kiểm soát đánh đổi giữa độ rộng lề và mức phạt sai số ($C$ nhỏ: lề rộng, tránh overfit; $C$ lớn: ép phân đúng điểm huấn luyện, tăng nguy cơ overfit).

### 2.2. Bài toán đối ngẫu (Dual) và Kernel Trick
Áp dụng điều kiện KKT và nhân tử Lagrange $\alpha_i \ge 0$, bài toán đối ngẫu có dạng quy hoạch toàn phương lồi:
$$\min_{\alpha} \; f(\alpha) = \frac{1}{2} \alpha^T Q \alpha - \mathbf{1}^T \alpha \quad \text{s.t. } 0 \le \alpha_i \le C, \quad \sum_{i=1}^{N} y_i \alpha_i = 0$$
trong đó $Q_{ij} = y_i y_j K(x_i, x_j)$. Những điểm có $\alpha_i > 0$ chính là **Support Vectors** ($S$), quyết định toàn bộ hàm quyết định:
$$f(x) = \sum_{i \in S} \alpha_i y_i K(x_i, x) + b$$

Ba hàm nhân (Kernel) được cài đặt tường minh:
1. **Linear Kernel:** $K(x, z) = x^T z$ (tính tường minh $w = \sum_i \alpha_i y_i x_i$ và lề hình học $2/\|w\|$).
2. **Polynomial Kernel:** $K(x, z) = (\gamma x^T z + r)^d$ với bậc $d \in \{2, 3, 4\}$.
3. **RBF (Gaussian) Kernel:** $K(x, z) = \exp(-\gamma \|x - z\|_2^2)$, ánh xạ dữ liệu lên không gian đặc trưng vô hạn chiều, rất mạnh cho biên phân tách phi tuyến. Giá trị `gamma="scale"` được tính bằng $\frac{1}{d \cdot \mathrm{Var}(X)}$.

### 2.3. Chiến lược giải tối ưu: SMO bậc hai (WSS2) cho Kernel phi tuyến & L-BFGS-B cho Linear Kernel
1. **Với RBF và Polynomial Kernel (bài toán đối ngẫu):** Thay vì khởi tạo toàn bộ ma trận Gram $N \times N$ (~930 MB cho $N=10.834$), dự án cài đặt thuật toán **Sequential Minimal Optimization (SMO)** với chiến lược chọn cặp biến vi phạm KKT bậc hai **WSS2** (Fan, Chen & Lin, *JMLR* 2005) kết hợp **LRU Kernel Row Cache** (2.048 hàng):
   - Duy trì vector gradient $G_t = (Q\alpha)_t - 1$, chọn $i = \arg\max_{t \in I_{\text{up}}} (-y_t G_t)$ và $j \in I_{\text{low}}$ tối đa hóa mức giảm hàm mục tiêu bậc hai $b_{ij}^2 / a_{ij}$.
   - Cập nhật giải tích 2 biến $\alpha_i, \alpha_j$ trên $[0, C]$ bảo toàn $y^T\alpha = 0$ và cập nhật gradient vector hóa $G \leftarrow G + \delta \cdot y \odot (K_i - K_j)$.
2. **Với Linear Kernel (bài toán gốc L2-SVM):** Khi $C$ lớn ($C=10, 100$) trên hạt nhân tuyến tính không bị chặn, SMO từng cặp có thể dao động mạnh và cần hàng chục nghìn vòng lặp. Do đó nhánh Linear Kernel giải trực tiếp bài toán gốc L2-SVM (Squared Hinge Loss) $J(w,b) = \frac{1}{2}\|w\|^2 + C\sum_i \max(0, 1 - y_i(w^T x_i + b))^2$ bằng bộ giải **SciPy L-BFGS-B vector hóa** (Chapelle, 2007), hội tụ trong ~0,02–0,1 giây và khôi phục chính xác nhân tử đối ngẫu KKT $\alpha_i = 2C\max(0, 1 - y_i f(x_i))$, Support Vectors và lề hình học $2/\|w\|$.

### 2.4. Phân loại đa lớp One-vs-Rest (OvR)
Với 7 giống đậu, huấn luyện 7 bộ phân loại nhị phân (lớp $c$ là $+1$, 6 lớp còn lại là $-1$), chạy song song đa luồng. Nhãn dự đoán là $\hat{y} = \arg\max_{c} f_c(x)$. SVM áp dụng Softmax lên vector biên quyết định để tạo điểm xếp hạng đã chuẩn hóa; điểm này chưa được hiệu chuẩn thành xác suất. Điểm biên thô `decision_function` được dùng để tính ROC-AUC đa lớp OvR.

---

## 3. Random Forest – Tự cài đặt từ đầu bằng NumPy (với bộ học cơ sở CART)

### 3.1. Bộ học cơ sở CART nội bộ (Gini / Entropy & Tìm ngưỡng vector hóa)
Mỗi cây thành viên bên trong Random Forest sử dụng thuật toán phân hoạch nhị phân CART ($x_j \le \theta$) nhằm tối đa hóa độ giảm bất thuần khiết tại các nút con:
- **Gini Impurity:**
  $$\mathrm{Gini}(D) = 1 - \sum_{c=1}^{C} p_c^2$$
- **Shannon Entropy:**
  $$H(D) = -\sum_{c: p_c > 0} p_c \log_2(p_c)$$
- **Information Gain / Impurity Reduction** khi chia nút $D$ thành $D_L$ ($x_j \le \theta$) và $D_R$ ($x_j > \theta$):
  $$\Delta I(D, j, \theta) = I(D) - \left(\frac{|D_L|}{|D|} I(D_L) + \frac{|D_R|}{|D|} I(D_R)\right)$$

Với mỗi đặc trưng $j$, giá trị được sắp xếp tăng dần; ma trận đếm lớp tích lũy được tính bằng `np.cumsum` trên mã hóa one-hot, từ đó tính đồng thời $\Delta I$ cho mọi trung điểm hợp lệ trong $O(n \log n)$. Vì phép so sánh $x_j \le \theta$ chỉ phụ thuộc vào **thứ tự xếp hạng đơn điệu**, phép chuẩn hóa tuyến tính `StandardScaler` không làm thay đổi kết quả phân chia của Random Forest.

### 3.2. Nguyên lý Bagging & Random Feature Selection
Cây quyết định đơn lẻ có phương sai cao (dễ overfitting khi phát triển sâu). Random Forest (Breiman, 2001) kết hợp $B$ cây CART độc lập thông qua hai cơ chế ngẫu nhiên hóa:
1. **Bootstrap Sampling (Bagging):** Mỗi cây $b \in \{1,\dots,B\}$ huấn luyện trên một tập mẫu kích thước $N$ được rút có hoàn lại từ tập Train. Theo lý thuyết xác suất, mỗi cây bỏ lại khoảng $(1 - 1/N)^N \approx e^{-1} \approx 36.8\%$ mẫu **Out-of-Bag (OOB)**.
2. **Random Feature Selection:** Tại mỗi nút phân chia, thay vì duyệt toàn bộ $d=16$ đặc trưng, cây chỉ xét một tập con ngẫu nhiên kích thước $m < d$ (khảo sát `sqrt` $\Rightarrow m=4$, $m=6$, $m=8$, đối chiếu với Bagging thuần `all` $\Rightarrow m=16$). Cơ chế này làm giảm mạnh tương quan $\rho$ giữa các cây, giúp phương sai trung bình giảm từ $\sigma^2$ xuống $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ và đảm bảo các đặc trưng đa cộng tuyến đều được phân bổ tầm quan trọng (MDI) công bằng.

### 3.3. Tổng hợp dự đoán, OOB & Feature Importance (MDI)
- **Tổng hợp xác suất (Soft Voting):** $\hat{P}(y=c \mid x) = \frac{1}{B} \sum_{b=1}^{B} P_b(y=c \mid x)$.
- **Biểu quyết đa số (Hard Majority Voting):** Đếm số cây bỏ phiếu cho từng lớp (phá hòa bằng xác suất trung bình).
- **OOB Evaluation:** Với mỗi mẫu $x_i$, chỉ dùng các cây mà $x_i$ nằm trong tập OOB của cây đó để dự đoán. Điểm OOB đóng vai trò ước lượng không thiên lệch cho sai số tổng quát hóa mà không cần tập validation riêng.
- **Feature Importance (MDI):** Trung bình chuẩn hóa mức giảm bất thuần khiết có trọng số số mẫu trên toàn bộ $B$ cây (kèm độ lệch chuẩn giữa các cây):
  $$\mathrm{FI}(j) = \frac{\sum_{t: \text{feat}(t)=j} \frac{n_t}{N} \Delta I_t}{\sum_{k=1}^{d} \sum_{t: \text{feat}(t)=k} \frac{n_t}{N} \Delta I_t}$$

---

## 4. Multi-Layer Perceptron (MLP) – Deep Learning với PyTorch

### 5.1. Kiến trúc mạng & Lan truyền tiến (Forward Propagation)
MLP là mạng nơ-ron truyền thẳng nhiều tầng kết nối đầy đủ (Fully Connected). Với đầu vào $a^{(0)} = x \in \mathbb{R}^{16}$, tầng ẩn thứ $l$:
$$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \sigma\big(z^{(l)}\big)$$
Kiến trúc đề xuất **MLP-3** (`16 → 128 → 64 → 32 → 7`) chèn tầng kích hoạt phi tuyến (`ReLU`, `Tanh` hoặc `LeakyReLU`) và tầng **Dropout** (ngẫu nhiên tắt một tỷ lệ $p$ neuron khi huấn luyện, tự động hiệu chỉnh tỷ lệ khi suy luận) để ngăn đồng thích nghi giữa các neuron và giảm overfitting.

### 5.2. Hàm mất mát Cross-Entropy và Softmax
Tầng đầu ra sinh vector logits $z^{(L)} \in \mathbb{R}^{7}$. Xác suất lớp được tính qua **Softmax**:
$$\hat{p}_c = \frac{\exp(z_c^{(L)})}{\sum_{k=1}^{7} \exp(z_k^{(L)})}$$
Hàm mất mát **Multiclass Cross-Entropy**:
$$\mathcal{L}_{\text{CE}} = -\frac{1}{B} \sum_{i=1}^{B} \log \hat{p}_{i, y_i}$$

### 5.3. Lan truyền ngược (Backpropagation) & Tối ưu hóa Gradient Descent
Áp dụng quy tắc đạo hàm hàm hợp (Chain Rule), gradient tại tầng đầu ra có dạng cực gọn $\frac{\partial \mathcal{L}}{\partial z^{(L)}} = \hat{p} - y_{\text{onehot}}$, sau đó lan truyền ngược về các tầng trước:
$$\delta^{(l)} = \big((W^{(l+1)})^T \delta^{(l+1)}\big) \odot \sigma'(z^{(l)}), \qquad \frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} (a^{(l-1)})^T$$
Dự án thực nghiệm 3 bộ tối ưu:
- **SGD + Momentum:** Cập nhật ổn định theo trung bình trượt gradient, nhạy hơn với learning rate.
- **Adam:** Tự điều chỉnh learning rate theo từng tham số nhờ ước lượng moment bậc 1 và bậc 2.
- **AdamW:** Tách riêng thành phần suy giảm trọng số (Decoupled Weight Decay), giúp tổng quát hóa tốt hơn Adam chuẩn.

### 5.4. Kỹ thuật kiểm soát hội tụ
- **Early Stopping:** Theo dõi `val_loss`, dừng huấn luyện khi không cải thiện sau `patience` epoch.
- **Model Checkpoint:** Luôn lưu và khôi phục trọng số tại epoch có `val_loss` thấp nhất.
- **Learning Rate Scheduler (`ReduceLROnPlateau`):** Tự động giảm một nửa `lr` khi `val_loss` chững lại để tinh chỉnh mịn quanh cực tiểu.

---

## 5. Bảng tổng hợp độ phức tạp tính toán lý thuyết

Với $N$: số mẫu huấn luyện, $M$: số mẫu kiểm tra, $d$: số đặc trưng ($d=16$), $C$: số lớp ($C=7$), $B$: số cây, $D$: độ sâu cây, $S$: số Support Vectors trung bình, $E$: số epoch, $P$: số tham số mạng MLP:

| Thuật toán | Thời gian huấn luyện | Thời gian dự đoán | Bộ nhớ lưu mô hình | Khả năng giải thích | Yêu cầu chuẩn hóa |
|---|---|---|---|---|---|
| **KNN** | $O(N d)$ | $O(M N d)$ | $O(N d)$ (lớn) | Trung bình (dựa láng giềng) | **Bắt buộc** |
| **SVM (SMO OvR)** | $O(C \cdot N^2 d)$ (xấp xỉ thực tế $O(C \cdot I_{\text{SMO}} N d)$) | $O(C \cdot M S d)$ | $O(C \cdot S d)$ | Thấp (kernel phi tuyến) | **Bắt buộc** |
| **Random Forest** | $O(B \cdot m \cdot N \log N \cdot D)$ | $O(M \cdot B \cdot D)$ | $O(B \cdot \text{số nút})$ | Trung bình (Feature Importance) | Không cần |
| **MLP (PyTorch)** | $O(E \cdot N \cdot P)$ (tăng tốc GPU) | $O(M \cdot P)$ (rất nhanh) | $O(P)$ (nhỏ gọn) | Thấp (hộp đen) | **Bắt buộc** |

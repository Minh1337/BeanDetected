"""Build the simplest, most intuitive Google Colab notebook using 100% basic Scikit-learn:
- KNeighborsClassifier (KNN)
- SVC (SVM)
- RandomForestClassifier (Random Forest)
- MLPClassifier (Multi-Layer Perceptron - Neural Network)
"""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent
OUT_NB = BASE_DIR / "Dry_Bean_CoBan_Colab.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.10"}
    nb.metadata["colab"] = {"name": "Dry_Bean_CoBan_Colab.ipynb", "provenance": []}

    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # Cell 0
    md(
        """
# BÀI TẬP LỚN HỌC MÁY VÀ HỌC SÂU
## Đề tài: Phân loại 7 giống đậu khô bằng đặc trưng hình ảnh (Dry Bean Dataset – UCI)

- **Trường:** Đại học Sư phạm Hà Nội — Khoa Công nghệ Thông tin
- **Nhóm thành viên:** Nguyễn Công Minh (`735105069`), Tống Văn Huy (`735105044`), Nguyễn Bá Lương (`735105062`), Nguyễn Duy Lương (`735105063`)
- **4 mô hình sử dụng (hoàn toàn bằng thư viện chuẩn `scikit-learn`):**
  1. **KNN** (`KNeighborsClassifier`)
  2. **SVM** (`SVC`)
  3. **Random Forest** (`RandomForestClassifier`)
  4. **MLP – Mạng nơ-ron đa tầng** (`MLPClassifier`)

> **Cách chạy trên Google Colab:** Bấm **Runtime → Run all** để chạy toàn bộ từ tải dữ liệu đến vẽ biểu đồ (chỉ mất chưa tới 1 phút trên CPU thông thường).
"""
    )

    # Cell 1
    code(
        """
# Import các thư viện cơ bản
import io, os, time, urllib.request, warnings, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
SEED = 42
print("Đã import xong các thư viện cần thiết!")
"""
    )

    # Cell 2
    md("## 1. Tải dữ liệu và Khám phá dữ liệu (EDA)")

    # Cell 3
    code(
        """
# Tải bộ dữ liệu Dry Bean Dataset từ UCI (tự lưu file CSV để lần sau mở nhanh hơn)
if os.path.exists("Dry_Bean_Dataset.csv"):
    df = pd.read_csv("Dry_Bean_Dataset.csv")
else:
    url = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
    data_zip = urllib.request.urlopen(url).read()
    with zipfile.ZipFile(io.BytesIO(data_zip)) as zf:
        excel_name = [name for name in zf.namelist() if name.endswith(".xlsx")][0]
        df = pd.read_excel(zf.open(excel_name))
    df.to_csv("Dry_Bean_Dataset.csv", index=False)

print("Kích thước dữ liệu gốc:", df.shape)
print("Số giá trị bị thiếu (Missing):", df.isnull().sum().sum())
print("Số dòng trùng lặp hoàn toàn:", df.duplicated().sum())
display(df.head())
"""
    )

    # Cell 4
    code(
        """
# Vẽ 3 biểu đồ khám phá dữ liệu: Phân bố 7 giống đậu, Ma trận tương quan và PCA 2D
feature_cols = [c for c in df.columns if c != "Class"]
class_counts = df["Class"].value_counts().sort_index()

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
colors = sns.color_palette("tab10", len(class_counts))

# Biểu đồ 1: Số lượng mẫu từng giống đậu
bars = axes[0].bar(class_counts.index, class_counts.values, color=colors, edgecolor="black")
for bar, val in zip(bars, class_counts.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, val + 50, f"{val}", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_title("Số lượng mẫu theo 7 giống đậu", fontweight="bold")
axes[0].set_ylabel("Số lượng mẫu")
axes[0].set_ylim(0, class_counts.max() * 1.18)
axes[0].tick_params(axis="x", rotation=30)

# Biểu đồ 2: Ma trận tương quan giữa 16 đặc trưng
corr = df[feature_cols].corr()
sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=axes[1], cbar_kws={"shrink": 0.8})
axes[1].set_title("Ma trận tương quan 16 đặc trưng", fontweight="bold")
axes[1].tick_params(axis="both", labelsize=7.5)

# Biểu đồ 3: Giảm chiều dữ liệu từ 16 chiều xuống 2 chiều bằng PCA để quan sát
X_temp = StandardScaler().fit_transform(df[feature_cols])
pca = PCA(n_components=2, random_state=SEED)
X_pca = pca.fit_transform(X_temp)

np.random.seed(SEED)
sample_idx = np.random.choice(len(df), size=3000, replace=False)
for i, name in enumerate(class_counts.index):
    mask = (df["Class"].values[sample_idx] == name)
    axes[2].scatter(X_pca[sample_idx][mask, 0], X_pca[sample_idx][mask, 1], s=10, alpha=0.6, color=colors[i], label=name)

var_2d = pca.explained_variance_ratio_.sum() * 100
axes[2].set_title(f"Trực quan hóa PCA 2D ({var_2d:.1f}% phương sai)", fontweight="bold")
axes[2].set_xlabel("PC1")
axes[2].set_ylabel("PC2")
axes[2].legend(fontsize=7.5, ncol=2)

plt.tight_layout()
plt.show()
"""
    )

    # Cell 5
    md("## 2. Tiền xử lý dữ liệu")

    # Cell 6
    code(
        """
# Bước 1: Xóa 68 dòng trùng lặp để tránh trùng mẫu giữa tập Train và tập Test
df_clean = df.drop_duplicates().reset_index(drop=True)

# Bước 2: Tách 16 cột đặc trưng (X) và cột nhãn (y)
X = df_clean[feature_cols].values
le = LabelEncoder()
y = le.fit_transform(df_clean["Class"])
class_names = list(le.classes_)

# Bước 3: Chia 80% Train - 20% Test (stratify=y giữ đúng tỷ lệ các giống đậu)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# Bước 4: Chuẩn hóa dữ liệu bằng StandardScaler (chỉ fit trên tập Train để tránh rò rỉ dữ liệu)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Sau khi xóa trùng lặp: {len(df_clean):,} mẫu")
print(f"Tập huấn luyện (Train - 80%): {X_train.shape}")
print(f"Tập kiểm tra   (Test  - 20%): {X_test.shape}")
print("7 giống đậu:", class_names)
"""
    )

    # Cell 7
    md("## 3. Mô hình 1: K-Nearest Neighbors (KNN)")

    # Cell 8
    code(
        """
# Thử các giá trị K khác nhau bằng 5-Fold Cross Validation
k_list = [1, 3, 5, 7, 11, 15, 21]
knn_scores = []

for k in k_list:
    model = KNeighborsClassifier(n_neighbors=k, weights="distance")
    score = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="f1_macro").mean()
    knn_scores.append(score)
    print(f"KNN (K = {k:2d}) -> 5-Fold CV Macro-F1 = {score*100:.2f}%")

# Thử nghiệm so sánh khi KHÔNG chuẩn hóa dữ liệu (với K = 7)
knn_unscaled_f1 = cross_val_score(
    KNeighborsClassifier(n_neighbors=7, weights="distance"),
    X_train, y_train, cv=5, scoring="f1_macro"
).mean()
print(f"--> Nếu KHÔNG chuẩn hóa (K = 7): Macro-F1 tụt xuống chỉ còn {knn_unscaled_f1*100:.2f}%")

# Chọn K tốt nhất và huấn luyện trên tập Train
best_k = k_list[int(np.argmax(knn_scores))]
knn_model = KNeighborsClassifier(n_neighbors=best_k, weights="distance")

t0 = time.time()
knn_model.fit(X_train_scaled, y_train)
knn_train_time = time.time() - t0

t0 = time.time()
y_pred_knn = knn_model.predict(X_test_scaled)
knn_pred_time = time.time() - t0

print(f"\\n[KNN tốt nhất: K={best_k}] Test Accuracy = {accuracy_score(y_test, y_pred_knn)*100:.2f}% | Macro-F1 = {f1_score(y_test, y_pred_knn, average='macro')*100:.2f}%")
"""
    )

    # Cell 9
    md("## 4. Mô hình 2: Support Vector Machine (SVM)")

    # Cell 10
    code(
        """
# Thử các loại kernel (linear, poly, rbf) và hệ số phạt C bằng 5-Fold CV
svm_configs = [
    ("linear", 1.0),
    ("linear", 10.0),
    ("poly",   10.0),
    ("rbf",    0.1),
    ("rbf",    1.0),
    ("rbf",    10.0),
]
svm_scores = []

for kernel, c_val in svm_configs:
    model = SVC(kernel=kernel, C=c_val, random_state=SEED)
    score = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="f1_macro").mean()
    svm_scores.append(score)
    print(f"SVM (kernel={kernel:6s}, C={c_val:4.1f}) -> 5-Fold CV Macro-F1 = {score*100:.2f}%")

# Chọn cấu hình tốt nhất và huấn luyện trên tập Train
best_kernel, best_c = svm_configs[int(np.argmax(svm_scores))]
svm_model = SVC(kernel=best_kernel, C=best_c, random_state=SEED)

t0 = time.time()
svm_model.fit(X_train_scaled, y_train)
svm_train_time = time.time() - t0

t0 = time.time()
y_pred_svm = svm_model.predict(X_test_scaled)
svm_pred_time = time.time() - t0

print(f"\\n[SVM tốt nhất: kernel={best_kernel}, C={best_c}] Test Accuracy = {accuracy_score(y_test, y_pred_svm)*100:.2f}% | Macro-F1 = {f1_score(y_test, y_pred_svm, average='macro')*100:.2f}%")
"""
    )

    # Cell 11
    md("## 5. Mô hình 3: Random Forest")

    # Cell 12
    code(
        """
# Thử số cây (n_estimators) và độ sâu tối đa (max_depth) bằng 5-Fold CV
# Lưu ý: Random Forest dựa trên cây quyết định nên dùng X_train gốc (không cần chuẩn hóa)
rf_configs = [
    (20,  10),
    (50,  10),
    (50,  20),
    (100, 10),
    (100, 20),
    (100, None),
]
rf_scores = []

for n_trees, depth in rf_configs:
    model = RandomForestClassifier(n_estimators=n_trees, max_depth=depth, random_state=SEED, n_jobs=4)
    score = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro").mean()
    rf_scores.append(score)
    print(f"Random Forest (n_trees={n_trees:3d}, max_depth={str(depth):4s}) -> 5-Fold CV Macro-F1 = {score*100:.2f}%")

# Chọn cấu hình tốt nhất và huấn luyện trên tập Train
best_n_trees, best_depth = rf_configs[int(np.argmax(rf_scores))]
rf_model = RandomForestClassifier(n_estimators=best_n_trees, max_depth=best_depth, random_state=SEED, n_jobs=4)

t0 = time.time()
rf_model.fit(X_train, y_train)
rf_train_time = time.time() - t0

t0 = time.time()
y_pred_rf = rf_model.predict(X_test)
rf_pred_time = time.time() - t0

print(f"\\n[RF tốt nhất: n_estimators={best_n_trees}, max_depth={best_depth}] Test Accuracy = {accuracy_score(y_test, y_pred_rf)*100:.2f}% | Macro-F1 = {f1_score(y_test, y_pred_rf, average='macro')*100:.2f}%")
"""
    )

    # Cell 13
    md("## 6. Mô hình 4: Mạng nơ-ron đa tầng – MLP (`MLPClassifier`)")

    # Cell 14
    code(
        """
# Thử 3 cấu trúc tầng ẩn từ đơn giản đến nhiều tầng hơn bằng 5-Fold CV
mlp_archs = [(32,), (64, 32), (128, 64, 32)]
mlp_scores = []

for arch in mlp_archs:
    model = MLPClassifier(
        hidden_layer_sizes=arch,
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=32,
        max_iter=100,
        early_stopping=True,
        random_state=SEED,
    )
    score = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="f1_macro").mean()
    mlp_scores.append(score)
    print(f"MLP {str(arch):14s} -> 5-Fold CV Macro-F1 = {score*100:.2f}%")

# Chọn cấu trúc tốt nhất và huấn luyện trên tập Train
best_arch = mlp_archs[int(np.argmax(mlp_scores))]
mlp_model = MLPClassifier(
    hidden_layer_sizes=best_arch,
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    batch_size=32,
    max_iter=100,
    early_stopping=True,
    random_state=SEED,
)

t0 = time.time()
mlp_model.fit(X_train_scaled, y_train)
mlp_train_time = time.time() - t0

t0 = time.time()
y_pred_mlp = mlp_model.predict(X_test_scaled)
mlp_pred_time = time.time() - t0

print(f"\\n[MLP tốt nhất: {best_arch}, dừng ở epoch {mlp_model.n_iter_}] Test Accuracy = {accuracy_score(y_test, y_pred_mlp)*100:.2f}% | Macro-F1 = {f1_score(y_test, y_pred_mlp, average='macro')*100:.2f}%")
"""
    )

    # Cell 15
    md("## 7. So sánh tổng hợp 4 mô hình và Trực quan hóa kết quả")

    # Cell 16
    code(
        """
# Tổng hợp kết quả 4 mô hình trên tập Test độc lập (N = 2.709)
all_preds = {
    "KNN":           (y_pred_knn, knn_train_time, knn_pred_time),
    "SVM":           (y_pred_svm, svm_train_time, svm_pred_time),
    "Random Forest": (y_pred_rf,  rf_train_time,  rf_pred_time),
    "MLP":           (y_pred_mlp, mlp_train_time, mlp_pred_time),
}

summary_rows = []
for name, (yp, t_tr, t_pr) in all_preds.items():
    summary_rows.append({
        "Mô hình": name,
        "Accuracy (%)": round(accuracy_score(y_test, yp) * 100, 2),
        "Precision (%)": round(precision_score(y_test, yp, average="macro") * 100, 2),
        "Recall (%)": round(recall_score(y_test, yp, average="macro") * 100, 2),
        "Macro-F1 (%)": round(f1_score(y_test, yp, average="macro") * 100, 2),
        "Train (s)": round(t_tr, 3),
        "Dự đoán (s)": round(t_pr, 4),
    })

summary_df = pd.DataFrame(summary_rows)
print(">>> BẢNG TỔNG HỢP KẾT QUẢ 4 MÔ HÌNH TRÊN TẬP TEST:")
display(summary_df)

# In báo cáo phân loại chi tiết của mô hình tốt nhất
best_model_name = summary_df.loc[summary_df["Macro-F1 (%)"].idxmax(), "Mô hình"]
print(f"\\n>>> BÁO CÁO CHI TIẾT THEO 7 GIỐNG ĐẬU ({best_model_name}):")
print(classification_report(y_test, all_preds[best_model_name][0], target_names=class_names, digits=4))
"""
    )

    # Cell 17
    code(
        """
# Biểu đồ 1: Ảnh hưởng tham số chính của 4 mô hình (lưới 2x2)
fig, axes = plt.subplots(2, 2, figsize=(13, 8))

# KNN
axes[0, 0].plot(k_list, [s*100 for s in knn_scores], "o-", color="#2563eb", lw=2, label="Có chuẩn hóa")
axes[0, 0].axhline(knn_unscaled_f1*100, color="#dc2626", ls="--", label=f"Không chuẩn hóa K=7 ({knn_unscaled_f1*100:.1f}%)")
axes[0, 0].set_title("KNN — Ảnh hưởng số láng giềng K", fontweight="bold")
axes[0, 0].set_xlabel("K"); axes[0, 0].set_ylabel("CV Macro-F1 (%)"); axes[0, 0].legend(fontsize=8.5)

# SVM
svm_labels = [f"{kn}\\nC={c}" for kn, c in svm_configs]
bars = axes[0, 1].bar(svm_labels, [s*100 for s in svm_scores], color="#10b981", edgecolor="black")
for b in bars: axes[0, 1].text(b.get_x()+b.get_width()/2, b.get_height()+0.1, f"{b.get_height():.2f}%", ha="center", fontsize=8, fontweight="bold")
axes[0, 1].set_title("SVM — Ảnh hưởng Kernel & hệ số C", fontweight="bold")
axes[0, 1].set_ylim(min(svm_scores)*100 - 1.5, max(svm_scores)*100 + 1.2)

# Random Forest
rf_labels = [f"n={n}\\nd={d}" for n, d in rf_configs]
bars = axes[1, 0].bar(rf_labels, [s*100 for s in rf_scores], color="#8b5cf6", edgecolor="black")
for b in bars: axes[1, 0].text(b.get_x()+b.get_width()/2, b.get_height()+0.08, f"{b.get_height():.2f}%", ha="center", fontsize=8, fontweight="bold")
axes[1, 0].set_title("Random Forest — Số cây (n) & Độ sâu (d)", fontweight="bold")
axes[1, 0].set_ylabel("CV Macro-F1 (%)")
axes[1, 0].set_ylim(min(rf_scores)*100 - 1.2, max(rf_scores)*100 + 1.0)

# MLP
mlp_labels = [str(a) for a in mlp_archs]
bars = axes[1, 1].bar(mlp_labels, [s*100 for s in mlp_scores], color="#ef4444", edgecolor="black")
for b in bars: axes[1, 1].text(b.get_x()+b.get_width()/2, b.get_height()+0.08, f"{b.get_height():.2f}%", ha="center", fontsize=8.5, fontweight="bold")
axes[1, 1].set_title("MLP — Ảnh hưởng cấu trúc tầng ẩn", fontweight="bold")
axes[1, 1].set_ylim(min(mlp_scores)*100 - 1.2, max(mlp_scores)*100 + 1.0)

plt.tight_layout()
plt.show()

# Biểu đồ 2: So sánh Accuracy/Macro-F1, Thời gian, Feature Importance (RF) và Đường cong Loss của MLP
fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
x = np.arange(len(summary_df))
w = 0.35

b1 = axes[0, 0].bar(x - w/2, summary_df["Accuracy (%)"], w, label="Accuracy", color="#3b82f6", edgecolor="black")
b2 = axes[0, 0].bar(x + w/2, summary_df["Macro-F1 (%)"], w, label="Macro-F1", color="#ef4444", edgecolor="black")
for bars in (b1, b2):
    for b in bars:
        axes[0, 0].text(b.get_x()+b.get_width()/2, b.get_height()+0.12, f"{b.get_height():.2f}", ha="center", fontsize=8, fontweight="bold")
axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(summary_df["Mô hình"], fontweight="bold")
axes[0, 0].set_ylim(89, 96); axes[0, 0].set_title("So sánh Accuracy và Macro-F1 (Tập Test)", fontweight="bold"); axes[0, 0].legend(loc="lower right")

bars = axes[0, 1].bar(summary_df["Mô hình"], summary_df["Train (s)"], color=["#3b82f6", "#10b981", "#8b5cf6", "#ef4444"], edgecolor="black")
for b in bars: axes[0, 1].text(b.get_x()+b.get_width()/2, b.get_height()+0.05, f"{b.get_height():.3f}s", ha="center", fontsize=8.5, fontweight="bold")
axes[0, 1].set_title("Thời gian huấn luyện 4 mô hình (giây)", fontweight="bold"); axes[0, 1].set_ylabel("Giây")
axes[0, 1].set_ylim(0, summary_df["Train (s)"].max() * 1.2)

fi = pd.Series(rf_model.feature_importances_ * 100, index=feature_cols).sort_values()
axes[1, 0].barh(fi.index, fi.values, color="#8b5cf6", edgecolor="black")
axes[1, 0].set_title("Mức độ quan trọng của 16 đặc trưng (Random Forest)", fontweight="bold"); axes[1, 0].set_xlabel("Đóng góp (%)")

axes[1, 1].plot(range(1, len(mlp_model.loss_curve_) + 1), mlp_model.loss_curve_, color="#2563eb", lw=2, label="Training Loss")
axes[1, 1].set_title(f"Đường cong hàm mất mát (Loss) của MLP {best_arch}", fontweight="bold")
axes[1, 1].set_xlabel("Epoch"); axes[1, 1].set_ylabel("Loss"); axes[1, 1].legend()

plt.tight_layout()
plt.show()

# Biểu đồ 3: Ma trận nhầm lẫn (Confusion Matrix) của 4 mô hình
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
for ax, (name, (yp, _, _)) in zip(axes.ravel(), all_preds.items()):
    cm = confusion_matrix(y_test, yp)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, cbar=False, ax=ax)
    ax.set_title(f"{name} (Acc = {accuracy_score(y_test, yp)*100:.2f}%)", fontweight="bold")
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.tick_params(axis="x", rotation=28)

plt.suptitle("Ma trận nhầm lẫn trên tập Test (N = 2.709)", fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()
"""
    )

    # Cell 18
    md("## 8. Demo dự đoán thử mẫu mới & Nhận xét")

    # Cell 19
    code(
        """
# Lấy thử 5 mẫu trong tập Test và so sánh kết quả dự đoán của cả 4 mô hình
demo_rows = []
for idx in [0, 250, 700, 1400, 2200]:
    demo_rows.append({
        "Mẫu Test #": idx,
        "Nhãn thật": class_names[y_test[idx]],
        "KNN": class_names[y_pred_knn[idx]],
        "SVM": class_names[y_pred_svm[idx]],
        "Random Forest": class_names[y_pred_rf[idx]],
        "MLP": class_names[y_pred_mlp[idx]],
    })
display(pd.DataFrame(demo_rows))
"""
    )

    # Cell 20
    md(
        """
### Nhận xét và lựa chọn mô hình

| Mô hình (`scikit-learn`) | Ưu điểm chính | Nhược điểm chính | Khi nào nên chọn? |
| :--- | :--- | :--- | :--- |
| **KNN** | Dễ hiểu, hầu như không tốn thời gian huấn luyện. | Phải chuẩn hóa dữ liệu; dự đoán chậm hơn nếu dữ liệu lớn. | Làm mô hình nền thử nghiệm nhanh. |
| **SVM (RBF)** | Phân tách ranh giới phi tuyến rất tốt, độ chính xác và Macro-F1 cao hàng đầu. | Huấn luyện chậm hơn khi dữ liệu rất lớn; khó giải thích trực quan. | **Ưu tiên độ chính xác cao** trên tập dữ liệu cỡ vừa. |
| **Random Forest** | Không cần chuẩn hóa dữ liệu, ít bị quá khớp (Overfitting), cho biết đặc trưng nào quan trọng nhất. | Mô hình nặng hơn do chứa nhiều cây quyết định. | Cần giải thích đặc trưng nào quan trọng khi phân loại. |
| **MLP** | Mạng nơ-ron học tốt mối quan hệ phi tuyến, **dự đoán cực nhanh**, code rất gọn với `MLPClassifier`. | Cần chọn số tầng ẩn và learning rate hợp lý. | Ứng dụng thực tế cần dự đoán nhanh và mở rộng dữ liệu lớn. |

**Phân tích sai số:** Giống **BOMBAY** dễ nhận diện nhất (đạt 100%) do kích thước hạt rất lớn. Các lỗi nhầm chủ yếu rơi vào hai cặp **SIRA ↔ DERMASON** và **BARBUNYA ↔ CALI** vì chúng có kích thước và hình dáng gần giống nhau, trong khi bộ dữ liệu chỉ có thông tin hình học mà chưa có màu sắc hay vân vỏ hạt.
"""
    )

    nb.cells = cells
    with open(OUT_NB, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated {OUT_NB} ({len(cells)} cells)")
    return OUT_NB


if __name__ == "__main__":
    build_notebook()

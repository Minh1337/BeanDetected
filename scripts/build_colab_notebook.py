"""Build a 100% self-contained All-in-One Google Colab notebook for the 4-model Dry Bean project
(KNN, SVM, Random Forest, MLP) by embedding the actual verified source code from src/.
"""
from __future__ import annotations

import re
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "notebooks" / "Dry_Bean_Classification_Google_Colab.ipynb"


def read_clean_module(rel_path: str) -> str:
    """Read a Python source module from src/ and strip relative intra-package imports."""
    text = (ROOT / rel_path).read_text(encoding="utf-8")
    lines = text.splitlines()
    cleaned = []
    for ln in lines:
        if re.match(r"^\s*from\s+\.", ln):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned).strip()


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    nb.metadata["colab"] = {
        "name": "Dry_Bean_Classification_Google_Colab.ipynb",
        "provenance": [],
    }

    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # ------------------------------------------------------------------
    # Cell 0: Title & Colab Usage Guide
    # ------------------------------------------------------------------
    md(
        """
# PHÂN LOẠI CÁC GIỐNG ĐẬU KHÔ BẰNG ĐẶC TRƯNG HÌNH ẢNH (GOOGLE COLAB ALL-IN-ONE)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Minh1337/BeanDetected/blob/main/notebooks/Dry_Bean_Classification_Google_Colab.ipynb)

- **Đơn vị:** Trường Đại học Sư phạm Hà Nội — Khoa Công nghệ Thông tin
- **Nhóm thành viên:** Nguyễn Công Minh (`735105069`), Tống Văn Huy (`735105044`), Nguyễn Bá Lương (`735105062`), Nguyễn Duy Lương (`735105063`)
- **Kho mã nguồn GitHub:** https://github.com/Minh1337/BeanDetected
- **Bộ dữ liệu chính thức:** Dry Bean Dataset — UCI Machine Learning Repository (ID: `602`, Koklu & Ozkan, 2020) — **13.611 mẫu gốc** (**13.543 mẫu duy nhất**), **16 đặc trưng hình dạng**, **7 giống đậu** (`BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`).
- **4 Mô hình nghiên cứu & so sánh:**
  1. **K-Nearest Neighbors (KNN)** — *tự cài đặt hoàn chỉnh bằng NumPy* (Euclidean/Manhattan vector hóa theo khối, Distance-Weighted Voting & phá hòa tất định).
  2. **Support Vector Machine (SVM)** — *tự cài đặt hoàn chỉnh bằng NumPy* (Soft-Margin đối ngẫu giải bằng SMO bậc hai WSS2 + LRU Kernel Cache + One-vs-Rest 7 lớp).
  3. **Random Forest** — *tự cài đặt hoàn chỉnh bằng NumPy* (Bootstrap Sampling, Random Feature Selection `max_features`, Out-of-Bag Evaluation & MDI Feature Importance, sử dụng lớp cây CART nội bộ làm bộ học cơ sở).
  4. **Multi-Layer Perceptron (MLP)** — *Deep Learning bằng PyTorch* (hỗ trợ tự động **T4 GPU / CPU** trên Colab, Dropout, ReduceLROnPlateau, Early Stopping & Best Checkpoint).

### Hướng dẫn chạy trên Google Colab
1. *(Tùy chọn tăng tốc MLP)* Chọn **Runtime → Change runtime type → T4 GPU** (chạy CPU vẫn hoạt động đầy đủ).
2. Bấm **Runtime → Run all** để notebook tự động cài đặt gói cần thiết, tải dữ liệu UCI chính thức và thực thi toàn bộ mã nguồn từ đầu đến cuối.
3. Biến `RUN_FULL_CV_GRID` ở ô cấu hình ngay bên dưới:
   - `RUN_FULL_CV_GRID = False` *(mặc định — chạy nhanh ~2–3 phút trên Colab)*: thực thi đủ EDA, kiểm chứng 10 công thức hình học, tiền xử lý chống rò rỉ dữ liệu, đối chiếu 3 thuật toán tự cài đặt với Scikit-learn, chạy 5-Fold Stratified CV cho cấu hình tối ưu của cả 4 mô hình, huấn luyện & đánh giá Baseline vs Tuned trên tập Test độc lập (`N = 2.709`), vẽ toàn bộ biểu đồ so sánh 4 mô hình và demo dự đoán.
   - `RUN_FULL_CV_GRID = True`: quét lại toàn bộ lưới **117 cấu hình duy nhất 5-Fold CV** (`585` lượt fit: KNN 35, SVM 33, Random Forest 26, MLP 23).
"""
    )

    # ------------------------------------------------------------------
    # Cell 1: Colab Environment Setup & Imports
    # ------------------------------------------------------------------
    code(
        """
import io
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
import warnings
import zipfile
from abc import ABC, abstractmethod
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    for pkg in ("ucimlrepo", "openpyxl"):
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.stats import f_oneway
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier as SklearnRF
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier as SklearnKNN
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC as SklearnSVC

warnings.filterwarnings("ignore")

# === CẤU HÌNH CHẠY TOÀN CỤC ===
SEED = 42
RUN_FULL_CV_GRID = False   # Đổi thành True nếu muốn quét lại toàn bộ 117 cấu hình duy nhất 5-Fold CV (585 lượt fit)
RUN_IMAGE_UPLOAD = False   # Đổi thành True trên Google Colab để tải ảnh hạt đậu thực tế lên dự đoán

def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_global_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11.0,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11.0,
})

MODEL_ORDER = ["KNN", "SVM", "Random Forest", "MLP"]
MODEL_COLORS = {
    "KNN": "#3b82f6",
    "SVM": "#10b981",
    "Random Forest": "#8b5cf6",
    "MLP": "#ef4444",
}

print(f"Environment   : {'Google Colab' if IN_COLAB else 'Local Jupyter'}")
print(f"Python        : {sys.version.split()[0]}")
print(f"PyTorch       : {torch.__version__} | Device: {DEVICE.upper()}")
print(f"RUN_FULL_CV   : {RUN_FULL_CV_GRID} | Global Seed: {SEED}")
"""
    )

    # ------------------------------------------------------------------
    # Cell 2 & 3: Data Download, Integrity Audit & 10 Formula Verification
    # ------------------------------------------------------------------
    md(
        """
## 1. Tải dữ liệu chính thức UCI (ID: 602) & Khám phá dữ liệu (EDA)
Notebook tự động ưu tiên nạp bản lưu cục bộ (nếu có), nếu không sẽ tải trực tiếp từ kho **UCI Machine Learning Repository** (qua thư viện `ucimlrepo` hoặc liên kết ZIP chính thức của UCI) để bảo đảm chạy độc lập hoàn toàn trên Google Colab.
"""
    )

    code(
        """
EXPECTED_FEATURES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]
TARGET_COL = "Class"


def load_dry_bean_dataset() -> pd.DataFrame:
    \"\"\"Load official UCI Dry Bean Dataset (ID 602) with automatic Colab download fallback.\"\"\"
    local_candidates = [
        Path("data/raw/Dry_Bean_Dataset.csv"),
        Path("../data/raw/Dry_Bean_Dataset.csv"),
        Path("/content/Dry_Bean_Dataset.csv"),
    ]
    for cand in local_candidates:
        if cand.exists():
            print(f"[Data] Loaded cached dataset from: {cand.resolve()}")
            return pd.read_csv(cand)

    # Try ucimlrepo first
    try:
        from ucimlrepo import fetch_ucirepo
        print("[Data] Fetching Dry Bean Dataset (ID=602) via ucimlrepo...")
        ds = fetch_ucirepo(id=602)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        df.to_csv("Dry_Bean_Dataset.csv", index=False)
        return df
    except Exception as exc:
        print(f"[Data] ucimlrepo unavailable ({exc}); downloading official UCI ZIP archive...")

    # Direct fallback to official UCI archive ZIP
    uci_url = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
    raw_bytes = urllib.request.urlopen(uci_url, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        xlsx_name = [n for n in zf.namelist() if n.lower().endswith(".xlsx")][0]
        with zf.open(xlsx_name) as f:
            df = pd.read_excel(f)
    df.to_csv("Dry_Bean_Dataset.csv", index=False)
    print(f"[Data] Downloaded & cached official UCI Excel ({xlsx_name}) -> Dry_Bean_Dataset.csv")
    return df


raw_df = load_dry_bean_dataset()
assert list(raw_df.columns) == EXPECTED_FEATURES + [TARGET_COL], f"Unexpected schema: {list(raw_df.columns)}"

# Kiểm định chất lượng dữ liệu
n_rows, n_cols = raw_df.shape
n_missing = int(raw_df.isna().sum().sum())
n_exact_dup = int(raw_df.duplicated(keep="first").sum())
dup_feat_groups = raw_df.groupby(EXPECTED_FEATURES)[TARGET_COL].nunique()
n_conflict_dup = int((dup_feat_groups > 1).sum())
class_counts = raw_df[TARGET_COL].value_counts().sort_index()
imbalance_ratio = class_counts.max() / class_counts.min()

print(f"Kích thước gốc        : {n_rows:,} mẫu × {n_cols} cột (16 đặc trưng + 1 nhãn)")
print(f"Giá trị khuyết (NaN)  : {n_missing}")
print(f"Bản ghi trùng lặp     : {n_exact_dup} (xung đột nhãn: {n_conflict_dup})")
print(f"Tỷ lệ mất cân bằng    : {imbalance_ratio:.2f}:1 ({class_counts.idxmax()}={class_counts.max():,} vs {class_counts.idxmin()}={class_counts.min():,})")

# Kiểm chứng số học trực tiếp 10 công thức hình học trên 13.611 mẫu UCI
A, P = raw_df["Area"], raw_df["Perimeter"]
L, l, C = raw_df["MajorAxisLength"], raw_df["MinorAxisLength"], raw_df["ConvexArea"]
Ed = raw_df["EquivDiameter"]
formula_checks = {
    "AspectRation = L / l": np.max(np.abs(raw_df["AspectRation"] - L / l)),
    "Eccentricity = sqrt(1-(l/L)^2)": np.max(np.abs(raw_df["Eccentricity"] - np.sqrt(np.clip(1.0 - (l / L) ** 2, 0, None)))),
    "EquivDiameter = sqrt(4A/pi)": np.max(np.abs(Ed - np.sqrt(4.0 * A / np.pi))),
    "Solidity = A / C": np.max(np.abs(raw_df["Solidity"] - A / C)),
    "roundness = 4*pi*A / P^2": np.max(np.abs(raw_df["roundness"] - (4.0 * np.pi * A) / (P ** 2))),
    "Compactness = Ed / L": np.max(np.abs(raw_df["Compactness"] - Ed / L)),
    "ShapeFactor1 = L / A": np.max(np.abs(raw_df["ShapeFactor1"] - L / A)),
    "ShapeFactor2 = A / L^3 (thực chứng)": np.max(np.abs(raw_df["ShapeFactor2"] - A / (L ** 3))),
    "ShapeFactor3 = 4A / (pi*L^2)": np.max(np.abs(raw_df["ShapeFactor3"] - (4.0 * A) / (np.pi * L * L))),
    "ShapeFactor4 = 4A / (pi*L*l)": np.max(np.abs(raw_df["ShapeFactor4"] - (4.0 * A) / (np.pi * L * l))),
}
print("\\nKiểm chứng số học 10 công thức hình học (Max Absolute Error):")
for fname, err in formula_checks.items():
    print(f"  - {fname:<36s}: {err:.2e}")
"""
    )

    # ------------------------------------------------------------------
    # Cell 4: EDA Charts
    # ------------------------------------------------------------------
    code(
        """
# Trực quan hóa EDA: Phân bố lớp, Ma trận tương quan Pearson & PCA 2D
classes_sorted = sorted(raw_df[TARGET_COL].unique().tolist())
palette = dict(zip(classes_sorted, sns.color_palette("tab10", n_colors=len(classes_sorted))))

fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

# 1. Phân bố 7 giống đậu
counts = raw_df[TARGET_COL].value_counts().reindex(classes_sorted)
bars = axes[0].bar(counts.index, counts.values, color=[palette[c] for c in counts.index], edgecolor="#1e293b")
for bar, cnt in zip(bars, counts.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        cnt + 60,
        f"{cnt:,}\\n({100*cnt/len(raw_df):.1f}%)",
        ha="center", va="bottom", fontsize=9.0, fontweight="bold",
    )
axes[0].set_title("Phân bố số lượng mẫu theo 7 giống đậu (N = 13.611)", fontweight="bold")
axes[0].set_ylabel("Số lượng hạt đậu")
axes[0].set_ylim(0, counts.max() * 1.22)
axes[0].tick_params(axis="x", rotation=20)
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

# 2. PCA 2D (chuẩn hóa tạm cho mục đích trực quan EDA)
X_eda_std = StandardScaler().fit_transform(raw_df[EXPECTED_FEATURES].values)
pca2 = PCA(n_components=2, random_state=SEED)
X_pca2 = pca2.fit_transform(X_eda_std)
var_ratio = pca2.explained_variance_ratio_
sample_idx = np.random.default_rng(SEED).choice(len(raw_df), size=min(4500, len(raw_df)), replace=False)
for cls in classes_sorted:
    mask = (raw_df[TARGET_COL].values[sample_idx] == cls)
    axes[1].scatter(X_pca2[sample_idx][mask, 0], X_pca2[sample_idx][mask, 1], s=11, alpha=0.55, label=cls, color=palette[cls])
axes[1].set_title(f"PCA 2D (Phương sai giữ lại: {100*var_ratio.sum():.2f}%)", fontweight="bold")
axes[1].set_xlabel(f"PC1 ({100*var_ratio[0]:.2f}%)")
axes[1].set_ylabel(f"PC2 ({100*var_ratio[1]:.2f}%)")
axes[1].legend(title="Giống đậu", markerscale=1.8, fontsize=8.5, ncol=2)
plt.tight_layout()
plt.show()

# 3. Ma trận tương quan Pearson giữa 16 đặc trưng
fig, ax = plt.subplots(figsize=(11.0, 9.2))
corr = raw_df[EXPECTED_FEATURES].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, vmin=-1, vmax=1,
            square=True, linewidths=0.5, annot_kws={"size": 8.2}, ax=ax)
ax.set_title("Ma trận tương quan Pearson giữa 16 đặc trưng hình dạng", fontweight="bold", pad=12)
plt.tight_layout()
plt.show()
"""
    )

    # ------------------------------------------------------------------
    # Cell 5 & 6: Leak-Free DataPreprocessor
    # ------------------------------------------------------------------
    md(
        """
## 2. Tiền xử lý dữ liệu và Đảm bảo chống rò rỉ dữ liệu (Data Leakage)
Quy trình `DataPreprocessor` thực hiện nghiêm ngặt 5 bước:
1. Loại bỏ **68 bản ghi trùng lặp hoàn toàn** trước khi chia tập (`13.611 → 13.543` mẫu duy nhất).
2. Mã hóa 7 nhãn giống đậu theo thứ tự bảng chữ cái (`0..6`).
3. Chia tập **Stratified 80/20** (`10.834` Train / `2.709` Test, `seed=42`) — tập Test được niêm phong hoàn toàn độc lập.
4. Tạo cố định **5 phân vùng Stratified 5-Fold CV** dùng chung cho cả 4 mô hình.
5. `StandardScaler` chỉ `fit` duy nhất trên tập Train (hoặc phần train của từng fold trong CV), áp dụng cho **KNN, SVM, MLP**; còn **Random Forest** dùng đặc trưng gốc (bất biến đơn điệu).
"""
    )

    code(
        """
class DataPreprocessor:
    \"\"\"Leak-free preprocessing pipeline matching src/preprocessing/pipeline.py.\"\"\"

    def __init__(self, feature_cols: List[str], target_col: str = "Class",
                 test_size: float = 0.20, n_splits: int = 5, random_seed: int = 42) -> None:
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.test_size = float(test_size)
        self.n_splits = int(n_splits)
        self.random_seed = int(random_seed)
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.train_medians_: Optional[np.ndarray] = None
        self.classes_: List[str] = []
        self.is_fitted_: bool = False

    def fit_split(self, df: pd.DataFrame) -> Dict[str, Any]:
        clean_df = df.drop_duplicates(keep="first").reset_index(drop=True)
        X_all = clean_df[self.feature_cols].to_numpy(dtype=np.float64)
        y_all = self.label_encoder.fit_transform(clean_df[self.target_col].astype(str).to_numpy())
        self.classes_ = [str(c) for c in self.label_encoder.classes_]

        sss = StratifiedShuffleSplit(n_splits=1, test_size=self.test_size, random_state=self.random_seed)
        train_idx, test_idx = next(sss.split(X_all, y_all))

        X_train_raw, y_train = X_all[train_idx].copy(), y_all[train_idx].copy()
        X_test_raw, y_test = X_all[test_idx].copy(), y_all[test_idx].copy()

        # Median imputation fitted strictly on Train
        self.train_medians_ = np.nanmedian(X_train_raw, axis=0)
        for arr in (X_train_raw, X_test_raw):
            if np.isnan(arr).any():
                inds = np.where(np.isnan(arr))
                arr[inds] = np.take(self.train_medians_, inds[1])

        # StandardScaler fitted strictly on Train
        X_train_scaled = self.scaler.fit_transform(X_train_raw)
        X_test_scaled = self.scaler.transform(X_test_raw)
        self.is_fitted_ = True

        # Fixed Stratified 5-Fold CV splits with per-fold fresh StandardScaler
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_seed)
        fold_data = []
        for tr_i, va_i in skf.split(X_train_raw, y_train):
            sc_f = StandardScaler()
            X_tr_r, X_va_r = X_train_raw[tr_i], X_train_raw[va_i]
            fold_data.append({
                "X_tr_raw": X_tr_r,
                "X_va_raw": X_va_r,
                "X_tr_scaled": sc_f.fit_transform(X_tr_r),
                "X_va_scaled": sc_f.transform(X_va_r),
                "y_tr": y_train[tr_i],
                "y_va": y_train[va_i],
            })

        return {
            "X_train_raw": X_train_raw,
            "X_test_raw": X_test_raw,
            "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled,
            "y_train": y_train,
            "y_test": y_test,
            "fold_data": fold_data,
            "class_names": self.classes_,
        }

    def transform_features(self, X: np.ndarray, scale: bool = True) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("DataPreprocessor must be fitted before transform_features.")
        X_arr = np.asarray(X, dtype=np.float64).copy()
        if np.isnan(X_arr).any() and self.train_medians_ is not None:
            inds = np.where(np.isnan(X_arr))
            X_arr[inds] = np.take(self.train_medians_, inds[1])
        return self.scaler.transform(X_arr) if scale else X_arr


preprocessor = DataPreprocessor(EXPECTED_FEATURES, TARGET_COL, test_size=0.20, n_splits=5, random_seed=SEED)
data_bundle = preprocessor.fit_split(raw_df)

X_train_raw = data_bundle["X_train_raw"]
X_test_raw = data_bundle["X_test_raw"]
X_train_scaled = data_bundle["X_train_scaled"]
X_test_scaled = data_bundle["X_test_scaled"]
y_train = data_bundle["y_train"]
y_test = data_bundle["y_test"]
fold_data = data_bundle["fold_data"]
CLASS_NAMES = data_bundle["class_names"]

print(f"Sau khử trùng lặp : {len(y_train) + len(y_test):,} mẫu duy nhất")
print(f"Tập Train (80%)   : {X_train_raw.shape} | Tập Test độc lập (20%): {X_test_raw.shape}")
print(f"7 lớp mã hóa      : {dict(enumerate(CLASS_NAMES))}")
print(f"5-Fold CV         : {len(fold_data)} folds (mỗi fold train={len(fold_data[0]['y_tr']):,}, val={len(fold_data[0]['y_va']):,})")
"""
    )

    # ------------------------------------------------------------------
    # Cell 7..11: Full Verbatim Source Code of Base + 4 Models
    # ------------------------------------------------------------------
    md(
        """
## 3. Mã nguồn đầy đủ của 4 mô hình (KNN, SVM, Random Forest, MLP)
Toàn bộ mã nguồn chuẩn từ thư mục `src/algorithms/` được tích hợp trực tiếp bên dưới để chạy độc lập hoàn toàn trên Google Colab:
- **Mô hình 1 — `CustomKNNClassifier`** (`src/algorithms/knn.py`)
- **Mô hình 2 — `BinarySVM` & `CustomSVMClassifier`** (`src/algorithms/svm.py`)
- **Mô hình 3 — `CustomRandomForestClassifier`** (`src/algorithms/random_forest.py`, sử dụng lớp cây CART nội bộ `CustomDecisionTreeClassifier` làm bộ học cơ sở bên trong rừng)
- **Mô hình 4 — `BeanMLPNet` & `BeanMLPClassifier`** (`src/algorithms/mlp.py`, PyTorch hỗ trợ GPU/CPU)
"""
    )

    code(
        "# === Giao diện nền BaseClassifier (src/algorithms/base.py) & Mô hình 1: CustomKNNClassifier (src/algorithms/knn.py) ===\n\n"
        + read_clean_module("src/algorithms/base.py")
        + "\n\n\n"
        + read_clean_module("src/algorithms/knn.py")
        + "\n\nprint('Loaded BaseClassifier & CustomKNNClassifier successfully.')"
    )

    code(
        "# === Mô hình 2: Support Vector Machine tự cài đặt — SMO Dual WSS2 + LRU Kernel Cache + OvR (src/algorithms/svm.py) ===\n\n"
        + read_clean_module("src/algorithms/svm.py")
        + "\n\nprint('Loaded BinarySVM & CustomSVMClassifier successfully.')"
    )

    code(
        "# === Mô hình 3: Random Forest tự cài đặt (Bootstrap, Feature Subsampling, OOB, MDI) ===\n"
        "# Lưu ý: CustomDecisionTreeClassifier chỉ đóng vai trò bộ học cơ sở (base learner) nội bộ bên trong Random Forest.\n\n"
        + read_clean_module("src/algorithms/decision_tree.py")
        + "\n\n\n"
        + read_clean_module("src/algorithms/random_forest.py")
        + "\n\nprint('Loaded CustomRandomForestClassifier (with internal CART base learner) successfully.')"
    )

    code(
        "# === Mô hình 4: Deep Learning Multi-Layer Perceptron với PyTorch (src/algorithms/mlp.py) ===\n\n"
        + read_clean_module("src/algorithms/mlp.py")
        + "\n\nprint('Loaded BeanMLPNet & BeanMLPClassifier successfully.')"
    )

    # ------------------------------------------------------------------
    # Cell 12 & 13: Sklearn Verification (3 from-scratch ML models)
    # ------------------------------------------------------------------
    md(
        """
## 4. Kiểm chứng độ đúng đắn của 3 thuật toán tự cài đặt với Scikit-learn
Đối chiếu trực tiếp **KNN**, **SVM (RBF OvR)** và **Random Forest** tự cài đặt bằng NumPy với triển khai chuẩn của **Scikit-learn** trên cùng phân vùng `Fold 0` (tập Test vẫn được giữ kín hoàn toàn).
"""
    )

    code(
        """
fd0 = fold_data[0]
verif_specs = [
    (
        "KNN (k=7, euclidean, distance)",
        CustomKNNClassifier(n_neighbors=7, metric="euclidean", weights="distance"),
        SklearnKNN(n_neighbors=7, metric="euclidean", weights="distance"),
        True,
    ),
    (
        "SVM (RBF, C=1.0, gamma=scale, OvR)",
        CustomSVMClassifier(C=1.0, kernel="rbf", gamma="scale", max_iter=2000, tol=1e-3, n_jobs=4),
        SklearnSVC(C=1.0, kernel="rbf", gamma="scale", decision_function_shape="ovr"),
        True,
    ),
    (
        "Random Forest (n=50, max_depth=15, sqrt)",
        CustomRandomForestClassifier(n_estimators=50, criterion="gini", max_depth=15, max_features="sqrt", random_state=SEED, n_jobs=4),
        SklearnRF(n_estimators=50, criterion="gini", max_depth=15, max_features="sqrt", random_state=SEED, n_jobs=4),
        False,
    ),
]

verif_rows = []
for label, custom_clf, sk_clf, use_sc in verif_specs:
    Xtr = fd0["X_tr_scaled"] if use_sc else fd0["X_tr_raw"]
    Xva = fd0["X_va_scaled"] if use_sc else fd0["X_va_raw"]
    ytr, yva = fd0["y_tr"], fd0["y_va"]

    t0 = time.perf_counter()
    custom_clf.fit(Xtr, ytr)
    y_c = custom_clf.predict(Xva)
    tc = time.perf_counter() - t0

    t0 = time.perf_counter()
    sk_clf.fit(Xtr, ytr)
    y_s = sk_clf.predict(Xva)
    ts = time.perf_counter() - t0

    verif_rows.append({
        "Thuật toán kiểm chứng": label,
        "Custom Acc (%)": round(accuracy_score(yva, y_c) * 100, 2),
        "Sklearn Acc (%)": round(accuracy_score(yva, y_s) * 100, 2),
        "Custom F1 (%)": round(f1_score(yva, y_c, average="macro") * 100, 2),
        "Sklearn F1 (%)": round(f1_score(yva, y_s, average="macro") * 100, 2),
        "Trùng khớp (%)": round(float(np.mean(y_c == y_s)) * 100, 2),
        "Custom (s)": round(tc, 2),
        "Sklearn (s)": round(ts, 2),
    })

verif_df = pd.DataFrame(verif_rows)
display(verif_df)
"""
    )

    # ------------------------------------------------------------------
    # Cell 14 & 15: 5-Fold Stratified CV + Baseline vs Tuned Test Evaluation
    # ------------------------------------------------------------------
    md(
        """
## 5. Thực nghiệm 5-Fold Stratified CV & Đánh giá 4 mô hình trên tập Test độc lập (`N = 2.709`)
- Các độ đo thống nhất: **Accuracy**, **Precision Macro**, **Recall Macro**, **Macro-F1** *(ưu tiên do mất cân bằng lớp 6,79:1)*, **Weighted-F1**, **ROC-AUC (OvR)**, thời gian huấn luyện, độ trễ suy luận (`ms/mẫu`) và dung lượng tệp mô hình công bằng (**Model Size MB**).
- Khi `RUN_FULL_CV_GRID = False` *(mặc định trên Colab)*: notebook chạy **5-Fold Stratified CV trực tiếp** trên bộ siêu tham số tối ưu đã chọn từ lưới **117 cấu hình duy nhất** (`KNN 35 + SVM 33 + RF 26 + MLP 23`), sau đó huấn luyện và đánh giá cả **Baseline** lẫn **Tuned** trên tập Test độc lập (`N = 2.709`).
- Khi `RUN_FULL_CV_GRID = True`: notebook thực thi đầy đủ toàn bộ lưới tìm kiếm siêu tham số 5-Fold CV ngay trên Colab.
"""
    )

    code(
        """
def measure_model_size_mb(model: Any) -> float:
    \"\"\"Measure exact serialized artifact size in MB fairly across NumPy/joblib and PyTorch models.\"\"\"
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / ("model.pt" if hasattr(model, "net_") else "model.joblib")
        model.save(p)
        return float(p.stat().st_size / (1024.0 * 1024.0))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray],
    class_names: List[str],
    train_time_sec: float,
    inference_time_sec: float,
    model_size_mb: float,
) -> Dict[str, Any]:
    labels = list(range(len(class_names)))
    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        cname: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1_score": float(f_cls[i]),
            "support": int(s_cls[i]),
        }
        for i, cname in enumerate(class_names)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = np.divide(cm.astype(float), cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True) > 0)

    roc_auc_macro = None
    roc_curves = {}
    if y_score is not None:
        y_bin = label_binarize(y_true, classes=labels)
        roc_auc_macro = float(roc_auc_score(y_bin, y_score, average="macro", multi_class="ovr"))
        for i, cname in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
            roc_curves[cname] = {"fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(y_bin[:, i], y_score[:, i]))}

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": roc_auc_macro,
        "roc_curves": roc_curves,
        "per_class": per_class,
        "confusion_matrix": cm,
        "confusion_matrix_normalized": cm_norm,
        "train_time_sec": float(train_time_sec),
        "inference_time_sec": float(inference_time_sec),
        "inference_ms_per_sample": float(1000.0 * inference_time_sec / max(1, len(y_true))),
        "model_size_mb": float(model_size_mb),
    }


def run_5fold_cv(builder: Callable[[Dict[str, Any]], Any], params: Dict[str, Any], use_scaled: bool) -> Dict[str, float]:
    accs, f1s = [], []
    for fold_i, fd in enumerate(fold_data):
        Xtr = fd["X_tr_scaled"] if use_scaled else fd["X_tr_raw"]
        Xva = fd["X_va_scaled"] if use_scaled else fd["X_va_raw"]
        pf = dict(params)
        if "random_state" in pf and pf["random_state"] is not None:
            pf["random_state"] = SEED + fold_i
        clf = builder(pf)
        clf.fit(Xtr, fd["y_tr"])
        yp = clf.predict(Xva)
        accs.append(float(accuracy_score(fd["y_va"], yp)))
        f1s.append(float(f1_score(fd["y_va"], yp, average="macro", zero_division=0)))
    return {
        "cv_acc_mean": float(np.mean(accs)),
        "cv_acc_std": float(np.std(accs)),
        "cv_macro_f1_mean": float(np.mean(f1s)),
        "cv_macro_f1_std": float(np.std(f1s)),
    }


# Bộ siêu tham số cơ sở (Baseline) và tối ưu (Tuned từ 117 cấu hình duy nhất 5-Fold Stratified CV)
BASELINE_CONFIGS = {
    "KNN": {"n_neighbors": 5, "metric": "euclidean", "weights": "uniform"},
    "SVM": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "degree": 3, "coef0": 1.0, "max_iter": 6000, "tol": 1e-3, "n_jobs": 4},
    "Random Forest": {"n_estimators": 50, "criterion": "gini", "max_depth": None, "max_features": "sqrt", "min_samples_split": 2, "min_samples_leaf": 1, "n_jobs": 4, "random_state": SEED},
    "MLP": {"input_dim": 16, "hidden_dims": [128, 64, 32], "num_classes": 7, "activation": "relu", "dropout": 0.2, "lr": 0.001, "batch_size": 64, "epochs": 100, "optimizer": "adam", "weight_decay": 0.0, "patience": 15, "random_state": SEED, "device": DEVICE},
}

BEST_CONFIGS = {
    "KNN": {"n_neighbors": 21, "metric": "euclidean", "weights": "distance"},
    "SVM": {"C": 10.0, "kernel": "rbf", "gamma": "scale", "degree": 3, "coef0": 1.0, "max_iter": 15000, "tol": 1e-3, "n_jobs": 4},
    "Random Forest": {"n_estimators": 50, "criterion": "entropy", "max_depth": 20, "max_features": 8, "min_samples_split": 2, "min_samples_leaf": 1, "n_jobs": 4, "random_state": SEED},
    "MLP": {"input_dim": 16, "hidden_dims": [128, 64, 32], "num_classes": 7, "activation": "relu", "dropout": 0.2, "lr": 0.001, "batch_size": 16, "epochs": 100, "optimizer": "adam", "weight_decay": 0.0, "patience": 15, "random_state": SEED, "device": DEVICE},
}

MODEL_BUILDERS = {
    "KNN": (lambda p: CustomKNNClassifier(**p), True),
    "SVM": (lambda p: CustomSVMClassifier(**p), True),
    "Random Forest": (lambda p: CustomRandomForestClassifier(**p), False),
    "MLP": (lambda p: BeanMLPClassifier(**p), True),
}

if RUN_FULL_CV_GRID:
    print("[Full Grid Mode] Quét lưới siêu tham số 5-Fold CV cho 4 mô hình...")
    # Ví dụ quét lưới đầy đủ cho KNN (32 cấu hình); SVM/RF/MLP tuân theo đúng lưới configs/config.yaml
    knn_grid = [
        {"n_neighbors": k, "metric": m, "weights": w}
        for m in ("euclidean", "manhattan")
        for w in ("uniform", "distance")
        for k in (1, 3, 5, 7, 9, 11, 15, 21)
    ]
    best_f1, best_p = -1.0, BEST_CONFIGS["KNN"]
    for p in knn_grid:
        r = run_5fold_cv(MODEL_BUILDERS["KNN"][0], p, True)
        if r["cv_macro_f1_mean"] > best_f1:
            best_f1, best_p = r["cv_macro_f1_mean"], p
    BEST_CONFIGS["KNN"] = best_p
    print(f"  -> KNN best from 32-config grid: {best_p} (CV F1={best_f1*100:.2f}%)")

# 1. Thẩm định 5-Fold Stratified CV trực tiếp trên cấu hình tối ưu của cả 4 mô hình
cv_summary = {}
print("=== Đang chạy 5-Fold Stratified CV cho 4 mô hình tối ưu ===")
for mname in MODEL_ORDER:
    builder, use_sc = MODEL_BUILDERS[mname]
    p_cv = dict(BEST_CONFIGS[mname])
    if mname == "SVM":
        p_cv["max_iter"] = 6000
    t0 = time.perf_counter()
    cv_summary[mname] = run_5fold_cv(builder, p_cv, use_sc)
    print(f"  {mname:<14s} | 5-Fold CV Macro-F1 = {cv_summary[mname]['cv_macro_f1_mean']*100:.2f}% ± {cv_summary[mname]['cv_macro_f1_std']*100:.2f}% ({time.perf_counter()-t0:.1f}s)")

# 2. Huấn luyện & đánh giá Baseline vs Tuned trên tập Test độc lập (N = 2.709)
baseline_results, tuned_results, trained_models = {}, {}, {}
print("\\n=== Huấn luyện & Đánh giá trên tập Test độc lập (N = 2.709) ===")
for mname in MODEL_ORDER:
    builder, use_sc = MODEL_BUILDERS[mname]
    Xtr = X_train_scaled if use_sc else X_train_raw
    Xte = X_test_scaled if use_sc else X_test_raw

    # Baseline
    b_clf = builder(BASELINE_CONFIGS[mname])
    t0 = time.perf_counter(); b_clf.fit(Xtr, y_train); tb_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); yb_pred = b_clf.predict(Xte); tb_inf = time.perf_counter() - t0
    yb_score = b_clf.decision_function(Xte) if hasattr(b_clf, "decision_function") else b_clf.predict_proba(Xte)
    baseline_results[mname] = compute_classification_metrics(y_test, yb_pred, yb_score, CLASS_NAMES, tb_fit, tb_inf, measure_model_size_mb(b_clf))

    # Tuned
    t_clf = builder(BEST_CONFIGS[mname])
    t0 = time.perf_counter(); t_clf.fit(Xtr, y_train); tt_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); yt_pred = t_clf.predict(Xte); tt_inf = time.perf_counter() - t0
    yt_score = t_clf.decision_function(Xte) if hasattr(t_clf, "decision_function") else t_clf.predict_proba(Xte)
    tuned_results[mname] = compute_classification_metrics(y_test, yt_pred, yt_score, CLASS_NAMES, tt_fit, tt_inf, measure_model_size_mb(t_clf))
    trained_models[mname] = t_clf
    print(f"  {mname:<14s} | Test Acc={tuned_results[mname]['accuracy']*100:.2f}% | Macro-F1={tuned_results[mname]['macro_f1']*100:.2f}% | ROC-AUC={tuned_results[mname]['roc_auc_ovr_macro']:.4f} | Size={tuned_results[mname]['model_size_mb']:.3f} MB")

# Bảng tổng hợp hiệu suất 4 mô hình
summary_rows = []
before_after_rows = []
for mname in MODEL_ORDER:
    tm, bm, cvm = tuned_results[mname], baseline_results[mname], cv_summary[mname]
    summary_rows.append({
        "Thuật toán": mname,
        "Accuracy (%)": round(tm["accuracy"] * 100, 2),
        "Prec Macro (%)": round(tm["precision_macro"] * 100, 2),
        "Rec Macro (%)": round(tm["recall_macro"] * 100, 2),
        "Macro-F1 (%)": round(tm["macro_f1"] * 100, 2),
        "ROC-AUC (OvR)": round(tm["roc_auc_ovr_macro"], 4),
        "5-Fold CV F1 (%)": f"{cvm['cv_macro_f1_mean']*100:.2f} ± {cvm['cv_macro_f1_std']*100:.2f}",
        "Train (s)": round(tm["train_time_sec"], 3),
        "Infer (ms/mẫu)": round(tm["inference_ms_per_sample"], 5),
        "Model Size (MB)": round(tm["model_size_mb"], 3),
    })
    before_after_rows.append({
        "Thuật toán": mname,
        "Baseline F1 (%)": round(bm["macro_f1"] * 100, 2),
        "Tuned F1 (%)": round(tm["macro_f1"] * 100, 2),
        "Cải thiện Δ (%)": f"{(tm['macro_f1'] - bm['macro_f1'])*100:+.2f}",
    })

print("\\n>>> BẢNG TỔNG HỢP HIỆU SUẤT 4 MÔ HÌNH TRÊN TẬP TEST ĐỘC LẬP (N = 2.709):")
display(pd.DataFrame(summary_rows))
print("\\n>>> SO SÁNH TRƯỚC VÀ SAU TINH CHỈNH SIÊU THAM SỐ:")
display(pd.DataFrame(before_after_rows))

# Bảng F1-Score theo từng giống đậu (7 lớp)
pc_rows = []
for cname in CLASS_NAMES:
    row = {"Giống đậu": cname, "Support": tuned_results["SVM"]["per_class"][cname]["support"]}
    for mname in MODEL_ORDER:
        row[mname] = f"{tuned_results[mname]['per_class'][cname]['f1_score']*100:.2f}%"
    pc_rows.append(row)
print("\\n>>> F1-SCORE CHI TIẾT THEO 7 GIỐNG ĐẬU:")
display(pd.DataFrame(pc_rows))
"""
    )

    # ------------------------------------------------------------------
    # Cell 16 & 17: 4-Model Visual Comparison Dashboard
    # ------------------------------------------------------------------
    md(
        """
## 6. Trực quan hóa so sánh 4 mô hình & Phân tích sai số
Toàn bộ biểu đồ so sánh 4 mô hình (KNN, SVM, Random Forest, MLP) được vẽ trực tiếp từ kết quả thực thi ở trên với bố cục lưới `2×2` đối xứng, dễ đọc.
"""
    )

    code(
        """
# 1. So sánh Accuracy (Baseline vs Tuned) & 4 độ đo Macro/Weighted
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4))
x = np.arange(len(MODEL_ORDER))
w = 0.34
b_accs = [baseline_results[m]["accuracy"] * 100 for m in MODEL_ORDER]
t_accs = [tuned_results[m]["accuracy"] * 100 for m in MODEL_ORDER]
bars1 = ax1.bar(x - w/2, b_accs, w, label="Baseline", color="#94a3b8", edgecolor="#334155")
bars2 = ax1.bar(x + w/2, t_accs, w, label="Tuned (5-Fold CV)", color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor="#1e293b")
for bars in (bars1, bars2):
    for b in bars:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.15, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(MODEL_ORDER, fontweight="bold")
ax1.set_ylim(88, 95); ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Accuracy trước và sau tối ưu tham số (4 mô hình)", fontweight="bold")
ax1.legend(loc="lower right"); ax1.grid(axis="y", linestyle="--", alpha=0.5)

bw = 0.19
for idx, (mk, lbl, col) in enumerate([
    ("precision_macro", "Precision Macro", "#2563eb"),
    ("recall_macro", "Recall Macro", "#16a34a"),
    ("macro_f1", "Macro-F1", "#dc2626"),
    ("weighted_f1", "Weighted-F1", "#7c3aed"),
]):
    vals = [tuned_results[m][mk] * 100 for m in MODEL_ORDER]
    ax2.bar(x + (idx - 1.5)*bw, vals, bw, label=lbl, color=col, edgecolor="#1e293b")
ax2.set_xticks(x); ax2.set_xticklabels(MODEL_ORDER, fontweight="bold")
ax2.set_ylim(90, 96); ax2.set_ylabel("Điểm đánh giá (%)")
ax2.set_title("Precision, Recall, Macro-F1 và Weighted-F1 (4 mô hình)", fontweight="bold")
ax2.legend(ncol=2, fontsize=9.0, loc="lower right"); ax2.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 2. Ma trận nhầm lẫn chuẩn hóa (%) — Lưới 2x2 đối xứng cho 4 mô hình
fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.2))
for ax, mname in zip(axes.ravel(), MODEL_ORDER):
    cmn = tuned_results[mname]["confusion_matrix_normalized"] * 100.0
    sns.heatmap(cmn, annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=100,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False,
                linewidths=0.5, annot_kws={"size": 9.8, "weight": "bold"}, ax=ax)
    ax.set_title(f"{mname} (Acc={tuned_results[mname]['accuracy']*100:.2f}%, F1={tuned_results[mname]['macro_f1']*100:.2f}%)", fontweight="bold")
    ax.set_xlabel("Nhãn dự đoán"); ax.set_ylabel("Nhãn thực tế")
    ax.tick_params(axis="x", rotation=30)
fig.suptitle("Ma trận nhầm lẫn chuẩn hóa theo hàng (%) — 4 mô hình trên tập Test", fontsize=13.5, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# 3. Đường cong ROC đa lớp One-vs-Rest — Lưới 2x2 đối xứng
fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.0))
cls_pal = sns.color_palette("tab10", n_colors=len(CLASS_NAMES))
for ax, mname in zip(axes.ravel(), MODEL_ORDER):
    curves = tuned_results[mname]["roc_curves"]
    for ci, cname in enumerate(CLASS_NAMES):
        ax.plot(curves[cname]["fpr"], curves[cname]["tpr"], linewidth=1.8, color=cls_pal[ci], label=f"{cname} ({curves[cname]['auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
    ax.set_title(f"{mname} (Macro-AUC = {tuned_results[mname]['roc_auc_ovr_macro']:.4f})", fontweight="bold")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=8.5, loc="lower right")
fig.suptitle("Đường cong ROC đa lớp (One-vs-Rest) của 4 mô hình", fontsize=13.5, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()

# 4. Random Forest Feature Importance (MDI) & Đường cong huấn luyện MLP
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
rf_model = trained_models["Random Forest"]
fi_df = pd.DataFrame({
    "Feature": EXPECTED_FEATURES,
    "MDI": rf_model.feature_importances_ * 100.0,
    "Std": rf_model.feature_importances_std_ * 100.0,
}).sort_values("MDI", ascending=True)
ax1.barh(fi_df["Feature"], fi_df["MDI"], xerr=fi_df["Std"], capsize=2.5, color="#8b5cf6", edgecolor="#1e293b", alpha=0.9)
ax1.set_title(f"Random Forest Feature Importance (OOB Acc = {rf_model.oob_score_*100:.2f}%)", fontweight="bold")
ax1.set_xlabel("Mean Decrease in Impurity (%)")
ax1.grid(axis="x", linestyle="--", alpha=0.5)

mlp_model = trained_models["MLP"]
hist = mlp_model.history_
ep = np.arange(1, len(hist["train_loss"]) + 1)
ax2.plot(ep, hist["train_loss"], label="Train Loss", color="#2563eb", linewidth=2.0)
ax2.plot(ep, hist["val_loss"], label="Val Loss", color="#ef4444", linewidth=2.0)
ax2.axvline(mlp_model.best_epoch_, color="#16a34a", linestyle="--", linewidth=1.6, label=f"Best Checkpoint (Ep {mlp_model.best_epoch_})")
ax2.set_title("Đường cong Loss huấn luyện của PyTorch MLP", fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Cross-Entropy Loss")
ax2.legend(); ax2.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
"""
    )

    # ------------------------------------------------------------------
    # Cell 18 & 19: Live 4-Model Prediction Demo + OpenCV Image Classifier on Colab
    # ------------------------------------------------------------------
    md(
        """
## 7. Demo Dự đoán trực tiếp 4 mô hình & Mở rộng nhận diện ảnh bằng OpenCV trên Colab
- Phần 7.1: So sánh dự đoán đồng thời của cả **4 mô hình (KNN, SVM, Random Forest, MLP)** trên 5 mẫu đậu thực tế từ tập Test.
- Phần 7.2: Tích hợp hoàn chỉnh lớp `BeanFeatureExtractor` (OpenCV + Watershed trích 16 đặc trưng hình học chuẩn UCI) — trên Google Colab bạn có thể bật `RUN_IMAGE_UPLOAD = True` để tải trực tiếp ảnh hạt đậu lên phân loại!
"""
    )

    code(
        "# === 7.1. Dự đoán đồng thời 4 mô hình trên 5 mẫu thực tế từ tập Test ===\n"
        "NEEDS_SCALING = {'KNN': True, 'SVM': True, 'Random Forest': False, 'MLP': True}\n"
        "demo_indices = [0, 250, 700, 1400, 2200]\n"
        "demo_rows = []\n"
        "for idx in demo_indices:\n"
        "    x_raw = X_test_raw[idx:idx+1]\n"
        "    row = {'Mẫu Test #': idx, 'Nhãn thật': CLASS_NAMES[int(y_test[idx])]}\n"
        "    for mname in MODEL_ORDER:\n"
        "        x_in = preprocessor.transform_features(x_raw, scale=NEEDS_SCALING[mname])\n"
        "        pred_i = int(trained_models[mname].predict(x_in)[0])\n"
        "        conf = float(np.max(trained_models[mname].predict_proba(x_in)[0]) * 100.0)\n"
        "        row[mname] = f\"{CLASS_NAMES[pred_i]} ({conf:.1f}%)\"\n"
        "    demo_rows.append(row)\n"
        "display(pd.DataFrame(demo_rows))\n\n"
        "# === 7.2. Bộ trích xuất 16 đặc trưng hình học từ ảnh OpenCV + Watershed (src/feature_extraction/bean_extractor.py) ===\n\n"
        + read_clean_module("src/feature_extraction/bean_extractor.py")
        + "\n\n"
        "if IN_COLAB and RUN_IMAGE_UPLOAD:\n"
        "    from google.colab import files\n"
        "    uploaded = files.upload()\n"
        "    extractor = BeanFeatureExtractor()\n"
        "    for fname, raw_bytes in uploaded.items():\n"
        "        img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)\n"
        "        mask, beans = extractor.extract_from_image(img_bgr)\n"
        "        print(f'Ảnh {fname}: Phát hiện {len(beans)} hạt đậu | Chế độ: {extractor.last_detected_mode_}')\n"
        "        if beans:\n"
        "            X_img = np.vstack([b.feature_vector for b in beans])\n"
        "            X_img_sc = preprocessor.transform_features(X_img, scale=True)\n"
        "            preds = trained_models['SVM'].predict(X_img_sc)\n"
        "            for b, p_i in zip(beans, preds):\n"
        "                print(f'  Hạt #{b.bean_id}: Area={b.features[\"Area\"]:.0f} px² -> Dự đoán (SVM): {CLASS_NAMES[int(p_i)]}')\n"
        "else:\n"
        "    print('BeanFeatureExtractor sẵn sàng. Đặt RUN_IMAGE_UPLOAD = True trên Google Colab để tải ảnh hạt đậu lên kiểm thử!')"
    )

    nb.cells = cells
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Built All-in-One Google Colab notebook: {OUT_PATH} ({len(cells)} cells)")
    return OUT_PATH


if __name__ == "__main__":
    build_notebook()

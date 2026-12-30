"""Build a concise, 100% standalone Google Colab notebook (~450 lines of clean Python total)
for the 4-model Dry Bean Classification project (KNN, SVM, Random Forest, MLP + compact OpenCV).

Design goals:
- ZERO `git clone`, ZERO external repo dependencies — runs standalone directly on Google Colab.
- Auto-downloads the official UCI Dry Bean Dataset (ID 602) directly inside Colab.
- Concise, readable from-scratch NumPy implementations (KNN, SVM SMO WSS2 OvR, Random Forest
  with internal CART base learner) + PyTorch MLP (T4 GPU / CPU) + ~35-line OpenCV extractor.
"""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "notebooks" / "Dry_Bean_Classification_Google_Colab.ipynb"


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
    # Cell 0: Title & Standalone Colab Guide
    # ------------------------------------------------------------------
    md(
        """
# PHÂN LOẠI 7 GIỐNG ĐẬU KHÔ BẰNG ĐẶC TRƯNG HÌNH ẢNH (GOOGLE COLAB ĐỘC LẬP)

- **Đơn vị:** Trường Đại học Sư phạm Hà Nội — Khoa Công nghệ Thông tin
- **Nhóm thành viên:** Nguyễn Công Minh (`735105069`), Tống Văn Huy (`735105044`), Nguyễn Bá Lương (`735105062`), Nguyễn Duy Lương (`735105063`)
- **Dữ liệu chính thức:** Dry Bean Dataset — UCI Machine Learning Repository (`ID = 602`, `13.611` mẫu gốc / `13.543` mẫu duy nhất, `16` đặc trưng hình học, `7` giống đậu).
- **4 mô hình so sánh (tự cài đặt gọn bằng NumPy + Deep Learning PyTorch):**
  1. **KNN** *(NumPy — khoảng cách Euclidean/Manhattan vector hóa + Distance-Weighted Voting)*
  2. **SVM** *(NumPy — Soft-Margin Dual giải bằng SMO bậc hai WSS2 + LRU Kernel Cache + One-vs-Rest 7 lớp)*
  3. **Random Forest** *(NumPy — Bootstrap Sampling, `max_features`, OOB, MDI, dùng cây CART nội bộ làm bộ học cơ sở)*
  4. **MLP** *(PyTorch — tự động chạy T4 GPU hoặc CPU, Dropout, ReduceLROnPlateau, Early Stopping)*

> **Hướng dẫn chạy trên Google Colab (không cần tải hay clone gì thêm):**
> 1. *(Tùy chọn tăng tốc MLP)* Chọn **Runtime → Change runtime type → T4 GPU**.
> 2. Chọn **Runtime → Run all** — notebook tự tải dữ liệu UCI, huấn luyện 4 mô hình, đánh giá 5-Fold CV & Test độc lập và vẽ đầy đủ biểu đồ.
> 3. Muốn thử nhận diện ảnh hạt đậu chụp thực tế: đặt `RUN_IMAGE_UPLOAD = True` ở ô cuối cùng và chạy lại ô đó để tải ảnh lên Colab.
"""
    )

    # ------------------------------------------------------------------
    # Cell 1: Colab Environment & Imports (~30 lines)
    # ------------------------------------------------------------------
    code(
        """
import io, os, random, subprocess, sys, tempfile, time, urllib.request, warnings, zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    try:
        __import__("openpyxl")
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openpyxl"])

import cv2, joblib, numpy as np, pandas as pd, seaborn as sns, torch
import matplotlib.pyplot as plt
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ORDER = ["KNN", "SVM", "Random Forest", "MLP"]
MODEL_COLORS = {"KNN": "#3b82f6", "SVM": "#10b981", "Random Forest": "#8b5cf6", "MLP": "#ef4444"}
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.unicode_minus": False})
print(f"Môi trường: {'Google Colab' if IN_COLAB else 'Local'} | PyTorch {torch.__version__} ({DEVICE.upper()}) | Seed={SEED}")
"""
    )

    # ------------------------------------------------------------------
    # Cell 2: Direct UCI Download + EDA (~45 lines)
    # ------------------------------------------------------------------
    md("## 1. Tải dữ liệu trực tiếp từ UCI (ID: 602) & Khám phá dữ liệu (EDA)")
    code(
        """
FEATURES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation", "Eccentricity",
    "ConvexArea", "EquivDiameter", "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]

def _normalize_bean_columns(df: pd.DataFrame) -> pd.DataFrame:
    canon = {c.lower(): c for c in FEATURES + ["Class"]}
    canon["aspectratio"] = "AspectRation"  # ucimlrepo đổi tên AspectRation -> AspectRatio, roundness -> Roundness
    df = df.rename(columns=lambda c: canon.get(str(c).strip().lower(), str(c).strip()))
    missing = [c for c in FEATURES + ["Class"] if c not in df.columns]
    if missing:
        raise KeyError(f"Thiếu cột dữ liệu: {missing}. Các cột hiện có: {list(df.columns)}")
    return df[FEATURES + ["Class"]]

def load_uci_dry_bean() -> pd.DataFrame:
    for p in (Path("data/raw/Dry_Bean_Dataset.csv"), Path("../data/raw/Dry_Bean_Dataset.csv"), Path("/content/Dry_Bean_Dataset.csv")):
        if p.exists():
            return _normalize_bean_columns(pd.read_csv(p))
    # Ưu tiên tải trực tiếp gói ZIP Excel gốc của UCI (đủ độ chính xác float64 & đúng tên cột gốc)
    try:
        url = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
        with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=60).read())) as zf:
            xlsx = [n for n in zf.namelist() if n.lower().endswith(".xlsx")][0]
            df = pd.read_excel(zf.open(xlsx))
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ucimlrepo"])
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=602)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df = _normalize_bean_columns(df)
    df.to_csv("Dry_Bean_Dataset.csv", index=False)
    return df

raw_df = load_uci_dry_bean()
counts = raw_df["Class"].value_counts().sort_index()
sf2_err = np.max(np.abs(raw_df["ShapeFactor2"] - raw_df["Area"] / (raw_df["MajorAxisLength"] ** 3)))
print(f"Kích thước gốc: {raw_df.shape[0]:,} mẫu × {raw_df.shape[1]} cột | Missing: {int(raw_df.isna().sum().sum())} | Trùng lặp: {int(raw_df.duplicated().sum())}")
print(f"Mất cân bằng lớp: {counts.max()/counts.min():.2f}:1 ({counts.idxmax()}={counts.max():,} vs {counts.idxmin()}={counts.min():,}) | Kiểm chứng SF2=A/L³ err={sf2_err:.2e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
bars = ax1.bar(counts.index, counts.values, color=sns.color_palette("tab10", len(counts)), edgecolor="#1e293b")
for b, v in zip(bars, counts.values):
    ax1.text(b.get_x() + b.get_width()/2, v + 60, f"{v:,}\\n({100*v/len(raw_df):.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax1.set_title("Phân bố 7 giống đậu (N = 13.611)", fontweight="bold"); ax1.set_ylim(0, counts.max()*1.22); ax1.tick_params(axis="x", rotation=20)

corr = raw_df[FEATURES].corr()
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), 1), cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax2, cbar_kws={"shrink": 0.8})
ax2.set_title("Ma trận tương quan Pearson (16 đặc trưng)", fontweight="bold")
plt.tight_layout(); plt.show()
"""
    )

    # ------------------------------------------------------------------
    # Cell 3: Leak-Free Preprocessing (~30 lines)
    # ------------------------------------------------------------------
    md("## 2. Tiền xử lý dữ liệu & Đảm bảo chống Data Leakage")
    code(
        """
clean_df = raw_df.drop_duplicates(keep="first").reset_index(drop=True)
X_all = clean_df[FEATURES].to_numpy(dtype=np.float64)
le = LabelEncoder()
y_all = le.fit_transform(clean_df["Class"].astype(str).to_numpy())
CLASS_NAMES = list(le.classes_)

# Chia phân tầng 80% Train / 20% Test độc lập (seed=42)
tr_idx, te_idx = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED).split(X_all, y_all))
X_tr_raw, y_tr = X_all[tr_idx], y_all[tr_idx]
X_te_raw, y_te = X_all[te_idx], y_all[te_idx]

# StandardScaler CHỈ fit trên tập Train (dùng cho KNN, SVM, MLP; Random Forest dùng dữ liệu gốc)
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr_raw)
X_te_sc = scaler.transform(X_te_raw)

# Tạo cố định 5 phân vùng Stratified 5-Fold CV với StandardScaler fit riêng trong từng fold
fold_data = []
for f_tr, f_va in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_tr_raw, y_tr):
    sc_f = StandardScaler()
    fold_data.append({
        "X_tr_raw": X_tr_raw[f_tr], "X_va_raw": X_tr_raw[f_va],
        "X_tr_sc": sc_f.fit_transform(X_tr_raw[f_tr]), "X_va_sc": sc_f.transform(X_tr_raw[f_va]),
        "y_tr": y_tr[f_tr], "y_va": y_tr[f_va],
    })
print(f"Sau khử trùng lặp: {len(clean_df):,} mẫu | Train: {X_tr_raw.shape} | Test độc lập: {X_te_raw.shape} | 7 lớp: {CLASS_NAMES}")
"""
    )

    # ------------------------------------------------------------------
    # Cell 4: Model 1 — CustomKNN (NumPy, ~35 lines)
    # ------------------------------------------------------------------
    md("## 3. Tự cài đặt gọn 4 mô hình: KNN, SVM, Random Forest (NumPy) & MLP (PyTorch)")
    code(
        """
# === MÔ HÌNH 1: K-Nearest Neighbors (tự cài đặt bằng NumPy) ===
class CustomKNN:
    def __init__(self, n_neighbors=21, metric="euclidean", weights="distance", chunk_size=512):
        self.k, self.metric, self.weights, self.chunk_size = n_neighbors, metric, weights, chunk_size

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(np.max(self.y_train_) + 1)
        self._x_sq_ = np.sum(self.X_train_ ** 2, axis=1)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        probs = np.zeros((len(X), self.n_classes_), dtype=np.float64)
        for s in range(0, len(X), self.chunk_size):
            Xb = X[s:s + self.chunk_size]
            if self.metric == "euclidean":
                d2 = np.maximum(np.sum(Xb ** 2, axis=1, keepdims=True) + self._x_sq_[None, :] - 2.0 * (Xb @ self.X_train_.T), 0.0)
                D = np.sqrt(d2)
            else:
                D = np.sum(np.abs(Xb[:, None, :] - self.X_train_[None, :, :]), axis=2)
            idx = np.argpartition(D, self.k - 1, axis=1)[:, :self.k]
            rows = np.arange(len(Xb))[:, None]
            d_k, y_k = D[rows, idx], self.y_train_[idx]
            for i in range(len(Xb)):
                if self.weights == "distance":
                    zero = d_k[i] <= 1e-12
                    w = zero.astype(float) if np.any(zero) else 1.0 / d_k[i]
                else:
                    w = np.ones(self.k)
                scores = np.bincount(y_k[i], weights=w, minlength=self.n_classes_)
                probs[s + i] = scores / max(scores.sum(), 1e-12)
        return probs

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

print("Sẵn sàng Mô hình 1: CustomKNN")
"""
    )

    # ------------------------------------------------------------------
    # Cell 5: Model 2 — CustomSVM (NumPy SMO WSS2 + LRU Cache + OvR, ~90 lines)
    # ------------------------------------------------------------------
    code(
        """
# === MÔ HÌNH 2: Support Vector Machine — SMO bậc hai WSS2 + LRU Cache + OvR 7 lớp (NumPy) ===
class BinarySVM:
    def __init__(self, C=10.0, kernel="rbf", gamma="scale", max_iter=15000, tol=1e-3, cache_size=4096):
        self.C, self.kernel, self.gamma, self.max_iter, self.tol, self.cache_size = C, kernel, gamma, max_iter, tol, cache_size

    def _k_row(self, X, x_sq, idx, cache):
        if idx in cache:
            cache.move_to_end(idx)
            return cache[idx]
        if self.kernel == "rbf":
            row = np.exp(-self.gamma_ * np.maximum(x_sq[idx] + x_sq - 2.0 * (X @ X[idx]), 0.0))
        else:
            row = X @ X[idx]
        cache[idx] = row
        if len(cache) > self.cache_size:
            cache.popitem(last=False)
        return row

    def fit(self, X, y_bin):
        X = np.asarray(X, dtype=np.float64)
        y = np.where(np.asarray(y_bin) > 0, 1.0, -1.0)
        n, d = X.shape
        self.gamma_ = 1.0 / (d * max(float(np.var(X)), 1e-12)) if self.gamma == "scale" else float(self.gamma)
        x_sq = np.sum(X ** 2, axis=1)
        K_diag = np.ones(n) if self.kernel == "rbf" else x_sq
        alpha, G, cache, eps, tau = np.zeros(n), -np.ones(n), OrderedDict(), 1e-12, 1e-12
        self.converged_ = False

        for _ in range(self.max_iter):
            neg_yG = -y * G
            I_up = ((y > 0) & (alpha < self.C - eps)) | ((y < 0) & (alpha > eps))
            I_low = ((y > 0) & (alpha > eps)) | ((y < 0) & (alpha < self.C - eps))
            if not (np.any(I_up) and np.any(I_low)):
                self.converged_ = True; break
            i = int(np.argmax(np.where(I_up, neg_yG, -np.inf)))
            G_max, G_min = float(neg_yG[i]), float(np.min(np.where(I_low, neg_yG, np.inf)))
            if G_max - G_min <= self.tol:
                self.converged_ = True; break

            K_i = self._k_row(X, x_sq, i, cache)
            b_vec = G_max - neg_yG
            a_vec = np.maximum(K_diag[i] + K_diag - 2.0 * K_i, tau)
            j = int(np.argmax(np.where(I_low & (b_vec > 0.0), (b_vec * b_vec) / a_vec, -1.0)))
            if b_vec[j] <= 0.0:
                self.converged_ = True; break

            K_j = self._k_row(X, x_sq, j, cache)
            cap_i = (self.C - alpha[i]) if y[i] > 0 else alpha[i]
            cap_j = alpha[j] if y[j] > 0 else (self.C - alpha[j])
            delta = min((neg_yG[i] - neg_yG[j]) / max(K_diag[i] + K_diag[j] - 2.0 * K_i[j], tau), cap_i, cap_j)
            if delta <= 1e-15:
                break
            alpha[i] += y[i] * delta; alpha[j] -= y[j] * delta
            G += delta * y * (K_i - K_j)

        free = (alpha > 1e-7) & (alpha < self.C - 1e-7)
        if np.any(free):
            self.b_ = float(np.mean(-y[free] * G[free]))
        else:
            neg_yG = -y * G
            I_up = ((y > 0) & (alpha < self.C - eps)) | ((y < 0) & (alpha > eps))
            I_low = ((y > 0) & (alpha > eps)) | ((y < 0) & (alpha < self.C - eps))
            self.b_ = 0.5 * (float(np.max(neg_yG[I_up])) + float(np.min(neg_yG[I_low])))
        sv = alpha > 1e-7
        self.sv_X_, self.sv_coef_, self.sv_sq_ = X[sv].copy(), (alpha[sv] * y[sv]).copy(), np.sum(X[sv] ** 2, axis=1)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.kernel == "rbf":
            K = np.exp(-self.gamma_ * np.maximum(np.sum(X ** 2, axis=1, keepdims=True) + self.sv_sq_[None, :] - 2.0 * (X @ self.sv_X_.T), 0.0))
        else:
            K = X @ self.sv_X_.T
        return K @ self.sv_coef_ + self.b_

class CustomSVM:
    def __init__(self, C=10.0, kernel="rbf", gamma="scale", max_iter=15000, tol=1e-3, n_jobs=4):
        self.C, self.kernel, self.gamma, self.max_iter, self.tol, self.n_jobs = C, kernel, gamma, max_iter, tol, n_jobs

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(np.max(y) + 1)
        def _train(c):
            return BinarySVM(self.C, self.kernel, self.gamma, self.max_iter, self.tol).fit(X, np.where(y == c, 1.0, -1.0))
        with ThreadPoolExecutor(max_workers=min(self.n_jobs, self.n_classes_)) as ex:
            self.estimators_ = list(ex.map(_train, range(self.n_classes_)))
        return self

    def decision_function(self, X):
        return np.column_stack([m.decision_function(X) for m in self.estimators_])

    def predict_proba(self, X):
        s = self.decision_function(X)
        e = np.exp(s - np.max(s, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1)

print("Sẵn sàng Mô hình 2: CustomSVM (SMO WSS2 OvR)")
"""
    )

    # ------------------------------------------------------------------
    # Cell 6: Model 3 — CustomRandomForest (with compact internal CART base learner, ~90 lines)
    # ------------------------------------------------------------------
    code(
        """
# === MÔ HÌNH 3: Random Forest tự cài đặt (bộ học cơ sở CART nội bộ, Bootstrap, OOB, MDI) ===
class _CARTTree:
    \"\"\"Bộ học cơ sở cây CART nội bộ cho Random Forest (vector hóa tìm ngưỡng Gini/Entropy).\"\"\"
    def __init__(self, criterion="entropy", max_depth=20, max_features=8, min_samples_split=2, min_samples_leaf=1, seed=42):
        self.criterion, self.max_depth, self.max_features = criterion, max_depth, max_features
        self.min_split, self.min_leaf, self.seed = min_samples_split, min_samples_leaf, seed

    def _impurity(self, counts):
        total = np.sum(counts, axis=-1, keepdims=True)
        p = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
        if self.criterion == "entropy":
            return -np.sum(np.where(p > 0, p * np.log2(np.maximum(p, 1e-15)), 0.0), axis=-1)
        return 1.0 - np.sum(p * p, axis=-1)

    def _best_split(self, X, y, n_cls, rng):
        n, d = X.shape
        m = int(np.sqrt(d)) if self.max_features == "sqrt" else min(d, int(self.max_features))
        feats = rng.choice(d, size=m, replace=False) if m < d else np.arange(d)
        p_counts = np.bincount(y, minlength=n_cls).astype(float)
        p_imp = float(self._impurity(p_counts))
        best = (0.0, None, None)
        idx_all = np.arange(n)
        size_ok = (np.arange(1, n) >= self.min_leaf) & (np.arange(n - 1, 0, -1) >= self.min_leaf)

        for f in feats:
            order = np.argsort(X[:, f], kind="mergesort")
            xs, ys = X[order, f], y[order]
            valid = np.flatnonzero((xs[:-1] != xs[1:]) & size_ok)
            if len(valid) == 0:
                continue
            oh = np.zeros((n, n_cls), dtype=float); oh[idx_all, ys] = 1.0
            lc = np.cumsum(oh, axis=0)[:-1][valid]
            rc = p_counts[None, :] - lc
            nl = (valid + 1).astype(float); nr = n - nl
            gains = p_imp - (nl / n) * self._impurity(lc) - (nr / n) * self._impurity(rc)
            bi = int(np.argmax(gains))
            if gains[bi] > best[0] + 1e-12:
                sp = int(valid[bi])
                best = (float(gains[bi]), int(f), float(0.5 * (xs[sp] + xs[sp + 1])))
        return best

    def _build(self, X, y, depth, n_cls, rng):
        counts = np.bincount(y, minlength=n_cls).astype(float)
        probs = counts / max(counts.sum(), 1.0)
        if len(y) < self.min_split or np.count_nonzero(counts) <= 1 or (self.max_depth is not None and depth >= self.max_depth):
            return {"leaf": True, "probs": probs}
        gain, f, thr = self._best_split(X, y, n_cls, rng)
        if f is None or gain <= 1e-12:
            return {"leaf": True, "probs": probs}
        self._mdi[f] += len(y) * gain
        lm = X[:, f] <= thr
        return {"leaf": False, "f": f, "thr": thr,
                "l": self._build(X[lm], y[lm], depth + 1, n_cls, rng),
                "r": self._build(X[~lm], y[~lm], depth + 1, n_cls, rng)}

    def fit(self, X, y, n_cls):
        self._mdi = np.zeros(X.shape[1], dtype=float)
        self.root_ = self._build(X, y, 0, n_cls, np.random.default_rng(self.seed))
        s = self._mdi.sum()
        self.feature_importances_ = self._mdi / s if s > 0 else self._mdi
        return self

    def predict_proba(self, X):
        out = np.empty((len(X), len(self._first_probs(self.root_))), dtype=float)
        def _walk(node, idxs):
            if len(idxs) == 0: return
            if node["leaf"]:
                out[idxs] = node["probs"]; return
            lm = X[idxs, node["f"]] <= node["thr"]
            _walk(node["l"], idxs[lm]); _walk(node["r"], idxs[~lm])
        _walk(self.root_, np.arange(len(X)))
        return out

    def _first_probs(self, node):
        return node["probs"] if node["leaf"] else self._first_probs(node["l"])

class CustomRandomForest:
    def __init__(self, n_estimators=50, criterion="entropy", max_depth=20, max_features=8, random_state=42, n_jobs=4):
        self.n_estimators, self.criterion, self.max_depth = n_estimators, criterion, max_depth
        self.max_features, self.random_state, self.n_jobs = max_features, random_state, n_jobs

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)
        n, self.n_classes_ = len(X), int(np.max(y) + 1)
        seeds = np.random.default_rng(self.random_state).integers(0, 2**31 - 1, size=self.n_estimators)

        def _fit_one(sd):
            rng = np.random.default_rng(int(sd))
            bag = rng.integers(0, n, size=n)
            oob = np.setdiff1d(np.arange(n), np.unique(bag))
            tree = _CARTTree(self.criterion, self.max_depth, self.max_features, seed=int(sd)).fit(X[bag], y[bag], self.n_classes_)
            return tree, oob

        with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
            fitted = list(ex.map(_fit_one, seeds))
        self.trees_ = [t for t, _ in fitted]
        fis = np.vstack([t.feature_importances_ for t in self.trees_])
        self.feature_importances_, self.feature_importances_std_ = fis.mean(axis=0), fis.std(axis=0)

        oob_sum, oob_cnt = np.zeros((n, self.n_classes_)), np.zeros(n)
        for tree, oob in fitted:
            if len(oob) > 0:
                oob_sum[oob] += tree.predict_proba(X[oob]); oob_cnt[oob] += 1
        mask = oob_cnt > 0
        self.oob_score_ = float(np.mean(np.argmax(oob_sum[mask], axis=1) == y[mask]))
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

print("Sẵn sàng Mô hình 3: CustomRandomForest (CART nội bộ + OOB + MDI)")
"""
    )

    # ------------------------------------------------------------------
    # Cell 7: Model 4 — BeanMLP (PyTorch, ~55 lines)
    # ------------------------------------------------------------------
    code(
        """
# === MÔ HÌNH 4: Deep Learning Multi-Layer Perceptron (PyTorch, hỗ trợ T4 GPU / CPU) ===
class BeanMLP:
    def __init__(self, hidden_dims=(128, 64, 32), dropout=0.2, lr=1e-3, batch_size=16, epochs=100, patience=15, random_state=42):
        self.hidden_dims, self.dropout, self.lr = tuple(hidden_dims), dropout, lr
        self.batch_size, self.epochs, self.patience, self.random_state = batch_size, epochs, patience, random_state

    def _build_net(self, in_dim, n_cls):
        layers, prev = [], in_dim
        for i, h in enumerate(self.hidden_dims):
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if self.dropout > 0 and i < len(self.hidden_dims) - 1:
                layers.append(nn.Dropout(self.dropout))
            prev = h
        layers.append(nn.Linear(prev, n_cls))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state); np.random.seed(self.random_state)
        X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)
        tr_i, va_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=self.random_state).split(X, y))
        Xtr, ytr = torch.tensor(X[tr_i], device=DEVICE), torch.tensor(y[tr_i], device=DEVICE)
        Xva, yva = torch.tensor(X[va_i], device=DEVICE), torch.tensor(y[va_i], device=DEVICE)

        self.net_ = self._build_net(X.shape[1], int(y.max() + 1)).to(DEVICE)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
        crit = nn.CrossEntropyLoss()
        rng = np.random.default_rng(self.random_state)

        best_loss, best_state, wait = float("inf"), None, 0
        self.history_ = {"train_loss": [], "val_loss": []}
        self.best_epoch_ = 1

        for ep in range(1, self.epochs + 1):
            self.net_.train()
            perm = torch.tensor(rng.permutation(len(Xtr)), dtype=torch.long, device=DEVICE)
            tr_loss = 0.0
            for s in range(0, len(Xtr), self.batch_size):
                bi = perm[s:s + self.batch_size]
                opt.zero_grad(); loss = crit(self.net_(Xtr[bi]), ytr[bi])
                loss.backward(); opt.step()
                tr_loss += loss.item() * len(bi)
            tr_loss /= len(Xtr)

            self.net_.eval()
            with torch.no_grad():
                val_loss = float(crit(self.net_(Xva), yva).item())
            sched.step(val_loss)
            self.history_["train_loss"].append(tr_loss); self.history_["val_loss"].append(val_loss)

            if val_loss < best_loss - 1e-4:
                best_loss, self.best_epoch_, wait = val_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        return self

    def predict_proba(self, X):
        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(torch.tensor(np.asarray(X, dtype=np.float32), device=DEVICE))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

print("Sẵn sàng Mô hình 4: BeanMLP (PyTorch)")
"""
    )

    # ------------------------------------------------------------------
    # Cell 8: 5-Fold Stratified CV + Independent Test Evaluation (~65 lines)
    # ------------------------------------------------------------------
    md("## 4. Thực nghiệm 5-Fold Stratified CV & Đánh giá 4 mô hình trên tập Test độc lập (`N = 2.709`)")
    code(
        """
def model_size_mb(m):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / ("m.pt" if hasattr(m, "net_") else "m.joblib")
        torch.save(m.net_.state_dict(), p) if hasattr(m, "net_") else joblib.dump(m, p)
        return p.stat().st_size / (1024.0 * 1024.0)

SPECS = {
    "KNN":           (lambda s: CustomKNN(n_neighbors=21, metric="euclidean", weights="distance"), True),
    "SVM":           (lambda s: CustomSVM(C=10.0, kernel="rbf", gamma="scale", max_iter=15000, tol=1e-3, n_jobs=4), True),
    "Random Forest": (lambda s: CustomRandomForest(n_estimators=50, criterion="entropy", max_depth=20, max_features=8, random_state=s, n_jobs=4), False),
    "MLP":           (lambda s: BeanMLP(hidden_dims=(128, 64, 32), dropout=0.2, lr=1e-3, batch_size=16, epochs=100, patience=15, random_state=s), True),
}

trained, results, summary_rows = {}, {}, []
y_te_bin = label_binarize(y_te, classes=list(range(len(CLASS_NAMES))))

for name in MODEL_ORDER:
    builder, use_sc = SPECS[name]
    # 1. Stratified 5-Fold CV (standard scaler fit riêng trong từng fold)
    cv_f1s = []
    for fi, fd in enumerate(fold_data):
        Xtr_f = fd["X_tr_sc"] if use_sc else fd["X_tr_raw"]
        Xva_f = fd["X_va_sc"] if use_sc else fd["X_va_raw"]
        m_cv = CustomSVM(C=10.0, kernel="rbf", gamma="scale", max_iter=6000, tol=1e-3, n_jobs=4) if name == "SVM" else builder(SEED + fi)
        m_cv.fit(Xtr_f, fd["y_tr"])
        cv_f1s.append(f1_score(fd["y_va"], m_cv.predict(Xva_f), average="macro", zero_division=0))

    # 2. Huấn luyện toàn bộ tập Train & Đánh giá trên tập Test độc lập
    Xtr, Xte = (X_tr_sc, X_te_sc) if use_sc else (X_tr_raw, X_te_raw)
    clf = builder(SEED)
    t0 = time.perf_counter(); clf.fit(Xtr, y_tr); t_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); y_pred = clf.predict(Xte); t_inf = time.perf_counter() - t0
    y_score = clf.decision_function(Xte) if hasattr(clf, "decision_function") else clf.predict_proba(Xte)

    acc = accuracy_score(y_te, y_pred)
    f1m = f1_score(y_te, y_pred, average="macro", zero_division=0)
    auc = roc_auc_score(y_te_bin, y_score, average="macro", multi_class="ovr")
    sz = model_size_mb(clf)
    cm = confusion_matrix(y_te, y_pred)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    f1_cls = f1_score(y_te, y_pred, average=None, zero_division=0)

    trained[name] = clf
    results[name] = {"acc": acc, "f1": f1m, "auc": auc, "cm_norm": cm_norm, "y_score": y_score, "f1_cls": f1_cls}
    summary_rows.append({
        "Mô hình": name, "5-Fold CV F1 (%)": f"{np.mean(cv_f1s)*100:.2f} ± {np.std(cv_f1s)*100:.2f}",
        "Test Acc (%)": round(acc * 100, 2), "Prec Macro (%)": round(precision_score(y_te, y_pred, average="macro") * 100, 2),
        "Rec Macro (%)": round(recall_score(y_te, y_pred, average="macro") * 100, 2), "Macro-F1 (%)": round(f1m * 100, 2),
        "ROC-AUC (OvR)": round(auc, 4), "Train (s)": round(t_fit, 2),
        "Infer (ms/mẫu)": round(1000 * t_inf / len(y_te), 5), "Size (MB)": round(sz, 3),
    })

print(">>> BẢNG TỔNG HỢP HIỆU SUẤT 4 MÔ HÌNH TRÊN TẬP TEST ĐỘC LẬP (N = 2.709):")
display(pd.DataFrame(summary_rows))

pc_df = pd.DataFrame({
    "Giống đậu": CLASS_NAMES,
    "Support": [int(np.sum(y_te == i)) for i in range(len(CLASS_NAMES))],
    **{m: [f"{v*100:.2f}%" for v in results[m]["f1_cls"]] for m in MODEL_ORDER},
})
print("\\n>>> F1-SCORE CHI TIẾT THEO 7 GIỐNG ĐẬU:")
display(pc_df)
"""
    )

    # ------------------------------------------------------------------
    # Cell 9: Clean 4-Model Visual Dashboard (~50 lines)
    # ------------------------------------------------------------------
    md("## 5. Trực quan hóa kết quả so sánh 4 mô hình")
    code(
        """
# 1. So sánh Accuracy & Macro-F1 + Feature Importance (RF) + Đường cong Loss (MLP)
fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
x, w = np.arange(len(MODEL_ORDER)), 0.35
accs = [results[m]["acc"]*100 for m in MODEL_ORDER]
f1s = [results[m]["f1"]*100 for m in MODEL_ORDER]
b1 = axes[0].bar(x - w/2, accs, w, label="Accuracy", color="#3b82f6", edgecolor="#1e293b")
b2 = axes[0].bar(x + w/2, f1s, w, label="Macro-F1", color="#ef4444", edgecolor="#1e293b")
for bars in (b1, b2):
    for b in bars:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.12, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels(MODEL_ORDER, fontweight="bold"); axes[0].set_ylim(89, 96)
axes[0].set_title("Accuracy vs Macro-F1 (4 mô hình)", fontweight="bold"); axes[0].legend(loc="lower right")

rf = trained["Random Forest"]
fi = pd.Series(rf.feature_importances_ * 100, index=FEATURES).sort_values()
axes[1].barh(fi.index, fi.values, color="#8b5cf6", edgecolor="#1e293b")
axes[1].set_title(f"RF Feature Importance (OOB={rf.oob_score_*100:.2f}%)", fontweight="bold"); axes[1].set_xlabel("MDI (%)")

mlp = trained["MLP"]
ep = np.arange(1, len(mlp.history_["train_loss"]) + 1)
axes[2].plot(ep, mlp.history_["train_loss"], label="Train Loss", color="#2563eb", lw=2)
axes[2].plot(ep, mlp.history_["val_loss"], label="Val Loss", color="#ef4444", lw=2)
axes[2].axvline(mlp.best_epoch_, color="#16a34a", ls="--", label=f"Best Ep {mlp.best_epoch_}")
axes[2].set_title("Đường cong huấn luyện MLP (PyTorch)", fontweight="bold"); axes[2].set_xlabel("Epoch"); axes[2].legend()
plt.tight_layout(); plt.show()

# 2. Ma trận nhầm lẫn chuẩn hóa (%) — Lưới 2x2 đối xứng cho 4 mô hình
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
for ax, m in zip(axes.ravel(), MODEL_ORDER):
    sns.heatmap(results[m]["cm_norm"]*100, annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=100,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False, annot_kws={"size": 9.2, "weight": "bold"}, ax=ax)
    ax.set_title(f"{m} (Acc={results[m]['acc']*100:.2f}%, F1={results[m]['f1']*100:.2f}%)", fontweight="bold")
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.tick_params(axis="x", rotation=28)
plt.suptitle("Ma trận nhầm lẫn chuẩn hóa (%) — 4 mô hình trên tập Test", fontweight="bold", y=1.01)
plt.tight_layout(); plt.show()

# 3. Đường cong ROC đa lớp One-vs-Rest — Lưới 2x2 đối xứng
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2))
pal = sns.color_palette("tab10", len(CLASS_NAMES))
for ax, m in zip(axes.ravel(), MODEL_ORDER):
    ys = results[m]["y_score"]
    for ci, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_te_bin[:, ci], ys[:, ci])
        ax.plot(fpr, tpr, lw=1.7, color=pal[ci], label=f"{cname} ({roc_auc_score(y_te_bin[:, ci], ys[:, ci]):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5)
    ax.set_title(f"{m} (Macro-AUC = {results[m]['auc']:.4f})", fontweight="bold")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=8.0, loc="lower right")
plt.suptitle("Đường cong ROC đa lớp (One-vs-Rest) của 4 mô hình", fontweight="bold", y=1.01)
plt.tight_layout(); plt.show()
"""
    )

    # ------------------------------------------------------------------
    # Cell 10: 4-Model Live Sample Demo + Ultra-Compact (~35-line) OpenCV Image Upload
    # ------------------------------------------------------------------
    md("## 6. Demo dự đoán 4 mô hình & Nhận diện ảnh hạt đậu siêu gọn bằng OpenCV trên Colab")
    code(
        """
# 6.1. So sánh dự đoán của cả 4 mô hình trên 5 hạt đậu thực tế từ tập Test
demo_rows = []
for idx in [0, 250, 700, 1400, 2200]:
    row = {"Mẫu Test #": idx, "Nhãn thật": CLASS_NAMES[int(y_te[idx])]}
    for m in MODEL_ORDER:
        x_in = X_te_sc[idx:idx+1] if SPECS[m][1] else X_te_raw[idx:idx+1]
        p = trained[m].predict_proba(x_in)[0]
        row[m] = f"{CLASS_NAMES[int(np.argmax(p))]} ({np.max(p)*100:.1f}%)"
    demo_rows.append(row)
display(pd.DataFrame(demo_rows))

# 6.2. Hàm trích xuất 16 đặc trưng hình học chuẩn UCI từ ảnh bằng OpenCV (~35 dòng)
def extract_beans_opencv(img_bgr, min_area=500):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    border = np.concatenate([blur[0], blur[-1], blur[:, 0], blur[:, -1]])
    flag = cv2.THRESH_BINARY_INV if np.median(border) > 127 else cv2.THRESH_BINARY
    _, mask = cv2.threshold(blur, 0, 255, flag + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    feats_list, boxes = [], []
    for cnt in contours:
        A = float(cv2.contourArea(cnt))
        if A < min_area: continue
        P = float(cv2.arcLength(cnt, True))
        C = float(cv2.contourArea(cv2.convexHull(cnt)))
        _, _, bw, bh = cv2.boundingRect(cnt)
        m = cv2.moments(cnt)
        if m["m00"] <= 0 or P <= 0 or C <= 0: continue
        mu20, mu02, mu11 = m["mu20"]/m["m00"], m["mu02"]/m["m00"], m["mu11"]/m["m00"]
        diff = np.sqrt(max((mu20 - mu02)**2 + 4*mu11**2, 0.0))
        L = float(2.0 * np.sqrt(2.0 * max((mu20 + mu02 + diff)/2.0, 1e-12)))
        l = float(2.0 * np.sqrt(2.0 * max((mu20 + mu02 - diff)/2.0, 1e-12)))
        Ed = float(np.sqrt(4.0 * A / np.pi))
        feats_list.append([
            A, P, L, l, L/l, np.sqrt(max(1.0 - (l/L)**2, 0.0)), C, Ed,
            A/(bw*bh), A/C, (4*np.pi*A)/(P**2), Ed/L,
            L/A, A/(L**3), (4*A)/(np.pi*L**2), (4*A)/(np.pi*L*l),
        ])
        boxes.append((bw, bh, cnt))
    return np.array(feats_list, dtype=np.float64), boxes

RUN_IMAGE_UPLOAD = False  # Đổi thành True trên Google Colab để tải ảnh hạt đậu lên nhận diện
if IN_COLAB and RUN_IMAGE_UPLOAD:
    from google.colab import files
    for fname, raw in files.upload().items():
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        X_img, boxes = extract_beans_opencv(img)
        print(f"Ảnh {fname}: phát hiện {len(X_img)} hạt đậu")
        if len(X_img) > 0:
            preds = trained["SVM"].predict(scaler.transform(X_img))
            vis = img.copy()
            for i, (pred_i, (_, _, cnt)) in enumerate(zip(preds, boxes), 1):
                x0, y0, w0, h0 = cv2.boundingRect(cnt)
                cv2.rectangle(vis, (x0, y0), (x0+w0, y0+h0), (16, 185, 129), 2)
                cv2.putText(vis, f"#{i}:{CLASS_NAMES[int(pred_i)]}", (x0, max(y0-6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (16, 185, 129), 2)
            plt.figure(figsize=(8, 6)); plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); plt.axis("off"); plt.show()
else:
    print("Hàm OpenCV extract_beans_opencv() sẵn sàng (~35 dòng). Bật RUN_IMAGE_UPLOAD = True trên Colab để tải ảnh lên dự đoán!")
"""
    )

    nb.cells = cells
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    code_lines = sum(len(c.source.splitlines()) for c in cells if c.cell_type == "code")
    print(f"Built compact standalone Colab notebook: {OUT_PATH} ({len(cells)} cells, {code_lines} lines of Python code)")
    return OUT_PATH


if __name__ == "__main__":
    build_notebook()

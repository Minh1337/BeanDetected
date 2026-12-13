"""Generate all 16+ required high-resolution (300 DPI) figures directly from experiment outputs."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns

from src.algorithms.decision_tree import CustomDecisionTreeClassifier, TreeNode
from src.utils import ensure_dir, get_logger, load_config, load_json, resolve_path

logger = get_logger(__name__)

MODEL_ORDER = ["KNN", "SVM", "Decision Tree", "Random Forest", "MLP"]
MODEL_COLORS = {
    "KNN": "#3b82f6",
    "SVM": "#10b981",
    "Decision Tree": "#f59e0b",
    "Random Forest": "#8b5cf6",
    "MLP": "#ef4444",
}


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["font.size"] = 11.5
    plt.rcParams["axes.titlesize"] = 13.0
    plt.rcParams["axes.labelsize"] = 11.5
    plt.rcParams["xtick.labelsize"] = 10.5
    plt.rcParams["ytick.labelsize"] = 10.5
    plt.rcParams["legend.fontsize"] = 10.0


def _plot_custom_tree_structure(
    tree: CustomDecisionTreeClassifier,
    feature_names: List[str],
    class_names: List[str],
    save_path: Path,
    max_depth_vis: int = 3,
    dpi: int = 300,
) -> None:
    """Render top levels of our custom CART Decision Tree using Matplotlib patches (no Graphviz needed)."""
    assert tree.root_ is not None
    fig, ax = plt.subplots(figsize=(14.5, 9.2))
    ax.axis("off")

    # Compute x-positions via inorder leaf spacing up to max_depth_vis
    positions: Dict[int, Tuple[float, float]] = {}
    leaf_counter = [0]

    def _assign_pos(node: TreeNode, depth: int) -> float:
        if node.is_leaf or depth >= max_depth_vis:
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
            positions[id(node)] = (x, -float(depth))
            return x
        assert node.left is not None and node.right is not None
        lx = _assign_pos(node.left, depth + 1)
        rx = _assign_pos(node.right, depth + 1)
        x = 0.5 * (lx + rx)
        positions[id(node)] = (x, -float(depth))
        return x

    _assign_pos(tree.root_, 0)
    max_x = max(1.0, float(leaf_counter[0] - 1))

    cls_colors = dict(zip(class_names, sns.color_palette("pastel", n_colors=len(class_names))))

    def _draw(node: TreeNode, depth: int) -> None:
        x, y = positions[id(node)]
        xn = x / max_x
        yn = 1.0 + y / (max_depth_vis + 0.6)
        cname = class_names[node.predicted_class]
        face = cls_colors.get(cname, "#e2e8f0")

        if node.is_leaf or depth >= max_depth_vis:
            tag = "Lá" if node.is_leaf else "Nhánh..."
            txt = f"[{tag}] {cname}\nn={node.n_samples}\n{tree.criterion}={node.impurity:.3f}\np={np.max(node.proba):.2f}"
        else:
            assert node.feature_idx is not None and node.threshold is not None
            fname = feature_names[node.feature_idx]
            txt = f"{fname}\n<= {node.threshold:.3f}\nn={node.n_samples} | {cname}\n{tree.criterion}={node.impurity:.3f}"

        if not node.is_leaf and depth < max_depth_vis:
            assert node.left is not None and node.right is not None
            for child, edge_lbl in [(node.left, "Đúng"), (node.right, "Sai")]:
                cx, cy = positions[id(child)]
                cxn = cx / max_x
                cyn = 1.0 + cy / (max_depth_vis + 0.6)
                ax.plot([xn, cxn], [yn, cyn], color="#475569", linewidth=1.6, zorder=1)
                mx, my = 0.5 * (xn + cxn), 0.5 * (yn + cyn)
                ax.text(
                    mx,
                    my + 0.015,
                    edge_lbl,
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    fontweight="bold",
                    color="#1e293b",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
                    zorder=2,
                )
                _draw(child, depth + 1)

        ax.text(
            xn,
            yn,
            txt,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold" if depth == 0 else "normal",
            bbox=dict(
                boxstyle="round,pad=0.38",
                facecolor=face,
                edgecolor="#334155",
                linewidth=1.2,
            ),
            zorder=3,
        )

    _draw(tree.root_, 0)
    ax.set_xlim(-0.09, 1.09)
    ax.set_ylim(-0.06, 1.10)
    ax.set_title(
        f"Trực quan hóa cấu trúc Cây Quyết Định tự cài đặt (3 tầng đầu, tiêu chí={tree.criterion}, tổng độ sâu={tree.tree_depth_})",
        fontsize=14.0,
        fontweight="bold",
        pad=10,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def generate_all_report_figures(config: Optional[Dict[str, Any]] = None) -> List[str]:
    """Generate all 16+ required high-resolution (300 DPI) scientific charts from real experiment data."""
    cfg = config or load_config()
    dpi = int(cfg["visualization"]["dpi"])
    fig_dir = ensure_dir(resolve_path(cfg["paths"]["figures_dir"]))
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
    models_dir = resolve_path(cfg["paths"]["saved_models_dir"])

    _setup_style()

    results = load_json(metrics_dir / "final_experiment_results.json")
    roc_data = load_json(metrics_dir / "roc_curves_ovr.json")
    lc_data = load_json(metrics_dir / "learning_curves.json")

    class_names: List[str] = results["class_names"]
    feature_names: List[str] = results["feature_names"]
    tuned = results["tuned_test_results"]
    baseline = results["baseline_test_results"]
    diag = results["extra_diagnostics"]

    knn_df = pd.read_csv(exp_dir / "knn_cv_results.csv")
    svm_df = pd.read_csv(exp_dir / "svm_cv_results.csv")
    dt_df = pd.read_csv(exp_dir / "decision_tree_cv_results.csv")
    rf_df = pd.read_csv(exp_dir / "random_forest_cv_results.csv")
    mlp_df = pd.read_csv(exp_dir / "mlp_cv_results.csv")

    generated: List[str] = []

    # ------------------------------------------------------------------
    # Chart 1: Accuracy Comparison (Baseline vs Tuned across 5 models)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    x = np.arange(len(MODEL_ORDER))
    w = 0.36
    base_accs = [baseline[m]["accuracy"] * 100.0 for m in MODEL_ORDER]
    tune_accs = [tuned[m]["accuracy"] * 100.0 for m in MODEL_ORDER]

    b1 = ax.bar(x - w / 2, base_accs, w, label="Baseline (mặc định)", color="#94a3b8", edgecolor="#334155")
    b2 = ax.bar(
        x + w / 2,
        tune_accs,
        w,
        label="Sau tối ưu tham số (5-Fold CV)",
        color=[MODEL_COLORS[m] for m in MODEL_ORDER],
        edgecolor="#1e293b",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.25,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Accuracy trên tập Test độc lập (%)", fontsize=11.5)
    ax.set_ylim(max(80.0, min(base_accs) - 3.0), 98.5)
    ax.set_title("So sánh Accuracy giữa 5 mô hình trước và sau tối ưu tham số", fontsize=13.5, fontweight="bold", pad=12)
    ax.legend(fontsize=10.5, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    p = fig_dir / "01_model_accuracy_comparison.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 2: Precision Macro, Recall Macro, Macro-F1 & Weighted-F1 Comparison
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    metrics_keys = [
        ("precision_macro", "Precision Macro", "#2563eb"),
        ("recall_macro", "Recall Macro", "#16a34a"),
        ("macro_f1", "Macro-F1 (ưu tiên)", "#dc2626"),
        ("weighted_f1", "Weighted-F1", "#7c3aed"),
    ]
    bw = 0.19
    for idx, (mk, mlbl, col) in enumerate(metrics_keys):
        vals = [tuned[m][mk] * 100.0 for m in MODEL_ORDER]
        offset = (idx - 1.5) * bw
        bars = ax.bar(x + offset, vals, bw, label=mlbl, color=col, edgecolor="#1e293b", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.20,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Điểm đánh giá trên tập Test (%)", fontsize=11.5)
    ax.set_ylim(85.0, 99.5)
    ax.set_title("So sánh Precision Macro, Recall Macro, Macro-F1 và Weighted-F1 giữa 5 mô hình", fontsize=12.8, fontweight="bold", pad=12)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.20), fontsize=10.0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    p = fig_dir / "02_model_metrics_comparison.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 3: Raw Confusion Matrices (All 5 Models) - 3x2 portrait layout for A4
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 15.0))
    axes_flat = axes.ravel()
    for idx, mname in enumerate(MODEL_ORDER):
        ax = axes_flat[idx]
        cm = np.array(tuned[mname]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=False,
            linewidths=0.5,
            annot_kws={"size": 10.5, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{mname} (Acc={tuned[mname]['accuracy']*100:.2f}%, F1={tuned[mname]['macro_f1']*100:.2f}%)",
            fontsize=12.2,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("Nhãn dự đoán", fontsize=10.5)
        ax.set_ylabel("Nhãn thực tế", fontsize=10.5)
        ax.tick_params(axis="x", rotation=32, labelsize=9.5)
        ax.tick_params(axis="y", rotation=0, labelsize=9.5)
    axes_flat[5].axis("off")
    fig.suptitle("Ma trận nhầm lẫn (Confusion Matrix – Số lượng mẫu) trên tập Test (N = 2.709)", fontsize=14.0, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "03_confusion_matrices_raw.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 4: Normalized Confusion Matrices (All 5 Models) - 3x2 portrait layout for A4
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 15.0))
    axes_flat = axes.ravel()
    for idx, mname in enumerate(MODEL_ORDER):
        ax = axes_flat[idx]
        cmn = np.array(tuned[mname]["confusion_matrix_normalized"]) * 100.0
        sns.heatmap(
            cmn,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            vmin=0,
            vmax=100,
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=False,
            linewidths=0.5,
            annot_kws={"size": 10.0, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(f"{mname} – Chuẩn hóa theo hàng (%)", fontsize=12.2, fontweight="bold", pad=8)
        ax.set_xlabel("Nhãn dự đoán", fontsize=10.5)
        ax.set_ylabel("Nhãn thực tế", fontsize=10.5)
        ax.tick_params(axis="x", rotation=32, labelsize=9.5)
        ax.tick_params(axis="y", rotation=0, labelsize=9.5)
    axes_flat[5].axis("off")
    fig.suptitle("Ma trận nhầm lẫn chuẩn hóa theo tỷ lệ Recall từng lớp (%) của 5 mô hình", fontsize=14.0, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "04_confusion_matrices_normalized.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 5: Multiclass One-vs-Rest ROC Curves - 3x2 portrait layout for A4
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 15.0))
    axes_flat = axes.ravel()
    cls_palette = sns.color_palette("tab10", n_colors=len(class_names))
    for idx, mname in enumerate(MODEL_ORDER):
        ax = axes_flat[idx]
        curves = roc_data[mname]
        for ci, cname in enumerate(class_names):
            ax.plot(
                curves[cname]["fpr"],
                curves[cname]["tpr"],
                linewidth=1.8,
                color=cls_palette[ci],
                label=f"{cname} ({curves[cname]['auc']:.4f})",
            )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, alpha=0.6)
        macro_auc = tuned[mname].get("roc_auc_ovr_macro", 0.0)
        ax.set_title(f"{mname} (Macro-AUC = {macro_auc:.4f})", fontsize=12.2, fontweight="bold", pad=6)
        ax.set_xlabel("False Positive Rate (FPR)", fontsize=10.5)
        ax.set_ylabel("True Positive Rate (TPR)", fontsize=10.5)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.02)
        ax.legend(fontsize=8.8, loc="lower right")
    # 6th panel: Macro ROC-AUC bar comparison
    ax6 = axes_flat[5]
    aucs = [tuned[m].get("roc_auc_ovr_macro", 0.0) for m in MODEL_ORDER]
    bars = ax6.barh(MODEL_ORDER, aucs, color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor="#1e293b")
    for bar, v in zip(bars, aucs):
        ax6.text(v + 0.001, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=10.5, fontweight="bold")
    ax6.set_xlim(min(aucs) - 0.03, 1.012)
    ax6.set_xlabel("Macro ROC-AUC (One-vs-Rest)", fontsize=10.5)
    ax6.set_title("Tổng hợp Macro ROC-AUC giữa 5 mô hình", fontsize=12.2, fontweight="bold", pad=6)
    ax6.tick_params(labelsize=10.0)
    fig.suptitle("Đường cong ROC đa lớp (One-vs-Rest) của 5 thuật toán phân loại", fontsize=14.0, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "05_roc_curves_ovr.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 6: Training Time Comparison
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    tr_times = [tuned[m]["train_time_sec"] for m in MODEL_ORDER]
    bars = ax.bar(MODEL_ORDER, tr_times, color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor="#1e293b")
    for bar, t in zip(bars, tr_times):
        ax.text(bar.get_x() + bar.get_width() / 2, t * 1.04 + 0.05, f"{t:.3f} s", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax.set_xticks(np.arange(len(MODEL_ORDER)))
    ax.set_xticklabels(MODEL_ORDER, fontsize=11.0, fontweight="bold")
    ax.set_ylabel("Thời gian huấn luyện (giây)", fontsize=11.5)
    ax.set_title("So sánh thời gian huấn luyện trên toàn bộ tập Train (N = 10.834)", fontsize=13.0, fontweight="bold", pad=12)
    ax.set_ylim(0, max(tr_times) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    p = fig_dir / "06_training_time_comparison.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 7: Inference Time Comparison - 2x1 stacked for A4 readability
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 8.6))
    inf_times = [tuned[m]["inference_time_sec"] for m in MODEL_ORDER]
    inf_ms = [tuned[m]["inference_ms_per_sample"] for m in MODEL_ORDER]
    bars1 = ax1.bar(MODEL_ORDER, inf_times, color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor="#1e293b")
    for bar, t in zip(bars1, inf_times):
        ax1.text(bar.get_x() + bar.get_width() / 2, t + max(inf_times) * 0.03, f"{t:.4f} s", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Tổng thời gian (giây)", fontsize=11.5)
    ax1.set_title("Tổng thời gian dự đoán tập Test (N = 2.709 mẫu)", fontsize=12.5, fontweight="bold")
    ax1.set_ylim(0, max(inf_times) * 1.24)
    ax1.tick_params(axis="x", labelsize=11.0)

    bars2 = ax2.bar(MODEL_ORDER, inf_ms, color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor="#1e293b")
    for bar, t in zip(bars2, inf_ms):
        ax2.text(bar.get_x() + bar.get_width() / 2, t + max(inf_ms) * 0.03, f"{t:.5f} ms", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Độ trễ trung bình (ms / mẫu)", fontsize=11.5)
    ax2.set_title("Độ trễ suy luận trên mỗi hạt đậu (ms/mẫu)", fontsize=12.5, fontweight="bold")
    ax2.set_ylim(0, max(inf_ms) * 1.24)
    ax2.tick_params(axis="x", labelsize=11.0)

    fig.suptitle("So sánh chi phí dự đoán (Inference Time) giữa 5 mô hình", fontsize=13.5, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "07_inference_time_comparison.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 8: KNN Effect of K, Metric, Weights (2x1 stacked for A4 readability)
    # ------------------------------------------------------------------
    knn_sc = knn_df[knn_df["experiment_group"] == "grid_scaled"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 9.0))
    styles = [
        ("euclidean", "uniform", "#2563eb", "-o", "Euclidean – Uniform"),
        ("euclidean", "distance", "#1d4ed8", "--s", "Euclidean – Distance"),
        ("manhattan", "uniform", "#ea580c", "-^", "Manhattan – Uniform"),
        ("manhattan", "distance", "#c2410c", "--D", "Manhattan – Distance"),
    ]
    for metric, w_mode, col, fmt, lbl in styles:
        sub = knn_sc[(knn_sc["metric"] == metric) & (knn_sc["weights"] == w_mode)].sort_values("n_neighbors")
        ax1.plot(sub["n_neighbors"], sub["cv_acc_mean"] * 100, fmt, color=col, linewidth=2.2, markersize=7, label=lbl)
        ax2.plot(sub["n_neighbors"], sub["cv_macro_f1_mean"] * 100, fmt, color=col, linewidth=2.2, markersize=7, label=lbl)

    # Also plot Train Accuracy vs CV Accuracy for Euclidean Uniform to show Overfitting at K=1
    sub_tr = knn_sc[(knn_sc["metric"] == "euclidean") & (knn_sc["weights"] == "uniform")].sort_values("n_neighbors")
    if "train_acc_mean" in sub_tr.columns and sub_tr["train_acc_mean"].notna().any():
        ax1.plot(sub_tr["n_neighbors"], sub_tr["train_acc_mean"] * 100, ":*", color="#64748b", linewidth=1.8, markersize=8, label="Train Acc (Euclid-Unif)")

    for ax, title, ylabel in [
        (ax1, "Accuracy (5-Fold CV) theo số láng giềng K", "Accuracy (%)"),
        (ax2, "Macro-F1 (5-Fold CV) theo số láng giềng K", "Macro-F1 (%)"),
    ]:
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.set_xlabel("Giá trị K (số láng giềng gần nhất)", fontsize=11.5)
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.set_xticks(sorted(knn_sc["n_neighbors"].unique()))
        ax.legend(fontsize=9.8, loc="best")
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Ảnh hưởng của tham số K, hàm khoảng cách và trọng số đến hiệu suất KNN", fontsize=13.5, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "08_knn_k_effect.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 9: SVM Effect of Kernel, C, Gamma & Degree - 2-row GridSpec for A4
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(12.2, 9.8))
    gs = fig.add_gridspec(2, 4, hspace=0.38, wspace=1.15)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[1, 1:3])

    # Panel A: RBF Heatmap C x Gamma
    rbf_df = svm_df[svm_df["experiment_group"] == "rbf_C_gamma_grid"].copy()
    rbf_df["gamma_str"] = rbf_df["gamma"].astype(str)
    piv = rbf_df.pivot(index="C", columns="gamma_str", values="cv_macro_f1_mean") * 100.0
    col_order = [g for g in ["0.001", "0.01", "scale", "0.1"] if g in piv.columns]
    piv = piv[col_order]
    sns.heatmap(
        piv,
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        ax=ax_a,
        linewidths=0.6,
        annot_kws={"size": 11.0, "weight": "bold"},
        cbar_kws={"label": "CV Macro-F1 (%)"},
    )
    ax_a.set_title("SVM RBF: Ảnh hưởng của C và Gamma", fontsize=12.5, fontweight="bold", pad=8)
    ax_a.set_xlabel("Gamma", fontsize=11.0)
    ax_a.set_ylabel("Tham số phạt C", fontsize=11.0)

    # Panel B: Compare Kernels across C (gamma=scale, degree=3)
    lin_sub = svm_df[svm_df["kernel"] == "linear"].sort_values("C")
    rbf_scale = svm_df[(svm_df["kernel"] == "rbf") & (svm_df["gamma"].astype(str) == "scale")].sort_values("C")
    poly3 = svm_df[(svm_df["kernel"] == "poly") & (svm_df["degree"] == 3) & (svm_df["gamma"].astype(str) == "scale")].sort_values("C")
    ax_b.plot(lin_sub["C"], lin_sub["cv_macro_f1_mean"] * 100, "-o", linewidth=2.2, markersize=7, label="Linear Kernel", color="#2563eb")
    ax_b.plot(rbf_scale["C"], rbf_scale["cv_macro_f1_mean"] * 100, "-s", linewidth=2.2, markersize=7, label="RBF Kernel (gamma=scale)", color="#10b981")
    ax_b.plot(poly3["C"], poly3["cv_macro_f1_mean"] * 100, "-^", linewidth=2.2, markersize=7, label="Polynomial Kernel (deg=3)", color="#f59e0b")
    ax_b.set_xscale("log")
    ax_b.set_xlabel("Tham số điều chuẩn C (thang log)", fontsize=11.0)
    ax_b.set_ylabel("CV Macro-F1 (%)", fontsize=11.0)
    ax_b.set_title("So sánh 3 loại Kernel theo tham số C", fontsize=12.5, fontweight="bold", pad=8)
    ax_b.legend(fontsize=9.5)
    ax_b.grid(True, linestyle="--", alpha=0.5)

    # Panel C: Polynomial Degree comparison (centered full second row)
    poly_deg = svm_df[svm_df["experiment_group"] == "poly_degree_C_sweep"]
    for deg, col in [(2, "#6366f1"), (3, "#f59e0b"), (4, "#ef4444")]:
        sub = poly_deg[poly_deg["degree"] == deg].sort_values("C")
        ax_c.plot(sub["C"], sub["cv_macro_f1_mean"] * 100, "-o", linewidth=2.2, markersize=7, color=col, label=f"Degree = {deg}")
    ax_c.set_xscale("log")
    ax_c.set_xlabel("Tham số C (thang log)", fontsize=11.0)
    ax_c.set_ylabel("CV Macro-F1 (%)", fontsize=11.0)
    ax_c.set_title("Polynomial Kernel: Ảnh hưởng của bậc đa thức (Degree)", fontsize=12.5, fontweight="bold", pad=8)
    ax_c.legend(fontsize=10.0)
    ax_c.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Phân tích ảnh hưởng của Kernel, C, Gamma và Degree trong thuật toán SVM tự cài đặt", fontsize=13.5, fontweight="bold", y=0.98)
    p = fig_dir / "09_svm_hyperparams_effect.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 10: Decision Tree Depth Effect (2x1 stacked for A4 readability)
    # ------------------------------------------------------------------
    dt_s1 = dt_df[dt_df["experiment_group"] == "depth_criterion_sweep"].copy()
    depth_order = ["3", "5", "10", "15", "20", "None"]
    dt_s1["depth_label"] = dt_s1["max_depth"].astype(object).fillna("None").astype(str).str.replace(".0", "", regex=False)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 9.0))
    for crit, col, mk in [("gini", "#f59e0b", "o"), ("entropy", "#2563eb", "s")]:
        sub = dt_s1[dt_s1["criterion"] == crit].set_index("depth_label").reindex(depth_order)
        x_pos = np.arange(len(depth_order))
        ax1.plot(x_pos, sub["cv_macro_f1_mean"] * 100, f"-{mk}", color=col, linewidth=2.2, markersize=7, label=f"{crit.upper()} – CV Macro-F1")
        ax1.plot(x_pos, sub["train_macro_f1_mean"] * 100, f"--{mk}", color=col, alpha=0.65, linewidth=1.8, markersize=6, label=f"{crit.upper()} – Train Macro-F1")
        ax2.plot(x_pos, sub["cv_acc_mean"] * 100, f"-{mk}", color=col, linewidth=2.2, markersize=7, label=f"{crit.upper()} – CV Accuracy")
        ax2.fill_between(
            x_pos,
            (sub["cv_acc_mean"] - sub["cv_acc_std"]) * 100,
            (sub["cv_acc_mean"] + sub["cv_acc_std"]) * 100,
            color=col,
            alpha=0.14,
        )

    for ax, title, yl in [
        (ax1, "Train vs CV Macro-F1 theo độ sâu cây (Hiện tượng Overfitting)", "Macro-F1 (%)"),
        (ax2, "So sánh Gini và Entropy theo độ sâu cây (CV Accuracy ± Std)", "Accuracy (%)"),
    ]:
        ax.set_xticks(np.arange(len(depth_order)))
        ax.set_xticklabels(depth_order, fontsize=11.0)
        ax.set_xlabel("Độ sâu tối đa (max_depth)", fontsize=11.5)
        ax.set_ylabel(yl, fontsize=11.5)
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.legend(fontsize=9.8)
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Phân tích độ sâu cây, tiêu chí phân chia và Overfitting của Decision Tree", fontsize=13.5, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "10_decision_tree_depth_effect.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # Chart 10b: Visual Decision Tree Structure (Section 9)
    dt_best_model = joblib.load(models_dir / "decision_tree_best.joblib")
    p_tree = fig_dir / "10b_decision_tree_structure.png"
    _plot_custom_tree_structure(dt_best_model, feature_names, class_names, p_tree, max_depth_vis=3, dpi=dpi)
    generated.append(p_tree.name)

    # ------------------------------------------------------------------
    # Chart 11: Random Forest n_estimators & max_depth Effect (2x1 stacked for A4)
    # ------------------------------------------------------------------
    rf_nest = rf_df[rf_df["experiment_group"] == "n_estimators_sweep"].sort_values("n_estimators")
    rf_depth = rf_df[rf_df["experiment_group"] == "max_depth_sweep"].copy()
    rf_depth["depth_label"] = rf_depth["max_depth"].astype(object).fillna("None").astype(str).str.replace(".0", "", regex=False)
    rf_d_order = ["5", "10", "15", "20", "None"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 9.2))
    ax1_t = ax1.twinx()
    l1 = ax1.plot(rf_nest["n_estimators"], rf_nest["cv_macro_f1_mean"] * 100, "-o", color="#8b5cf6", linewidth=2.4, markersize=7, label="CV Macro-F1 (%)")
    if "oob_acc_mean" in rf_nest.columns and rf_nest["oob_acc_mean"].notna().any():
        l2 = ax1.plot(rf_nest["n_estimators"], rf_nest["oob_acc_mean"] * 100, "--s", color="#10b981", linewidth=2.0, markersize=7, label="OOB Accuracy (%)")
    else:
        l2 = []
    l3 = ax1_t.plot(rf_nest["n_estimators"], rf_nest["mean_fit_time_sec"], ":^", color="#ef4444", linewidth=2.0, markersize=7, label="Thời gian huấn luyện/fold (s)")
    ax1.set_xlabel("Số lượng cây (n_estimators)", fontsize=11.5)
    ax1.set_ylabel("Hiệu suất (%)", fontsize=11.5, color="#4c1d95")
    ax1_t.set_ylabel("Thời gian huấn luyện (giây)", fontsize=11.5, color="#b91c1c")
    ax1.set_title("Đánh đổi giữa Hiệu suất và Chi phí tính toán theo số cây", fontsize=12.5, fontweight="bold")
    lines = l1 + l2 + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=9.8)
    ax1.grid(True, linestyle="--", alpha=0.5)

    sub_d = rf_depth.set_index("depth_label").reindex(rf_d_order)
    xd = np.arange(len(rf_d_order))
    ax2.plot(xd, sub_d["cv_macro_f1_mean"] * 100, "-o", color="#8b5cf6", linewidth=2.4, markersize=7, label="CV Macro-F1 (%)")
    ax2.plot(xd, sub_d["train_macro_f1_mean"] * 100, "--s", color="#64748b", linewidth=2.0, markersize=7, label="Train Macro-F1 (%)")
    if "oob_acc_mean" in sub_d.columns and sub_d["oob_acc_mean"].notna().any():
        ax2.plot(xd, sub_d["oob_acc_mean"] * 100, ":^", color="#10b981", linewidth=2.0, markersize=7, label="OOB Accuracy (%)")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(rf_d_order, fontsize=11.0)
    ax2.set_xlabel("Độ sâu tối đa mỗi cây (max_depth)", fontsize=11.5)
    ax2.set_ylabel("Điểm số (%)", fontsize=11.5)
    ax2.set_title("Ảnh hưởng của max_depth và khả năng giảm Overfitting", fontsize=12.5, fontweight="bold")
    ax2.legend(fontsize=9.8)
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Phân tích tham số n_estimators và max_depth trong Random Forest tự cài đặt", fontsize=13.5, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "11_random_forest_estimators_effect.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 12: MLP Training Loss and Validation Loss
    # ------------------------------------------------------------------
    mlp_hist = diag["MLP"]["history"]
    epochs_ran = np.arange(1, len(mlp_hist["train_loss"]) + 1)
    best_ep = int(diag["MLP"]["best_epoch"])

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.plot(epochs_ran, mlp_hist["train_loss"], label="Training Loss (Cross-Entropy)", color="#2563eb", linewidth=2.2)
    ax.plot(epochs_ran, mlp_hist["val_loss"], label="Validation Loss (Cross-Entropy)", color="#ef4444", linewidth=2.2)
    if 1 <= best_ep <= len(epochs_ran):
        ax.axvline(best_ep, color="#16a34a", linestyle="--", linewidth=1.8, label=f"Best Checkpoint (Epoch {best_ep})")
        ax.scatter([best_ep], [mlp_hist["val_loss"][best_ep - 1]], color="#16a34a", s=70, zorder=5)
    ax.set_xlabel("Epoch", fontsize=11.5)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11.5)
    ax.set_title("Đường cong Training Loss và Validation Loss của mô hình MLP tốt nhất", fontsize=12.8, fontweight="bold", pad=12)
    ax.legend(fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    p = fig_dir / "12_mlp_loss_curves.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 13: MLP Training Accuracy & Validation Accuracy (+ Macro-F1)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.plot(epochs_ran, [v * 100 for v in mlp_hist["train_acc"]], label="Training Accuracy (%)", color="#2563eb", linewidth=2.2)
    ax.plot(epochs_ran, [v * 100 for v in mlp_hist["val_acc"]], label="Validation Accuracy (%)", color="#ef4444", linewidth=2.2)
    ax.plot(epochs_ran, [v * 100 for v in mlp_hist["val_macro_f1"]], label="Validation Macro-F1 (%)", color="#8b5cf6", linestyle="-.", linewidth=2.0)
    if 1 <= best_ep <= len(epochs_ran):
        ax.axvline(best_ep, color="#16a34a", linestyle="--", linewidth=1.8, label=f"Best Checkpoint (Epoch {best_ep})")
    ax.set_xlabel("Epoch", fontsize=11.5)
    ax.set_ylabel("Hiệu suất (%)", fontsize=11.5)
    ax.set_title("Đường cong Training Accuracy và Validation Accuracy/Macro-F1 của mô hình MLP", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(fontsize=10.0, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    p = fig_dir / "13_mlp_accuracy_curves.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # Chart 13b: MLP Hyperparameter Ablation Overview (Architecture, LR, Optimizer, Dropout)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 9.0))
    mlp_panels = [
        ("architecture_sweep", "label", "Kiến trúc mạng (MLP-1 đến MLP-4)"),
        ("lr_sweep", "label", "Tốc độ học (Learning Rate)"),
        ("optimizer_sweep", "label", "Thuật toán tối ưu (Optimizer)"),
        ("dropout_sweep", "label", "Tỷ lệ Dropout"),
    ]
    for ax, (grp, col, title) in zip(axes.ravel(), mlp_panels):
        sub = mlp_df[mlp_df["experiment_group"] == grp]
        bars = ax.bar(sub[col], sub["cv_macro_f1_mean"] * 100, yerr=sub["cv_macro_f1_std"] * 100, capsize=4, color="#ef4444", alpha=0.85, edgecolor="#1e293b")
        for bar, val in zip(bars, sub["cv_macro_f1_mean"] * 100):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.18, f"{val:.2f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=12.2, fontweight="bold")
        ax.set_ylabel("CV Macro-F1 (%)", fontsize=10.5)
        ax.tick_params(axis="x", labelsize=9.8)
        lo = max(50.0, float((sub["cv_macro_f1_mean"] * 100).min()) - 2.5)
        ax.set_ylim(lo, min(98.5, float((sub["cv_macro_f1_mean"] * 100).max()) + 1.8))
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.suptitle("Phân tích ảnh hưởng các siêu tham số chính của mô hình Deep Learning MLP", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    p = fig_dir / "13b_mlp_hyperparams_ablation.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 14: Feature Importance (Decision Tree vs Random Forest)
    # ------------------------------------------------------------------
    dt_imp = diag["Decision Tree"]["feature_importances"]
    rf_imp = diag["Random Forest"]["feature_importances_mean"]
    rf_std = diag["Random Forest"]["feature_importances_std"]
    fi_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "RF": [rf_imp[f] for f in feature_names],
            "RF_std": [rf_std[f] for f in feature_names],
            "DT": [dt_imp[f] for f in feature_names],
        }
    ).sort_values("RF", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 7.8), sharey=True)
    y_pos = np.arange(len(fi_df))
    ax1.barh(y_pos, fi_df["RF"] * 100, xerr=fi_df["RF_std"] * 100, capsize=3, color="#8b5cf6", edgecolor="#1e293b", alpha=0.9)
    for i, v in enumerate(fi_df["RF"] * 100):
        ax1.text(v + 0.35, i, f"{v:.2f}%", va="center", fontsize=9.2, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(fi_df["Feature"], fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Mức độ quan trọng MDI (%)", fontsize=11.0)
    ax1.set_title("Random Forest (± Std giữa các cây)", fontsize=12.0, fontweight="bold")
    ax1.set_xlim(0, max(fi_df["RF"] * 100) * 1.28)

    ax2.barh(y_pos, fi_df["DT"] * 100, color="#f59e0b", edgecolor="#1e293b", alpha=0.9)
    for i, v in enumerate(fi_df["DT"] * 100):
        ax2.text(v + 0.35, i, f"{v:.2f}%", va="center", fontsize=9.2, fontweight="bold")
    ax2.set_xlabel("Mức độ quan trọng MDI (%)", fontsize=11.0)
    ax2.set_title("Decision Tree Feature Importance", fontsize=12.0, fontweight="bold")
    ax2.set_xlim(0, max(fi_df["DT"] * 100) * 1.25)

    fig.suptitle("Tầm quan trọng của 16 đặc trưng hình dạng hạt đậu (Mean Decrease in Impurity)", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    p = fig_dir / "14_feature_importance.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 15: Learning Curves (All 5 Best Models) - 3x2 portrait layout for A4
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 14.8))
    axes_flat = axes.ravel()
    sizes = lc_data["train_sizes"]
    for idx, mname in enumerate(MODEL_ORDER):
        ax = axes_flat[idx]
        tr_sc = [v * 100 for v in lc_data["models"][mname]["train_macro_f1"]]
        va_sc = [v * 100 for v in lc_data["models"][mname]["val_macro_f1"]]
        ax.plot(sizes, tr_sc, "-o", color="#2563eb", linewidth=2.2, markersize=6, label="Train Macro-F1 (%)")
        ax.plot(sizes, va_sc, "-s", color=MODEL_COLORS[mname], linewidth=2.4, markersize=6, label="Validation Macro-F1 (%)")
        ax.set_title(f"Learning Curve – {mname}", fontsize=12.2, fontweight="bold")
        ax.set_xlabel("Số lượng mẫu huấn luyện", fontsize=10.5)
        ax.set_ylabel("Macro-F1 (%)", fontsize=10.5)
        ax.set_ylim(85.0, 101.0)
        ax.legend(fontsize=9.5, loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.5)

    # 6th panel: Combined Validation Learning Curves
    ax6 = axes_flat[5]
    for mname in MODEL_ORDER:
        va_sc = [v * 100 for v in lc_data["models"][mname]["val_macro_f1"]]
        ax6.plot(sizes, va_sc, "-o", color=MODEL_COLORS[mname], linewidth=2.2, markersize=6, label=mname)
    ax6.set_title("Tổng hợp Validation Learning Curve (5 mô hình)", fontsize=12.2, fontweight="bold")
    ax6.set_xlabel("Số lượng mẫu huấn luyện", fontsize=10.5)
    ax6.set_ylabel("Validation Macro-F1 (%)", fontsize=10.5)
    ax6.legend(fontsize=9.5, loc="lower right")
    ax6.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Đường cong học tập (Learning Curve) của 5 mô hình theo kích thước dữ liệu huấn luyện", fontsize=13.5, fontweight="bold", y=1.005)
    plt.tight_layout()
    p = fig_dir / "15_learning_curves.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    # ------------------------------------------------------------------
    # Chart 16: Per-Class F1-Score across all 7 Bean Varieties & 5 Models
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    xc = np.arange(len(class_names))
    bw = 0.16
    for idx, mname in enumerate(MODEL_ORDER):
        vals = [tuned[mname]["per_class"][c]["f1_score"] * 100.0 for c in class_names]
        offset = (idx - 2.0) * bw
        bars = ax.bar(xc + offset, vals, bw, label=mname, color=MODEL_COLORS[mname], edgecolor="#1e293b", linewidth=0.6)
        if mname in ("SVM", "MLP"):
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", rotation=90)
    ax.set_xticks(xc)
    ax.set_xticklabels(class_names, fontsize=11.0, fontweight="bold")
    ax.set_ylabel("F1-Score trên tập Test (%)", fontsize=11.5)
    ax.set_ylim(78.0, 103.5)
    ax.set_title("So sánh F1-Score theo từng giống đậu (7 lớp) giữa 5 thuật toán", fontsize=13.2, fontweight="bold", pad=12)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.19), fontsize=10.0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    p = fig_dir / "16_per_class_f1_scores.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated.append(p.name)

    logger.info("Generated %d high-resolution (300 DPI) report figures in %s", len(generated), fig_dir)
    return generated

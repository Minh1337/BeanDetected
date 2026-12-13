"""Comprehensive Exploratory Data Analysis (EDA) and high-DPI visualization generation."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import ensure_dir, get_logger, load_config, resolve_path, save_json
from .loader import FEATURE_METADATA, inspect_data_integrity, load_raw_dataset

logger = get_logger(__name__)


def _configure_plot_style() -> None:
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


def run_full_eda(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute complete EDA, export descriptive tables, and generate 300-DPI EDA figures."""
    cfg = config or load_config()
    dpi = int(cfg["visualization"]["dpi"])
    feature_cols: List[str] = list(cfg["data"]["expected_features"])
    target_col: str = str(cfg["data"]["target_column"])

    fig_dir = ensure_dir(resolve_path(cfg["paths"]["figures_dir"]))
    table_dir = ensure_dir(resolve_path(cfg["paths"]["tables_dir"]))
    metric_dir = ensure_dir(resolve_path(cfg["paths"]["metrics_dir"]))

    df = load_raw_dataset(cfg)
    integrity = inspect_data_integrity(df, feature_cols, target_col)

    # 1. Comprehensive descriptive statistics
    desc_rows = []
    for col in feature_cols:
        s = df[col]
        desc_rows.append(
            {
                "Feature": col,
                "Mean": float(s.mean()),
                "Std": float(s.std()),
                "Min": float(s.min()),
                "Q1 (25%)": float(s.quantile(0.25)),
                "Median (50%)": float(s.median()),
                "Q3 (75%)": float(s.quantile(0.75)),
                "Max": float(s.max()),
                "IQR": float(s.quantile(0.75) - s.quantile(0.25)),
                "Skewness": float(s.skew()),
                "Kurtosis": float(s.kurtosis()),
                "Outliers_IQR": integrity["outliers_per_feature"][col]["n_outliers"],
                "Outliers_Pct": integrity["outliers_per_feature"][col]["pct_outliers"],
            }
        )
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(table_dir / "eda_descriptive_stats.csv", index=False)

    # 2. Per-class mean & std summary
    class_means = df.groupby(target_col)[feature_cols].mean()
    class_stds = df.groupby(target_col)[feature_cols].std()
    class_means.to_csv(table_dir / "eda_class_feature_means.csv")
    class_stds.to_csv(table_dir / "eda_class_feature_stds.csv")

    # 3. Correlation matrix & strongly correlated feature pairs
    corr_mat = df[feature_cols].corr(method="pearson")
    corr_mat.to_csv(table_dir / "eda_correlation_matrix.csv")

    high_corr_pairs = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            val = float(corr_mat.iloc[i, j])
            if abs(val) >= 0.85:
                high_corr_pairs.append(
                    {"feature_1": feature_cols[i], "feature_2": feature_cols[j], "pearson_r": val}
                )
    high_corr_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # 4. Feature discriminability (ANOVA F-statistic & Mutual Information)
    le = LabelEncoder()
    y_enc = le.fit_transform(df[target_col].to_numpy())
    X_vals = df[feature_cols].to_numpy(dtype=np.float64)
    f_vals, p_vals = f_classif(X_vals, y_enc)
    mi_vals = mutual_info_classif(X_vals, y_enc, random_state=int(cfg["project"]["random_seed"]))

    disc_df = pd.DataFrame(
        {
            "Feature": feature_cols,
            "ANOVA_F": f_vals,
            "ANOVA_p_value": p_vals,
            "Mutual_Info": mi_vals,
        }
    ).sort_values("ANOVA_F", ascending=False)
    disc_df.to_csv(table_dir / "eda_feature_discriminability.csv", index=False)

    # 5. PCA (on standardized features for visual exploration)
    scaler_vis = StandardScaler()
    X_std = scaler_vis.fit_transform(X_vals)
    pca3 = PCA(n_components=3, random_state=int(cfg["project"]["random_seed"]))
    X_pca3 = pca3.fit_transform(X_std)
    pca_var = pca3.explained_variance_ratio_.tolist()

    # Generate high-DPI EDA figures
    _configure_plot_style()
    classes_sorted = sorted(df[target_col].unique().tolist())
    palette = dict(zip(classes_sorted, sns.color_palette("tab10", n_colors=len(classes_sorted))))

    # Figure EDA-1: Class Distribution
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    counts = df[target_col].value_counts().reindex(classes_sorted)
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[palette[c] for c in counts.index],
        edgecolor="#222222",
        linewidth=0.8,
    )
    total = len(df)
    for bar, cnt in zip(bars, counts.values):
        pct = 100.0 * cnt / total
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 60,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax.set_title(
        "Phân bố số lượng mẫu theo 7 giống đậu (Dry Bean Dataset – UCI, N = 13.611)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Giống đậu (Class)", fontsize=11.5)
    ax.set_ylabel("Số lượng mẫu (hạt đậu)", fontsize=11.5)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.set_ylim(0, counts.max() * 1.20)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_class_distribution.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Figure EDA-2: Histograms of all 16 features
    fig, axes = plt.subplots(4, 4, figsize=(13.2, 12.2))
    for idx, col in enumerate(feature_cols):
        ax = axes[idx // 4, idx % 4]
        sns.histplot(df[col], bins=40, kde=True, ax=ax, color="#2b6cb0", edgecolor="white", alpha=0.75)
        ax.axvline(df[col].mean(), color="#e53e3e", linestyle="--", linewidth=1.3, label="Mean")
        ax.axvline(df[col].median(), color="#38a169", linestyle=":", linewidth=1.5, label="Median")
        ax.set_title(col, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(FEATURE_METADATA[col]["unit"], fontsize=9.5)
        ax.set_ylabel("Tần suất", fontsize=9.5)
        ax.tick_params(labelsize=8.5)
        if idx == 0:
            ax.legend(fontsize=8.8)
    fig.suptitle(
        "Phân phối (Histogram & KDE) của 16 đặc trưng hình dạng hạt đậu",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_feature_histograms.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Figure EDA-3: Standardized Boxplot for outlier overview across all 16 features
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    df_z = pd.DataFrame(X_std, columns=feature_cols)
    df_z_melt = df_z.melt(var_name="Đặc trưng", value_name="Giá trị chuẩn hóa (Z-score)")
    sns.boxplot(
        data=df_z_melt,
        x="Đặc trưng",
        y="Giá trị chuẩn hóa (Z-score)",
        hue="Đặc trưng",
        legend=False,
        ax=ax,
        palette="viridis",
        fliersize=2.2,
        linewidth=1.1,
    )
    ax.set_title(
        "Biểu đồ Boxplot chuẩn hóa (Z-score) của 16 đặc trưng – Phân tích phân tán và ngoại lai",
        fontsize=12.8,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Đặc trưng", fontsize=11.5)
    ax.set_ylabel("Giá trị chuẩn hóa (Z-score)", fontsize=11.5)
    ax.tick_params(axis="x", rotation=35, labelsize=10)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_feature_boxplots.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Figure EDA-4: Boxplot by Class for top 6 discriminative features (3x2 portrait layout for A4)
    top6_features = disc_df["Feature"].head(6).tolist()
    fig, axes = plt.subplots(3, 2, figsize=(11.2, 12.6))
    for idx, col in enumerate(top6_features):
        ax = axes[idx // 2, idx % 2]
        sns.boxplot(
            data=df,
            x=target_col,
            y=col,
            hue=target_col,
            legend=False,
            order=classes_sorted,
            palette=palette,
            ax=ax,
            fliersize=1.8,
        )
        ax.set_title(f"{col} theo giống đậu", fontsize=12.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(f"{col} ({FEATURE_METADATA[col]['unit']})", fontsize=10.5)
        ax.tick_params(axis="x", rotation=28, labelsize=9.8)
        ax.tick_params(axis="y", labelsize=9.8)
    fig.suptitle(
        "Phân bố 6 đặc trưng có khả năng phân biệt cao nhất (theo ANOVA F-score) giữa 7 giống đậu",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_top_features_by_class.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Figure EDA-5: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(11.2, 10.0))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.82, "label": "Hệ số tương quan Pearson (r)"},
        annot_kws={"size": 8.8},
        ax=ax,
    )
    ax.set_title(
        "Ma trận tương quan Pearson giữa 16 đặc trưng hình dạng hạt đậu",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(labelsize=9.8)
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_correlation_heatmap.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Figure EDA-6: Scatter plots of key complementary feature pairs
    scatter_pairs = [
        ("Area", "AspectRation"),
        ("MajorAxisLength", "roundness"),
        ("ShapeFactor1", "ShapeFactor3"),
        ("Perimeter", "Compactness"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 10.2))
    sample_df = df.sample(n=min(4000, len(df)), random_state=int(cfg["project"]["random_seed"]))
    for idx, (fx, fy) in enumerate(scatter_pairs):
        ax = axes[idx // 2, idx % 2]
        for cls in classes_sorted:
            sub = sample_df[sample_df[target_col] == cls]
            ax.scatter(
                sub[fx],
                sub[fy],
                s=14,
                alpha=0.55,
                label=cls,
                color=palette[cls],
                edgecolors="none",
            )
        ax.set_title(f"{fx} vs {fy}", fontsize=12.5, fontweight="bold")
        ax.set_xlabel(f"{fx} ({FEATURE_METADATA[fx]['unit']})", fontsize=10.5)
        ax.set_ylabel(f"{fy} ({FEATURE_METADATA[fy]['unit']})", fontsize=10.5)
        ax.tick_params(labelsize=9.5)
        if idx == 0:
            ax.legend(title="Giống đậu", markerscale=1.8, fontsize=9.2, title_fontsize=9.8)
    fig.suptitle(
        "Biểu đồ phân tán (Scatter Plot) của các cặp đặc trưng hình dạng tiêu biểu",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_scatter_plots.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Figure EDA-7: PCA 2D and 3D visualization (2x1 stacked for A4 readability)
    fig = plt.figure(figsize=(9.2, 11.2))
    ax1 = fig.add_subplot(2, 1, 1)
    pca_df = pd.DataFrame(
        {"PC1": X_pca3[:, 0], "PC2": X_pca3[:, 1], "PC3": X_pca3[:, 2], target_col: df[target_col].values}
    )
    pca_sample = pca_df.sample(n=min(5000, len(pca_df)), random_state=int(cfg["project"]["random_seed"]))
    for cls in classes_sorted:
        sub = pca_sample[pca_sample[target_col] == cls]
        ax1.scatter(sub["PC1"], sub["PC2"], s=13, alpha=0.55, label=cls, color=palette[cls])
    ax1.set_title(
        f"PCA 2D (Tổng phương sai giữ lại: {100.0 * (pca_var[0] + pca_var[1]):.2f}%)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax1.set_xlabel(f"PC1 ({100.0 * pca_var[0]:.2f}%)", fontsize=11)
    ax1.set_ylabel(f"PC2 ({100.0 * pca_var[1]:.2f}%)", fontsize=11)
    ax1.legend(title="Giống đậu", markerscale=2.0, fontsize=9.5, title_fontsize=10, ncol=2)

    ax2 = fig.add_subplot(2, 1, 2, projection="3d")
    for cls in classes_sorted:
        sub = pca_sample[pca_sample[target_col] == cls]
        ax2.scatter(sub["PC1"], sub["PC2"], sub["PC3"], s=10, alpha=0.48, label=cls, color=palette[cls])
    ax2.set_title(
        f"PCA 3D (Tổng phương sai giữ lại: {100.0 * sum(pca_var):.2f}%)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel(f"PC1 ({100.0 * pca_var[0]:.1f}%)", fontsize=10.5, labelpad=6)
    ax2.set_ylabel(f"PC2 ({100.0 * pca_var[1]:.1f}%)", fontsize=10.5, labelpad=6)
    ax2.set_zlabel(f"PC3 ({100.0 * pca_var[2]:.1f}%)", fontsize=10.5, labelpad=6)
    ax2.view_init(elev=22, azim=42)

    fig.suptitle(
        "Trực quan hóa khả năng phân tách giữa 7 giống đậu bằng PCA 2D và 3D",
        fontsize=13.5,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_pca_2d_3d.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    eda_summary = {
        "integrity": integrity,
        "high_correlation_pairs_abs_ge_085": high_corr_pairs,
        "top_discriminative_features_anova": disc_df.to_dict(orient="records"),
        "pca_explained_variance_ratio": {
            "PC1": pca_var[0],
            "PC2": pca_var[1],
            "PC3": pca_var[2],
            "cumulative_2d": pca_var[0] + pca_var[1],
            "cumulative_3d": sum(pca_var),
        },
        "generated_figures": [
            "eda_class_distribution.png",
            "eda_feature_histograms.png",
            "eda_feature_boxplots.png",
            "eda_top_features_by_class.png",
            "eda_correlation_heatmap.png",
            "eda_scatter_plots.png",
            "eda_pca_2d_3d.png",
        ],
    }
    save_json(eda_summary, metric_dir / "eda_summary.json")
    logger.info("Full EDA completed: 7 figures (300 DPI) and summary tables exported.")
    return eda_summary

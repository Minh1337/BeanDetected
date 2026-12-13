"""Streamlit Vietnamese Demo Application for Dry Bean Classification Research Project.

Run with:
    streamlit run app/app.py
"""

import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithms import BeanMLPClassifier
from src.feature_extraction import BeanImageFeatureExtractor, generate_synthetic_demo_image
from src.preprocessing.loader import FEATURE_METADATA
from src.utils import load_config, load_json, resolve_path

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Phân loại giống đậu – ML & Deep Learning",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #0f766e 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
    }
    .main-header h1 { color: white; margin: 0 0 0.4rem 0; font-size: 1.85rem; }
    .main-header p { color: #e2e8f0; margin: 0; font-size: 0.98rem; }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #2563eb;
        border-radius: 10px;
        padding: 1rem 1.2rem;
    }
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_NAMES = ["KNN", "SVM", "Decision Tree", "Random Forest", "MLP"]
NEEDS_SCALING = {"KNN": True, "SVM": True, "Decision Tree": False, "Random Forest": False, "MLP": True}


# ---------------------------------------------------------------------------
# Cached Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_all_models_and_preprocessor() -> Tuple[Any, Dict[str, Any]]:
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["saved_models_dir"])
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    models = {
        "KNN": joblib.load(models_dir / "knn_best.joblib"),
        "SVM": joblib.load(models_dir / "svm_best.joblib"),
        "Decision Tree": joblib.load(models_dir / "decision_tree_best.joblib"),
        "Random Forest": joblib.load(models_dir / "random_forest_best.joblib"),
        "MLP": BeanMLPClassifier.load(models_dir / "mlp_best.pt"),
    }
    return preprocessor, models


@st.cache_data
def load_artifacts() -> Dict[str, Any]:
    cfg = load_config()
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])

    data: Dict[str, Any] = {
        "cfg": cfg,
        "fig_dir": fig_dir,
        "eda": load_json(metrics_dir / "eda_summary.json"),
        "prep": load_json(metrics_dir / "preprocessing_summary.json"),
        "final": load_json(metrics_dir / "final_experiment_results.json"),
        "summary_df": pd.read_csv(tables_dir / "model_comparison_summary.csv"),
        "before_after_df": pd.read_csv(tables_dir / "before_after_tuning.csv"),
        "per_class_df": pd.read_csv(tables_dir / "per_class_performance.csv"),
        "fi_df": pd.read_csv(tables_dir / "feature_importance.csv"),
        "desc_df": pd.read_csv(tables_dir / "eda_descriptive_stats.csv"),
        "class_means_df": pd.read_csv(tables_dir / "eda_class_feature_means.csv", index_col=0),
        "test_raw_df": pd.read_csv(proc_dir / "test_raw.csv"),
        "raw_df": pd.read_csv(resolve_path(cfg["paths"]["raw_data_csv"])),
        "cv_dfs": {
            "KNN": pd.read_csv(exp_dir / "knn_cv_results.csv"),
            "SVM": pd.read_csv(exp_dir / "svm_cv_results.csv"),
            "Decision Tree": pd.read_csv(exp_dir / "decision_tree_cv_results.csv"),
            "Random Forest": pd.read_csv(exp_dir / "random_forest_cv_results.csv"),
            "MLP": pd.read_csv(exp_dir / "mlp_cv_results.csv"),
        },
    }
    verif_csv = tables_dir / "sklearn_verification.csv"
    if verif_csv.exists():
        data["sklearn_verif_df"] = pd.read_csv(verif_csv)
    return data


def predict_with_model(
    model_name: str, X_raw: np.ndarray, preprocessor: Any, models: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Run leak-free preprocessing + inference for any of the 5 models."""
    X_in = preprocessor.transform_features(X_raw, scale=NEEDS_SCALING[model_name])
    clf = models[model_name]
    preds_idx = clf.predict(X_in)
    probas = clf.predict_proba(X_in)
    return preds_idx, probas


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🫘 Dry Bean AI System")
st.sidebar.caption("Nghiên cứu ML (tự cài đặt) & Deep Learning")
page = st.sidebar.radio(
    "Điều hướng chức năng:",
    [
        "🏠 Tổng quan dự án",
        "📊 Khám phá dữ liệu (EDA)",
        "🧠 Phân tích từng thuật toán",
        "📈 So sánh hiệu suất & Biểu đồ",
        "🔮 Dự đoán giống đậu (1 mẫu / CSV)",
        "📷 Nhận diện từ ảnh (OpenCV)",
    ],
)

try:
    artifacts = load_artifacts()
    preprocessor, models = load_all_models_and_preprocessor()
except Exception as e:
    st.error(
        f"Không thể tải dữ liệu hoặc mô hình đã huấn luyện ({e}). "
        "Hãy chạy `python main.py --stage all` trước khi mở giao diện."
    )
    st.stop()

feature_names: List[str] = artifacts["final"]["feature_names"]
class_names: List[str] = artifacts["final"]["class_names"]
fig_dir: Path = artifacts["fig_dir"]
summary_df: pd.DataFrame = artifacts["summary_df"]

st.sidebar.divider()
best_row = summary_df.loc[summary_df["Macro-F1"].idxmax()]
st.sidebar.success(
    f"**Mô hình tốt nhất (Test):**\n\n"
    f"🏆 **{best_row['Thuật toán']}**\n\n"
    f"- Accuracy: **{best_row['Accuracy']*100:.2f}%**\n"
    f"- Macro-F1: **{best_row['Macro-F1']*100:.2f}%**\n"
    f"- ROC-AUC: **{best_row['ROC-AUC (OvR)']:.4f}**"
)

# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
if page == "🏠 Tổng quan dự án":
    st.markdown(
        """
        <div class="main-header">
            <h1>🫘 PHÂN LOẠI CÁC GIỐNG ĐẬU BẰNG ĐẶC TRƯNG HÌNH ẢNH</h1>
            <p>Dự án nghiên cứu Machine Learning (4 thuật toán tự cài đặt từ đầu) & Deep Learning (PyTorch MLP) trên Dry Bean Dataset – UCI</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prep = artifacts["prep"]
    eda_int = artifacts["eda"]["integrity"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tổng mẫu UCI gốc", f"{eda_int['n_rows']:,}")
    c2.metric("Sau loại trùng lặp", f"{prep['clean_n_rows']:,}", f"-{prep['dropped_exact_duplicates']} mẫu")
    c3.metric("Số đặc trưng hình học", "16")
    c4.metric("Số lớp giống đậu", "7")
    c5.metric("Macro-F1 tốt nhất", f"{best_row['Macro-F1']*100:.2f}%", best_row["Thuật toán"])

    st.subheader("1. Bối cảnh và phương pháp nghiên cứu")
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.markdown(
            """
            - **Bộ dữ liệu chính thức:** Dry Bean Dataset – UCI Machine Learning Repository (Koklu & Ozkan, 2020), gồm **13.611 mẫu** dữ liệu dạng bảng trích xuất sẵn từ ảnh 7 giống đậu khô đã đăng ký: `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`.
            - **Tính trung thực & chống rò rỉ dữ liệu:** Loại bỏ **68 bản ghi trùng lặp hoàn toàn** trước khi chia tập **80% Train (`10.834` mẫu) / 20% Test (`2.709` mẫu)** phân tầng (`Stratified Split`, `seed=42`). Toàn bộ tìm kiếm tham số sử dụng **Stratified 5-Fold Cross Validation** trên tập Train; `StandardScaler` chỉ `fit` trên tập/fold huấn luyện; tập Test được giữ hoàn toàn độc lập.
            - **5 Thuật toán triển khai:**
              1. **KNN** *(tự cài đặt bằng NumPy)*: Euclidean/Manhattan, Uniform/Distance weights, tie-breaking.
              2. **SVM** *(tự cài đặt bằng giải đối ngẫu SMO WSS2 + Kernel Cache)*: Soft Margin, Hinge Loss, Linear/Poly/RBF, One-vs-Rest.
              3. **Decision Tree** *(tự cài đặt CART bằng NumPy)*: Gini, Entropy, Information Gain, tối ưu ngưỡng vector hóa, Feature Importance.
              4. **Random Forest** *(tự cài đặt trên Decision Tree tự viết)*: Bootstrap, Bagging, Random Feature Selection, OOB Evaluation.
              5. **MLP** *(Deep Learning với PyTorch)*: Cross-Entropy, Early Stopping, LR Scheduler, Checkpoint trên GPU/CPU.
            """
        )
    with col_b:
        st.markdown("**Tóm tắt kết quả trên tập Test độc lập (`N = 2.709`):**")
        disp = summary_df[["Thuật toán", "Accuracy", "Macro-F1", "ROC-AUC (OvR)", "Training Time (s)"]].copy()
        disp["Accuracy"] = (disp["Accuracy"] * 100).map("{:.2f}%".format)
        disp["Macro-F1"] = (disp["Macro-F1"] * 100).map("{:.2f}%".format)
        disp["ROC-AUC (OvR)"] = disp["ROC-AUC (OvR)"].map("{:.4f}".format)
        disp["Training Time (s)"] = disp["Training Time (s)"].map("{:.2f}s".format)
        st.dataframe(disp, width="stretch", hide_index=True)

    st.subheader("2. Ý nghĩa và công thức 16 đặc trưng hình dạng (đã kiểm chứng trên UCI)")
    meta_rows = []
    for idx, fname in enumerate(feature_names, start=1):
        m = FEATURE_METADATA[fname]
        meta_rows.append(
            {
                "STT": idx,
                "Đặc trưng": fname,
                "Ký hiệu": m["symbol"],
                "Đơn vị": m["unit"],
                "Công thức / Cách xác định": m["formula"],
                "Vai trò phân loại": m["role"],
            }
        )
    st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 2: EDA
# ---------------------------------------------------------------------------
elif page == "📊 Khám phá dữ liệu (EDA)":
    st.title("📊 Khám phá và Phân tích dữ liệu (EDA)")
    eda_int = artifacts["eda"]["integrity"]
    pca_info = artifacts["eda"]["pca_explained_variance_ratio"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Giá trị thiếu (Missing)", str(eda_int["total_missing"]))
    c2.metric("Bản ghi trùng lặp hoàn toàn", str(eda_int["exact_duplicates"]))
    c3.metric("Trùng đặc trưng khác nhãn", str(eda_int["conflicting_label_groups"]))
    c4.metric("Tỷ lệ mất cân bằng (Max/Min)", f"{eda_int['imbalance_ratio_max_to_min']:.2f}x")

    st.info(
        f"**Nhận xét chất lượng dữ liệu:** Tập dữ liệu không có giá trị thiếu và không có xung đột nhãn, "
        f"nhưng có **{eda_int['exact_duplicates']} dòng trùng lặp hoàn toàn** (đã loại bỏ trước khi chia Train/Test). "
        f"Dữ liệu mất cân bằng rõ rệt giữa lớp lớn nhất `DERMASON` (3.546 mẫu – 26,05%) và lớp nhỏ nhất `BOMBAY` (522 mẫu – 3,84%, tỷ lệ 6,79:1). "
        f"Do đó **Macro-F1** được chọn làm độ đo ưu tiên tối ưu mô hình. "
        f"Hai thành phần chính đầu tiên (PCA 2D) giữ lại **{pca_info['cumulative_2d']*100:.2f}%** và 3 thành phần (PCA 3D) giữ lại **{pca_info['cumulative_3d']*100:.2f}%** tổng phương sai."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Thống kê mô tả & Lớp", "Biểu đồ EDA (300 DPI)", "Khám phá tương tác (Plotly)", "Kiểm chứng công thức UCI"]
    )

    with tab1:
        st.markdown("**Bảng thống kê mô tả 16 đặc trưng (Mean, Std, Min, Q1, Median, Q3, Max, Outliers IQR):**")
        st.dataframe(artifacts["desc_df"], width="stretch", hide_index=True)
        st.markdown("**Giá trị trung bình các đặc trưng theo từng giống đậu:**")
        st.dataframe(artifacts["class_means_df"].style.format("{:.4f}"), width="stretch")

    with tab2:
        eda_figs = [
            ("eda_class_distribution.png", "Phân bố số lượng mẫu theo 7 giống đậu – cho thấy mức độ mất cân bằng 6,79:1 giữa DERMASON và BOMBAY."),
            ("eda_feature_histograms.png", "Histogram & KDE của 16 đặc trưng – nhiều đặc trưng kích thước lệch phải do nhóm hạt rất lớn BOMBAY."),
            ("eda_feature_boxplots.png", "Boxplot chuẩn hóa Z-score – minh họa phạm vi phân tán và ngoại lai sinh học tự nhiên."),
            ("eda_top_features_by_class.png", "6 đặc trưng có chỉ số phân biệt ANOVA F-score cao nhất giữa 7 giống đậu."),
            ("eda_correlation_heatmap.png", "Ma trận tương quan Pearson – phát hiện đa cộng tuyến rất cao giữa nhóm kích thước (Area, ConvexArea, Perimeter, EquivDiameter, r > 0.98)."),
            ("eda_scatter_plots.png", "Scatter Plot các cặp đặc trưng bổ trợ (kích thước × hình dạng) cho thấy cụm BOMBAY, SEKER, HOROZ tách biệt rõ, trong khi SIRA–DERMASON và BARBUNYA–CALI chồng lấn một phần."),
            ("eda_pca_2d_3d.png", "PCA 2D và 3D trực quan hóa khả năng phân tách phi tuyến giữa 7 lớp."),
        ]
        for fname, caption in eda_figs:
            p = fig_dir / fname
            if p.exists():
                st.image(str(p), caption=caption, width="stretch")

    with tab3:
        raw_df = artifacts["raw_df"]
        col1, col2 = st.columns(2)
        fx = col1.selectbox("Trục X:", feature_names, index=0)
        fy = col2.selectbox("Trục Y:", feature_names, index=4)
        sample_plot = raw_df.sample(n=min(3500, len(raw_df)), random_state=42)
        fig_sc = px.scatter(
            sample_plot,
            x=fx,
            y=fy,
            color="Class",
            opacity=0.65,
            title=f"Scatter Plot tương tác: {fx} vs {fy}",
            height=540,
        )
        st.plotly_chart(fig_sc, width="stretch")

    with tab4:
        st.markdown("**Kiểm chứng toán học trực tiếp công thức các đặc trưng suy dẫn trên 13.611 mẫu UCI:**")
        fv = eda_int["formula_verification"]
        fv_df = pd.DataFrame(
            [{"Quan hệ kiểm chứng": k, "Sai số tuyệt đối lớn nhất": f"{v:.3e}"} for k, v in fv.items()]
        )
        st.dataframe(fv_df, width="stretch", hide_index=True)
        st.success("Tất cả 10 quan hệ hình học khớp tới độ chính xác số học dấu phẩy động (`~1e-16` đến `1e-13`), bao gồm phát hiện thực nghiệm `ShapeFactor2 = Area / MajorAxisLength^3`.")

# ---------------------------------------------------------------------------
# PAGE 3: ALGORITHM ANALYSIS
# ---------------------------------------------------------------------------
elif page == "🧠 Phân tích từng thuật toán":
    st.title("🧠 Phân tích chi tiết từng thuật toán")
    algo = st.selectbox("Chọn thuật toán để phân tích:", MODEL_NAMES)

    final_data = artifacts["final"]
    tm = final_data["tuned_test_results"][algo]
    bm = final_data["baseline_test_results"][algo]
    best_p = final_data["best_hyperparameters"][algo]
    cv_sum = final_data["cv_best_summary"][algo]
    cv_df = artifacts["cv_dfs"][algo]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{tm['accuracy']*100:.2f}%", f"{(tm['accuracy']-bm['accuracy'])*100:+.2f}% vs baseline")
    c2.metric("Test Macro-F1", f"{tm['macro_f1']*100:.2f}%", f"{(tm['macro_f1']-bm['macro_f1'])*100:+.2f}% vs baseline")
    c3.metric("5-Fold CV Macro-F1", f"{cv_sum['cv_macro_f1_mean']*100:.2f}%", f"± {cv_sum['cv_macro_f1_std']*100:.2f}%")
    c4.metric("Thời gian huấn luyện", f"{tm['train_time_sec']:.3f} s")
    c5.metric("Thời gian suy luận", f"{tm['inference_ms_per_sample']:.4f} ms/mẫu")

    st.subheader("Bộ tham số tốt nhất (chọn theo 5-Fold CV Macro-F1)")
    st.json(best_p)

    # Model-specific charts & diagnostics
    algo_fig_map = {
        "KNN": ["08_knn_k_effect.png"],
        "SVM": ["09_svm_hyperparams_effect.png"],
        "Decision Tree": ["10_decision_tree_depth_effect.png", "10b_decision_tree_structure.png", "14_feature_importance.png"],
        "Random Forest": ["11_random_forest_estimators_effect.png", "14_feature_importance.png"],
        "MLP": ["12_mlp_loss_curves.png", "13_mlp_accuracy_curves.png", "13b_mlp_hyperparams_ablation.png"],
    }
    for fname in algo_fig_map[algo]:
        p = fig_dir / fname
        if p.exists():
            st.image(str(p), width="stretch")

    if algo == "Decision Tree":
        st.subheader("Luật quyết định top-3 tầng của Cây Quyết Định tự cài đặt")
        st.code(final_data["extra_diagnostics"]["Decision Tree"]["tree_text_preview"], language="text")
    elif algo == "SVM":
        st.subheader("Chẩn đoán nội bộ SMO One-vs-Rest")
        st.json(final_data["extra_diagnostics"]["SVM"])
    elif algo == "Random Forest":
        st.subheader("Đánh giá Out-of-Bag (OOB)")
        st.metric("OOB Accuracy (trên tập Train)", f"{final_data['extra_diagnostics']['Random Forest']['oob_score']*100:.2f}%")
    elif algo == "MLP":
        d_mlp = final_data["extra_diagnostics"]["MLP"]
        st.subheader("Thông tin huấn luyện mạng nơ-ron PyTorch")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Thiết bị chạy", str(d_mlp["device"]).upper())
        mc2.metric("Số tham số học được", f"{d_mlp['n_parameters']:,}")
        mc3.metric("Best Epoch (Checkpoint)", str(d_mlp["best_epoch"]))
        mc4.metric("Best Validation Loss", f"{d_mlp['best_val_loss']:.4f}")

    st.subheader(f"Toàn bộ bảng kết quả thực nghiệm 5-Fold CV ({len(cv_df)} cấu hình)")
    st.dataframe(cv_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 4: COMPARISON & ALL CHARTS
# ---------------------------------------------------------------------------
elif page == "📈 So sánh hiệu suất & Biểu đồ":
    st.title("📈 So sánh hiệu suất 5 mô hình và Thư viện biểu đồ khoa học")

    st.subheader("1. Bảng tổng hợp hiệu suất trên tập Test độc lập (N = 2.709)")
    fmt_map = {
        "Accuracy": "{:.4f}",
        "Precision Macro": "{:.4f}",
        "Recall Macro": "{:.4f}",
        "Macro-F1": "{:.4f}",
        "Weighted-F1": "{:.4f}",
        "ROC-AUC (OvR)": "{:.4f}",
        "CV Macro-F1 Mean": "{:.4f}",
        "CV Macro-F1 Std": "{:.4f}",
        "Training Time (s)": "{:.3f}",
        "Inference Time (s)": "{:.4f}",
        "Inference (ms/mẫu)": "{:.4f}",
        "Model Size (MB)": "{:.3f}",
        "Memory (MB)": "{:.3f}",
    }
    st.dataframe(
        summary_df.style.format({k: v for k, v in fmt_map.items() if k in summary_df.columns}),
        width="stretch",
        hide_index=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("2. So sánh trước và sau tối ưu tham số")
        st.dataframe(artifacts["before_after_df"], width="stretch", hide_index=True)
    with col_r:
        if "sklearn_verif_df" in artifacts:
            st.subheader("3. Đối chiếu thuật toán tự code với Scikit-learn")
            st.dataframe(artifacts["sklearn_verif_df"], width="stretch", hide_index=True)

    st.subheader("4. Hiệu suất phân loại chi tiết theo từng giống đậu")
    pc_piv = artifacts["per_class_df"].pivot(index="Giống đậu", columns="Thuật toán", values="F1-Score")[MODEL_NAMES]
    st.dataframe((pc_piv * 100).style.format("{:.2f}%").background_gradient(cmap="YlGn", axis=None), width="stretch")

    st.subheader("5. Thư viện 16 nhóm biểu đồ chất lượng cao (300 DPI)")
    chart_catalog = [
        ("01_model_accuracy_comparison.png", "Biểu đồ 1: So sánh Accuracy giữa 5 mô hình (Trước & Sau tối ưu)"),
        ("02_model_metrics_comparison.png", "Biểu đồ 2: So sánh Precision, Recall, Macro-F1 và Weighted-F1"),
        ("03_confusion_matrices_raw.png", "Biểu đồ 3: Ma trận nhầm lẫn (Số lượng mẫu)"),
        ("04_confusion_matrices_normalized.png", "Biểu đồ 4: Ma trận nhầm lẫn chuẩn hóa (%)"),
        ("05_roc_curves_ovr.png", "Biểu đồ 5: Đường cong ROC đa lớp (One-vs-Rest)"),
        ("06_training_time_comparison.png", "Biểu đồ 6: So sánh thời gian huấn luyện"),
        ("07_inference_time_comparison.png", "Biểu đồ 7: So sánh thời gian dự đoán"),
        ("14_feature_importance.png", "Biểu đồ 14: Mức độ quan trọng của 16 đặc trưng (MDI)"),
        ("15_learning_curves.png", "Biểu đồ 15: Learning Curve của 5 mô hình"),
        ("16_per_class_f1_scores.png", "Biểu đồ 16: So sánh F1-score theo 7 giống đậu"),
    ]
    for fname, title in chart_catalog:
        p = fig_dir / fname
        if p.exists():
            with st.expander(title, expanded=(fname in ("01_model_accuracy_comparison.png", "04_confusion_matrices_normalized.png"))):
                st.image(str(p), width="stretch")

# ---------------------------------------------------------------------------
# PAGE 5: TABULAR PREDICTION (SINGLE SAMPLE + CSV + 5-MODEL COMPARISON)
# ---------------------------------------------------------------------------
elif page == "🔮 Dự đoán giống đậu (1 mẫu / CSV)":
    st.title("🔮 Dự đoán giống đậu từ 16 đặc trưng hình học")

    tab_single, tab_csv = st.tabs(["🔎 Dự đoán 1 hạt đậu & So sánh 5 mô hình", "📁 Dự đoán hàng loạt từ tệp CSV"])

    with tab_single:
        test_df = artifacts["test_raw_df"]
        col_btn1, col_btn2, col_sel = st.columns([1, 1.3, 1.5])

        if "sample_values" not in st.session_state:
            row0 = test_df.iloc[0]
            st.session_state["sample_values"] = {f: float(row0[f]) for f in feature_names}
            st.session_state["sample_true_label"] = str(row0["Class"])

        # Widget state is authoritative once a number_input has been rendered.
        # Seed its keys before rendering and update them together when loading a demo row.
        for fname in feature_names:
            widget_key = f"inp_{fname}"
            if widget_key not in st.session_state:
                st.session_state[widget_key] = float(st.session_state["sample_values"].get(fname, 0.0))

        selected_demo_class = col_btn2.selectbox("Hoặc nạp mẫu ngẫu nhiên từ giống (tập Test):", ["Ngẫu nhiên bất kỳ"] + class_names)
        if col_btn1.button("🎲 Nạp mẫu thực tế từ Test Set", width="stretch"):
            sub = test_df if selected_demo_class == "Ngẫu nhiên bất kỳ" else test_df[test_df["Class"] == selected_demo_class]
            picked = sub.sample(n=1).iloc[0]
            st.session_state["sample_values"] = {f: float(picked[f]) for f in feature_names}
            st.session_state["sample_true_label"] = str(picked["Class"])
            for fname in feature_names:
                st.session_state[f"inp_{fname}"] = float(picked[fname])

        chosen_model = col_sel.selectbox("Mô hình chính để dự đoán:", MODEL_NAMES, index=MODEL_NAMES.index(str(best_row["Thuật toán"])))

        if "sample_true_label" in st.session_state:
            st.caption(f"Nhãn thực tế của mẫu vừa nạp từ tập Test (để đối chiếu demo): **`{st.session_state['sample_true_label']}`**")

        st.markdown("#### Nhập / chỉnh sửa 16 đặc trưng hình dạng:")
        input_vals: Dict[str, float] = {}
        cols = st.columns(4)
        for i, fname in enumerate(feature_names):
            input_vals[fname] = cols[i % 4].number_input(
                f"{fname} ({FEATURE_METADATA[fname]['symbol']})",
                format="%.6f",
                key=f"inp_{fname}",
            )

        if st.button("🚀 Dự đoán giống đậu", type="primary"):
            x_vec = np.array([[input_vals[f] for f in feature_names]], dtype=np.float64)

            # Primary model prediction
            pred_idx, probas = predict_with_model(chosen_model, x_vec, preprocessor, models)
            pred_label = class_names[int(pred_idx[0])]
            conf = float(np.max(probas[0]))
            score_label = (
                "điểm softmax từ lề SVM, chưa hiệu chuẩn"
                if chosen_model == "SVM"
                else "xác suất ước lượng"
            )

            st.success(f"### Kết quả mô hình **{chosen_model}**: Giống đậu **`{pred_label}`** (Giá trị cao nhất: **{conf*100:.2f}%**) — {score_label}.")

            # Probability bar chart
            score_column = "Điểm softmax (%)" if chosen_model == "SVM" else "Xác suất ước lượng (%)"
            prob_df = pd.DataFrame({"Giống đậu": class_names, score_column: probas[0] * 100.0})
            fig_p = px.bar(
                prob_df,
                x="Giống đậu",
                y=score_column,
                color="Giống đậu",
                text=prob_df[score_column].map("{:.2f}%".format),
                title=f"Phân bố {score_column.lower()} của mô hình {chosen_model}",
                height=380,
            )
            fig_p.update_layout(showlegend=False, yaxis_range=[0, 108])
            st.plotly_chart(fig_p, width="stretch")

            # Compare all 5 models simultaneously on the same bean sample
            st.subheader("So sánh kết quả đồng thời của cả 5 mô hình trên cùng mẫu đậu")
            comp_rows = []
            for mname in MODEL_NAMES:
                p_i, pr_i = predict_with_model(mname, x_vec, preprocessor, models)
                row_d = {
                    "Mô hình": mname,
                    "Nhãn dự đoán": class_names[int(p_i[0])],
                    "Giá trị cao nhất (%)": float(np.max(pr_i[0]) * 100.0),
                }
                for ci, cname in enumerate(class_names):
                    row_d[cname] = float(pr_i[0, ci] * 100.0)
                comp_rows.append(row_d)
            comp_df = pd.DataFrame(comp_rows)
            st.dataframe(
                comp_df.style.format({c: "{:.2f}%" for c in ["Giá trị cao nhất (%)"] + class_names}),
                width="stretch",
                hide_index=True,
            )
            st.caption("Với SVM, các tỷ lệ là softmax của lề quyết định và chưa được hiệu chuẩn thành xác suất.")

    with tab_csv:
        st.markdown(
            "Tải lên tệp CSV chứa 16 cột đặc trưng đúng tên chuẩn UCI "
            "(`Area, Perimeter, MajorAxisLength, ..., ShapeFactor4`)."
        )
        # Provide downloadable sample CSV from test set
        sample_csv_bytes = artifacts["test_raw_df"][feature_names].head(25).to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Tải tệp CSV mẫu (25 hạt đậu từ Test Set)",
            data=sample_csv_bytes,
            file_name="sample_beans_25.csv",
            mime="text/csv",
        )
        csv_model = st.selectbox("Chọn mô hình dự đoán hàng loạt:", MODEL_NAMES, index=MODEL_NAMES.index(str(best_row["Thuật toán"])), key="csv_model")
        uploaded_csv = st.file_uploader("Tải lên tệp CSV:", type=["csv"])

        if uploaded_csv is not None:
            try:
                df_up = pd.read_csv(uploaded_csv)
            except Exception as exc:
                st.error(f"Không đọc được tệp CSV: {exc}")
                st.stop()
            missing = [c for c in feature_names if c not in df_up.columns]
            if missing:
                st.error(f"Tệp CSV thiếu các cột bắt buộc: {missing}")
            else:
                try:
                    X_batch = df_up[feature_names].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    st.error(f"Các cột đặc trưng phải chứa giá trị số hợp lệ: {exc}")
                    st.stop()
                if len(X_batch) == 0:
                    st.error("Tệp CSV không có dòng dữ liệu để dự đoán.")
                    st.stop()
                if np.isinf(X_batch).any():
                    st.error("Tệp CSV có giá trị vô cực; hãy sửa dữ liệu trước khi dự đoán.")
                    st.stop()
                p_idx, p_probs = predict_with_model(csv_model, X_batch, preprocessor, models)
                out_df = df_up.copy()
                out_df["Predicted_Class"] = [class_names[int(i)] for i in p_idx]
                out_df["Top_Score_Pct"] = np.max(p_probs, axis=1) * 100.0

                st.success(f"Đã dự đoán thành công **{len(out_df):,}** mẫu đậu bằng mô hình **{csv_model}**!")
                if csv_model == "SVM":
                    st.caption("Top_Score_Pct là điểm softmax từ lề SVM, chưa được hiệu chuẩn thành xác suất.")
                cnt_df = out_df["Predicted_Class"].value_counts().reset_index()
                cnt_df.columns = ["Giống đậu", "Số lượng"]
                c_left, c_right = st.columns([1, 1.4])
                with c_left:
                    st.dataframe(cnt_df, width="stretch", hide_index=True)
                with c_right:
                    st.plotly_chart(px.pie(cnt_df, names="Giống đậu", values="Số lượng", title="Tỷ lệ giống đậu dự đoán"), width="stretch")

                st.dataframe(out_df.head(50), width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Tải kết quả dự đoán (.csv)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{csv_model.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )

# ---------------------------------------------------------------------------
# PAGE 6: OPENCV IMAGE EXTENSION
# ---------------------------------------------------------------------------
elif page == "📷 Nhận diện từ ảnh (OpenCV)":
    st.title("📷 Chức năng mở rộng: Tách hạt & Phân loại từ ảnh bằng OpenCV")

    st.warning(
        "**Lưu ý khoa học bắt buộc về tính tương thích miền dữ liệu (Domain Compatibility):**\n"
        "- Mô hình được huấn luyện trên dữ liệu bảng UCI (chụp bằng buồng sáng cố định độ phân giải cao, diện tích hạt đậu nằm trong khoảng ~`20.420 – 254.616 px²`).\n"
        "- 8 đặc trưng phụ thuộc kích thước (`Area, Perimeter, MajorAxisLength, MinorAxisLength, ConvexArea, EquivDiameter, ShapeFactor1, ShapeFactor2`) thay đổi trực tiếp theo khoảng cách camera và độ phân giải ảnh.\n"
        "- Chức năng này là **mở rộng minh họa kỹ thuật Computer Vision + ML**, sử dụng hệ số hiệu chuẩn tỷ lệ pixel (`pixel_scale_factor`) khi cần và **không tuyên bố độ chính xác trên ảnh chụp thực tế tự do bằng kết quả trên tập Test UCI** do chưa có tập ảnh gán nhãn thực địa đánh giá riêng."
    )

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    img_model = col_cfg1.selectbox("Mô hình phân loại:", MODEL_NAMES, index=MODEL_NAMES.index(str(best_row["Thuật toán"])), key="img_model")
    bg_label_map = {
        "Tự động (Auto – hỗ trợ cả hạt rời & xếp dày)": "auto",
        "Nền tối / hạt sáng (chuẩn UCI & đậu trắng xếp dày)": "dark",
        "Nền sáng / hạt tối (đậu màu trên nền trắng)": "light",
    }
    bg_choice = col_cfg2.selectbox("Chế độ nền / màu hạt:", list(bg_label_map.keys()))
    bg_mode = bg_label_map[bg_choice]

    ws_label_map = {
        "Tự động (bật Watershed khi hạt chạm nhau)": None,
        "Bật Watershed (tách hạt đậu xếp dày/chạm nhau)": True,
        "Tắt Watershed (chỉ tách hạt rời trên nền phẳng)": False,
    }
    ws_choice = col_cfg3.selectbox("Tách hạt chạm nhau:", list(ws_label_map.keys()))
    separate_touching = ws_label_map[ws_choice]

    scale_mode = col_cfg4.selectbox(
        "Cách hiệu chuẩn tỷ lệ ảnh UCI:",
        [
            "Theo chiều dài thực tế hạt (mm)",
            "Nhập hệ số tỷ lệ pixel thủ công",
        ],
    )

    col_adv1, col_adv2, col_adv3, col_adv4 = st.columns(4)
    min_area = col_adv1.number_input("Diện tích contour tối thiểu (px²):", min_value=30, max_value=50000, value=180, step=50)
    peak_ratio = col_adv2.slider("Độ nhạy tách hạt Watershed (peak ratio):", min_value=0.20, max_value=0.75, value=0.38, step=0.02)
    if scale_mode.startswith("Theo chiều dài"):
        real_length_mm = col_adv3.slider(
            "Chiều dài thực tế trung bình 1 hạt (mm):",
            min_value=8.0,
            max_value=25.0,
            value=14.5,
            step=0.5,
            help="Buồng chụp UCI có mật độ ~25.5 px/mm. Tham khảo: DERMASON/SEKER ≈ 9–10 mm, SIRA ≈ 11–12 mm, BARBUNYA/HOROZ ≈ 14–15 mm, CALI ≈ 16 mm, BOMBAY ≈ 23 mm.",
        )
        scale_factor = 1.0
    else:
        real_length_mm = None
        scale_factor = col_adv3.number_input("Hệ số hiệu chuẩn tỷ lệ pixel:", min_value=0.1, max_value=25.0, value=1.0, step=0.5)

    compact_mode_choice = col_adv4.selectbox(
        "Kiểu hiển thị nhãn trên ảnh:",
        ["Tự động (gọn #ID khi > 12 hạt)", "Nhãn gọn (#ID + bảng màu)", "Nhãn đầy đủ (#ID Tên %)"],
    )
    compact_override = None if compact_mode_choice.startswith("Tự động") else compact_mode_choice.startswith("Nhãn gọn")

    source_mode = st.radio(
        "Nguồn ảnh đầu vào:",
        ["📤 Tải ảnh hạt đậu của bạn (JPG/PNG)", "🧪 Dùng ảnh kiểm chuẩn tổng hợp (từ kích thước trung bình 7 giống UCI)"],
        horizontal=True,
    )

    image_bgr = None
    active_scale = float(scale_factor)

    if source_mode.startswith("📤"):
        up_img = st.file_uploader("Chọn ảnh chứa các hạt đậu (hỗ trợ cả ảnh hạt rời lẫn chùm đậu chạm nhau bằng Watershed):", type=["jpg", "jpeg", "png"])
        if up_img is not None:
            file_bytes = np.asarray(bytearray(up_img.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image_bgr is None:
                st.error("Không giải mã được ảnh. Hãy tải lên tệp JPG hoặc PNG hợp lệ.")
    else:
        class_means_dict = artifacts["class_means_df"].to_dict(orient="index")
        image_bgr, rec_scale = generate_synthetic_demo_image(class_means_dict, scale_down=0.5)
        active_scale = rec_scale
        real_length_mm = None
        st.caption(
            f"Ảnh hình elip tổng hợp tạo từ trục lớn/trục nhỏ trung bình 7 giống đậu UCI (tỷ lệ thu nhỏ 0.5x → hệ số hiệu chuẩn tự động = `{rec_scale:.1f}x`). "
            "Ảnh dùng để minh họa và kiểm chứng quy trình phân đoạn OpenCV → trích xuất 16 đặc trưng → dự đoán."
        )

    if image_bgr is not None:
        # Pass 1: segment at scale=1.0 first if calibrating via physical mm length
        extractor = BeanImageFeatureExtractor(
            min_contour_area=int(min_area),
            background_mode=bg_mode,
            separate_touching=separate_touching,
            watershed_peak_ratio=float(peak_ratio),
            pixel_scale_factor=active_scale,
        )
        binary_mask, beans = extractor.extract_from_image(image_bgr)

        if beans and real_length_mm is not None:
            # UCI camera physical scale ≈ 25.5 px/mm across all 7 varieties (Koklu & Ozkan, 2020)
            median_raw_L = float(np.median([b.features["MajorAxisLength"] for b in beans]))
            if median_raw_L > 1.0:
                active_scale = float((real_length_mm * 25.5) / median_raw_L)
                extractor = BeanImageFeatureExtractor(
                    min_contour_area=int(min_area),
                    background_mode=bg_mode,
                    separate_touching=separate_touching,
                    watershed_peak_ratio=float(peak_ratio),
                    pixel_scale_factor=active_scale,
                )
                binary_mask, beans = extractor.extract_from_image(image_bgr)

        st.info(
            f"**Chế độ phân đoạn:** `{extractor.last_detected_mode_}` — Phát hiện **{len(beans)}** hạt đậu | "
            f"**Hệ số tỷ lệ áp dụng:** `{active_scale:.2f}x`"
            + (f" *(từ chiều dài thực tế {real_length_mm:.1f} mm × 25.5 px/mm)*" if real_length_mm is not None else "")
        )

        if not beans:
            st.error("Không phát hiện được hạt đậu nào thỏa điều kiện diện tích/độ đặc tối thiểu. Hãy giảm diện tích tối thiểu hoặc đổi chế độ nền.")
        else:
            median_raw_area = float(np.median([b.raw_area for b in beans]))
            median_scaled_area = float(np.median([b.features["Area"] for b in beans]))
            median_scaled_L = float(np.median([b.features["MajorAxisLength"] for b in beans]))

            X_extracted = np.vstack([b.feature_vector for b in beans])
            pred_ids, pred_probs = predict_with_model(img_model, X_extracted, preprocessor, models)
            pred_labels = [class_names[int(i)] for i in pred_ids]
            confs = [float(np.max(p)) for p in pred_probs]
            if img_model == "SVM":
                st.caption("Các phần trăm trên ảnh và bảng là điểm softmax từ lề SVM, chưa được hiệu chuẩn thành xác suất.")

            annotated_bgr = BeanImageFeatureExtractor.annotate_image(
                image_bgr, beans, pred_labels, confs, compact_labels=compact_override
            )

            if any(b.scale_warning for b in beans):
                st.warning(
                    f"⚠️ Diện tích trung vị sau hiệu chuẩn là **`{median_scaled_area:,.0f} px²`** (gốc: `{median_raw_area:,.0f} px²`, `L = {median_scaled_L:.1f} px`), "
                    f"có hạt nằm ngoài dải chuẩn buồng ảnh UCI `[20.000 – 260.000 px²]`. "
                    f"Lưu ý: nếu để tỷ lệ quá nhỏ (`Area < 35.000 px²`), mọi giống đậu đều sẽ bị mô hình UCI đẩy về lớp hạt nhỏ nhất (`DERMASON`)."
                )

            c_im1, c_im2 = st.columns(2)
            with c_im1:
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), caption=f"Ảnh kết quả phân loại ({len(beans)} hạt đậu phát hiện)", width="stretch")
            with c_im2:
                st.image(binary_mask, caption="Mặt nạ phân đoạn hạt đậu (Red-enhanced / Adaptive + Watershed)", width="stretch")

            # Scale-invariant 8-feature shape comparison (educational domain-shift transparency)
            inv_cols = ["AspectRation", "Eccentricity", "Extent", "Solidity", "roundness", "Compactness", "ShapeFactor3", "ShapeFactor4"]
            cm_df = artifacts["class_means_df"]
            std_df = artifacts["desc_df"].set_index("Feature")["Std"]
            med_inv = np.array([float(np.median([b.features[c] for b in beans])) for c in inv_cols])
            shape_dists = []
            for cname in class_names:
                c_vec = cm_df.loc[cname, inv_cols].to_numpy(dtype=np.float64)
                s_vec = std_df.loc[inv_cols].to_numpy(dtype=np.float64)
                z_dist = float(np.sqrt(np.mean(((med_inv - c_vec) / s_vec) ** 2)))
                shape_dists.append(
                    {
                        "Giống đậu (UCI)": cname,
                        "Area chuẩn UCI (px²)": f"{cm_df.loc[cname, 'Area']:,.0f}",
                        "MajorAxis chuẩn (px)": f"{cm_df.loc[cname, 'MajorAxisLength']:.1f}",
                        "Độ dài ước lượng (mm)": f"~{cm_df.loc[cname, 'MajorAxisLength']/25.5:.1f} mm",
                        "Khoảng cách hình dạng thuần (8 đặc trưng bất biến)": round(z_dist, 3),
                    }
                )
            with st.expander("🔬 Đối chiếu kích thước UCI & Phân tích 8 đặc trưng BẤT BIẾN TỶ LỆ (giải thích Domain Shift)", expanded=False):
                st.caption(
                    "Lưu ý khoa học: Bộ dữ liệu UCI **chỉ chứa 16 đặc trưng hình học đơn sắc, hoàn toàn không có thông tin màu sắc hay vân đốm vỏ hạt** "
                    "(như vân đốm đỏ đặc trưng của BARBUNYA). Do đó trên ảnh chụp tự do, hiệu chuẩn đúng kích thước mm thực tế và tách sạch đường viền là điều kiện tiên quyết."
                )
                st.dataframe(pd.DataFrame(shape_dists).sort_values("Khoảng cách hình dạng thuần (8 đặc trưng bất biến)"), width="stretch", hide_index=True)

            # Summary count per variety
            summary_counts = pd.Series(pred_labels).value_counts().reset_index()
            summary_counts.columns = ["Giống đậu", "Số lượng phát hiện"]
            st.subheader(f"Thống kê số lượng từng giống đậu (Tổng: {len(beans)} hạt)")
            st.dataframe(summary_counts, width="stretch", hide_index=True)

            # Detailed extracted 16-feature table
            rows_detail = []
            for b, lbl, cf in zip(beans, pred_labels, confs):
                r = {"Hạt #": b.bean_id, "Dự đoán": lbl, "Điểm cao nhất (%)": round(cf * 100.0, 2), "Cảnh báo tỷ lệ": "⚠️" if b.scale_warning else "OK"}
                for fn in feature_names:
                    r[fn] = round(b.features[fn], 4)
                rows_detail.append(r)
            st.subheader("Bảng 16 đặc trưng hình dạng trích xuất bằng OpenCV")
            st.dataframe(pd.DataFrame(rows_detail), width="stretch", hide_index=True)

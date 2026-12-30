"""Ung dung demo Streamlit (localhost) minh hoa ket qua notebook Dry_Bean_CoBan_Colab.ipynb.
Su dung dung 4 mo hinh Scikit-learn co ban (KNN, SVM, Random Forest, MLP) — khong thay doi notebook.

Chay bang lenh:
    streamlit run demo_app.py
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from bean_opencv import BeanImageFeatureExtractor, generate_synthetic_demo_image

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "Dry_Bean_Dataset.csv"
RES_JSON = BASE_DIR / "results_basic.json"
FIG_DIR = BASE_DIR / "figures"

SEED = 42
MODEL_NAMES = ["KNN", "SVM", "Random Forest", "MLP"]
NEEDS_SCALING = {"KNN": True, "SVM": True, "Random Forest": False, "MLP": True}

FEATURE_INFO: Dict[str, Tuple[str, str, str]] = {
    "Area": ("A", "pixel²", "Diện tích vùng hạt đậu, tách mạnh giống hạt lớn (BOMBAY) và hạt nhỏ (DERMASON)."),
    "Perimeter": ("P", "pixel", "Chu vi đường biên hạt đậu, phản ánh kích thước và độ kéo dài."),
    "MajorAxisLength": ("L", "pixel", "Độ dài trục lớn elip tương đương, tách giống thon dài (HOROZ, CALI)."),
    "MinorAxisLength": ("l", "pixel", "Độ dài trục nhỏ elip tương đương, phản ánh độ rộng thân hạt."),
    "AspectRation": ("K = L/l", "—", "Tỷ lệ trục lớn/nhỏ (bất biến tỷ lệ), tách hạt tròn (SEKER) và thon dài (HOROZ)."),
    "Eccentricity": ("Ec", "[0, 1)", "Độ lệch tâm elip, gần 1 là hạt dài, gần 0 là hạt tròn."),
    "ConvexArea": ("C", "pixel²", "Diện tích bao lồi nhỏ nhất chứa hạt đậu."),
    "EquivDiameter": ("Ed", "pixel", "Đường kính hình tròn có cùng diện tích với hạt."),
    "Extent": ("Ex", "(0, 1]", "Tỷ lệ diện tích hạt so với khung hình chữ nhật bao ngoài."),
    "Solidity": ("S = A/C", "(0, 1]", "Độ đặc, giúp phát hiện phần lõm rốn đậu đặc trưng."),
    "roundness": ("R", "(0, 1]", "Độ tròn 4πA/P², tách rất tốt giống tròn đều SEKER."),
    "Compactness": ("CO", "(0, 1]", "Độ gọn Ed/L, đo mức độ cân đối hình dạng hạt."),
    "ShapeFactor1": ("SF1", "pixel⁻¹", "Tỷ lệ L/A, tách tốt nhóm hạt nhỏ và hạt lớn."),
    "ShapeFactor2": ("SF2", "pixel⁻¹", "A/L³, hỗ trợ tách các giống có kích thước trung bình."),
    "ShapeFactor3": ("SF3", "—", "4A/(πL²), đo trực tiếp độ tròn không phụ thuộc kích thước."),
    "ShapeFactor4": ("SF4", "—", "4A/(πLl), đo mức độ gần với hình elip lý tưởng."),
}

# ---------------------------------------------------------------------------
# Cau hinh trang & giao dien (dong bo phong cach demo cu)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Demo Phân loại giống đậu – Scikit-learn",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #0f766e 100%);
        padding: 1.4rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
    }
    .main-header h1 { color: white; margin: 0 0 0.35rem 0; font-size: 1.8rem; }
    .main-header p { color: #e2e8f0; margin: 0; font-size: 0.98rem; }
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Tai du lieu & huan luyen dung 4 mo hinh tu notebook Dry_Bean_CoBan_Colab.ipynb
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang khởi tạo và huấn luyện 4 mô hình Scikit-learn (~3 giây)...")
def load_and_train_demo() -> Dict[str, Any]:
    if DATA_CSV.exists():
        df_raw = pd.read_csv(DATA_CSV)
    else:
        url = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
        data_zip = urllib.request.urlopen(url, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(data_zip)) as zf:
            excel_name = [name for name in zf.namelist() if name.endswith(".xlsx")][0]
            df_raw = pd.read_excel(zf.open(excel_name))
        df_raw.to_csv(DATA_CSV, index=False)
    feature_cols = [c for c in df_raw.columns if c != "Class"]

    # Giong het notebook: xoa 68 dong trung -> LabelEncoder -> train_test_split(80/20, stratify) -> StandardScaler
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)
    X = df_clean[feature_cols].values
    le = LabelEncoder()
    y = le.fit_transform(df_clean["Class"])
    class_names = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Dung tham so tot nhat tu notebook Dry_Bean_CoBan_Colab.ipynb
    models = {
        "KNN": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "SVM": SVC(kernel="rbf", C=10.0, probability=True, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=20, random_state=SEED, n_jobs=4),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            batch_size=32,
            max_iter=100,
            early_stopping=True,
            random_state=SEED,
        ),
    }

    summary_rows = []
    for name in MODEL_NAMES:
        clf = models[name]
        Xtr_in = X_train_scaled if NEEDS_SCALING[name] else X_train
        Xte_in = X_test_scaled if NEEDS_SCALING[name] else X_test

        t0 = time.time()
        clf.fit(Xtr_in, y_train)
        t_train = time.time() - t0

        t0 = time.time()
        y_pred = clf.predict(Xte_in)
        t_pred = time.time() - t0

        summary_rows.append(
            {
                "Mô hình": name,
                "Accuracy": float(accuracy_score(y_test, y_pred)),
                "Precision": float(precision_score(y_test, y_pred, average="macro")),
                "Recall": float(recall_score(y_test, y_pred, average="macro")),
                "Macro-F1": float(f1_score(y_test, y_pred, average="macro")),
                "Train (s)": round(t_train, 3),
                "Dự đoán (s)": round(t_pred, 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    test_raw_df = pd.DataFrame(X_test, columns=feature_cols)
    test_raw_df["Class"] = [class_names[i] for i in y_test]

    desc_df = df_raw[feature_cols].describe().T.reset_index().rename(columns={"index": "Feature"})
    class_means_df = df_raw.groupby("Class")[feature_cols].mean()

    basic_json = None
    if RES_JSON.exists():
        with open(RES_JSON, encoding="utf-8") as f:
            basic_json = json.load(f)

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "test_raw_df": test_raw_df,
        "desc_df": desc_df,
        "class_means_df": class_means_df,
        "feature_cols": feature_cols,
        "class_names": class_names,
        "scaler": scaler,
        "models": models,
        "summary_df": summary_df,
        "basic_json": basic_json,
    }


def predict_sample(
    model_name: str, X_raw: np.ndarray, scaler: StandardScaler, models: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    X_in = scaler.transform(X_raw) if NEEDS_SCALING[model_name] else X_raw
    clf = models[model_name]
    preds = clf.predict(X_in)
    probas = clf.predict_proba(X_in)
    return preds, probas


# ---------------------------------------------------------------------------
# Sidebar dieu huong
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🫘 Dry Bean Demo")
st.sidebar.caption("Minh họa trực quan 4 mô hình Scikit-learn (đồng bộ notebook cơ bản)")

page = st.sidebar.radio(
    "Chọn màn hình trình diễn:",
    [
        "🏠 Tổng quan dự án",
        "📊 Khám phá dữ liệu (EDA)",
        "📈 So sánh 4 mô hình & Biểu đồ",
        "🔮 Dự đoán giống đậu (1 mẫu / CSV)",
        "📷 Nhận diện từ ảnh (OpenCV)",
    ],
)

bundle = load_and_train_demo()
feature_names: List[str] = bundle["feature_cols"]
class_names: List[str] = bundle["class_names"]
scaler: StandardScaler = bundle["scaler"]
models: Dict[str, Any] = bundle["models"]
summary_df: pd.DataFrame = bundle["summary_df"]
basic_json: Dict[str, Any] | None = bundle["basic_json"]

best_row = summary_df.loc[summary_df["Macro-F1"].idxmax()]
st.sidebar.divider()
st.sidebar.success(
    f"**Mô hình tốt nhất (Test):**\n\n"
    f"🏆 **{best_row['Mô hình']}**\n\n"
    f"- Accuracy: **{best_row['Accuracy']*100:.2f}%**\n"
    f"- Macro-F1: **{best_row['Macro-F1']*100:.2f}%**"
)
st.sidebar.caption("Notebook nguồn: `Dry_Bean_CoBan_Colab.ipynb` (không chỉnh sửa)")


# ---------------------------------------------------------------------------
# TRANG 1: TONG QUAN DU AN
# ---------------------------------------------------------------------------
if page == "🏠 Tổng quan dự án":
    st.markdown(
        """
        <div class="main-header">
            <h1>🫘 PHÂN LOẠI 7 GIỐNG ĐẬU KHÔ BẰNG ĐẶC TRƯNG HÌNH ẢNH</h1>
            <p>Giao diện trình diễn (localhost) cho 4 mô hình chuẩn Scikit-learn: KNN, SVM, Random Forest & MLP</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_raw = bundle["df_raw"]
    df_clean = bundle["df_clean"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Mẫu UCI gốc", f"{len(df_raw):,}")
    c2.metric("Sau xóa trùng lặp", f"{len(df_clean):,}", f"-{len(df_raw) - len(df_clean)} mẫu")
    c3.metric("Đặc trưng hình học", "16")
    c4.metric("Số giống đậu", "7")
    c5.metric("Macro-F1 cao nhất", f"{best_row['Macro-F1']*100:.2f}%", str(best_row["Mô hình"]))

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.subheader("1. Giới thiệu nhanh quy trình")
        st.markdown(
            """
            - **Bộ dữ liệu:** Dry Bean Dataset – UCI (`13.611` mẫu gốc, `16` đặc trưng hình dạng, `7` giống đậu: `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`).
            - **Tiền xử lý:** Xóa `68` dòng trùng lặp còn `13.543` mẫu → chia **80% Train (`10.834`) / 20% Test (`2.709`)** giữ nguyên tỷ lệ lớp (`stratify=y`) → chuẩn hóa `StandardScaler` (chỉ `fit` trên Train).
            - **4 mô hình sử dụng từ `scikit-learn`:**
              1. **KNN:** `KNeighborsClassifier(n_neighbors=15, weights='distance')`
              2. **SVM:** `SVC(kernel='rbf', C=10)`
              3. **Random Forest:** `RandomForestClassifier(n_estimators=100, max_depth=20)`
              4. **MLP:** `MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam')`
            """
        )
    with col_b:
        st.subheader("2. Kết quả trên tập Test (N = 2.709)")
        disp = summary_df.copy()
        for col in ["Accuracy", "Precision", "Recall", "Macro-F1"]:
            disp[col] = (disp[col] * 100).map("{:.2f}%".format)
        st.dataframe(disp, width="stretch", hide_index=True)

    st.subheader("3. Ý nghĩa 16 đặc trưng hình dạng của hạt đậu")
    rows_meta = []
    for idx, fname in enumerate(feature_names, start=1):
        sym, unit, role = FEATURE_INFO[fname]
        rows_meta.append({"STT": idx, "Đặc trưng": fname, "Ký hiệu": sym, "Đơn vị": unit, "Vai trò phân loại": role})
    st.dataframe(pd.DataFrame(rows_meta), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# TRANG 2: KHAM PHA DU LIEU (EDA)
# ---------------------------------------------------------------------------
elif page == "📊 Khám phá dữ liệu (EDA)":
    st.title("📊 Khám phá dữ liệu (EDA)")
    df_raw = bundle["df_raw"]
    counts = df_raw["Class"].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Giá trị bị thiếu (Missing)", str(int(df_raw.isnull().sum().sum())))
    c2.metric("Dòng trùng lặp hoàn toàn", str(int(df_raw.duplicated().sum())))
    c3.metric("Lớp nhiều nhất", f"{counts.idxmax()} ({counts.max():,})")
    c4.metric("Tỷ lệ lệch Max / Min", f"{counts.max()/counts.min():.2f}x")

    tab1, tab2, tab3 = st.tabs(["Biểu đồ EDA tổng hợp", "Khám phá tương tác (Plotly)", "Thống kê mô tả"])

    with tab1:
        p1 = FIG_DIR / "fig1_eda.png"
        if p1.exists():
            st.image(str(p1), caption="Phân bố 7 giống đậu, Ma trận tương quan 16 đặc trưng và Giảm chiều PCA 2D (81,9% phương sai).", width="stretch")

    with tab2:
        col1, col2 = st.columns(2)
        fx = col1.selectbox("Chọn trục X:", feature_names, index=0)
        fy = col2.selectbox("Chọn trục Y:", feature_names, index=4)
        sample_df = df_raw.sample(n=min(3000, len(df_raw)), random_state=SEED)
        fig_sc = px.scatter(
            sample_df, x=fx, y=fy, color="Class", opacity=0.65,
            title=f"Biểu đồ phân tán tương tác: {fx} vs {fy}", height=520,
        )
        st.plotly_chart(fig_sc, width="stretch")

    with tab3:
        st.markdown("**Thống kê mô tả 16 đặc trưng:**")
        st.dataframe(bundle["desc_df"], width="stretch", hide_index=True)
        st.markdown("**Giá trị trung bình các đặc trưng theo 7 giống đậu:**")
        st.dataframe(bundle["class_means_df"].style.format("{:.4f}"), width="stretch")


# ---------------------------------------------------------------------------
# TRANG 3: SO SANH 4 MO HINH & BIEU DO
# ---------------------------------------------------------------------------
elif page == "📈 So sánh 4 mô hình & Biểu đồ":
    st.title("📈 So sánh hiệu suất 4 mô hình & Biểu đồ từ Notebook")

    disp = summary_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "Macro-F1"]:
        disp[col] = (disp[col] * 100).map("{:.2f}%".format)
    st.subheader("1. Bảng tổng hợp hiệu suất trên tập Test (N = 2.709)")
    st.dataframe(disp, width="stretch", hide_index=True)

    if basic_json is not None:
        st.subheader("2. F1-Score chi tiết theo từng giống đậu (7 lớp)")
        pc_data = {m: [basic_json["models"][m]["per_class_f1"][c] * 100 for c in class_names] for m in MODEL_NAMES}
        pc_df = pd.DataFrame(pc_data, index=class_names)
        st.dataframe(pc_df.style.format("{:.2f}%").background_gradient(cmap="YlGn", axis=None), width="stretch")

    st.subheader("3. Các biểu đồ thực nghiệm (300 DPI)")
    charts = [
        ("fig2_tuning.png", "Biểu đồ thử nghiệm tham số chính bằng 5-Fold Cross Validation (4 mô hình)"),
        ("fig3_comparison.png", "So sánh Accuracy/Macro-F1, Thời gian huấn luyện, Feature Importance (RF) & Đường cong Loss (MLP)"),
        ("fig4_confusion.png", "Ma trận nhầm lẫn (Confusion Matrix) của 4 mô hình trên tập Test"),
        ("fig5_per_class_f1.png", "So sánh F1-Score theo 7 giống đậu"),
    ]
    for fname, title in charts:
        p = FIG_DIR / fname
        if p.exists():
            with st.expander(title, expanded=(fname in ("fig3_comparison.png", "fig4_confusion.png"))):
                st.image(str(p), width="stretch")


# ---------------------------------------------------------------------------
# TRANG 4: DU DOAN 1 MAU / CSV
# ---------------------------------------------------------------------------
elif page == "🔮 Dự đoán giống đậu (1 mẫu / CSV)":
    st.title("🔮 Dự đoán giống đậu từ 16 đặc trưng hình học")

    tab_single, tab_csv = st.tabs(["🔎 Dự đoán 1 hạt đậu & So sánh 4 mô hình", "📁 Dự đoán hàng loạt từ file CSV"])

    with tab_single:
        test_df = bundle["test_raw_df"]
        col_btn1, col_btn2, col_sel = st.columns([1.0, 1.3, 1.4])

        if "sample_values" not in st.session_state:
            row0 = test_df.iloc[0]
            st.session_state["sample_values"] = {f: float(row0[f]) for f in feature_names}
            st.session_state["sample_true_label"] = str(row0["Class"])

        for fname in feature_names:
            wkey = f"inp_{fname}"
            if wkey not in st.session_state:
                st.session_state[wkey] = float(st.session_state["sample_values"][fname])

        demo_cls = col_btn2.selectbox("Nạp mẫu thực tế từ giống (Test Set):", ["Ngẫu nhiên bất kỳ"] + class_names)
        if col_btn1.button("🎲 Nạp mẫu ngẫu nhiên", width="stretch"):
            sub = test_df if demo_cls == "Ngẫu nhiên bất kỳ" else test_df[test_df["Class"] == demo_cls]
            picked = sub.sample(n=1).iloc[0]
            st.session_state["sample_values"] = {f: float(picked[f]) for f in feature_names}
            st.session_state["sample_true_label"] = str(picked["Class"])
            for fname in feature_names:
                st.session_state[f"inp_{fname}"] = float(picked[fname])

        chosen_model = col_sel.selectbox("Mô hình chính để dự đoán:", MODEL_NAMES, index=MODEL_NAMES.index(str(best_row["Mô hình"])))
        st.caption(f"Nhãn thực tế của mẫu đang chọn từ tập Test (để đối chiếu khi thuyết trình): **`{st.session_state['sample_true_label']}`**")

        st.markdown("#### 16 đặc trưng đầu vào:")
        input_vals: Dict[str, float] = {}
        cols = st.columns(4)
        for i, fname in enumerate(feature_names):
            input_vals[fname] = cols[i % 4].number_input(
                f"{fname} ({FEATURE_INFO[fname][0]})",
                format="%.6f",
                key=f"inp_{fname}",
            )

        if st.button("🚀 Dự đoán giống đậu", type="primary"):
            x_vec = np.array([[input_vals[f] for f in feature_names]], dtype=np.float64)
            pred_idx, probas = predict_sample(chosen_model, x_vec, scaler, models)
            pred_label = class_names[int(pred_idx[0])]
            conf = float(np.max(probas[0]))

            st.success(f"### Mô hình **{chosen_model}** dự đoán: **`{pred_label}`** (Độ tin cậy: **{conf*100:.2f}%**)")

            prob_df = pd.DataFrame({"Giống đậu": class_names, "Xác suất (%)": probas[0] * 100.0})
            fig_p = px.bar(
                prob_df, x="Giống đậu", y="Xác suất (%)", color="Giống đậu",
                text=prob_df["Xác suất (%)"].map("{:.2f}%".format),
                title=f"Phân bố xác suất dự đoán ({chosen_model})", height=360,
            )
            fig_p.update_layout(showlegend=False, yaxis_range=[0, 108])
            st.plotly_chart(fig_p, width="stretch")

            st.subheader("So sánh dự đoán đồng thời của cả 4 mô hình")
            comp_rows = []
            for mname in MODEL_NAMES:
                p_i, pr_i = predict_sample(mname, x_vec, scaler, models)
                row_d: Dict[str, Any] = {
                    "Mô hình": mname,
                    "Dự đoán": class_names[int(p_i[0])],
                    "Độ tin cậy (%)": float(np.max(pr_i[0]) * 100.0),
                }
                for ci, cname in enumerate(class_names):
                    row_d[cname] = float(pr_i[0, ci] * 100.0)
                comp_rows.append(row_d)
            comp_df = pd.DataFrame(comp_rows)
            st.dataframe(
                comp_df.style.format({c: "{:.2f}%" for c in ["Độ tin cậy (%)"] + class_names}),
                width="stretch", hide_index=True,
            )

    with tab_csv:
        st.markdown("Tải lên tệp CSV có 16 cột đặc trưng chuẩn UCI (`Area, Perimeter, ..., ShapeFactor4`).")
        sample_csv = bundle["test_raw_df"][feature_names].head(25).to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Tải tệp CSV mẫu (25 hạt đậu)", data=sample_csv, file_name="sample_beans_25.csv", mime="text/csv")

        csv_model = st.selectbox("Chọn mô hình:", MODEL_NAMES, index=MODEL_NAMES.index(str(best_row["Mô hình"])), key="csv_m")
        up_csv = st.file_uploader("Chọn file CSV:", type=["csv"])
        if up_csv is not None:
            df_up = pd.read_csv(up_csv)
            missing = [c for c in feature_names if c not in df_up.columns]
            if missing:
                st.error(f"Thiếu các cột bắt buộc: {missing}")
            else:
                X_batch = df_up[feature_names].to_numpy(dtype=np.float64)
                p_idx, p_probs = predict_sample(csv_model, X_batch, scaler, models)
                out_df = df_up.copy()
                out_df["Predicted_Class"] = [class_names[int(i)] for i in p_idx]
                out_df["Confidence_Pct"] = np.max(p_probs, axis=1) * 100.0
                st.success(f"Đã dự đoán xong **{len(out_df):,}** mẫu bằng **{csv_model}**!")

                cnt_df = out_df["Predicted_Class"].value_counts().reset_index()
                cnt_df.columns = ["Giống đậu", "Số lượng"]
                c_l, c_r = st.columns([1, 1.4])
                with c_l:
                    st.dataframe(cnt_df, width="stretch", hide_index=True)
                with c_r:
                    st.plotly_chart(px.pie(cnt_df, names="Giống đậu", values="Số lượng", title="Tỷ lệ các giống đậu dự đoán"), width="stretch")

                st.dataframe(out_df.head(50), width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Tải kết quả dự đoán (.csv)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{csv_model.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )


# ---------------------------------------------------------------------------
# TRANG 5: NHAN DIEN TU ANH (OPENCV - GIONG DEMO CU)
# ---------------------------------------------------------------------------
elif page == "📷 Nhận diện từ ảnh (OpenCV)":
    st.title("📷 Minh họa: Tách hạt & Phân loại từ ảnh bằng OpenCV")

    st.info(
        "**Lưu ý khi trình diễn:** Mô hình học từ 16 đặc trưng hình học của bộ dữ liệu UCI (ảnh chụp trong buồng sáng cố định, diện tích hạt `20.000 – 260.000 px²`). "
        "Khi thử ảnh chụp tự do, bạn có thể chỉnh chiều dài thực tế của hạt (mm) hoặc thử **ảnh kiểm chuẩn tổng hợp 7 giống đậu** để minh họa trọn luồng OpenCV → 16 đặc trưng → Scikit-learn."
    )

    col1, col2, col3, col4 = st.columns(4)
    img_model = col1.selectbox("Mô hình dự đoán:", MODEL_NAMES, index=MODEL_NAMES.index(str(best_row["Mô hình"])), key="img_m")
    bg_map = {
        "Tự động (Auto)": "auto",
        "Nền tối / hạt sáng": "dark",
        "Nền sáng / hạt tối": "light",
    }
    bg_mode = bg_map[col2.selectbox("Chế độ nền:", list(bg_map.keys()))]
    ws_map = {
        "Tự động (Watershed khi chạm nhau)": None,
        "Bật Watershed (hạt xếp dày)": True,
        "Tắt Watershed (hạt rời)": False,
    }
    sep_touching = ws_map[col3.selectbox("Tách hạt chạm nhau:", list(ws_map.keys()))]
    real_mm = col4.slider("Chiều dài trung bình 1 hạt (mm):", 8.0, 25.0, 14.5, 0.5)

    source_mode = st.radio(
        "Nguồn ảnh đầu vào:",
        ["🧪 Dùng ảnh kiểm chuẩn tổng hợp (7 giống đậu UCI)", "📤 Tải ảnh hạt đậu của bạn (JPG/PNG)"],
        horizontal=True,
    )

    image_bgr = None
    active_scale = 1.0
    use_mm_cal = False

    if source_mode.startswith("🧪"):
        means_dict = bundle["class_means_df"].to_dict(orient="index")
        image_bgr, active_scale = generate_synthetic_demo_image(means_dict, scale_down=0.5)
        st.caption("Ảnh tổng hợp 7 hạt đậu từ kích thước trung bình chuẩn UCI (tỷ lệ thu nhỏ 0.5x → tự hiệu chuẩn 2.0x).")
    else:
        up_img = st.file_uploader("Chọn ảnh hạt đậu (JPG/PNG):", type=["jpg", "jpeg", "png"])
        if up_img is not None:
            file_bytes = np.asarray(bytearray(up_img.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            use_mm_cal = True

    if image_bgr is not None:
        extractor = BeanImageFeatureExtractor(
            min_contour_area=180,
            background_mode=bg_mode,
            separate_touching=sep_touching,
            pixel_scale_factor=active_scale,
        )
        binary_mask, beans = extractor.extract_from_image(image_bgr)

        if beans and use_mm_cal:
            med_L = float(np.median([b.features["MajorAxisLength"] for b in beans]))
            if med_L > 1.0:
                active_scale = float((real_mm * 25.5) / med_L)
                extractor = BeanImageFeatureExtractor(
                    min_contour_area=180,
                    background_mode=bg_mode,
                    separate_touching=sep_touching,
                    pixel_scale_factor=active_scale,
                )
                binary_mask, beans = extractor.extract_from_image(image_bgr)

        st.success(f"Chế độ tách ảnh: `{extractor.last_detected_mode_}` — Phát hiện **{len(beans)}** hạt đậu | Hệ số tỷ lệ: `{active_scale:.2f}x`")

        if beans:
            X_ext = np.vstack([b.feature_vector for b in beans])
            p_ids, p_probs = predict_sample(img_model, X_ext, scaler, models)
            p_labels = [class_names[int(i)] for i in p_ids]
            confs = [float(np.max(p)) for p in p_probs]

            annotated = BeanImageFeatureExtractor.annotate_image(image_bgr, beans, p_labels, confs)

            im1, im2 = st.columns(2)
            with im1:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Ảnh kết quả dự đoán ({img_model})", width="stretch")
            with im2:
                st.image(binary_mask, caption="Mặt nạ tách hạt (OpenCV)", width="stretch")

            cnt_s = pd.Series(p_labels).value_counts().reset_index()
            cnt_s.columns = ["Giống đậu", "Số lượng"]
            st.subheader(f"Thống kê số lượng (Tổng: {len(beans)} hạt)")
            st.dataframe(cnt_s, width="stretch", hide_index=True)

            rows_detail = []
            for b, lbl, cf in zip(beans, p_labels, confs):
                r = {"Hạt #": b.bean_id, "Dự đoán": lbl, "Độ tin cậy (%)": round(cf * 100.0, 2)}
                for fn in feature_names:
                    r[fn] = round(b.features[fn], 4)
                rows_detail.append(r)
            with st.expander("Xem bảng 16 đặc trưng trích xuất từ ảnh", expanded=False):
                st.dataframe(pd.DataFrame(rows_detail), width="stretch", hide_index=True)
        else:
            st.warning("Không phát hiện được hạt đậu nào trong ảnh. Hãy thử đổi chế độ nền hoặc chọn ảnh rõ nét hơn.")

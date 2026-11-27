"""Dataset loader, schema verifier, and domain feature metadata for Dry Bean Dataset (UCI 602)."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

# Detailed scientific explanation of all 16 features (Koklu & Ozkan, 2020)
FEATURE_METADATA: Dict[str, Dict[str, str]] = {
    "Area": {
        "symbol": "A",
        "unit": "pixel^2",
        "formula": "Số lượng điểm ảnh (pixel) bên trong đường biên hạt đậu",
        "meaning": "Diện tích vùng ảnh hạt đậu, phản ánh trực tiếp kích thước tổng thể của hạt.",
        "role": "Đặc trưng cực mạnh để tách các giống hạt rất lớn (như BOMBAY) khỏi giống nhỏ (DERMASON).",
    },
    "Perimeter": {
        "symbol": "P",
        "unit": "pixel",
        "formula": "Tổng độ dài đường biên (contour) bao quanh hạt đậu",
        "meaning": "Chu vi hình học của hạt đậu trong ảnh nhị phân sau phân đoạn.",
        "role": "Phản ánh đồng thời kích thước và độ dài đường viền, giúp tách các giống dài hoặc lớn.",
    },
    "MajorAxisLength": {
        "symbol": "L",
        "unit": "pixel",
        "formula": "Độ dài trục lớn của hình elip có cùng moment bậc hai với vùng hạt đậu",
        "meaning": "Chiều dài lớn nhất dọc theo thân hạt đậu.",
        "role": "Phân biệt rõ các giống đậu thon dài (HOROZ, CALI) với giống tròn ngắn (SEKER).",
    },
    "MinorAxisLength": {
        "symbol": "l",
        "unit": "pixel",
        "formula": "Độ dài trục nhỏ vuông góc với trục lớn của hình elip tương đương",
        "meaning": "Bề rộng lớn nhất của hạt đậu theo phương vuông góc trục chính.",
        "role": "Kết hợp với trục lớn để đánh giá độ mập/thon của từng giống đậu.",
    },
    "AspectRation": {
        "symbol": "K",
        "unit": "không thứ nguyên",
        "formula": "K = L / l",
        "meaning": "Tỷ số khung hình giữa trục lớn và trục nhỏ (giữ nguyên tên cột gốc 'AspectRation' của UCI).",
        "role": "Bất biến với tỷ lệ ảnh, đặc biệt mạnh khi phân biệt hạt tròn (SEKER, K≈1.2) với hạt dài (HOROZ, K≈2.0).",
    },
    "Eccentricity": {
        "symbol": "Ec",
        "unit": "không thứ nguyên [0, 1)",
        "formula": "Ec = sqrt(1 - (l / L)^2)",
        "meaning": "Độ lệch tâm của elip tương đương (0 là hình tròn hoàn hảo, tiến tới 1 là rất dẹt/dài).",
        "role": "Bất biến kích thước, giúp nhận diện hình thái thon dài của HOROZ và CALI.",
    },
    "ConvexArea": {
        "symbol": "C",
        "unit": "pixel^2",
        "formula": "Diện tích đa giác lồi nhỏ nhất (convex hull) bao trọn vùng hạt đậu",
        "meaning": "Phản ánh kích thước bao lồi của hạt đậu, tương quan rất mạnh với Area.",
        "role": "Cung cấp cơ sở để tính độ đặc (Solidity) nhằm phát hiện vùng lõm (rốn đậu).",
    },
    "EquivDiameter": {
        "symbol": "Ed",
        "unit": "pixel",
        "formula": "Ed = sqrt(4 * A / pi)",
        "meaning": "Đường kính của hình tròn có cùng diện tích với hạt đậu.",
        "role": "Biểu diễn kích thước tuyến tính theo quy mô bán kính tương đương, ít lệch hơn Area.",
    },
    "Extent": {
        "symbol": "Ex",
        "unit": "không thứ nguyên (0, 1]",
        "formula": "Ex = A / Area(BoundingBox)",
        "meaning": "Tỷ số giữa diện tích hạt đậu và diện tích hình chữ nhật bao ngoài (bounding box).",
        "role": "Phản ánh mức độ lấp đầy khung chữ nhật, nhạy với hình dạng thuôn và góc nghiêng hạt.",
    },
    "Solidity": {
        "symbol": "S",
        "unit": "không thứ nguyên (0, 1]",
        "formula": "S = A / C",
        "meaning": "Độ đặc (convexity), tỷ số giữa diện tích thực tế và diện tích bao lồi.",
        "role": "Phát hiện độ lõm/cong đặc trưng hình hạt thận ở một số giống như CALI và HOROZ.",
    },
    "roundness": {
        "symbol": "R",
        "unit": "không thứ nguyên (0, 1]",
        "formula": "R = (4 * pi * A) / P^2",
        "meaning": "Độ tròn của hạt đậu dựa trên diện tích và bình phương chu vi (tối đa = 1 với hình tròn).",
        "role": "Đặc trưng then chốt tách giống tròn mịn (SEKER) khỏi các giống thon hoặc biên gồ ghề.",
    },
    "Compactness": {
        "symbol": "CO",
        "unit": "không thứ nguyên (0, 1]",
        "formula": "CO = Ed / L",
        "meaning": "Độ gọn/độ tròn theo tỷ số đường kính tương đương và trục lớn.",
        "role": "Bất biến tỷ lệ ảnh, phân biệt rõ mức độ cân đối hình học giữa các giống.",
    },
    "ShapeFactor1": {
        "symbol": "SF1",
        "unit": "pixel^-1",
        "formula": "SF1 = L / A",
        "meaning": "Hệ số hình dạng 1: tỷ số trục lớn trên diện tích, tỷ lệ nghịch với kích thước.",
        "role": "Khả năng phân biệt rất cao giữa giống kích thước nhỏ (DERMASON) và giống lớn (BOMBAY).",
    },
    "ShapeFactor2": {
        "symbol": "SF2",
        "unit": "pixel^-1",
        "formula": "SF2 = A / L^3 (đã kiểm chứng thực nghiệm trực tiếp trên dữ liệu UCI với sai số ~1e-16)",
        "meaning": "Hệ số hình dạng 2: tỷ số giữa diện tích hạt đậu và lập phương trục lớn.",
        "role": "Kết hợp thông tin diện tích và chiều dài theo bậc ba, giúp tách tốt nhóm trung bình (SIRA, BARBUNYA, CALI).",
    },
    "ShapeFactor3": {
        "symbol": "SF3",
        "unit": "không thứ nguyên",
        "formula": "SF3 = (4 * A) / (pi * L^2) = CO^2",
        "meaning": "Hệ số hình dạng 3: tỷ số diện tích hạt trên diện tích hình tròn đường kính L.",
        "role": "Đo trực tiếp độ tròn không phụ thuộc kích thước, tương quan mạnh với Compactness và AspectRation.",
    },
    "ShapeFactor4": {
        "symbol": "SF4",
        "unit": "không thứ nguyên",
        "formula": "SF4 = (4 * A) / (pi * L * l)",
        "meaning": "Hệ số hình dạng 4: tỷ số diện tích hạt đậu trên diện tích hình elip có trục (L, l).",
        "role": "Đánh giá mức độ gần với hình elip lý tưởng của từng giống đậu.",
    },
}


def load_raw_dataset(config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Load official UCI Dry Bean Dataset from Excel (and cache a UTF-8 CSV copy)."""
    cfg = config or load_config()
    xlsx_path = resolve_path(cfg["paths"]["raw_data_xlsx"])
    csv_path = resolve_path(cfg["paths"]["raw_data_csv"])

    if csv_path.exists():
        logger.info("Loading cached raw CSV dataset from %s", csv_path)
        df = pd.read_csv(csv_path)
    elif xlsx_path.exists():
        logger.info("Reading official UCI Excel dataset from %s", xlsx_path)
        df = pd.read_excel(xlsx_path, engine="openpyxl")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        logger.info("Saved clean raw CSV cache to %s", csv_path)
    else:
        raise FileNotFoundError(
            f"Raw dataset not found at {xlsx_path} or {csv_path}. "
            "Please download UCI Dry Bean Dataset (ID 602) into data/raw/."
        )

    expected_cols: List[str] = list(cfg["data"]["expected_features"]) + [
        cfg["data"]["target_column"]
    ]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset schema mismatch! Missing columns: {missing_cols}")

    return df[expected_cols].copy()


def inspect_data_integrity(
    df: pd.DataFrame, feature_cols: List[str], target_col: str = "Class"
) -> Dict[str, Any]:
    """Audit raw data quality: shape, dtypes, missing values, duplicates, label conflicts, outliers, formula verification."""
    n_rows, n_cols = df.shape
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = int(sum(missing_per_col.values()))

    exact_duplicates = int(df.duplicated(keep="first").sum())
    feature_duplicates_mask = df.duplicated(subset=feature_cols, keep=False)
    # Check if any identical feature vectors have conflicting class labels
    conflicting_groups = 0
    conflicting_rows = 0
    if feature_duplicates_mask.any():
        dup_df = df.loc[feature_duplicates_mask]
        grouped = dup_df.groupby(feature_cols)[target_col].nunique()
        conflicting_groups = int((grouped > 1).sum())
        if conflicting_groups > 0:
            conflict_keys = grouped[grouped > 1].index
            conflicting_rows = int(
                dup_df.set_index(feature_cols).index.isin(conflict_keys).sum()
            )

    # Outlier audit via Tukey IQR rule (1.5 * IQR)
    outlier_summary: Dict[str, Dict[str, Any]] = {}
    any_outlier_mask = np.zeros(n_rows, dtype=bool)
    for col in feature_cols:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        any_outlier_mask |= mask.to_numpy()
        outlier_summary[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_fence": lower,
            "upper_fence": upper,
            "n_outliers": int(mask.sum()),
            "pct_outliers": float(100.0 * mask.mean()),
        }

    # Numerically verify geometric formula relationships directly on UCI data
    A = df["Area"].to_numpy(dtype=np.float64)
    P = df["Perimeter"].to_numpy(dtype=np.float64)
    L = df["MajorAxisLength"].to_numpy(dtype=np.float64)
    l = df["MinorAxisLength"].to_numpy(dtype=np.float64)
    C = df["ConvexArea"].to_numpy(dtype=np.float64)
    Ed = df["EquivDiameter"].to_numpy(dtype=np.float64)

    formula_verification = {
        "AspectRation_vs_L_div_l_max_abs_err": float(np.max(np.abs(df["AspectRation"] - (L / l)))),
        "Eccentricity_vs_sqrt_1_minus_l_div_L_sq_max_abs_err": float(
            np.max(np.abs(df["Eccentricity"] - np.sqrt(np.maximum(0.0, 1.0 - (l / L) ** 2))))
        ),
        "EquivDiameter_vs_sqrt_4A_div_pi_max_abs_err": float(
            np.max(np.abs(Ed - np.sqrt(4.0 * A / np.pi)))
        ),
        "Solidity_vs_A_div_C_max_abs_err": float(np.max(np.abs(df["Solidity"] - (A / C)))),
        "roundness_vs_4piA_div_P2_max_abs_err": float(
            np.max(np.abs(df["roundness"] - (4.0 * np.pi * A / (P ** 2))))
        ),
        "Compactness_vs_Ed_div_L_max_abs_err": float(np.max(np.abs(df["Compactness"] - (Ed / L)))),
        "ShapeFactor1_vs_L_div_A_max_abs_err": float(np.max(np.abs(df["ShapeFactor1"] - (L / A)))),
        "ShapeFactor2_vs_A_div_L3_max_abs_err": float(np.max(np.abs(df["ShapeFactor2"] - (A / (L ** 3))))),
        "ShapeFactor3_vs_4A_div_piL2_max_abs_err": float(
            np.max(np.abs(df["ShapeFactor3"] - (4.0 * A / (np.pi * L * L))))
        ),
        "ShapeFactor4_vs_4A_div_piLl_max_abs_err": float(
            np.max(np.abs(df["ShapeFactor4"] - (4.0 * A / (np.pi * L * l))))
        ),
    }

    class_counts = df[target_col].value_counts().sort_index()
    max_c = int(class_counts.max())
    min_c = int(class_counts.min())
    imbalance_ratio = float(max_c / min_c) if min_c > 0 else float("inf")
    probs = (class_counts / n_rows).to_numpy(dtype=np.float64)
    norm_entropy = float(-np.sum(probs * np.log(probs)) / np.log(len(probs)))

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing": total_missing,
        "missing_per_col": missing_per_col,
        "exact_duplicates": exact_duplicates,
        "conflicting_label_groups": conflicting_groups,
        "conflicting_label_rows": conflicting_rows,
        "n_rows_with_any_iqr_outlier": int(any_outlier_mask.sum()),
        "pct_rows_with_any_iqr_outlier": float(100.0 * any_outlier_mask.mean()),
        "outliers_per_feature": outlier_summary,
        "class_distribution": {
            str(k): {"count": int(v), "percentage": float(100.0 * v / n_rows)}
            for k, v in class_counts.items()
        },
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "normalized_class_entropy": norm_entropy,
        "formula_verification": formula_verification,
    }

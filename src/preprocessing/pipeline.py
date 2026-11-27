"""Leak-free data preprocessing pipeline for Dry Bean Classification."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import ensure_dir, get_logger, load_config, resolve_path, save_json
from .loader import inspect_data_integrity, load_raw_dataset

logger = get_logger(__name__)


class DataPreprocessor:
    """Unified preprocessing pipeline guaranteeing zero Data Leakage.

    Steps:
    1. Load raw UCI dataset and verify schema.
    2. Handle missing values (median imputation fitted ONLY on train if any exist).
    3. Audit exact duplicates and conflicting feature duplicates; drop exact duplicates before splitting
       so identical samples never appear in both Training Set and Test Set.
    4. Encode 7 bean classes alphabetically (BARBUNYA..SIRA -> 0..6).
    5. Stratified 80/20 Train/Test split with fixed random_seed.
    6. Generate fixed Stratified 5-Fold CV indices on Training Set shared by all 5 models.
    7. Fit StandardScaler strictly on Training Set (for final KNN/SVM/MLP training and inference).
       Note: During 5-Fold CV, each training fold fits its own fresh StandardScaler.
    8. Save processed datasets, CV folds, and fitted preprocessor artifact for reproducible inference.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        self.random_seed: int = int(self.config["project"]["random_seed"])
        self.n_splits: int = int(self.config["project"]["n_splits"])
        self.test_size: float = float(self.config["project"]["test_size"])
        self.feature_cols: List[str] = list(self.config["data"]["expected_features"])
        self.target_col: str = str(self.config["data"]["target_column"])
        self.drop_exact_duplicates: bool = bool(
            self.config["data"].get("drop_exact_duplicates", True)
        )

        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.train_medians_: Optional[np.ndarray] = None
        self.classes_: List[str] = []
        self.is_fitted_: bool = False

    def transform_features(self, X: np.ndarray, scale: bool = True) -> np.ndarray:
        """Apply train-fitted imputation (if NaN present) and optional StandardScaler."""
        if not self.is_fitted_:
            raise RuntimeError("DataPreprocessor must be fitted before transform_features.")
        X_arr = np.asarray(X, dtype=np.float64).copy()
        if np.isnan(X_arr).any() and self.train_medians_ is not None:
            inds = np.where(np.isnan(X_arr))
            X_arr[inds] = np.take(self.train_medians_, inds[1])
        if scale:
            return self.scaler.transform(X_arr)
        return X_arr

    def decode_labels(self, y_encoded: np.ndarray) -> np.ndarray:
        """Convert integer class indices back to bean variety names."""
        return self.label_encoder.inverse_transform(np.asarray(y_encoded, dtype=np.int64))

    def run_and_save(self) -> Dict[str, Any]:
        """Execute full preprocessing pipeline and persist all outputs."""
        df_raw = load_raw_dataset(self.config)
        integrity = inspect_data_integrity(df_raw, self.feature_cols, self.target_col)
        logger.info(
            "Raw dataset loaded: %d rows x %d cols | missing=%d | exact_dups=%d | conflicts=%d",
            integrity["n_rows"],
            integrity["n_cols"],
            integrity["total_missing"],
            integrity["exact_duplicates"],
            integrity["conflicting_label_groups"],
        )

        df_clean = df_raw.copy()
        n_before = len(df_clean)
        n_dropped_dups = 0
        if self.drop_exact_duplicates and integrity["exact_duplicates"] > 0:
            df_clean = df_clean.drop_duplicates(keep="first").reset_index(drop=True)
            n_dropped_dups = n_before - len(df_clean)
            logger.info(
                "Dropped %d exact duplicate rows before train/test split to prevent cross-split leakage (%d -> %d rows).",
                n_dropped_dups,
                n_before,
                len(df_clean),
            )

        # Label encoding (sorted alphabetically by sklearn LabelEncoder)
        y_all = self.label_encoder.fit_transform(df_clean[self.target_col].to_numpy())
        self.classes_ = [str(c) for c in self.label_encoder.classes_]
        X_all = df_clean[self.feature_cols].to_numpy(dtype=np.float64)

        # Stratified 80/20 Train/Test split
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=self.test_size, random_state=self.random_seed
        )
        train_idx, test_idx = next(sss.split(X_all, y_all))

        X_train_raw = X_all[train_idx].copy()
        y_train = y_all[train_idx].copy()
        X_test_raw = X_all[test_idx].copy()
        y_test = y_all[test_idx].copy()

        # Fit median imputer strictly on Training Set
        self.train_medians_ = np.nanmedian(X_train_raw, axis=0)
        if np.isnan(X_train_raw).any():
            inds = np.where(np.isnan(X_train_raw))
            X_train_raw[inds] = np.take(self.train_medians_, inds[1])
        if np.isnan(X_test_raw).any():
            inds = np.where(np.isnan(X_test_raw))
            X_test_raw[inds] = np.take(self.train_medians_, inds[1])

        # Fit StandardScaler strictly on Training Set (never on Test Set!)
        X_train_scaled = self.scaler.fit_transform(X_train_raw)
        X_test_scaled = self.scaler.transform(X_test_raw)
        self.is_fitted_ = True

        # Generate fixed Stratified K-Fold indices on Training Set
        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_seed
        )
        folds: List[Dict[str, List[int]]] = []
        for fold_i, (tr_f, va_f) in enumerate(skf.split(X_train_raw, y_train)):
            folds.append(
                {
                    "fold": fold_i,
                    "train_indices": tr_f.tolist(),
                    "val_indices": va_f.tolist(),
                }
            )

        # Persist processed datasets and metadata
        proc_dir = ensure_dir(resolve_path(self.config["paths"]["processed_dir"]))
        models_dir = ensure_dir(resolve_path(self.config["paths"]["saved_models_dir"]))

        def _save_split(X_mat: np.ndarray, y_vec: np.ndarray, filename: str) -> None:
            out_df = pd.DataFrame(X_mat, columns=self.feature_cols)
            out_df["Class_ID"] = y_vec
            out_df[self.target_col] = self.decode_labels(y_vec)
            out_df.to_csv(proc_dir / filename, index=False)

        _save_split(X_train_raw, y_train, "train_raw.csv")
        _save_split(X_test_raw, y_test, "test_raw.csv")
        _save_split(X_train_scaled, y_train, "train_scaled.csv")
        _save_split(X_test_scaled, y_test, "test_scaled.csv")

        save_json(
            {"n_splits": self.n_splits, "random_seed": self.random_seed, "folds": folds},
            proc_dir / "cv_folds.json",
        )

        # Save fitted preprocessor artifact
        joblib.dump(self, models_dir / "preprocessor.joblib")
        joblib.dump(self, proc_dir / "preprocessor.joblib")

        # Audit class distributions in train and test
        train_dist = {
            self.classes_[i]: int(np.sum(y_train == i)) for i in range(len(self.classes_))
        }
        test_dist = {
            self.classes_[i]: int(np.sum(y_test == i)) for i in range(len(self.classes_))
        }

        summary = {
            "raw_n_rows": n_before,
            "dropped_exact_duplicates": n_dropped_dups,
            "clean_n_rows": len(df_clean),
            "n_features": len(self.feature_cols),
            "feature_names": self.feature_cols,
            "classes": self.classes_,
            "label_mapping": {name: idx for idx, name in enumerate(self.classes_)},
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "train_ratio": float(len(y_train) / len(df_clean)),
            "test_ratio": float(len(y_test) / len(df_clean)),
            "train_class_distribution": train_dist,
            "test_class_distribution": test_dist,
            "n_cv_folds": self.n_splits,
            "random_seed": self.random_seed,
            "scaler_mean": {
                col: float(m) for col, m in zip(self.feature_cols, self.scaler.mean_)
            },
            "scaler_std": {
                col: float(s) for col, s in zip(self.feature_cols, self.scaler.scale_)
            },
            "scaling_policy": {
                "requires_scaling": ["KNN", "SVM", "MLP"],
                "scale_invariant": ["Decision Tree", "Random Forest"],
                "reason": (
                    "KNN và SVM phụ thuộc trực tiếp vào khoảng cách/tích vô hướng trong không gian đặc trưng; "
                    "MLP tối ưu bằng Gradient Descent cần phân bố đặc trưng cân bằng để hội tụ ổn định. "
                    "Ngược lại, Decision Tree và Random Forest phân chia theo thứ tự đơn điệu (x_j <= threshold), "
                    "nên bất biến với phép biến đổi tuyến tính dương như StandardScaler."
                ),
            },
        }
        save_json(summary, proc_dir / "preprocessing_summary.json")
        save_json(
            summary,
            resolve_path(self.config["paths"]["metrics_dir"]) / "preprocessing_summary.json",
        )
        logger.info(
            "Preprocessing completed: Train=%d, Test=%d, 5-Fold CV saved. Preprocessor saved to %s",
            len(y_train),
            len(y_test),
            models_dir / "preprocessor.joblib",
        )
        return summary

    @staticmethod
    def load_processed_data(
        config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, List[int]]], "DataPreprocessor"]:
        """Load saved raw & scaled train/test arrays, CV folds, and fitted preprocessor."""
        cfg = config or load_config()
        proc_dir = resolve_path(cfg["paths"]["processed_dir"])
        models_dir = resolve_path(cfg["paths"]["saved_models_dir"])
        feature_cols = list(cfg["data"]["expected_features"])

        tr_raw_df = pd.read_csv(proc_dir / "train_raw.csv")
        te_raw_df = pd.read_csv(proc_dir / "test_raw.csv")
        tr_sc_df = pd.read_csv(proc_dir / "train_scaled.csv")
        te_sc_df = pd.read_csv(proc_dir / "test_scaled.csv")

        X_train_raw = tr_raw_df[feature_cols].to_numpy(dtype=np.float64)
        y_train = tr_raw_df["Class_ID"].to_numpy(dtype=np.int64)
        X_test_raw = te_raw_df[feature_cols].to_numpy(dtype=np.float64)
        y_test = te_raw_df["Class_ID"].to_numpy(dtype=np.int64)

        X_train_scaled = tr_sc_df[feature_cols].to_numpy(dtype=np.float64)
        X_test_scaled = te_sc_df[feature_cols].to_numpy(dtype=np.float64)

        from src.utils import load_json

        folds_data = load_json(proc_dir / "cv_folds.json")
        preprocessor: DataPreprocessor = joblib.load(models_dir / "preprocessor.joblib")
        return (
            X_train_raw,
            X_test_raw,
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test,
            folds_data["folds"],
            preprocessor,
        )

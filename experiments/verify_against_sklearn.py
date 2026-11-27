"""Verification benchmark: Compare all 4 custom ML algorithms against Scikit-learn baselines."""

import time
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.algorithms import (
    CustomDecisionTreeClassifier,
    CustomKNNClassifier,
    CustomRandomForestClassifier,
    CustomSVMClassifier,
)
from src.evaluation import evaluate_predictions
from src.preprocessing import DataPreprocessor
from src.utils import ensure_dir, get_logger, load_config, resolve_path, save_json, set_global_seed

logger = get_logger(__name__)


def run_sklearn_verification(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Verify exactness of custom KNN, SVM, Decision Tree, and Random Forest against Scikit-learn.

    Evaluates on the SAME held-out split (1st validation fold of Training Set so Test Set remains untouched!).
    """
    cfg = config or load_config()
    set_global_seed(int(cfg["project"]["random_seed"]))
    (
        X_train_raw,
        _,
        _,
        _,
        y_train,
        _,
        folds,
        preprocessor,
    ) = DataPreprocessor.load_processed_data(cfg)

    from sklearn.preprocessing import StandardScaler

    # Use Fold 0 of Training Set for verification (NEVER touch Test Set for verification/tuning!)
    tr_idx = np.array(folds[0]["train_indices"])
    va_idx = np.array(folds[0]["val_indices"])

    X_tr_raw, y_tr = X_train_raw[tr_idx], y_train[tr_idx]
    X_va_raw, y_va = X_train_raw[va_idx], y_train[va_idx]

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw)
    X_va_sc = scaler.transform(X_va_raw)

    class_names = preprocessor.classes_

    comparisons = [
        (
            "KNN (k=7, euclidean, distance)",
            CustomKNNClassifier(n_neighbors=7, metric="euclidean", weights="distance"),
            KNeighborsClassifier(n_neighbors=7, metric="euclidean", weights="distance"),
            True,
        ),
        (
            "SVM (RBF, C=1.0, gamma=scale, OvR)",
            CustomSVMClassifier(C=1.0, kernel="rbf", gamma="scale", max_iter=2000, tol=1e-3, n_jobs=4),
            SVC(C=1.0, kernel="rbf", gamma="scale", decision_function_shape="ovr"),
            True,
        ),
        (
            "Decision Tree (gini, max_depth=10)",
            CustomDecisionTreeClassifier(criterion="gini", max_depth=10, min_samples_split=2, min_samples_leaf=1, random_state=42),
            DecisionTreeClassifier(criterion="gini", max_depth=10, min_samples_split=2, min_samples_leaf=1, random_state=42),
            False,
        ),
        (
            "Random Forest (n=50, max_depth=15, sqrt)",
            CustomRandomForestClassifier(n_estimators=50, criterion="gini", max_depth=15, max_features="sqrt", random_state=42, n_jobs=4),
            RandomForestClassifier(n_estimators=50, criterion="gini", max_depth=15, max_features="sqrt", random_state=42, n_jobs=4),
            False,
        ),
    ]

    rows = []
    details: Dict[str, Any] = {}
    for label, custom_clf, sk_clf, use_scaled in comparisons:
        X_tr_use = X_tr_sc if use_scaled else X_tr_raw
        X_va_use = X_va_sc if use_scaled else X_va_raw

        t0 = time.perf_counter()
        custom_clf.fit(X_tr_use, y_tr)
        t_c_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred_c = custom_clf.predict(X_va_use)
        t_c_pred = time.perf_counter() - t0
        m_c = evaluate_predictions(y_va, y_pred_c, class_names)

        t0 = time.perf_counter()
        sk_clf.fit(X_tr_use, y_tr)
        t_s_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred_s = sk_clf.predict(X_va_use)
        t_s_pred = time.perf_counter() - t0
        m_s = evaluate_predictions(y_va, y_pred_s, class_names)

        pred_agreement = float(np.mean(y_pred_c == y_pred_s))
        row = {
            "Algorithm": label,
            "Custom_Accuracy": m_c["accuracy"],
            "Sklearn_Accuracy": m_s["accuracy"],
            "Acc_Diff": m_c["accuracy"] - m_s["accuracy"],
            "Custom_Macro_F1": m_c["macro_f1"],
            "Sklearn_Macro_F1": m_s["macro_f1"],
            "F1_Diff": m_c["macro_f1"] - m_s["macro_f1"],
            "Prediction_Agreement": pred_agreement,
            "Custom_Train_s": t_c_fit,
            "Sklearn_Train_s": t_s_fit,
            "Custom_Infer_s": t_c_pred,
            "Sklearn_Infer_s": t_s_pred,
        }
        rows.append(row)
        details[label] = row
        logger.info(
            "Verify %-40s | Custom Acc=%.4f (F1=%.4f) vs Sklearn Acc=%.4f (F1=%.4f) | Agree=%.2f%% | t_fit=%.2fs vs %.2fs",
            label,
            m_c["accuracy"],
            m_c["macro_f1"],
            m_s["accuracy"],
            m_s["macro_f1"],
            pred_agreement * 100.0,
            t_c_fit,
            t_s_fit,
        )

    df_out = pd.DataFrame(rows)
    table_dir = ensure_dir(resolve_path(cfg["paths"]["tables_dir"]))
    metric_dir = ensure_dir(resolve_path(cfg["paths"]["metrics_dir"]))
    df_out.to_csv(table_dir / "sklearn_verification.csv", index=False)
    save_json({"fold_used": 0, "results": rows}, metric_dir / "sklearn_verification.json")
    return {"table": rows}


if __name__ == "__main__":
    run_sklearn_verification()

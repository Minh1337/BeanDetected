"""Comprehensive multiclass classification evaluation metrics."""

from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    y_score: Optional[np.ndarray] = None,
    train_time_sec: Optional[float] = None,
    inference_time_sec: Optional[float] = None,
    memory_mb: Optional[float] = None,
    model_size_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute complete multiclass evaluation metrics (Accuracy, Macro-F1, Per-Class, CM, ROC-AUC OvR)."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))

    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    per_class = {}
    for idx, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1_score": float(f_cls[idx]),
            "support": int(s_cls[idx]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    roc_auc_macro: Optional[float] = None
    roc_auc_per_class: Optional[Dict[str, float]] = None
    if y_score is not None:
        try:
            y_score_arr = np.asarray(y_score, dtype=np.float64)
            y_bin = label_binarize(y_true_arr, classes=labels)
            roc_auc_macro = float(roc_auc_score(y_bin, y_score_arr, average="macro", multi_class="ovr"))
            per_cls_auc = roc_auc_score(y_bin, y_score_arr, average=None, multi_class="ovr")
            roc_auc_per_class = {
                class_names[i]: float(per_cls_auc[i]) for i in range(n_classes)
            }
        except Exception:
            roc_auc_macro = None
            roc_auc_per_class = None

    result: Dict[str, Any] = {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "roc_auc_ovr_macro": roc_auc_macro,
        "roc_auc_ovr_per_class": roc_auc_per_class,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }

    if train_time_sec is not None:
        result["train_time_sec"] = float(train_time_sec)
    if inference_time_sec is not None:
        result["inference_time_sec"] = float(inference_time_sec)
        result["inference_ms_per_sample"] = float(1000.0 * inference_time_sec / max(1, len(y_true_arr)))
    if memory_mb is not None:
        result["memory_mb"] = float(memory_mb)
    if model_size_mb is not None:
        result["model_size_mb"] = float(model_size_mb)
    return result


def compute_roc_curves_ovr(
    y_true: np.ndarray, y_score: np.ndarray, class_names: List[str]
) -> Dict[str, Dict[str, Any]]:
    """Compute per-class One-vs-Rest ROC curves (fpr, tpr, auc) for visualization."""
    n_classes = len(class_names)
    y_bin = label_binarize(np.asarray(y_true, dtype=np.int64), classes=list(range(n_classes)))
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    curves: Dict[str, Dict[str, Any]] = {}
    for i, cname in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score_arr[:, i])
        curves[cname] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(auc(fpr, tpr)),
        }
    return curves


def format_classification_summary(metrics: Dict[str, Any], model_name: str) -> str:
    """Format a concise Vietnamese summary string for logging."""
    auc_str = (
        f", ROC-AUC={metrics['roc_auc_ovr_macro']:.4f}"
        if metrics.get("roc_auc_ovr_macro") is not None
        else ""
    )
    time_str = (
        f" | Train={metrics['train_time_sec']:.2f}s, Infer={metrics['inference_time_sec']:.3f}s"
        if "train_time_sec" in metrics and "inference_time_sec" in metrics
        else ""
    )
    return (
        f"[{model_name}] Acc={metrics['accuracy']:.4f}, "
        f"Prec={metrics['precision_macro']:.4f}, "
        f"Rec={metrics['recall_macro']:.4f}, "
        f"Macro-F1={metrics['macro_f1']:.4f}, "
        f"Weighted-F1={metrics['weighted_f1']:.4f}{auc_str}{time_str}"
    )

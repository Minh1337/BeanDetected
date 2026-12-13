"""Re-tune MLP with nested early stopping and refresh dependent research artifacts."""

import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithms import BeanMLPClassifier
from src.training import ExperimentRunner
from src.utils import load_config, load_json, resolve_path, save_json
from src.visualization import generate_all_report_figures


MODEL_ORDER = ["KNN", "SVM", "Decision Tree", "Random Forest", "MLP"]


def main() -> None:
    started = time.perf_counter()
    cfg = load_config()
    runner = ExperimentRunner(cfg)

    # Each CV model now reserves an inner split from its training fold for
    # early stopping. The outer fold remains unused until CV scoring.
    best_mlp, mlp_cv = runner.tune_mlp()

    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    final = load_json(metrics_dir / "final_experiment_results.json")
    roc_data = load_json(metrics_dir / "roc_curves_ovr.json")

    best_row = mlp_cv.loc[mlp_cv["cv_macro_f1_mean"].idxmax()]
    n_unique = int((~mlp_cv["is_cached"]).sum()) if "is_cached" in mlp_cv.columns else int(len(mlp_cv))
    final["cv_best_summary"]["MLP"] = {
        "cv_acc_mean": float(best_row["cv_acc_mean"]),
        "cv_acc_std": float(best_row["cv_acc_std"]),
        "cv_macro_f1_mean": float(best_row["cv_macro_f1_mean"]),
        "cv_macro_f1_std": float(best_row["cv_macro_f1_std"]),
        "n_configs_tested": n_unique,
        "n_sweep_rows": int(len(mlp_cv)),
    }
    final["best_hyperparameters"]["MLP"] = best_mlp

    # Select parameters using CV first; use the independent Test split only here.
    mlp, metrics, roc = runner._fit_and_test(
        "MLP (Tuned)",
        BeanMLPClassifier(**best_mlp),
        use_scaled=True,
        save_filename="mlp_best.pt",
    )
    final["tuned_test_results"]["MLP"] = metrics
    final["extra_diagnostics"]["MLP"] = {
        "device": mlp.device_str,
        "n_parameters": mlp.count_parameters(),
        "best_epoch": mlp.best_epoch_,
        "total_epochs_ran": len(mlp.history_.get("train_loss", [])),
        "best_val_loss": mlp.best_val_loss_,
        "best_val_macro_f1": mlp.best_val_macro_f1_,
        "history": mlp.history_,
    }
    roc_data["MLP"] = roc

    # Refresh curves for all models so their train/validation protocol agrees
    # with the current nested-early-stopping implementation.
    runner.compute_learning_curves(final["best_hyperparameters"])

    tuned = final["tuned_test_results"]
    baseline = final["baseline_test_results"]
    cv_best = final["cv_best_summary"]
    class_names = final["class_names"]
    summary_rows, before_after_rows, per_class_rows = [], [], []

    for model_name in MODEL_ORDER:
        tm, bm, cvm = tuned[model_name], baseline[model_name], cv_best[model_name]
        summary_rows.append(
            {
                "Thuật toán": model_name,
                "Accuracy": tm["accuracy"],
                "Precision Macro": tm["precision_macro"],
                "Recall Macro": tm["recall_macro"],
                "Macro-F1": tm["macro_f1"],
                "Weighted-F1": tm["weighted_f1"],
                "ROC-AUC (OvR)": tm.get("roc_auc_ovr_macro"),
                "CV Macro-F1 Mean": cvm["cv_macro_f1_mean"],
                "CV Macro-F1 Std": cvm["cv_macro_f1_std"],
                "Training Time (s)": tm["train_time_sec"],
                "Inference Time (s)": tm["inference_time_sec"],
                "Inference (ms/mẫu)": tm["inference_ms_per_sample"],
                "Model Size (MB)": tm.get("model_size_mb", tm["memory_mb"]),
            }
        )
        before_after_rows.append(
            {
                "Thuật toán": model_name,
                "Baseline Accuracy": bm["accuracy"],
                "Tuned Accuracy": tm["accuracy"],
                "Delta Accuracy": tm["accuracy"] - bm["accuracy"],
                "Baseline Macro-F1": bm["macro_f1"],
                "Tuned Macro-F1": tm["macro_f1"],
                "Delta Macro-F1": tm["macro_f1"] - bm["macro_f1"],
                "Configs Tested": cvm["n_configs_tested"],
            }
        )
        for class_name in class_names:
            cls_metrics = tm["per_class"][class_name]
            per_class_rows.append(
                {
                    "Thuật toán": model_name,
                    "Giống đậu": class_name,
                    "Precision": cls_metrics["precision"],
                    "Recall": cls_metrics["recall"],
                    "F1-Score": cls_metrics["f1_score"],
                    "Support": cls_metrics["support"],
                }
            )

    pd.DataFrame(summary_rows).to_csv(tables_dir / "model_comparison_summary.csv", index=False)
    pd.DataFrame(before_after_rows).to_csv(tables_dir / "before_after_tuning.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(tables_dir / "per_class_performance.csv", index=False)
    final["mlp_refresh_wall_time_sec"] = float(time.perf_counter() - started)

    save_json(final, metrics_dir / "final_experiment_results.json")
    save_json(final["best_hyperparameters"], metrics_dir / "best_hyperparameters.json")
    save_json(roc_data, metrics_dir / "roc_curves_ovr.json")
    generate_all_report_figures(cfg)
    print("MLP CV, test metrics, curves, tables, and figures refreshed.")


if __name__ == "__main__":
    main()

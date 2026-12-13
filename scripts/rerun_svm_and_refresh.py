"""Surgical re-run of ONLY SVM after fixing Linear DCD & Poly/RBF SMO convergence, updating all downstream tables & figures."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithms import CustomSVMClassifier
from src.training import ExperimentRunner
from src.utils import load_config, load_json, resolve_path, save_json
from src.visualization import generate_all_report_figures

MODEL_ORDER = ["KNN", "SVM", "Decision Tree", "Random Forest", "MLP"]


def main() -> None:
    cfg = load_config()
    runner = ExperimentRunner(cfg)

    # 1. Re-tune SVM across all 33 configs (with Linear DCD + coef0=1.0 for Poly + max_iter=4000)
    best_svm, df_svm = runner.tune_svm()

    # 2. Load existing consolidated results so KNN/DT/RF/MLP stay untouched
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])

    final = load_json(metrics_dir / "final_experiment_results.json")
    roc_data = load_json(metrics_dir / "roc_curves_ovr.json")
    lc_data = load_json(metrics_dir / "learning_curves.json")

    conv_df = df_svm[df_svm["cv_converged_rate"] >= 0.95] if "cv_converged_rate" in df_svm.columns else df_svm
    sel_df = conv_df if len(conv_df) > 0 else df_svm
    best_row = sel_df.loc[sel_df["cv_macro_f1_mean"].idxmax()]
    final["cv_best_summary"]["SVM"] = {
        "cv_acc_mean": float(best_row["cv_acc_mean"]),
        "cv_acc_std": float(best_row["cv_acc_std"]),
        "cv_macro_f1_mean": float(best_row["cv_macro_f1_mean"]),
        "cv_macro_f1_std": float(best_row["cv_macro_f1_std"]),
        "n_configs_tested": int(len(df_svm)),
        "n_sweep_rows": int(len(df_svm)),
    }
    final["best_hyperparameters"]["SVM"] = best_svm
    save_json(final["best_hyperparameters"], metrics_dir / "best_hyperparameters.json")

    # 3. Re-evaluate SVM Baseline & SVM Tuned on Independent Test Set
    base_svm_clf = CustomSVMClassifier(**{**cfg["svm"]["baseline"], "n_jobs": 4})
    _, base_m, _ = runner._fit_and_test("SVM (Baseline)", base_svm_clf, use_scaled=True, save_filename=None)
    final["baseline_test_results"]["SVM"] = base_m

    tuned_svm_clf = CustomSVMClassifier(**best_svm)
    svm_fitted, tuned_m, svm_roc = runner._fit_and_test("SVM (Tuned)", tuned_svm_clf, use_scaled=True, save_filename="svm_best.joblib")
    final["tuned_test_results"]["SVM"] = tuned_m
    final["extra_diagnostics"]["SVM"] = svm_fitted.get_training_diagnostics()
    roc_data["SVM"] = svm_roc

    # 4. Recompute SVM Learning Curve
    fd = runner.fold_data[0]
    y_tr_full, y_va = fd["y_tr"], fd["y_va"]
    X_tr_all, X_va = fd["X_tr_scaled"], fd["X_va_scaled"]
    tr_f1s, va_f1s = [], []
    for frac in lc_data["fractions"]:
        if frac >= 1.0:
            ix = np.arange(len(y_tr_full))
        else:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=runner.seed)
            ix, _ = next(sss.split(np.zeros(len(y_tr_full)), y_tr_full))
        clf = CustomSVMClassifier(**best_svm).fit(X_tr_all[ix], y_tr_full[ix])
        tr_f1s.append(float(f1_score(y_tr_full[ix], clf.predict(X_tr_all[ix]), average="macro", zero_division=0)))
        va_f1s.append(float(f1_score(y_va, clf.predict(X_va), average="macro", zero_division=0)))
    lc_data["models"]["SVM"] = {"train_macro_f1": tr_f1s, "val_macro_f1": va_f1s}

    save_json(final, metrics_dir / "final_experiment_results.json")
    save_json(roc_data, metrics_dir / "roc_curves_ovr.json")
    save_json(lc_data, metrics_dir / "learning_curves.json")

    # 5. Refresh all CSV summary tables
    tuned = final["tuned_test_results"]
    baseline = final["baseline_test_results"]
    cv_best = final["cv_best_summary"]
    class_names = final["class_names"]

    main_rows, ba_rows, pc_rows = [], [], []
    for mname in MODEL_ORDER:
        tm, bm, cvm = tuned[mname], baseline[mname], cv_best[mname]
        main_rows.append(
            {
                "Thuật toán": mname,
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
        ba_rows.append(
            {
                "Thuật toán": mname,
                "Baseline Accuracy": bm["accuracy"],
                "Tuned Accuracy": tm["accuracy"],
                "Delta Accuracy": tm["accuracy"] - bm["accuracy"],
                "Baseline Macro-F1": bm["macro_f1"],
                "Tuned Macro-F1": tm["macro_f1"],
                "Delta Macro-F1": tm["macro_f1"] - bm["macro_f1"],
                "Configs Tested": cvm["n_configs_tested"],
            }
        )
        for cname in class_names:
            pc = tm["per_class"][cname]
            pc_rows.append(
                {
                    "Thuật toán": mname,
                    "Giống đậu": cname,
                    "Precision": pc["precision"],
                    "Recall": pc["recall"],
                    "F1-Score": pc["f1_score"],
                    "Support": pc["support"],
                }
            )

    pd.DataFrame(main_rows).to_csv(tables_dir / "model_comparison_summary.csv", index=False)
    pd.DataFrame(ba_rows).to_csv(tables_dir / "before_after_tuning.csv", index=False)
    pd.DataFrame(pc_rows).to_csv(tables_dir / "per_class_performance.csv", index=False)

    # 6. Regenerate all 18 300-DPI figures
    generate_all_report_figures(cfg)
    print("SVM surgical update, tables, and 18 figures refreshed successfully!")


if __name__ == "__main__":
    main()

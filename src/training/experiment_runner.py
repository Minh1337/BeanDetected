"""Unified Stratified 5-Fold CV hyperparameter tuning, final retraining, and independent test evaluation."""

import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.algorithms import (
    BeanMLPClassifier,
    CustomDecisionTreeClassifier,
    CustomKNNClassifier,
    CustomRandomForestClassifier,
    CustomSVMClassifier,
)
from src.evaluation import compute_roc_curves_ovr, evaluate_predictions, format_classification_summary
from src.preprocessing import DataPreprocessor
from src.utils import (
    ensure_dir,
    get_logger,
    load_config,
    measure_model_size_mb,
    resolve_path,
    save_json,
    set_global_seed,
)

logger = get_logger(__name__)


class ExperimentRunner:
    """Orchestrates leak-free 5-Fold Stratified CV tuning, final training, learning curves, and test evaluation."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = config or load_config()
        self.seed = int(self.cfg["project"]["random_seed"])
        set_global_seed(self.seed)

        (
            self.X_train_raw,
            self.X_test_raw,
            self.X_train_scaled,
            self.X_test_scaled,
            self.y_train,
            self.y_test,
            self.folds,
            self.preprocessor,
        ) = DataPreprocessor.load_processed_data(self.cfg)

        self.class_names: List[str] = list(self.preprocessor.classes_)
        self.feature_names: List[str] = list(self.preprocessor.feature_cols)

        # Precompute leak-free per-fold scaled matrices ONCE (fit StandardScaler strictly on each train fold!)
        self.fold_data: List[Dict[str, np.ndarray]] = []
        for f in self.folds:
            tr_idx = np.array(f["train_indices"], dtype=np.int64)
            va_idx = np.array(f["val_indices"], dtype=np.int64)
            X_tr_r, y_tr = self.X_train_raw[tr_idx], self.y_train[tr_idx]
            X_va_r, y_va = self.X_train_raw[va_idx], self.y_train[va_idx]
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr_r)
            X_va_s = sc.transform(X_va_r)
            self.fold_data.append(
                {
                    "X_tr_raw": X_tr_r,
                    "X_va_raw": X_va_r,
                    "X_tr_scaled": X_tr_s,
                    "X_va_scaled": X_va_s,
                    "y_tr": y_tr,
                    "y_va": y_va,
                }
            )

        self.exp_dir = ensure_dir(resolve_path(self.cfg["paths"]["experiments_dir"]))
        self.models_dir = ensure_dir(resolve_path(self.cfg["paths"]["saved_models_dir"]))
        self.metrics_dir = ensure_dir(resolve_path(self.cfg["paths"]["metrics_dir"]))
        self.tables_dir = ensure_dir(resolve_path(self.cfg["paths"]["tables_dir"]))

    def _run_cv(
        self,
        builder: Callable[[Dict[str, Any]], Any],
        params: Dict[str, Any],
        use_scaled: bool,
        compute_train_score: bool = False,
        collect_oob: bool = False,
        collect_convergence: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a single hyperparameter configuration across all 5 stratified folds."""
        val_accs: List[float] = []
        val_f1s: List[float] = []
        tr_accs: List[float] = []
        tr_f1s: List[float] = []
        fit_times: List[float] = []
        infer_times: List[float] = []
        oob_scores: List[float] = []
        conv_rates: List[float] = []

        for fold_i, fd in enumerate(self.fold_data):
            X_tr = fd["X_tr_scaled"] if use_scaled else fd["X_tr_raw"]
            X_va = fd["X_va_scaled"] if use_scaled else fd["X_va_raw"]
            y_tr = fd["y_tr"]
            y_va = fd["y_va"]

            p_fold = dict(params)
            if "random_state" in p_fold and p_fold["random_state"] is not None:
                p_fold["random_state"] = self.seed + fold_i

            model = builder(p_fold)
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            y_pred = model.predict(X_va)
            infer_times.append(time.perf_counter() - t0)

            val_accs.append(float(accuracy_score(y_va, y_pred)))
            val_f1s.append(float(f1_score(y_va, y_pred, average="macro", zero_division=0)))

            if compute_train_score:
                y_tr_pred = model.predict(X_tr)
                tr_accs.append(float(accuracy_score(y_tr, y_tr_pred)))
                tr_f1s.append(float(f1_score(y_tr, y_tr_pred, average="macro", zero_division=0)))

            if collect_oob and getattr(model, "oob_score_", None) is not None:
                oob_scores.append(float(model.oob_score_))

            if collect_convergence and hasattr(model, "get_training_diagnostics"):
                diag = model.get_training_diagnostics()
                conv_rates.append(float(diag.get("converged_rate", 0.0)))

        out: Dict[str, Any] = {
            "cv_acc_mean": float(np.mean(val_accs)),
            "cv_acc_std": float(np.std(val_accs)),
            "cv_macro_f1_mean": float(np.mean(val_f1s)),
            "cv_macro_f1_std": float(np.std(val_f1s)),
            "mean_fit_time_sec": float(np.mean(fit_times)),
            "mean_infer_time_sec": float(np.mean(infer_times)),
        }
        if compute_train_score:
            out["train_acc_mean"] = float(np.mean(tr_accs))
            out["train_macro_f1_mean"] = float(np.mean(tr_f1s))
        if collect_oob and oob_scores:
            out["oob_acc_mean"] = float(np.mean(oob_scores))
        if collect_convergence and conv_rates:
            out["cv_converged_rate"] = float(np.mean(conv_rates))
        return out

    # ------------------------------------------------------------------
    # 1. KNN Tuning (Full 32-config Grid + Scaling Ablation)
    # ------------------------------------------------------------------
    def tune_knn(self) -> Tuple[Dict[str, Any], pd.DataFrame]:
        logger.info("=== [1/5] Tuning Custom KNN (5-Fold Stratified CV) ===")
        tcfg = self.cfg["knn"]["tuning"]
        configs = [
            {"n_neighbors": k, "metric": m, "weights": w}
            for m in tcfg["metrics"]
            for w in tcfg["weights"]
            for k in tcfg["k_values"]
        ]
        rows = []
        for idx, p in enumerate(tqdm(configs, desc="KNN 5-Fold CV", disable=None), start=1):
            # Compute train score for uniform euclidean to analyze under/overfitting vs K
            track_tr = (p["metric"] == "euclidean" and p["weights"] == "uniform")
            res = self._run_cv(
                lambda prm: CustomKNNClassifier(**prm),
                p,
                use_scaled=True,
                compute_train_score=track_tr,
            )
            rows.append({"config_id": idx, "experiment_group": "grid_scaled", **p, **res})

        # Scaling ablation: evaluate K=5, 7, 11 on UNSCALED raw features to prove scaling importance
        for k in [5, 7, 11]:
            p = {"n_neighbors": k, "metric": "euclidean", "weights": "distance"}
            res = self._run_cv(lambda prm: CustomKNNClassifier(**prm), p, use_scaled=False)
            rows.append({"config_id": len(rows) + 1, "experiment_group": "ablation_unscaled", **p, **res})

        df = pd.DataFrame(rows)
        df.to_csv(self.exp_dir / "knn_cv_results.csv", index=False)

        scaled_df = df[df["experiment_group"] == "grid_scaled"]
        best_row = scaled_df.loc[scaled_df["cv_macro_f1_mean"].idxmax()]
        best_params = {
            "n_neighbors": int(best_row["n_neighbors"]),
            "metric": str(best_row["metric"]),
            "weights": str(best_row["weights"]),
        }
        logger.info(
            "Best KNN: %s | CV Macro-F1=%.4f ± %.4f | CV Acc=%.4f",
            best_params,
            best_row["cv_macro_f1_mean"],
            best_row["cv_macro_f1_std"],
            best_row["cv_acc_mean"],
        )
        return best_params, df

    # ------------------------------------------------------------------
    # 2. SVM Tuning (Staged + RBF full C x Gamma Grid + Linear + Poly)
    # ------------------------------------------------------------------
    def tune_svm(self) -> Tuple[Dict[str, Any], pd.DataFrame]:
        logger.info("=== [2/5] Tuning Custom SVM (SMO Dual OvR, 5-Fold Stratified CV) ===")
        tcfg = self.cfg["svm"]["tuning"]
        max_iter = int(tcfg.get("max_iter", 6000))
        tol = float(tcfg.get("tol", 1e-3))

        configs: List[Tuple[str, Dict[str, Any]]] = []
        # Group 1: Linear kernel across all C
        for c in tcfg["C_values"]:
            configs.append(
                ("linear_C_sweep", {"C": float(c), "kernel": "linear", "gamma": "scale", "degree": 3, "coef0": 0.0})
            )
        # Group 2: RBF kernel full C x Gamma grid (4 x 4 = 16 configs)
        for c in tcfg["C_values"]:
            for g in tcfg["gamma_values"]:
                configs.append(
                    ("rbf_C_gamma_grid", {"C": float(c), "kernel": "rbf", "gamma": g, "degree": 3, "coef0": 0.0})
                )
        # Group 3: Polynomial kernel (inhomogeneous coef0=1.0) varying degree and C
        for deg in tcfg["degrees"]:
            for c in [0.1, 1.0, 10.0]:
                configs.append(
                    ("poly_degree_C_sweep", {"C": float(c), "kernel": "poly", "gamma": "scale", "degree": int(deg), "coef0": 1.0})
                )
        for g in [0.001, 0.01, 0.1]:
            configs.append(
                ("poly_gamma_sweep", {"C": 10.0, "kernel": "poly", "gamma": g, "degree": 3, "coef0": 1.0})
            )
        configs.append(
            ("poly_C100", {"C": 100.0, "kernel": "poly", "gamma": "scale", "degree": 3, "coef0": 1.0})
        )

        rows = []
        for idx, (group, p) in enumerate(tqdm(configs, desc="SVM 5-Fold CV", disable=None), start=1):
            full_p = {**p, "max_iter": max_iter, "tol": tol, "n_jobs": 4}
            res = self._run_cv(
                lambda prm: CustomSVMClassifier(**prm),
                full_p,
                use_scaled=True,
                collect_convergence=True,
            )
            rows.append({"config_id": idx, "experiment_group": group, **p, **res})

        df = pd.DataFrame(rows)
        df.to_csv(self.exp_dir / "svm_cv_results.csv", index=False)

        # Prefer reliably converged optimizer solutions (>= 95% of OvR binary SVMs converged)
        converged_df = df[df["cv_converged_rate"] >= 0.95]
        selection_df = converged_df if len(converged_df) > 0 else df
        best_row = selection_df.loc[selection_df["cv_macro_f1_mean"].idxmax()]
        best_gamma = best_row["gamma"]
        if best_gamma not in ("scale", "auto"):
            best_gamma = float(best_gamma)
        best_coef0 = float(best_row["coef0"]) if "coef0" in best_row and pd.notna(best_row["coef0"]) else 0.0
        best_params = {
            "C": float(best_row["C"]),
            "kernel": str(best_row["kernel"]),
            "gamma": best_gamma,
            "degree": int(best_row["degree"]),
            "coef0": best_coef0,
            "max_iter": max(15000, max_iter),
            "tol": tol,
            "n_jobs": 4,
        }
        logger.info(
            "Best SVM: %s | CV Macro-F1=%.4f ± %.4f | CV Acc=%.4f | Conv=%.1f%%",
            {k: v for k, v in best_params.items() if k not in ("n_jobs",)},
            best_row["cv_macro_f1_mean"],
            best_row["cv_macro_f1_std"],
            best_row["cv_acc_mean"],
            best_row["cv_converged_rate"] * 100.0,
        )
        return best_params, df

    # ------------------------------------------------------------------
    # 3. Decision Tree Tuning (Depth & Criterion Sweep + Split/Leaf Refinement)
    # ------------------------------------------------------------------
    def tune_decision_tree(self) -> Tuple[Dict[str, Any], pd.DataFrame]:
        logger.info("=== [3/5] Tuning Custom Decision Tree (5-Fold Stratified CV) ===")
        tcfg = self.cfg["decision_tree"]["tuning"]
        rows = []

        # Stage 1: Criterion x Max Depth sweep (tracks Train vs Val to illustrate Overfitting!)
        stage1_configs = [
            {"criterion": crit, "max_depth": d, "min_samples_split": 2, "min_samples_leaf": 1, "random_state": self.seed}
            for crit in tcfg["criteria"]
            for d in tcfg["max_depths"]
        ]
        for p in tqdm(stage1_configs, desc="DT Stage 1 (Depth/Criterion)", disable=None):
            res = self._run_cv(
                lambda prm: CustomDecisionTreeClassifier(**prm),
                p,
                use_scaled=False,
                compute_train_score=True,
            )
            rows.append(
                {
                    "config_id": len(rows) + 1,
                    "experiment_group": "depth_criterion_sweep",
                    "criterion": p["criterion"],
                    "max_depth": "None" if p["max_depth"] is None else int(p["max_depth"]),
                    "min_samples_split": p["min_samples_split"],
                    "min_samples_leaf": p["min_samples_leaf"],
                    **res,
                }
            )

        s1_df = pd.DataFrame(rows)
        best_s1 = s1_df.loc[s1_df["cv_macro_f1_mean"].idxmax()]
        best_crit_s1 = str(best_s1["criterion"])
        best_depth_s1 = None if best_s1["max_depth"] == "None" else int(best_s1["max_depth"])

        # Stage 2: Fine grid over mathematically distinct (min_samples_split, min_samples_leaf) pairs
        # Skip mss > 2 when mss <= 2 * msl because the stopping rule n_samples < 2 * min_samples_leaf dominates.
        stage2_configs = []
        for crit in tcfg["criteria"]:
            for d in [best_depth_s1, 10] if crit == best_crit_s1 else [best_depth_s1]:
                for mss in tcfg["min_samples_splits"]:
                    for msl in tcfg["min_samples_leaves"]:
                        if mss == 2 and msl == 1:
                            continue
                        if int(mss) > 2 and int(mss) <= 2 * int(msl):
                            continue
                        stage2_configs.append(
                            {
                                "criterion": crit,
                                "max_depth": d,
                                "min_samples_split": int(mss),
                                "min_samples_leaf": int(msl),
                                "random_state": self.seed,
                            }
                        )
        # Deduplicate configs
        seen = set()
        unique_s2 = []
        for p in stage2_configs:
            key = (p["criterion"], p["max_depth"], p["min_samples_split"], p["min_samples_leaf"])
            if key not in seen:
                seen.add(key)
                unique_s2.append(p)

        for p in tqdm(unique_s2, desc="DT Stage 2 (Split/Leaf)", disable=None):
            res = self._run_cv(
                lambda prm: CustomDecisionTreeClassifier(**prm),
                p,
                use_scaled=False,
                compute_train_score=True,
            )
            rows.append(
                {
                    "config_id": len(rows) + 1,
                    "experiment_group": "regularization_grid",
                    "criterion": p["criterion"],
                    "max_depth": "None" if p["max_depth"] is None else int(p["max_depth"]),
                    "min_samples_split": p["min_samples_split"],
                    "min_samples_leaf": p["min_samples_leaf"],
                    **res,
                }
            )

        # Stage 3: Scaling invariance empirical proof (best DT on scaled vs raw)
        df_tmp = pd.DataFrame(rows)
        best_row = df_tmp.loc[df_tmp["cv_macro_f1_mean"].idxmax()]
        best_depth_val = None if best_row["max_depth"] == "None" else int(best_row["max_depth"])
        best_params = {
            "criterion": str(best_row["criterion"]),
            "max_depth": best_depth_val,
            "min_samples_split": int(best_row["min_samples_split"]),
            "min_samples_leaf": int(best_row["min_samples_leaf"]),
            "random_state": self.seed,
        }
        res_scaled_check = self._run_cv(
            lambda prm: CustomDecisionTreeClassifier(**prm), best_params, use_scaled=True
        )
        rows.append(
            {
                "config_id": len(rows) + 1,
                "experiment_group": "scaling_invariance_check",
                "criterion": best_params["criterion"],
                "max_depth": "None" if best_params["max_depth"] is None else int(best_params["max_depth"]),
                "min_samples_split": best_params["min_samples_split"],
                "min_samples_leaf": best_params["min_samples_leaf"],
                **res_scaled_check,
            }
        )

        df = pd.DataFrame(rows)
        df.to_csv(self.exp_dir / "decision_tree_cv_results.csv", index=False)
        logger.info(
            "Best Decision Tree: %s | CV Macro-F1=%.4f ± %.4f | CV Acc=%.4f",
            best_params,
            best_row["cv_macro_f1_mean"],
            best_row["cv_macro_f1_std"],
            best_row["cv_acc_mean"],
        )
        return best_params, df

    # ------------------------------------------------------------------
    # 4. Random Forest Tuning (Staged Sensitivity + Final Refinement)
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_max_features_value(val: Any) -> Any:
        s = str(val)
        if s in ("sqrt", "log2", "all"):
            return s
        try:
            return int(float(s))
        except ValueError:
            return s

    def tune_random_forest(self) -> Tuple[Dict[str, Any], pd.DataFrame]:
        logger.info("=== [4/5] Tuning Custom Random Forest (5-Fold Stratified CV) ===")
        tcfg = self.cfg["random_forest"]["tuning"]
        rows: List[Dict[str, Any]] = []
        cv_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        def _eval_rf(group: str, p: Dict[str, Any], track_tr: bool = False) -> Dict[str, Any]:
            mf_val = self._parse_max_features_value(p["max_features"])
            cache_key = (
                int(p["n_estimators"]),
                str(p["criterion"]),
                None if p["max_depth"] is None else int(p["max_depth"]),
                str(mf_val),
                int(p["min_samples_split"]),
                int(p["min_samples_leaf"]),
            )
            cached = cv_cache.get(cache_key)
            if cached is not None and (not track_tr or "train_acc_mean" in cached):
                res = dict(cached)
                is_cached = True
            else:
                full_p = {
                    **p,
                    "max_features": mf_val,
                    "bootstrap": True,
                    "oob_score": True,
                    "voting": "soft",
                    "n_jobs": 8,
                    "random_state": self.seed,
                }
                res = self._run_cv(
                    lambda prm: CustomRandomForestClassifier(**prm),
                    full_p,
                    use_scaled=False,
                    compute_train_score=track_tr,
                    collect_oob=True,
                )
                cv_cache[cache_key] = dict(res)
                is_cached = False

            row = {
                "config_id": len(rows) + 1,
                "experiment_group": group,
                "n_estimators": int(p["n_estimators"]),
                "criterion": str(p["criterion"]),
                "max_depth": "None" if p["max_depth"] is None else int(p["max_depth"]),
                "max_features": str(mf_val),
                "min_samples_split": int(p["min_samples_split"]),
                "min_samples_leaf": int(p["min_samples_leaf"]),
                "is_cached": is_cached,
                **res,
            }
            rows.append(row)
            return row

        # Stage 1: n_estimators sweep
        for n_est in tqdm(tcfg["n_estimators_list"], desc="RF Stage 1 (n_estimators)", disable=None):
            _eval_rf(
                "n_estimators_sweep",
                {
                    "n_estimators": n_est,
                    "criterion": "gini",
                    "max_depth": 15,
                    "max_features": "sqrt",
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                },
                track_tr=True,
            )

        # Stage 2: max_depth sweep (at n_estimators=50)
        for d in tqdm(tcfg["max_depths"], desc="RF Stage 2 (max_depth)", disable=None):
            _eval_rf(
                "max_depth_sweep",
                {
                    "n_estimators": 50,
                    "criterion": "gini",
                    "max_depth": d,
                    "max_features": "sqrt",
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                },
                track_tr=True,
            )

        # Pick best depth from Stage 2
        s2_df = pd.DataFrame([r for r in rows if r["experiment_group"] == "max_depth_sweep"])
        best_d_raw = s2_df.loc[s2_df["cv_macro_f1_mean"].idxmax(), "max_depth"]
        best_d = None if best_d_raw == "None" else int(best_d_raw)

        # Stage 3: max_features x criterion sweep (compares true Random Forest subsets vs Bagging 'all')
        mf_crit_pairs = [(mf, cr) for mf in tcfg["max_features_list"] for cr in ["gini", "entropy"]]
        for mf, cr in tqdm(mf_crit_pairs, desc="RF Stage 3 (max_features/criterion)", disable=None):
            _eval_rf(
                "max_features_criterion_sweep",
                {
                    "n_estimators": 50,
                    "criterion": cr,
                    "max_depth": best_d,
                    "max_features": mf,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                },
            )

        # Enforce Breiman's Random Feature Selection (m < d) for true Random Forest; keep 'all' as Bagging ablation
        s3_df = pd.DataFrame([r for r in rows if r["experiment_group"] == "max_features_criterion_sweep"])
        s3_rf_only = s3_df[s3_df["max_features"] != "all"]
        best_s3 = (s3_rf_only if len(s3_rf_only) > 0 else s3_df).loc[
            (s3_rf_only if len(s3_rf_only) > 0 else s3_df)["cv_macro_f1_mean"].idxmax()
        ]
        best_mf = self._parse_max_features_value(best_s3["max_features"])
        best_cr = str(best_s3["criterion"])

        # Stage 4: mathematically distinct min_samples_split x min_samples_leaf refinement
        reg_pairs = [
            (int(mss), int(msl))
            for mss in tcfg["min_samples_splits"]
            for msl in tcfg["min_samples_leaves"]
            if not (int(mss) > 2 and int(mss) <= 2 * int(msl))
        ]
        for mss, msl in tqdm(reg_pairs, desc="RF Stage 4 (split/leaf)", disable=None):
            _eval_rf(
                "regularization_sweep",
                {
                    "n_estimators": 50,
                    "criterion": best_cr,
                    "max_depth": best_d,
                    "max_features": best_mf,
                    "min_samples_split": mss,
                    "min_samples_leaf": msl,
                },
            )

        # Stage 5: Scale up top 2 configurations to n_estimators=100 and 200
        s4_df = pd.DataFrame([r for r in rows if r["experiment_group"] == "regularization_sweep"]).sort_values(
            "cv_macro_f1_mean", ascending=False
        )
        top2 = s4_df.head(2).to_dict(orient="records")
        for cand in tqdm(top2, desc="RF Stage 5 (Scale to 100/200 trees)", disable=None):
            for n_est in [100, 200]:
                _eval_rf(
                    "final_refinement",
                    {
                        "n_estimators": n_est,
                        "criterion": str(cand["criterion"]),
                        "max_depth": None if cand["max_depth"] == "None" else int(cand["max_depth"]),
                        "max_features": self._parse_max_features_value(cand["max_features"]),
                        "min_samples_split": int(cand["min_samples_split"]),
                        "min_samples_leaf": int(cand["min_samples_leaf"]),
                    },
                )

        df = pd.DataFrame(rows)
        df.to_csv(self.exp_dir / "random_forest_cv_results.csv", index=False)

        rf_candidates = df[df["max_features"] != "all"]
        best_pool = rf_candidates if len(rf_candidates) > 0 else df
        best_row = best_pool.loc[best_pool["cv_macro_f1_mean"].idxmax()]
        best_params = {
            "n_estimators": int(best_row["n_estimators"]),
            "criterion": str(best_row["criterion"]),
            "max_depth": None if best_row["max_depth"] == "None" else int(best_row["max_depth"]),
            "max_features": self._parse_max_features_value(best_row["max_features"]),
            "min_samples_split": int(best_row["min_samples_split"]),
            "min_samples_leaf": int(best_row["min_samples_leaf"]),
            "bootstrap": True,
            "oob_score": True,
            "voting": "soft",
            "n_jobs": 8,
            "random_state": self.seed,
        }
        logger.info(
            "Best Random Forest: n=%d, depth=%s, mf=%s, crit=%s, split=%d, leaf=%d | CV Macro-F1=%.4f ± %.4f | unique_configs=%d",
            best_params["n_estimators"],
            best_params["max_depth"],
            best_params["max_features"],
            best_params["criterion"],
            best_params["min_samples_split"],
            best_params["min_samples_leaf"],
            best_row["cv_macro_f1_mean"],
            best_row["cv_macro_f1_std"],
            int((~df["is_cached"]).sum()),
        )
        return best_params, df

    # ------------------------------------------------------------------
    # 5. Deep Learning MLP Tuning (PyTorch GPU/CPU, Staged Sensitivity + Final Refinement)
    # ------------------------------------------------------------------
    def tune_mlp(self) -> Tuple[Dict[str, Any], pd.DataFrame]:
        logger.info("=== [5/5] Tuning PyTorch Deep Learning MLP (5-Fold Stratified CV) ===")
        tcfg = self.cfg["mlp"]["tuning"]
        base = dict(self.cfg["mlp"]["baseline"])
        rows: List[Dict[str, Any]] = []
        cv_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        def _eval_mlp(group: str, label: str, p: Dict[str, Any]) -> Dict[str, Any]:
            full_p = {
                "input_dim": len(self.feature_names),
                "hidden_dims": list(p["hidden_dims"]),
                "num_classes": len(self.class_names),
                "activation": str(p["activation"]),
                "dropout": float(p["dropout"]),
                "lr": float(p["lr"]),
                "batch_size": int(p["batch_size"]),
                "epochs": int(p["epochs"]),
                "optimizer": str(p["optimizer"]),
                "weight_decay": float(p.get("weight_decay", 0.0)),
                "patience": int(p.get("patience", tcfg["patience"])),
                "use_scheduler": True,
                "random_state": self.seed,
            }
            cache_key = (
                tuple(full_p["hidden_dims"]),
                full_p["activation"],
                full_p["dropout"],
                full_p["lr"],
                full_p["batch_size"],
                full_p["epochs"],
                full_p["optimizer"],
                full_p["weight_decay"],
                full_p["patience"],
            )
            cached = cv_cache.get(cache_key)
            if cached is not None:
                res = dict(cached)
                is_cached = True
            else:
                res = self._run_cv(
                    lambda prm: BeanMLPClassifier(**prm),
                    full_p,
                    use_scaled=True,
                )
                cv_cache[cache_key] = dict(res)
                is_cached = False

            row = {
                "config_id": len(rows) + 1,
                "experiment_group": group,
                "label": label,
                "hidden_dims": str(full_p["hidden_dims"]),
                "activation": full_p["activation"],
                "dropout": full_p["dropout"],
                "lr": full_p["lr"],
                "batch_size": full_p["batch_size"],
                "epochs": full_p["epochs"],
                "optimizer": full_p["optimizer"],
                "weight_decay": full_p["weight_decay"],
                "patience": full_p["patience"],
                "is_cached": is_cached,
                **res,
            }
            rows.append(row)
            return row

        # Stage 1: Architecture comparison (MLP-1, MLP-2, MLP-3, MLP-4)
        for arch_name, hdims in tqdm(tcfg["architectures"].items(), desc="MLP Stage 1 (Architectures)", disable=None):
            p = {**base, "hidden_dims": hdims}
            _eval_mlp("architecture_sweep", arch_name, p)

        # Stage 2: Learning Rate sweep
        for lr in tqdm(tcfg["learning_rates"], desc="MLP Stage 2 (Learning Rate)", disable=None):
            _eval_mlp("lr_sweep", f"lr={lr}", {**base, "lr": lr})

        # Stage 3: Batch Size sweep
        for bs in tqdm(tcfg["batch_sizes"], desc="MLP Stage 3 (Batch Size)", disable=None):
            _eval_mlp("batch_size_sweep", f"bs={bs}", {**base, "batch_size": bs})

        # Stage 4: Optimizer sweep
        for opt in tqdm(tcfg["optimizers"], desc="MLP Stage 4 (Optimizer)", disable=None):
            opt_lr = 0.01 if opt == "sgd" else base["lr"]
            opt_wd = 1e-4 if opt == "adamw" else 0.0
            _eval_mlp("optimizer_sweep", f"opt={opt}", {**base, "optimizer": opt, "lr": opt_lr, "weight_decay": opt_wd})

        # Stage 5: Activation sweep
        for act in tqdm(tcfg["activations"], desc="MLP Stage 5 (Activation)", disable=None):
            _eval_mlp("activation_sweep", f"act={act}", {**base, "activation": act})

        # Stage 6: Dropout sweep
        for dr in tqdm(tcfg["dropouts"], desc="MLP Stage 6 (Dropout)", disable=None):
            _eval_mlp("dropout_sweep", f"drop={dr}", {**base, "dropout": dr})

        # Stage 7: Epochs sweep (20, 50, 100, 200)
        for ep in tqdm(tcfg["epochs_list"], desc="MLP Stage 7 (Epochs)", disable=None):
            _eval_mlp("epochs_sweep", f"ep={ep}", {**base, "epochs": ep, "patience": base["patience"]})

        # Stage 8: Final Refinement combining compatible top individual choices
        df_so_far = pd.DataFrame(rows)
        best_arch_str = df_so_far[df_so_far["experiment_group"] == "architecture_sweep"].sort_values(
            "cv_macro_f1_mean", ascending=False
        ).iloc[0]["label"]
        best_arch = tcfg["architectures"][best_arch_str]
        best_act = str(
            df_so_far[df_so_far["experiment_group"] == "activation_sweep"]
            .sort_values("cv_macro_f1_mean", ascending=False)
            .iloc[0]["activation"]
        )
        best_drop = float(
            df_so_far[df_so_far["experiment_group"] == "dropout_sweep"]
            .sort_values("cv_macro_f1_mean", ascending=False)
            .iloc[0]["dropout"]
        )

        refined_candidates = [
            ("refined_combo_1", {**base, "hidden_dims": best_arch, "lr": 0.001, "batch_size": 32, "optimizer": "adam", "activation": best_act, "dropout": best_drop, "epochs": 150, "patience": 20}),
            ("refined_combo_2", {**base, "hidden_dims": [128, 64, 32], "lr": 0.001, "batch_size": 32, "optimizer": "adamw", "weight_decay": 1e-4, "activation": best_act, "dropout": 0.0, "epochs": 150, "patience": 20}),
            ("refined_combo_3", {**base, "hidden_dims": [256, 128, 64, 32], "lr": 0.001, "batch_size": 64, "optimizer": "adamw", "weight_decay": 1e-4, "activation": best_act, "dropout": 0.1, "epochs": 150, "patience": 20}),
            ("refined_combo_4", {**base, "hidden_dims": [128, 64, 32], "lr": 0.01, "batch_size": 64, "optimizer": "sgd", "activation": best_act, "dropout": 0.0, "epochs": 150, "patience": 20}),
        ]
        for lbl, cand_p in tqdm(refined_candidates, desc="MLP Stage 8 (Final Refinement)", disable=None):
            _eval_mlp("final_refinement", lbl, cand_p)

        df = pd.DataFrame(rows)
        df.to_csv(self.exp_dir / "mlp_cv_results.csv", index=False)

        best_row = df.loc[df["cv_macro_f1_mean"].idxmax()]
        import ast

        best_params = {
            "input_dim": len(self.feature_names),
            "hidden_dims": ast.literal_eval(str(best_row["hidden_dims"])),
            "num_classes": len(self.class_names),
            "activation": str(best_row["activation"]),
            "dropout": float(best_row["dropout"]),
            "lr": float(best_row["lr"]),
            "batch_size": int(best_row["batch_size"]),
            "epochs": int(best_row["epochs"]),
            "optimizer": str(best_row["optimizer"]),
            "weight_decay": float(best_row["weight_decay"]),
            "patience": int(best_row["patience"]),
            "use_scheduler": True,
            "random_state": self.seed,
        }
        logger.info(
            "Best MLP: %s | CV Macro-F1=%.4f ± %.4f | CV Acc=%.4f | unique_configs=%d",
            {k: v for k, v in best_params.items() if k not in ("input_dim", "num_classes", "use_scheduler")},
            best_row["cv_macro_f1_mean"],
            best_row["cv_macro_f1_std"],
            best_row["cv_acc_mean"],
            int((~df["is_cached"]).sum()),
        )
        return best_params, df

    # ------------------------------------------------------------------
    # 6. Final Training, Independent Test Evaluation, and Learning Curves
    # ------------------------------------------------------------------
    def _fit_and_test(
        self,
        model_key: str,
        model: Any,
        use_scaled: bool,
        save_filename: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
        X_tr = self.X_train_scaled if use_scaled else self.X_train_raw
        X_te = self.X_test_scaled if use_scaled else self.X_test_raw

        t0 = time.perf_counter()
        model.fit(X_tr, self.y_train)
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = model.predict(X_te)
        infer_time = time.perf_counter() - t0

        # Score matrix for ROC-AUC OvR
        if hasattr(model, "decision_function"):
            y_score = model.decision_function(X_te)
        else:
            y_score = model.predict_proba(X_te)

        saved_path = None
        if save_filename is not None:
            saved_path = model.save(self.models_dir / save_filename)

        model_size_mb = measure_model_size_mb(model, saved_path)

        metrics = evaluate_predictions(
            self.y_test,
            y_pred,
            self.class_names,
            y_score=y_score,
            train_time_sec=train_time,
            inference_time_sec=infer_time,
            memory_mb=model_size_mb,
            model_size_mb=model_size_mb,
        )
        roc_curves = compute_roc_curves_ovr(self.y_test, y_score, self.class_names)

        logger.info(format_classification_summary(metrics, model_key))
        return model, metrics, roc_curves

    def compute_learning_curves(self, best_configs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compute Train vs Validation Macro-F1 learning curves across 20%..100% of training fold."""
        logger.info("=== Computing Learning Curves for all 5 Best Models ===")
        fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
        fd = self.fold_data[0]  # Held-out Fold 0 validation (never Test Set!)
        y_tr_full = fd["y_tr"]
        y_va = fd["y_va"]

        # Stratified subsampling helper
        from sklearn.model_selection import StratifiedShuffleSplit

        def _subsample(frac: float) -> np.ndarray:
            if frac >= 1.0:
                return np.arange(len(y_tr_full))
            sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=self.seed)
            idx, _ = next(sss.split(np.zeros(len(y_tr_full)), y_tr_full))
            return idx

        builders: Dict[str, Tuple[bool, Callable[[], Any]]] = {
            "KNN": (True, lambda: CustomKNNClassifier(**best_configs["KNN"])),
            "SVM": (True, lambda: CustomSVMClassifier(**best_configs["SVM"])),
            "Decision Tree": (False, lambda: CustomDecisionTreeClassifier(**best_configs["Decision Tree"])),
            "Random Forest": (False, lambda: CustomRandomForestClassifier(**best_configs["Random Forest"])),
            "MLP": (True, lambda: BeanMLPClassifier(**best_configs["MLP"])),
        }

        curves: Dict[str, Any] = {"fractions": fractions, "train_sizes": [], "models": {}}
        sample_indices = [_subsample(f) for f in fractions]
        curves["train_sizes"] = [int(len(ix)) for ix in sample_indices]

        for name, (use_sc, make_fn) in tqdm(builders.items(), desc="Learning Curves", disable=None):
            X_tr_all = fd["X_tr_scaled"] if use_sc else fd["X_tr_raw"]
            X_va = fd["X_va_scaled"] if use_sc else fd["X_va_raw"]
            tr_f1s, va_f1s = [], []
            for ix in sample_indices:
                clf = make_fn()
                # MLP uses an inner holdout from this training subset for early
                # stopping; the outer validation fold is kept for scoring only.
                clf.fit(X_tr_all[ix], y_tr_full[ix])
                tr_pred = clf.predict(X_tr_all[ix])
                va_pred = clf.predict(X_va)
                tr_f1s.append(float(f1_score(y_tr_full[ix], tr_pred, average="macro", zero_division=0)))
                va_f1s.append(float(f1_score(y_va, va_pred, average="macro", zero_division=0)))
            curves["models"][name] = {"train_macro_f1": tr_f1s, "val_macro_f1": va_f1s}

        save_json(curves, self.metrics_dir / "learning_curves.json")
        return curves

    def run_all_experiments(self) -> Dict[str, Any]:
        """Run full 5-model tuning, baseline vs tuned Test evaluation, and persist all artifacts."""
        t_total = time.perf_counter()

        # 1. Tune all 5 models via 5-Fold Stratified CV on Training Set ONLY
        best_knn, df_knn = self.tune_knn()
        best_svm, df_svm = self.tune_svm()
        best_dt, df_dt = self.tune_decision_tree()
        best_rf, df_rf = self.tune_random_forest()
        best_mlp, df_mlp = self.tune_mlp()

        best_configs = {
            "KNN": best_knn,
            "SVM": best_svm,
            "Decision Tree": best_dt,
            "Random Forest": best_rf,
            "MLP": best_mlp,
        }
        save_json(best_configs, self.metrics_dir / "best_hyperparameters.json")

        # Extract CV summary (mean ± std Macro-F1 & Accuracy) for best configs
        def _best_cv_row(
            df: pd.DataFrame,
            group_filter: Optional[str] = None,
            require_converged: bool = False,
            exclude_bagging_all: bool = False,
        ) -> Dict[str, Any]:
            sub = df[df["experiment_group"] == group_filter] if group_filter else df
            if require_converged and "cv_converged_rate" in sub.columns:
                conv_sub = sub[sub["cv_converged_rate"] >= 0.95]
                if len(conv_sub) > 0:
                    sub = conv_sub
            if exclude_bagging_all and "max_features" in sub.columns:
                rf_sub = sub[sub["max_features"].astype(str) != "all"]
                if len(rf_sub) > 0:
                    sub = rf_sub
            r = sub.loc[sub["cv_macro_f1_mean"].idxmax()]
            n_unique = int((~df["is_cached"]).sum()) if "is_cached" in df.columns else int(len(df))
            return {
                "cv_acc_mean": float(r["cv_acc_mean"]),
                "cv_acc_std": float(r["cv_acc_std"]),
                "cv_macro_f1_mean": float(r["cv_macro_f1_mean"]),
                "cv_macro_f1_std": float(r["cv_macro_f1_std"]),
                "n_configs_tested": n_unique,
                "n_sweep_rows": int(len(df)),
            }

        cv_best_summary = {
            "KNN": _best_cv_row(df_knn, group_filter="grid_scaled"),
            "SVM": _best_cv_row(df_svm, require_converged=True),
            "Decision Tree": _best_cv_row(df_dt),
            "Random Forest": _best_cv_row(df_rf, exclude_bagging_all=True),
            "MLP": _best_cv_row(df_mlp),
        }

        # 2. Evaluate Baseline (default) models on Independent Test Set (for Before vs After table)
        logger.info("=== Evaluating Baseline (Untuned) Models on Independent Test Set ===")
        baseline_specs = [
            ("KNN", CustomKNNClassifier(**self.cfg["knn"]["baseline"]), True),
            ("SVM", CustomSVMClassifier(**{**self.cfg["svm"]["baseline"], "n_jobs": 4}), True),
            ("Decision Tree", CustomDecisionTreeClassifier(**{**self.cfg["decision_tree"]["baseline"], "random_state": self.seed}), False),
            ("Random Forest", CustomRandomForestClassifier(**{**self.cfg["random_forest"]["baseline"], "n_jobs": 8, "random_state": self.seed}), False),
            ("MLP", BeanMLPClassifier(**{**self.cfg["mlp"]["baseline"], "input_dim": len(self.feature_names), "num_classes": len(self.class_names), "random_state": self.seed}), True),
        ]
        baseline_results: Dict[str, Any] = {}
        for name, clf, use_sc in baseline_specs:
            _, m, _ = self._fit_and_test(f"{name} (Baseline)", clf, use_sc, save_filename=None)
            baseline_results[name] = m

        # 3. Train final models from the Train split and evaluate ONCE on the independent Test Set.
        # MLP reserves an internal stratified holdout for early stopping.
        logger.info("=== Training Final Tuned Models & Evaluating on Independent Test Set ===")
        final_specs = [
            ("KNN", CustomKNNClassifier(**best_knn), True, "knn_best.joblib"),
            ("SVM", CustomSVMClassifier(**best_svm), True, "svm_best.joblib"),
            ("Decision Tree", CustomDecisionTreeClassifier(**best_dt), False, "decision_tree_best.joblib"),
            ("Random Forest", CustomRandomForestClassifier(**best_rf), False, "random_forest_best.joblib"),
            ("MLP", BeanMLPClassifier(**best_mlp), True, "mlp_best.pt"),
        ]

        tuned_results: Dict[str, Any] = {}
        roc_data: Dict[str, Any] = {}
        trained_models: Dict[str, Any] = {}
        extra_diagnostics: Dict[str, Any] = {}

        for name, clf, use_sc, fname in final_specs:
            model_fitted, metrics, roc_c = self._fit_and_test(f"{name} (Tuned)", clf, use_sc, save_filename=fname)
            trained_models[name] = model_fitted
            tuned_results[name] = metrics
            roc_data[name] = roc_c

        # Collect rich model-specific diagnostics (Feature Importance, SVM SVs, DT depth/text, RF OOB, MLP history)
        dt_model: CustomDecisionTreeClassifier = trained_models["Decision Tree"]
        rf_model: CustomRandomForestClassifier = trained_models["Random Forest"]
        svm_model: CustomSVMClassifier = trained_models["SVM"]
        mlp_model: BeanMLPClassifier = trained_models["MLP"]

        extra_diagnostics["SVM"] = svm_model.get_training_diagnostics()
        extra_diagnostics["Decision Tree"] = {
            "tree_depth": dt_model.tree_depth_,
            "n_nodes": dt_model.n_nodes_,
            "n_leaves": dt_model.n_leaves_,
            "feature_importances": {
                f: float(v) for f, v in zip(self.feature_names, dt_model.feature_importances_)
            },
            "tree_text_preview": dt_model.export_text(self.feature_names, self.class_names, max_depth=3),
        }
        extra_diagnostics["Random Forest"] = {
            "oob_score": rf_model.oob_score_,
            "feature_importances_mean": {
                f: float(v) for f, v in zip(self.feature_names, rf_model.feature_importances_)
            },
            "feature_importances_std": {
                f: float(v) for f, v in zip(self.feature_names, rf_model.feature_importances_std_)
            },
        }
        extra_diagnostics["MLP"] = {
            "device": mlp_model.device_str,
            "n_parameters": mlp_model.count_parameters(),
            "best_epoch": mlp_model.best_epoch_,
            "total_epochs_ran": len(mlp_model.history_.get("train_loss", [])),
            "best_val_loss": mlp_model.best_val_loss_,
            "best_val_macro_f1": mlp_model.best_val_macro_f1_,
            "history": mlp_model.history_,
        }

        # 4. Learning Curves
        learning_curves = self.compute_learning_curves(best_configs)

        # 5. Export Summary Tables (CSV) and Consolidated JSON
        model_order = ["KNN", "SVM", "Decision Tree", "Random Forest", "MLP"]

        # Main Comparison Table (Section 14)
        main_rows = []
        before_after_rows = []
        per_class_rows = []

        for mname in model_order:
            tm = tuned_results[mname]
            bm = baseline_results[mname]
            cvm = cv_best_summary[mname]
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
            before_after_rows.append(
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
            for cname in self.class_names:
                pc = tm["per_class"][cname]
                per_class_rows.append(
                    {
                        "Thuật toán": mname,
                        "Giống đậu": cname,
                        "Precision": pc["precision"],
                        "Recall": pc["recall"],
                        "F1-Score": pc["f1_score"],
                        "Support": pc["support"],
                    }
                )

        pd.DataFrame(main_rows).to_csv(self.tables_dir / "model_comparison_summary.csv", index=False)
        pd.DataFrame(before_after_rows).to_csv(self.tables_dir / "before_after_tuning.csv", index=False)
        pd.DataFrame(per_class_rows).to_csv(self.tables_dir / "per_class_performance.csv", index=False)

        fi_df = pd.DataFrame(
            {
                "Feature": self.feature_names,
                "Decision_Tree_Importance": dt_model.feature_importances_,
                "Random_Forest_Importance": rf_model.feature_importances_,
                "Random_Forest_Std": rf_model.feature_importances_std_,
            }
        ).sort_values("Random_Forest_Importance", ascending=False)
        fi_df.to_csv(self.tables_dir / "feature_importance.csv", index=False)

        consolidated = {
            "total_experiment_wall_time_sec": float(time.perf_counter() - t_total),
            "class_names": self.class_names,
            "feature_names": self.feature_names,
            "cv_best_summary": cv_best_summary,
            "best_hyperparameters": best_configs,
            "baseline_test_results": baseline_results,
            "tuned_test_results": tuned_results,
            "extra_diagnostics": extra_diagnostics,
        }
        save_json(consolidated, self.metrics_dir / "final_experiment_results.json")
        save_json(roc_data, self.metrics_dir / "roc_curves_ovr.json")

        logger.info(
            "ALL 5 MODEL EXPERIMENTS COMPLETED in %.1f seconds!",
            consolidated["total_experiment_wall_time_sec"],
        )
        return consolidated

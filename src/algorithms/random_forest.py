"""From-scratch Random Forest classifier built on CustomDecisionTreeClassifier."""

from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal, Optional, Tuple, Union
import numpy as np

from .base import BaseClassifier
from .decision_tree import CustomDecisionTreeClassifier


class CustomRandomForestClassifier(BaseClassifier):
    """Random Forest ensemble built entirely on CustomDecisionTreeClassifier.

    Implements:
    - Bootstrap Sampling (Bagging).
    - Random Feature Selection at each split (sqrt, log2, all).
    - Parallel training of independent decision trees.
    - Majority Voting and Probability Averaging.
    - Out-of-Bag (OOB) accuracy & Macro-F1 evaluation.
    - Aggregated Mean Decrease in Impurity (MDI) Feature Importance (mean & std).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        criterion: Literal["gini", "entropy"] = "gini",
        max_depth: Optional[int] = None,
        max_features: Optional[Union[int, float, Literal["sqrt", "log2", "all"]]] = "sqrt",
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        bootstrap: bool = True,
        oob_score: bool = True,
        voting: Literal["hard", "soft"] = "soft",
        n_jobs: int = 4,
        random_state: Optional[int] = 42,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")
        if voting not in ("hard", "soft"):
            raise ValueError("voting must be 'hard' or 'soft'.")

        self.n_estimators = int(n_estimators)
        self.criterion = criterion
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.bootstrap = bool(bootstrap)
        self.oob_score = bool(oob_score)
        self.voting = voting
        self.n_jobs = int(n_jobs)
        self.random_state = random_state

        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.n_features_: int = 0
        self.estimators_: List[CustomDecisionTreeClassifier] = []
        self.feature_importances_: Optional[np.ndarray] = None
        self.feature_importances_std_: Optional[np.ndarray] = None
        self.oob_score_: Optional[float] = None
        self.oob_decision_function_: Optional[np.ndarray] = None

    @staticmethod
    def bootstrap_sample_indices(
        n_samples: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate bootstrap sample indices and complementary Out-of-Bag (OOB) indices."""
        in_bag = rng.integers(0, n_samples, size=n_samples)
        in_bag_mask = np.zeros(n_samples, dtype=bool)
        in_bag_mask[in_bag] = True
        oob_indices = np.where(~in_bag_mask)[0]
        return in_bag, oob_indices

    def _fit_single_tree(
        self, X: np.ndarray, y_encoded: np.ndarray, tree_seed: int
    ) -> Tuple[CustomDecisionTreeClassifier, np.ndarray]:
        rng = np.random.default_rng(tree_seed)
        n_samples = X.shape[0]
        if self.bootstrap:
            in_bag, oob_idx = self.bootstrap_sample_indices(n_samples, rng)
            X_sub = X[in_bag]
            y_sub = y_encoded[in_bag]
        else:
            X_sub = X
            y_sub = y_encoded
            oob_idx = np.array([], dtype=np.int64)

        tree = CustomDecisionTreeClassifier(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=tree_seed,
        )
        tree.fit(X_sub, y_sub)
        return tree, oob_idx

    def _align_tree_proba(
        self, tree: CustomDecisionTreeClassifier, X: np.ndarray
    ) -> np.ndarray:
        """Align a tree's class probabilities to the full forest class set."""
        raw_proba = tree.predict_proba(X)
        if tree.classes_ is not None and len(tree.classes_) == self.n_classes_:
            return raw_proba
        aligned = np.zeros((X.shape[0], self.n_classes_), dtype=np.float64)
        if tree.classes_ is not None:
            for col_i, cls_id in enumerate(tree.classes_):
                aligned[:, int(cls_id)] = raw_proba[:, col_i]
        return aligned

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "CustomRandomForestClassifier":
        """Train an ensemble of independent decision trees with bagging and random features."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        n_samples, self.n_features_ = X_arr.shape
        self.classes_, y_encoded = np.unique(y_arr, return_inverse=True)
        self.n_classes_ = len(self.classes_)

        master_rng = np.random.default_rng(self.random_state)
        tree_seeds = master_rng.integers(0, 2**31 - 1, size=self.n_estimators).tolist()

        if self.n_jobs > 1 and self.n_estimators > 1:
            workers = min(self.n_jobs, self.n_estimators)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(
                    ex.map(lambda s: self._fit_single_tree(X_arr, y_encoded, s), tree_seeds)
                )
        else:
            results = [self._fit_single_tree(X_arr, y_encoded, s) for s in tree_seeds]

        self.estimators_ = [r[0] for r in results]
        oob_lists = [r[1] for r in results]

        # Aggregate feature importances across trees
        imp_matrix = np.vstack([t.feature_importances_ for t in self.estimators_])
        mean_imp = np.mean(imp_matrix, axis=0)
        imp_sum = float(np.sum(mean_imp))
        self.feature_importances_ = (mean_imp / imp_sum) if imp_sum > 0 else mean_imp
        self.feature_importances_std_ = np.std(imp_matrix, axis=0)

        # Out-of-Bag evaluation
        if self.bootstrap and self.oob_score:
            oob_proba_sum = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
            oob_counts = np.zeros(n_samples, dtype=np.int64)
            for tree, oob_idx in zip(self.estimators_, oob_lists):
                if len(oob_idx) == 0:
                    continue
                oob_proba_sum[oob_idx] += self._align_tree_proba(tree, X_arr[oob_idx])
                oob_counts[oob_idx] += 1

            valid = oob_counts > 0
            oob_df = np.zeros_like(oob_proba_sum)
            oob_df[valid] = oob_proba_sum[valid] / oob_counts[valid, np.newaxis]
            self.oob_decision_function_ = oob_df
            if np.any(valid):
                oob_preds = np.argmax(oob_df[valid], axis=1)
                self.oob_score_ = float(np.mean(oob_preds == y_encoded[valid]))
            else:
                self.oob_score_ = None
        else:
            self.oob_score_ = None
            self.oob_decision_function_ = None

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Aggregate predicted class probabilities by averaging across all trees."""
        if not self.estimators_ or self.classes_ is None:
            raise RuntimeError("Random Forest must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        proba_sum = np.zeros((X_arr.shape[0], self.n_classes_), dtype=np.float64)
        for tree in self.estimators_:
            proba_sum += self._align_tree_proba(tree, X_arr)
        return proba_sum / float(len(self.estimators_))

    def predict_majority_vote(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using explicit Hard Majority Voting across trees."""
        if not self.estimators_ or self.classes_ is None:
            raise RuntimeError("Random Forest must be fitted before predicting.")
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples = X_arr.shape[0]
        votes = np.zeros((n_samples, self.n_classes_), dtype=np.int64)
        for tree in self.estimators_:
            tree_preds = tree.predict(X_arr)
            for i in range(n_samples):
                votes[i, int(tree_preds[i])] += 1

        # Tie-breaking via soft averaged probabilities when vote counts tie
        avg_probas = self.predict_proba(X_arr)
        final_encoded = np.empty(n_samples, dtype=np.int64)
        for i in range(n_samples):
            max_v = np.max(votes[i])
            tied = np.where(votes[i] == max_v)[0]
            if len(tied) == 1:
                final_encoded[i] = tied[0]
            else:
                final_encoded[i] = tied[int(np.argmax(avg_probas[i, tied]))]
        return self.classes_[final_encoded]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using configured voting mechanism ('soft' or 'hard')."""
        assert self.classes_ is not None
        if self.voting == "hard":
            return self.predict_majority_vote(X)
        probas = self.predict_proba(X)
        return self.classes_[np.argmax(probas, axis=1)]

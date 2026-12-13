"""From-scratch CART Decision Tree classifier for multiclass classification."""

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, Union
import numpy as np

from .base import BaseClassifier


@dataclass
class TreeNode:
    """Node structure for a binary CART Decision Tree (internal node or leaf node)."""

    n_samples: int
    class_counts: np.ndarray
    proba: np.ndarray
    predicted_class: int
    impurity: float
    depth: int
    feature_idx: Optional[int] = None
    threshold: Optional[float] = None
    impurity_decrease: float = 0.0
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class CustomDecisionTreeClassifier(BaseClassifier):
    """Multiclass Decision Tree (CART) implemented completely from scratch with NumPy.

    Supports:
    - Gini Impurity and Shannon Entropy (Information Gain).
    - Exact vectorized best feature & threshold search.
    - Stopping criteria: max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease.
    - Random feature subsampling (max_features) for Random Forest integration.
    - Leaf class probability estimates and Mean Decrease in Impurity (MDI) Feature Importance.
    """

    def __init__(
        self,
        criterion: Literal["gini", "entropy"] = "gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[Union[int, float, Literal["sqrt", "log2", "all"]]] = None,
        min_impurity_decrease: float = 0.0,
        random_state: Optional[int] = None,
    ) -> None:
        if criterion not in ("gini", "entropy"):
            raise ValueError(f"Unsupported criterion: {criterion}. Use 'gini' or 'entropy'.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2.")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.random_state = random_state

        self.root_: Optional[TreeNode] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.n_features_: int = 0
        self.n_samples_train_: int = 0
        self.feature_importances_: Optional[np.ndarray] = None
        self.tree_depth_: int = 0
        self.n_nodes_: int = 0
        self.n_leaves_: int = 0

    @staticmethod
    def gini_impurity(counts: np.ndarray) -> float:
        """Compute Gini impurity: 1 - sum_k p_k^2 from class counts."""
        counts_arr = np.asarray(counts, dtype=np.float64)
        total = np.sum(counts_arr)
        if total <= 0.0:
            return 0.0
        probs = counts_arr / total
        return float(1.0 - np.sum(probs * probs))

    @staticmethod
    def entropy(counts: np.ndarray) -> float:
        """Compute Shannon entropy (base 2): -sum_{p_k > 0} p_k log2(p_k)."""
        counts_arr = np.asarray(counts, dtype=np.float64)
        total = np.sum(counts_arr)
        if total <= 0.0:
            return 0.0
        probs = counts_arr / total
        nonzero = probs[probs > 0.0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    @classmethod
    def impurity_from_counts(cls, counts: np.ndarray, criterion: str) -> float:
        """Dispatch impurity metric by criterion name."""
        if criterion == "gini":
            return cls.gini_impurity(counts)
        if criterion == "entropy":
            return cls.entropy(counts)
        raise ValueError(f"Unknown criterion: {criterion}")

    @classmethod
    def information_gain(
        cls,
        parent_counts: np.ndarray,
        left_counts: np.ndarray,
        right_counts: np.ndarray,
        criterion: str = "entropy",
    ) -> float:
        """Compute impurity reduction (Information Gain for entropy, Gini Gain for gini)."""
        n_parent = float(np.sum(parent_counts))
        n_left = float(np.sum(left_counts))
        n_right = float(np.sum(right_counts))
        if n_parent <= 0.0 or n_left <= 0.0 or n_right <= 0.0:
            return 0.0
        parent_imp = cls.impurity_from_counts(parent_counts, criterion)
        left_imp = cls.impurity_from_counts(left_counts, criterion)
        right_imp = cls.impurity_from_counts(right_counts, criterion)
        weighted_child = (n_left / n_parent) * left_imp + (n_right / n_parent) * right_imp
        return float(parent_imp - weighted_child)

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.max_features
        if mf is None or mf == "all":
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, int):
            return max(1, min(mf, n_features))
        if isinstance(mf, float):
            return max(1, min(int(mf * n_features), n_features))
        raise ValueError(f"Invalid max_features: {mf}")

    def _vectorized_impurity(self, counts_2d: np.ndarray, totals: np.ndarray) -> np.ndarray:
        """Compute Gini or Entropy across a 2D array of candidate splits (m, n_classes)."""
        probs = counts_2d / totals[:, np.newaxis]
        if self.criterion == "gini":
            return 1.0 - np.sum(probs * probs, axis=1)
        # Entropy with safe log2 for zero probabilities
        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where(probs > 0.0, np.log2(probs), 0.0)
        return -np.sum(probs * log_p, axis=1)

    def _find_best_split(
        self,
        X: np.ndarray,
        y_encoded: np.ndarray,
        parent_counts: np.ndarray,
        parent_impurity: float,
        rng: np.random.Generator,
    ) -> Tuple[Optional[int], Optional[float], float]:
        """Find best (feature_idx, threshold, gain) across candidate features using vectorized scans."""
        n_samples, n_features = X.shape
        if n_samples < 2 * self.min_samples_leaf:
            return None, None, 0.0

        k_feats = self._resolve_max_features(n_features)
        if k_feats < n_features:
            feature_indices = rng.choice(n_features, size=k_feats, replace=False)
        else:
            feature_indices = np.arange(n_features)

        best_gain = -1.0
        best_feat: Optional[int] = None
        best_thresh: Optional[float] = None

        min_leaf = self.min_samples_leaf
        row_idx = np.arange(n_samples)
        left_sizes = np.arange(1, n_samples, dtype=np.float64)
        right_sizes = float(n_samples) - left_sizes
        size_valid = (left_sizes >= min_leaf) & (right_sizes >= min_leaf)

        for feat_idx in feature_indices:
            col = X[:, feat_idx]
            order = np.argsort(col)
            col_sorted = col[order]

            # Skip constant feature
            if col_sorted[0] == col_sorted[-1]:
                continue

            # Candidate split positions strictly between distinct consecutive values
            diff_mask = col_sorted[:-1] != col_sorted[1:]
            valid_mask = diff_mask & size_valid
            if not np.any(valid_mask):
                continue

            y_sorted = y_encoded[order]
            # Cumulative class counts for all prefix splits
            one_hot = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
            one_hot[row_idx, y_sorted] = 1.0
            cum_counts = np.cumsum(one_hot, axis=0)[:-1]

            valid_idx = np.where(valid_mask)[0]
            left_c = cum_counts[valid_idx]
            right_c = parent_counts[np.newaxis, :] - left_c
            n_l = left_sizes[valid_idx]
            n_r = right_sizes[valid_idx]

            left_imp = self._vectorized_impurity(left_c, n_l)
            right_imp = self._vectorized_impurity(right_c, n_r)
            gains = parent_impurity - ((n_l / n_samples) * left_imp + (n_r / n_samples) * right_imp)

            local_best_pos = int(np.argmax(gains))
            local_best_gain = float(gains[local_best_pos])

            if local_best_gain > best_gain + 1e-12:
                split_i = int(valid_idx[local_best_pos])
                best_gain = local_best_gain
                best_feat = int(feat_idx)
                best_thresh = float(0.5 * (col_sorted[split_i] + col_sorted[split_i + 1]))

        if best_feat is None or best_gain <= self.min_impurity_decrease + 1e-12:
            return None, None, 0.0
        return best_feat, best_thresh, best_gain

    def _build_tree(
        self,
        X: np.ndarray,
        y_encoded: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        raw_importances: np.ndarray,
    ) -> TreeNode:
        """Recursively build CART tree nodes."""
        n_samples = len(y_encoded)
        counts = np.bincount(y_encoded, minlength=self.n_classes_).astype(np.float64)
        proba = counts / float(n_samples)
        predicted_class = int(np.argmax(counts))
        impurity = self.impurity_from_counts(counts, self.criterion)

        self.n_nodes_ += 1
        if depth > self.tree_depth_:
            self.tree_depth_ = depth

        # Stopping conditions
        reached_max_depth = self.max_depth is not None and depth >= self.max_depth
        if (
            impurity <= 1e-12
            or reached_max_depth
            or n_samples < self.min_samples_split
            or n_samples < 2 * self.min_samples_leaf
        ):
            self.n_leaves_ += 1
            return TreeNode(
                n_samples=n_samples,
                class_counts=counts,
                proba=proba,
                predicted_class=predicted_class,
                impurity=impurity,
                depth=depth,
            )

        best_feat, best_thresh, best_gain = self._find_best_split(
            X, y_encoded, counts, impurity, rng
        )
        if best_feat is None or best_thresh is None:
            self.n_leaves_ += 1
            return TreeNode(
                n_samples=n_samples,
                class_counts=counts,
                proba=proba,
                predicted_class=predicted_class,
                impurity=impurity,
                depth=depth,
            )

        # Accumulate weighted impurity decrease for MDI Feature Importance
        weighted_decrease = (float(n_samples) / float(self.n_samples_train_)) * best_gain
        raw_importances[best_feat] += weighted_decrease

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        left_child = self._build_tree(
            X[left_mask], y_encoded[left_mask], depth + 1, rng, raw_importances
        )
        right_child = self._build_tree(
            X[right_mask], y_encoded[right_mask], depth + 1, rng, raw_importances
        )

        return TreeNode(
            n_samples=n_samples,
            class_counts=counts,
            proba=proba,
            predicted_class=predicted_class,
            impurity=impurity,
            depth=depth,
            feature_idx=best_feat,
            threshold=best_thresh,
            impurity_decrease=weighted_decrease,
            left=left_child,
            right=right_child,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "CustomDecisionTreeClassifier":
        """Fit CART Decision Tree on training set (X, y)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        self.n_samples_train_, self.n_features_ = X_arr.shape
        self.classes_, y_encoded = np.unique(y_arr, return_inverse=True)
        self.n_classes_ = len(self.classes_)

        self.tree_depth_ = 0
        self.n_nodes_ = 0
        self.n_leaves_ = 0

        rng = np.random.default_rng(self.random_state)
        raw_importances = np.zeros(self.n_features_, dtype=np.float64)

        self.root_ = self._build_tree(X_arr, y_encoded, 0, rng, raw_importances)
        imp_sum = float(np.sum(raw_importances))
        if imp_sum > 0.0:
            self.feature_importances_ = raw_importances / imp_sum
        else:
            self.feature_importances_ = np.zeros(self.n_features_, dtype=np.float64)
        return self

    def _predict_proba_recursive(
        self, node: TreeNode, X: np.ndarray, indices: np.ndarray, out: np.ndarray
    ) -> None:
        """Vectorized batch traversal down the decision tree."""
        if len(indices) == 0:
            return
        if node.is_leaf:
            out[indices] = node.proba
            return
        assert node.feature_idx is not None and node.threshold is not None
        assert node.left is not None and node.right is not None
        go_left = X[indices, node.feature_idx] <= node.threshold
        self._predict_proba_recursive(node.left, X, indices[go_left], out)
        self._predict_proba_recursive(node.right, X, indices[~go_left], out)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict leaf class probability distributions for X."""
        if self.root_ is None or self.classes_ is None:
            raise RuntimeError("Decision Tree must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.shape[0] == 0:
            return np.empty((0, self.n_classes_), dtype=np.float64)
        out = np.zeros((X_arr.shape[0], self.n_classes_), dtype=np.float64)
        self._predict_proba_recursive(
            self.root_, X_arr, np.arange(X_arr.shape[0], dtype=np.int64), out
        )
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for samples in X."""
        assert self.classes_ is not None
        probas = self.predict_proba(X)
        return self.classes_[np.argmax(probas, axis=1)]

    def export_text(
        self,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        max_depth: int = 4,
    ) -> str:
        """Export a human-readable text representation of the top levels of the tree."""
        if self.root_ is None:
            return "<Unfitted Decision Tree>"

        lines: List[str] = []

        def _recurse(node: TreeNode, prefix: str = "") -> None:
            cls_lbl = (
                class_names[node.predicted_class]
                if class_names is not None
                else str(node.predicted_class)
            )
            if node.is_leaf or node.depth >= max_depth:
                tag = "LEAF" if node.is_leaf else "TRUNCATED"
                lines.append(
                    f"{prefix}[{tag}] class={cls_lbl}, n={node.n_samples}, "
                    f"{self.criterion}={node.impurity:.4f}, p_max={np.max(node.proba):.3f}"
                )
                return
            assert node.feature_idx is not None and node.threshold is not None
            assert node.left is not None and node.right is not None
            fname = (
                feature_names[node.feature_idx]
                if feature_names is not None
                else f"X[{node.feature_idx}]"
            )
            lines.append(
                f"{prefix}if {fname} <= {node.threshold:.4f} "
                f"(n={node.n_samples}, {self.criterion}={node.impurity:.4f}):"
            )
            _recurse(node.left, prefix + "  ├── ")
            lines.append(f"{prefix}else ({fname} > {node.threshold:.4f}):")
            _recurse(node.right, prefix + "  └── ")

        _recurse(self.root_)
        return "\n".join(lines)

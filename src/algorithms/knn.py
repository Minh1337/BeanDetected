"""From-scratch K-Nearest Neighbors (KNN) classifier using pure NumPy."""

from typing import Literal, Optional, Tuple
import numpy as np

from .base import BaseClassifier


class CustomKNNClassifier(BaseClassifier):
    """K-Nearest Neighbors multiclass classifier implemented from scratch with NumPy.

    Supports:
    - Euclidean (L2) and Manhattan (L1) distance metrics.
    - Uniform (Majority Voting) and Distance-Weighted Voting (w = 1 / d).
    - Deterministic tie-breaking using inverse-distance weight and nearest-neighbor distance.
    - Batch-wise distance calculation to keep memory footprint bounded.
    - Probability estimation via normalized vote weights.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: Literal["euclidean", "manhattan"] = "euclidean",
        weights: Literal["uniform", "distance"] = "uniform",
        batch_size: int = 128,
        eps: float = 1e-12,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1.")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError(f"Unsupported metric: {metric}. Choose 'euclidean' or 'manhattan'.")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"Unsupported weights: {weights}. Choose 'uniform' or 'distance'.")

        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.weights = weights
        self.batch_size = int(batch_size)
        self.eps = float(eps)

        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self._X_train_sq_norm_: Optional[np.ndarray] = None

    @staticmethod
    def euclidean_distance(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Compute pairwise Euclidean (L2) distance matrix between X1 (m, d) and X2 (n, d)."""
        X1 = np.asarray(X1, dtype=np.float64)
        X2 = np.asarray(X2, dtype=np.float64)
        x1_sq = np.sum(X1 * X1, axis=1, keepdims=True)
        x2_sq = np.sum(X2 * X2, axis=1, keepdims=True).T
        dist_sq = np.maximum(0.0, x1_sq + x2_sq - 2.0 * (X1 @ X2.T))
        return np.sqrt(dist_sq)

    @staticmethod
    def manhattan_distance(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Compute pairwise Manhattan (L1) distance matrix between X1 (m, d) and X2 (n, d)."""
        X1 = np.asarray(X1, dtype=np.float64)
        X2 = np.asarray(X2, dtype=np.float64)
        return np.sum(np.abs(X1[:, np.newaxis, :] - X2[np.newaxis, :, :]), axis=2)

    def _compute_batch_distances(self, X_batch: np.ndarray) -> np.ndarray:
        """Compute distances from a query batch to X_train_."""
        assert self.X_train_ is not None
        if self.metric == "euclidean":
            assert self._X_train_sq_norm_ is not None
            batch_sq = np.sum(X_batch * X_batch, axis=1, keepdims=True)
            dist_sq = np.maximum(
                0.0,
                batch_sq + self._X_train_sq_norm_.T - 2.0 * (X_batch @ self.X_train_.T),
            )
            return np.sqrt(dist_sq)
        return self.manhattan_distance(X_batch, self.X_train_)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "CustomKNNClassifier":
        """Store training instances (lazy learner)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if len(X_arr) != len(y_arr):
            raise ValueError("X and y must have the same number of samples.")
        if self.n_neighbors > len(X_arr):
            raise ValueError("n_neighbors cannot exceed the number of training samples.")

        self.X_train_ = X_arr.copy()
        self.classes_, y_encoded = np.unique(y_arr, return_inverse=True)
        self.y_train_ = y_encoded
        self.n_classes_ = len(self.classes_)
        self._X_train_sq_norm_ = np.sum(self.X_train_ * self.X_train_, axis=1, keepdims=True)
        return self

    def _find_k_nearest(self, X_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return sorted K nearest neighbor distances and their encoded labels for a batch."""
        assert self.y_train_ is not None
        dists = self._compute_batch_distances(X_batch)
        k = self.n_neighbors
        n_train = dists.shape[1]

        if k < n_train:
            # O(N) selection of K smallest distances, then sort only those K items
            part_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
            row_idx = np.arange(dists.shape[0])[:, np.newaxis]
            k_dists = dists[row_idx, part_idx]
            order = np.argsort(k_dists, axis=1)
            sorted_idx = part_idx[row_idx, order]
            sorted_dists = k_dists[row_idx, order]
        else:
            order = np.argsort(dists, axis=1)
            row_idx = np.arange(dists.shape[0])[:, np.newaxis]
            sorted_idx = order[:, :k]
            sorted_dists = dists[row_idx, sorted_idx]

        neighbor_labels = self.y_train_[sorted_idx]
        return sorted_dists, neighbor_labels

    def _vote_batch(
        self, neighbor_dists: np.ndarray, neighbor_labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Aggregate votes and resolve ties deterministically for a batch."""
        batch_n = neighbor_dists.shape[0]
        vote_scores = np.zeros((batch_n, self.n_classes_), dtype=np.float64)
        inv_dist_scores = np.zeros((batch_n, self.n_classes_), dtype=np.float64)

        for i in range(batch_n):
            dists = neighbor_dists[i]
            labels = neighbor_labels[i]

            zero_mask = dists <= self.eps
            if np.any(zero_mask):
                # Exact match(es): dominate distance weighting
                zero_labels = labels[zero_mask]
                for lbl in zero_labels:
                    inv_dist_scores[i, lbl] += 1.0
            else:
                inv_w = 1.0 / dists
                np.add.at(inv_dist_scores[i], labels, inv_w)

            if self.weights == "uniform":
                np.add.at(vote_scores[i], labels, 1.0)
            else:
                vote_scores[i] = inv_dist_scores[i]

        # Normalize to class probabilities
        row_sums = vote_scores.sum(axis=1, keepdims=True)
        probas = np.divide(
            vote_scores,
            row_sums,
            out=np.full_like(vote_scores, 1.0 / self.n_classes_),
            where=row_sums > 0,
        )

        # Deterministic tie-breaking:
        # 1) Highest primary vote score
        # 2) Among tied classes, highest inverse-distance score (closer neighbors win)
        # 3) Among still tied classes, smallest distance to nearest neighbor of that class
        # 4) Fallback: smallest class index
        preds_encoded = np.empty(batch_n, dtype=np.int64)
        for i in range(batch_n):
            max_score = np.max(vote_scores[i])
            tied = np.where(np.isclose(vote_scores[i], max_score, rtol=1e-12, atol=1e-12))[0]
            if len(tied) == 1:
                preds_encoded[i] = tied[0]
            else:
                tied_inv = inv_dist_scores[i, tied]
                max_inv = np.max(tied_inv)
                still_tied = tied[np.isclose(tied_inv, max_inv, rtol=1e-12, atol=1e-12)]
                if len(still_tied) == 1:
                    preds_encoded[i] = still_tied[0]
                else:
                    # Pick class with smallest closest-neighbor distance
                    best_cls = still_tied[0]
                    best_min_dist = np.inf
                    labels_i = neighbor_labels[i]
                    dists_i = neighbor_dists[i]
                    for cls_idx in still_tied:
                        min_d = float(np.min(dists_i[labels_i == cls_idx]))
                        if min_d < best_min_dist - 1e-12:
                            best_min_dist = min_d
                            best_cls = cls_idx
                    preds_encoded[i] = best_cls

        return preds_encoded, probas

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities based on normalized neighbor vote weights."""
        if self.X_train_ is None or self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples = X_arr.shape[0]
        if n_samples == 0:
            return np.empty((0, self.n_classes_), dtype=np.float64)
        all_probas = np.zeros((n_samples, self.n_classes_), dtype=np.float64)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            dists, labels = self._find_k_nearest(X_arr[start:end])
            _, probas = self._vote_batch(dists, labels)
            all_probas[start:end] = probas

        return all_probas

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for samples in X."""
        if self.X_train_ is None or self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples = X_arr.shape[0]
        if n_samples == 0:
            return np.empty((0,), dtype=self.classes_.dtype)
        preds_encoded = np.empty(n_samples, dtype=np.int64)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            dists, labels = self._find_k_nearest(X_arr[start:end])
            batch_preds, _ = self._vote_batch(dists, labels)
            preds_encoded[start:end] = batch_preds

        return self.classes_[preds_encoded]

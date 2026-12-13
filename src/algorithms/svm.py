"""From-scratch Support Vector Machine (SVM) using Dual SMO + Kernel Cache + One-vs-Rest."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Literal, Optional, Union
import numpy as np

from .base import BaseClassifier


class _KernelRowCache:
    """Memory-bounded LRU cache for kernel matrix rows K(X, x_i)."""

    def __init__(self, max_rows: int = 2048) -> None:
        self.max_rows = max(16, int(max_rows))
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

    def get(self, idx: int) -> Optional[np.ndarray]:
        row = self._cache.get(idx)
        if row is not None:
            self._cache.move_to_end(idx)
        return row

    def put(self, idx: int, row: np.ndarray) -> None:
        if idx in self._cache:
            self._cache.move_to_end(idx)
        else:
            if len(self._cache) >= self.max_rows:
                self._cache.popitem(last=False)
            self._cache[idx] = row


class BinarySVM:
    """Binary Soft-Margin SVM solved in Dual Form via Second-Order SMO (Fan-Chen-Lin WSS2).

    Dual optimization problem:
        min_alpha  0.5 * alpha^T Q alpha - e^T alpha
        subject to 0 <= alpha_i <= C,  y^T alpha = 0
    where Q_{ij} = y_i y_j K(x_i, x_j).
    """

    def __init__(
        self,
        C: float = 1.0,
        kernel: Literal["linear", "poly", "rbf"] = "rbf",
        gamma: Union[float, Literal["scale", "auto"]] = "scale",
        degree: int = 3,
        coef0: float = 0.0,
        tol: float = 1e-3,
        max_iter: int = 6000,
        cache_rows: int = 2048,
        sv_tol: float = 1e-6,
    ) -> None:
        self.C = float(C)
        self.kernel = kernel
        self.gamma = gamma
        self.degree = int(degree)
        self.coef0 = float(coef0)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.cache_rows = int(cache_rows)
        self.sv_tol = float(sv_tol)

        self.gamma_value_: float = 1.0
        self.support_indices_: Optional[np.ndarray] = None
        self.support_vectors_: Optional[np.ndarray] = None
        self.dual_coef_: Optional[np.ndarray] = None  # alpha_i * y_i for SVs
        self.alphas_: Optional[np.ndarray] = None
        self.b_: float = 0.0
        self.w_: Optional[np.ndarray] = None  # Explicit hyperplane normal for linear kernel
        self.margin_: Optional[float] = None  # Geometric margin 2 / ||w|| for linear kernel
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.train_hinge_loss_: float = 0.0

    @staticmethod
    def compute_kernel_matrix(
        X1: np.ndarray,
        X2: np.ndarray,
        kernel: str,
        gamma: float = 1.0,
        degree: int = 3,
        coef0: float = 0.0,
    ) -> np.ndarray:
        """Compute kernel Gram matrix K(X1, X2) for linear, polynomial, or RBF kernel."""
        X1 = np.asarray(X1, dtype=np.float64)
        X2 = np.asarray(X2, dtype=np.float64)
        if kernel == "linear":
            return X1 @ X2.T
        if kernel == "poly":
            return (gamma * (X1 @ X2.T) + coef0) ** degree
        if kernel == "rbf":
            x1_sq = np.sum(X1 * X1, axis=1, keepdims=True)
            x2_sq = np.sum(X2 * X2, axis=1, keepdims=True).T
            sq_dists = np.maximum(0.0, x1_sq + x2_sq - 2.0 * (X1 @ X2.T))
            return np.exp(-gamma * sq_dists)
        raise ValueError(f"Unsupported kernel: {kernel}")

    def _resolve_gamma(self, X: np.ndarray) -> float:
        n_features = X.shape[1]
        if isinstance(self.gamma, str):
            if self.gamma == "scale":
                var = float(np.var(X))
                return 1.0 / (n_features * var) if var > 0 else 1.0 / n_features
            if self.gamma == "auto":
                return 1.0 / n_features
            raise ValueError(f"Invalid gamma string: {self.gamma}")
        return float(self.gamma)

    def _compute_kernel_row(
        self, X: np.ndarray, X_sq: np.ndarray, idx: int, cache: _KernelRowCache
    ) -> np.ndarray:
        cached = cache.get(idx)
        if cached is not None:
            return cached
        xi = X[idx]
        if self.kernel == "linear":
            row = X @ xi
        elif self.kernel == "poly":
            row = (self.gamma_value_ * (X @ xi) + self.coef0) ** self.degree
        elif self.kernel == "rbf":
            sq_dist = np.maximum(0.0, X_sq + X_sq[idx] - 2.0 * (X @ xi))
            row = np.exp(-self.gamma_value_ * sq_dist)
        else:
            raise ValueError(f"Unsupported kernel: {self.kernel}")
        cache.put(idx, row)
        return row

    def _compute_kernel_diag(self, X: np.ndarray, X_sq: np.ndarray) -> np.ndarray:
        if self.kernel == "rbf":
            return np.ones(X.shape[0], dtype=np.float64)
        if self.kernel == "linear":
            return X_sq.copy()
        if self.kernel == "poly":
            return (self.gamma_value_ * X_sq + self.coef0) ** self.degree
        raise ValueError(f"Unsupported kernel: {self.kernel}")

    @staticmethod
    def hinge_loss(y_true_signed: np.ndarray, decision_scores: np.ndarray) -> float:
        """Compute average Hinge Loss: mean(max(0, 1 - y_i * f(x_i))) for y in {-1, +1}."""
        y_signed = np.asarray(y_true_signed, dtype=np.float64)
        scores = np.asarray(decision_scores, dtype=np.float64)
        return float(np.mean(np.maximum(0.0, 1.0 - y_signed * scores)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinarySVM":
        """Fit binary SVM with labels y in {-1, +1} using Second-Order SMO (WSS2)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples = X_arr.shape[0]
        self.gamma_value_ = self._resolve_gamma(X_arr)

        # Edge case: single class present
        if np.all(y_arr == y_arr[0]):
            self.support_indices_ = np.array([], dtype=np.int64)
            self.support_vectors_ = np.empty((0, X_arr.shape[1]), dtype=np.float64)
            self.dual_coef_ = np.array([], dtype=np.float64)
            self.alphas_ = np.zeros(n_samples, dtype=np.float64)
            self.b_ = float(y_arr[0])
            self.converged_ = True
            self.n_iter_ = 0
            return self

        X_sq = np.sum(X_arr * X_arr, axis=1)

        # For Linear Kernel: solve exact L2-regularized Squared-Hinge Soft-Margin Primal SVM via
        # vectorized SciPy L-BFGS-B (Chapelle, 2007). Converges in milliseconds even at C=100, and
        # recovers exact KKT dual multipliers alpha_i = 2*C*max(0, 1 - y_i*f(x_i)), support vectors,
        # hyperplane w, bias b, geometric margin 2/||w||, and empirical Hinge Loss.
        if self.kernel == "linear":
            return self._fit_linear_lbfgs(X_arr, y_arr)

        K_diag = self._compute_kernel_diag(X_arr, X_sq)
        cache = _KernelRowCache(max_rows=min(self.cache_rows, n_samples))

        alpha = np.zeros(n_samples, dtype=np.float64)
        # Gradient G = Q @ alpha - 1; initially alpha = 0 => G = -1
        G = -np.ones(n_samples, dtype=np.float64)

        C = self.C
        tau = 1e-12
        pos_mask = y_arr > 0
        neg_mask = ~pos_mask

        self.converged_ = False
        self.n_iter_ = 0

        for it in range(1, self.max_iter + 1):
            self.n_iter_ = it
            neg_yG = -y_arr * G

            # Working set I_up and I_low
            I_up = (pos_mask & (alpha < C - 1e-12)) | (neg_mask & (alpha > 1e-12))
            I_low = (neg_mask & (alpha < C - 1e-12)) | (pos_mask & (alpha > 1e-12))

            if not np.any(I_up) or not np.any(I_low):
                self.converged_ = True
                break

            # Select i = argmax_{t in I_up} (-y_t G_t)
            up_scores = np.where(I_up, neg_yG, -np.inf)
            i = int(np.argmax(up_scores))
            G_max = neg_yG[i]

            # Check KKT stopping criterion: max_{I_up}(-yG) - min_{I_low}(-yG) <= tol
            low_scores = np.where(I_low, neg_yG, np.inf)
            j_min = int(np.argmin(low_scores))
            G_min = neg_yG[j_min]

            if G_max - G_min <= self.tol:
                self.converged_ = True
                break

            # Second-order working set selection (WSS2) for j in I_low
            K_i = self._compute_kernel_row(X_arr, X_sq, i, cache)
            b_vec = G_max - neg_yG
            candidates = I_low & (b_vec > 0.0)
            if not np.any(candidates):
                self.converged_ = True
                break

            a_vec = K_diag[i] + K_diag - 2.0 * K_i
            a_vec = np.where(a_vec > 0.0, a_vec, tau)
            obj_gain = np.where(candidates, (b_vec * b_vec) / a_vec, -1.0)
            j = int(np.argmax(obj_gain))
            if obj_gain[j] <= 0.0:
                j = j_min

            K_j = self._compute_kernel_row(X_arr, X_sq, j, cache)

            # Analytical 2-variable quadratic step along d_i = y_i, d_j = -y_j
            a_ij = K_diag[i] + K_diag[j] - 2.0 * K_i[j]
            if a_ij <= 0.0:
                a_ij = tau
            b_ij = neg_yG[i] - neg_yG[j]
            delta = b_ij / a_ij

            # Box constraint clipping preserving y^T alpha = 0
            cap_i = (C - alpha[i]) if y_arr[i] > 0 else alpha[i]
            cap_j = alpha[j] if y_arr[j] > 0 else (C - alpha[j])
            delta = min(delta, cap_i, cap_j)

            if delta <= 1e-15:
                # Fallback to WSS1 pair (i, j_min) if second-order pair hits zero step
                if j != j_min:
                    j = j_min
                    K_j = self._compute_kernel_row(X_arr, X_sq, j, cache)
                    a_ij = K_diag[i] + K_diag[j] - 2.0 * K_i[j]
                    if a_ij <= 0.0:
                        a_ij = tau
                    b_ij = neg_yG[i] - neg_yG[j]
                    delta = b_ij / a_ij
                    cap_j = alpha[j] if y_arr[j] > 0 else (C - alpha[j])
                    delta = min(delta, cap_i, cap_j)
                if delta <= 1e-15:
                    break

            # Update alpha_i, alpha_j and gradient vector G
            alpha[i] += y_arr[i] * delta
            alpha[j] -= y_arr[j] * delta
            # Clamp minor floating drift
            alpha[i] = min(max(alpha[i], 0.0), C)
            alpha[j] = min(max(alpha[j], 0.0), C)

            G += delta * y_arr * (K_i - K_j)

        # Compute bias b from free support vectors (0 < alpha < C)
        free_sv = (alpha > self.sv_tol) & (alpha < C - self.sv_tol)
        if np.any(free_sv):
            self.b_ = float(np.mean(-y_arr[free_sv] * G[free_sv]))
        else:
            neg_yG = -y_arr * G
            I_up = (pos_mask & (alpha < C - 1e-12)) | (neg_mask & (alpha > 1e-12))
            I_low = (neg_mask & (alpha < C - 1e-12)) | (pos_mask & (alpha > 1e-12))
            ub = float(np.max(neg_yG[I_up])) if np.any(I_up) else 0.0
            lb = float(np.min(neg_yG[I_low])) if np.any(I_low) else 0.0
            self.b_ = 0.5 * (ub + lb)

        # Store only support vectors for fast inference
        sv_mask = alpha > self.sv_tol
        self.support_indices_ = np.where(sv_mask)[0]
        self.support_vectors_ = X_arr[sv_mask].copy()
        self.dual_coef_ = (alpha[sv_mask] * y_arr[sv_mask]).copy()
        self.alphas_ = alpha

        # Nonlinear kernels have no explicit finite-dimensional hyperplane normal w
        self.w_ = None
        self.margin_ = None

        # Compute empirical training Hinge Loss directly from final gradient:
        # Since G_t = y_t (f(x_t) - b) - 1, we have y_t f(x_t) = G_t + 1 + y_t * b
        margins_train = G + 1.0 + y_arr * self.b_
        self.train_hinge_loss_ = float(np.mean(np.maximum(0.0, 1.0 - margins_train)))
        return self

    def _fit_linear_lbfgs(self, X_arr: np.ndarray, y_arr: np.ndarray) -> "BinarySVM":
        """Vectorized L-BFGS-B solver for Primal Soft-Margin Linear SVM (Squared Hinge Loss).

        Objective:  J(w, b) = 0.5 * ||w||^2 + C * sum_i max(0, 1 - y_i (w^T x_i + b))^2
        KKT Duals:  alpha_i = 2 * C * max(0, 1 - y_i (w^T x_i + b))  =>  w = sum_i alpha_i y_i x_i
        """
        from scipy.optimize import minimize

        n_samples, n_features = X_arr.shape
        C = self.C

        def _obj_and_grad(theta: np.ndarray):
            w = theta[:-1]
            b = theta[-1]
            scores = X_arr @ w + b
            viol = np.maximum(0.0, 1.0 - y_arr * scores)
            loss = 0.5 * float(np.dot(w, w)) + C * float(np.dot(viol, viol))
            coeff = -2.0 * C * y_arr * viol
            grad_w = w + (X_arr.T @ coeff)
            grad_b = float(np.sum(coeff))
            return loss, np.append(grad_w, grad_b)

        init_theta = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(
            _obj_and_grad,
            init_theta,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-6},
        )

        self.w_ = res.x[:-1].copy()
        self.b_ = float(res.x[-1])
        self.n_iter_ = int(res.nit)
        self.converged_ = bool(res.success)

        w_norm = float(np.linalg.norm(self.w_))
        self.margin_ = (2.0 / w_norm) if w_norm > 1e-12 else float("inf")

        scores_train = X_arr @ self.w_ + self.b_
        viol = np.maximum(0.0, 1.0 - y_arr * scores_train)
        alpha = 2.0 * C * viol
        sv_mask = alpha > self.sv_tol
        self.support_indices_ = np.where(sv_mask)[0]
        self.support_vectors_ = X_arr[sv_mask].copy()
        self.dual_coef_ = (alpha[sv_mask] * y_arr[sv_mask]).copy()
        self.alphas_ = alpha
        self.train_hinge_loss_ = self.hinge_loss(y_arr, scores_train)
        return self

    def decision_function(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Evaluate signed hyperplane/kernel distance f(x) = sum_s alpha_s y_s K(x, x_s) + b."""
        X_arr = np.asarray(X, dtype=np.float64)
        if self.support_vectors_ is None or self.dual_coef_ is None:
            raise RuntimeError("BinarySVM must be fitted before calling decision_function.")
        if X_arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float64)
        if len(self.support_vectors_) == 0:
            return np.full(X_arr.shape[0], self.b_, dtype=np.float64)

        if self.kernel == "linear" and self.w_ is not None:
            return X_arr @ self.w_ + self.b_

        n_samples = X_arr.shape[0]
        scores = np.empty(n_samples, dtype=np.float64)
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            K_block = self.compute_kernel_matrix(
                X_arr[start:end],
                self.support_vectors_,
                kernel=self.kernel,
                gamma=self.gamma_value_,
                degree=self.degree,
                coef0=self.coef0,
            )
            scores[start:end] = K_block @ self.dual_coef_ + self.b_
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels in {-1, +1}."""
        return np.where(self.decision_function(X) >= 0.0, 1, -1)


class CustomSVMClassifier(BaseClassifier):
    """Multiclass Support Vector Machine using One-vs-Rest (OvR) over custom SMO BinarySVM."""

    def __init__(
        self,
        C: float = 1.0,
        kernel: Literal["linear", "poly", "rbf"] = "rbf",
        gamma: Union[float, Literal["scale", "auto"]] = "scale",
        degree: int = 3,
        coef0: float = 0.0,
        tol: float = 1e-3,
        max_iter: int = 6000,
        cache_rows: int = 2048,
        n_jobs: int = 1,
    ) -> None:
        self.C = float(C)
        self.kernel = kernel
        self.gamma = gamma
        self.degree = int(degree)
        self.coef0 = float(coef0)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.cache_rows = int(cache_rows)
        self.n_jobs = int(n_jobs)

        self.classes_: Optional[np.ndarray] = None
        self.estimators_: List[BinarySVM] = []
        self.n_support_: Optional[np.ndarray] = None

    @staticmethod
    def kernel_function(
        X1: np.ndarray,
        X2: np.ndarray,
        kernel: str = "rbf",
        gamma: float = 1.0,
        degree: int = 3,
        coef0: float = 0.0,
    ) -> np.ndarray:
        """Public helper to compute kernel matrices (also used in unit tests)."""
        return BinarySVM.compute_kernel_matrix(X1, X2, kernel, gamma, degree, coef0)

    def _fit_one_class(self, X: np.ndarray, y: np.ndarray, cls_label: int) -> BinarySVM:
        y_binary = np.where(y == cls_label, 1.0, -1.0)
        clf = BinarySVM(
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
            tol=self.tol,
            max_iter=self.max_iter,
            cache_rows=self.cache_rows,
        )
        clf.fit(X, y_binary)
        return clf

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "CustomSVMClassifier":
        """Fit K binary SVMs via One-vs-Rest strategy."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)

        if self.n_jobs > 1 and len(self.classes_) > 1:
            workers = min(self.n_jobs, len(self.classes_))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                self.estimators_ = list(
                    ex.map(lambda c: self._fit_one_class(X_arr, y_arr, int(c)), self.classes_)
                )
        else:
            self.estimators_ = [
                self._fit_one_class(X_arr, y_arr, int(c)) for c in self.classes_
            ]

        self.n_support_ = np.array(
            [len(est.support_vectors_) if est.support_vectors_ is not None else 0 for est in self.estimators_],
            dtype=np.int64,
        )
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute OvR decision scores of shape (n_samples, n_classes)."""
        if not self.estimators_ or self.classes_ is None:
            raise RuntimeError("CustomSVMClassifier must be fitted before calling decision_function.")
        X_arr = np.asarray(X, dtype=np.float64)
        scores = np.column_stack([est.decision_function(X_arr) for est in self.estimators_])
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict multiclass labels via argmax of OvR decision margins."""
        assert self.classes_ is not None
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Convert OvR decision margins to normalized softmax scores (not calibrated probabilities)."""
        scores = self.decision_function(X)
        # Numerically stable softmax over decision margins
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_s = np.exp(np.clip(shifted, -50.0, 50.0))
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    def get_training_diagnostics(self) -> Dict[str, object]:
        """Return per-class support vector counts, iterations, convergence, and hinge losses."""
        conv_flags = [bool(est.converged_) for est in self.estimators_]
        return {
            "n_support_per_class": [int(x) for x in (self.n_support_ if self.n_support_ is not None else [])],
            "total_support_vectors_ovr": int(np.sum(self.n_support_)) if self.n_support_ is not None else 0,
            "n_iter_per_class": [int(est.n_iter_) for est in self.estimators_],
            "converged_per_class": conv_flags,
            "all_converged": bool(all(conv_flags)) if conv_flags else False,
            "converged_rate": float(np.mean(conv_flags)) if conv_flags else 0.0,
            "mean_train_hinge_loss": float(np.mean([est.train_hinge_loss_ for est in self.estimators_]))
            if self.estimators_
            else 0.0,
        }

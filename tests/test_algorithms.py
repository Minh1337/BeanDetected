"""Comprehensive Unit Tests for all 4 from-scratch ML algorithms and PyTorch MLP."""

from pathlib import Path
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.algorithms import (
    BeanMLPClassifier,
    BinarySVM,
    CustomDecisionTreeClassifier,
    CustomKNNClassifier,
    CustomRandomForestClassifier,
    CustomSVMClassifier,
)


# ---------------------------------------------------------------------------
# 1. KNN Unit Tests
# ---------------------------------------------------------------------------
def test_knn_distance_functions() -> None:
    X1 = np.array([[0.0, 0.0], [1.0, 2.0]])
    X2 = np.array([[3.0, 4.0], [1.0, 2.0]])

    euclid = CustomKNNClassifier.euclidean_distance(X1, X2)
    assert np.allclose(euclid, [[5.0, np.sqrt(5.0)], [np.sqrt(8.0), 0.0]], atol=1e-10)

    manh = CustomKNNClassifier.manhattan_distance(X1, X2)
    assert np.allclose(manh, [[7.0, 3.0], [4.0, 0.0]], atol=1e-10)


def test_knn_majority_weighted_and_tie_breaking() -> None:
    # Construct points where K=2 gives a 1-1 vote tie: class 1 is closer (dist 0.1) than class 0 (dist 1.0)
    X_train = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 0.0], [5.0, 5.0]])
    y_train = np.array([0, 1, 0, 2])
    X_query = np.array([[0.12, 0.0]])  # nearest: idx 1 (class 1, d=0.02), idx 0 (class 0, d=0.12)

    knn_uniform = CustomKNNClassifier(n_neighbors=2, metric="euclidean", weights="uniform")
    knn_uniform.fit(X_train, y_train)
    pred_u = knn_uniform.predict(X_query)
    proba_u = knn_uniform.predict_proba(X_query)
    # Tie-breaker picks class 1 because its neighbor is strictly closer
    assert pred_u[0] == 1
    assert np.allclose(proba_u.sum(axis=1), 1.0)

    knn_dist = CustomKNNClassifier(n_neighbors=3, metric="manhattan", weights="distance")
    knn_dist.fit(X_train, y_train)
    assert knn_dist.predict(X_query)[0] == 1
    assert np.allclose(knn_dist.predict_proba(X_query).sum(axis=1), 1.0)


def test_knn_matches_sklearn() -> None:
    X, y = make_classification(
        n_samples=240, n_features=6, n_informative=5, n_redundant=0, n_classes=3, random_state=42
    )
    X = StandardScaler().fit_transform(X)
    X_tr, y_tr = X[:180], y[:180]
    X_te = X[180:]

    for metric in ("euclidean", "manhattan"):
        for weights in ("uniform", "distance"):
            custom = CustomKNNClassifier(n_neighbors=5, metric=metric, weights=weights).fit(X_tr, y_tr)
            sk = KNeighborsClassifier(n_neighbors=5, metric=metric, weights=weights).fit(X_tr, y_tr)
            agreement = float(np.mean(custom.predict(X_te) == sk.predict(X_te)))
            assert agreement >= 0.98, f"KNN mismatch for {metric}/{weights}: agreement={agreement}"


# ---------------------------------------------------------------------------
# 2. SVM Unit Tests
# ---------------------------------------------------------------------------
def test_svm_kernel_functions() -> None:
    X1 = np.array([[1.0, 2.0], [3.0, 0.0]])
    X2 = np.array([[1.0, 2.0], [0.0, 1.0]])

    K_lin = CustomSVMClassifier.kernel_function(X1, X2, kernel="linear")
    assert np.allclose(K_lin, [[5.0, 2.0], [3.0, 0.0]])

    K_poly = CustomSVMClassifier.kernel_function(X1, X2, kernel="poly", gamma=0.5, degree=2, coef0=1.0)
    expected_poly = (0.5 * (X1 @ X2.T) + 1.0) ** 2
    assert np.allclose(K_poly, expected_poly)

    K_rbf = CustomSVMClassifier.kernel_function(X1, X2, kernel="rbf", gamma=0.5)
    assert np.isclose(K_rbf[0, 0], 1.0)
    assert np.isclose(K_rbf[0, 1], np.exp(-0.5 * ((1 - 0) ** 2 + (2 - 1) ** 2)))


def test_svm_hinge_loss_and_linear_margin() -> None:
    y_true = np.array([1.0, 1.0, -1.0, -1.0])
    scores = np.array([1.5, 0.5, -2.0, 0.2])
    # Losses: max(0, -0.5)=0, max(0, 0.5)=0.5, max(0, -1)=0, max(0, 1.2)=1.2 -> mean = 0.425
    assert np.isclose(BinarySVM.hinge_loss(y_true, scores), 0.425, atol=1e-10)

    # Linearly separable binary dataset
    rng = np.random.default_rng(42)
    X_pos = rng.normal(loc=2.5, scale=0.4, size=(40, 2))
    X_neg = rng.normal(loc=-2.5, scale=0.4, size=(40, 2))
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * 40 + [-1] * 40)

    bsvm = BinarySVM(C=10.0, kernel="linear", max_iter=1000).fit(X, y)
    assert bsvm.w_ is not None and bsvm.margin_ is not None and bsvm.margin_ > 0
    assert len(bsvm.support_vectors_) > 0
    assert accuracy_score(y, bsvm.predict(X)) == 1.0


def test_svm_multiclass_matches_sklearn() -> None:
    X, y = make_classification(
        n_samples=250, n_features=6, n_informative=5, n_redundant=0, n_classes=3, random_state=7
    )
    X = StandardScaler().fit_transform(X)
    X_tr, y_tr = X[:180], y[:180]
    X_te, y_te = X[180:], y[180:]

    for kernel in ("linear", "rbf", "poly"):
        custom = CustomSVMClassifier(C=1.0, kernel=kernel, gamma="scale", degree=3, max_iter=1500).fit(X_tr, y_tr)
        sk = SVC(C=1.0, kernel=kernel, gamma="scale", degree=3, decision_function_shape="ovr").fit(X_tr, y_tr)
        acc_custom = accuracy_score(y_te, custom.predict(X_te))
        acc_sk = accuracy_score(y_te, sk.predict(X_te))
        probas = custom.predict_proba(X_te)
        assert probas.shape == (len(X_te), 3)
        assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-6)
        assert abs(acc_custom - acc_sk) <= 0.12, f"SVM {kernel}: custom={acc_custom:.3f}, sk={acc_sk:.3f}"


# ---------------------------------------------------------------------------
# 3. Decision Tree Unit Tests
# ---------------------------------------------------------------------------
def test_decision_tree_gini_entropy_information_gain() -> None:
    # Pure node
    assert np.isclose(CustomDecisionTreeClassifier.gini_impurity(np.array([10, 0])), 0.0)
    assert np.isclose(CustomDecisionTreeClassifier.entropy(np.array([10, 0])), 0.0)

    # 50-50 binary split
    assert np.isclose(CustomDecisionTreeClassifier.gini_impurity(np.array([5, 5])), 0.5)
    assert np.isclose(CustomDecisionTreeClassifier.entropy(np.array([5, 5])), 1.0)

    # Perfect split gives full Information Gain = 1.0
    ig = CustomDecisionTreeClassifier.information_gain(
        np.array([5, 5]), np.array([5, 0]), np.array([0, 5]), criterion="entropy"
    )
    assert np.isclose(ig, 1.0)


def test_decision_tree_stopping_conditions_and_sklearn_parity() -> None:
    X, y = make_classification(
        n_samples=300, n_features=8, n_informative=5, n_redundant=1, n_classes=3, random_state=42
    )
    X_tr, y_tr = X[:220], y[:220]
    X_te, y_te = X[220:], y[220:]

    # Max depth stopping condition
    dt_d3 = CustomDecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_split=10, min_samples_leaf=5)
    dt_d3.fit(X_tr, y_tr)
    assert dt_d3.tree_depth_ <= 3
    assert dt_d3.feature_importances_ is not None
    assert np.isclose(np.sum(dt_d3.feature_importances_), 1.0, atol=1e-6)

    # Compare against sklearn DecisionTreeClassifier
    for crit in ("gini", "entropy"):
        custom = CustomDecisionTreeClassifier(criterion=crit, max_depth=6, random_state=42).fit(X_tr, y_tr)
        sk = DecisionTreeClassifier(criterion=crit, max_depth=6, random_state=42).fit(X_tr, y_tr)
        acc_c = accuracy_score(y_te, custom.predict(X_te))
        acc_s = accuracy_score(y_te, sk.predict(X_te))
        assert abs(acc_c - acc_s) <= 0.06, f"DT {crit}: custom={acc_c:.3f}, sk={acc_s:.3f}"


# ---------------------------------------------------------------------------
# 4. Random Forest Unit Tests
# ---------------------------------------------------------------------------
def test_random_forest_bootstrap_and_aggregation() -> None:
    rng = np.random.default_rng(42)
    in_bag, oob = CustomRandomForestClassifier.bootstrap_sample_indices(1000, rng)
    assert len(in_bag) == 1000
    # Theoretical OOB ratio is (1 - 1/N)^N ≈ e^-1 ≈ 0.368
    oob_ratio = len(oob) / 1000.0
    assert 0.30 <= oob_ratio <= 0.44
    assert len(np.intersect1d(in_bag, oob)) == 0

    X, y = make_classification(
        n_samples=260, n_features=10, n_informative=6, n_classes=3, random_state=42
    )
    rf = CustomRandomForestClassifier(
        n_estimators=20, max_depth=8, max_features="sqrt", oob_score=True, random_state=42, n_jobs=2
    ).fit(X[:200], y[:200])

    assert len(rf.estimators_) == 20
    assert rf.oob_score_ is not None and 0.5 <= rf.oob_score_ <= 1.0
    assert rf.feature_importances_ is not None and np.isclose(rf.feature_importances_.sum(), 1.0)

    probas = rf.predict_proba(X[200:])
    preds_soft = rf.predict(X[200:])
    preds_hard = rf.predict_majority_vote(X[200:])
    assert probas.shape == (60, 3)
    assert np.allclose(probas.sum(axis=1), 1.0)
    assert float(np.mean(preds_soft == preds_hard)) >= 0.85


# ---------------------------------------------------------------------------
# 5. Deep Learning MLP Unit Tests
# ---------------------------------------------------------------------------
def test_mlp_io_shapes_training_and_save_load(tmp_path: Path) -> None:
    X, y = make_classification(
        n_samples=210, n_features=16, n_informative=10, n_classes=7, n_clusters_per_class=1, random_state=42
    )
    X = StandardScaler().fit_transform(X)

    mlp = BeanMLPClassifier(
        input_dim=16,
        hidden_dims=[64, 32],
        num_classes=7,
        activation="relu",
        dropout=0.2,
        lr=1e-2,
        batch_size=32,
        epochs=15,
        patience=10,
        random_state=42,
    )
    mlp.fit(X[:170], y[:170])
    probas = mlp.predict_proba(X[170:])
    preds = mlp.predict(X[170:])
    assert probas.shape == (40, 7)
    assert preds.shape == (40,)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)
    assert len(mlp.history_["train_loss"]) >= 1

    # Save & reload consistency check
    ckpt = tmp_path / "mlp_test.pt"
    mlp.save(ckpt)
    loaded = BeanMLPClassifier.load(ckpt)
    assert np.array_equal(preds, loaded.predict(X[170:]))
    assert np.allclose(probas, loaded.predict_proba(X[170:]), atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Model Persistence & Deterministic Consistency across all 4 ML Models
# ---------------------------------------------------------------------------
def test_all_ml_models_save_load_consistency(tmp_path: Path) -> None:
    X, y = make_classification(
        n_samples=160, n_features=6, n_informative=4, n_classes=3, random_state=123
    )
    X = StandardScaler().fit_transform(X)
    X_tr, y_tr, X_te = X[:120], y[:120], X[120:]

    models = [
        ("knn", CustomKNNClassifier(n_neighbors=5)),
        ("svm", CustomSVMClassifier(C=1.0, kernel="rbf", max_iter=500)),
        ("dt", CustomDecisionTreeClassifier(max_depth=5, random_state=42)),
        ("rf", CustomRandomForestClassifier(n_estimators=10, max_depth=5, random_state=42, n_jobs=2)),
    ]
    for name, model in models:
        model.fit(X_tr, y_tr)
        p1 = model.predict(X_te)
        pr1 = model.predict_proba(X_te)

        path = tmp_path / f"{name}.joblib"
        model.save(path)
        reloaded = type(model).load(path)
        p2 = reloaded.predict(X_te)
        pr2 = reloaded.predict_proba(X_te)

        assert np.array_equal(p1, p2), f"{name} prediction changed after save/load"
        assert np.allclose(pr1, pr2, atol=1e-10), f"{name} proba changed after save/load"


def test_empty_input_and_diagnostics_edge_cases() -> None:
    """Verify empty batch safety across all 5 models, SVM convergence diagnostics, and RF feature diversity."""
    X, y = make_classification(
        n_samples=150, n_features=6, n_informative=4, n_redundant=0, n_classes=3, random_state=99
    )
    # Append an exact monotonic duplicate of feature 0 to verify RF subsampling gives both non-zero importance
    X_aug = np.column_stack([X, X[:, 0] * 2.0 + 1.0])
    X_sc = StandardScaler().fit_transform(X_aug)
    X_empty = np.empty((0, X_sc.shape[1]), dtype=np.float64)

    models = [
        CustomKNNClassifier(n_neighbors=5),
        CustomSVMClassifier(C=1.0, kernel="rbf", max_iter=2000),
        CustomDecisionTreeClassifier(max_depth=5, random_state=42),
        CustomRandomForestClassifier(n_estimators=20, max_depth=6, max_features="sqrt", random_state=42, n_jobs=2),
        BeanMLPClassifier(input_dim=X_sc.shape[1], hidden_dims=[32], num_classes=3, epochs=5, patience=5, random_state=42),
    ]
    for model in models:
        model.fit(X_sc, y)
        preds_empty = model.predict(X_empty)
        probas_empty = model.predict_proba(X_empty)
        assert preds_empty.shape == (0,)
        assert probas_empty.shape == (0, 3)

    svm_diag = models[1].get_training_diagnostics()
    assert svm_diag["all_converged"] is True
    assert svm_diag["converged_rate"] == 1.0

    rf_imp = models[3].feature_importances_
    assert rf_imp is not None
    assert rf_imp[0] > 0.0 and rf_imp[-1] > 0.0

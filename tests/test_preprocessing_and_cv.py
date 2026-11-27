"""Unit tests for data preprocessing (zero leakage) and OpenCV feature extraction."""

import numpy as np
import pandas as pd

from src.feature_extraction import BeanImageFeatureExtractor, generate_synthetic_demo_image
from src.preprocessing import DataPreprocessor
from src.training.experiment_runner import ExperimentRunner


def test_cv_keeps_outer_validation_out_of_mlp_fit() -> None:
    """The CV scoring fold must not be passed to fit for early stopping."""

    class TrainOnlyClassifier:
        def fit(self, X: np.ndarray, y: np.ndarray) -> "TrainOnlyClassifier":
            self.fit_size = len(X)
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.zeros(len(X), dtype=np.int64)

    runner = object.__new__(ExperimentRunner)
    runner.seed = 42
    runner.fold_data = [
        {
            "X_tr_scaled": np.array([[0.0], [1.0], [2.0], [3.0]]),
            "X_va_scaled": np.array([[4.0], [5.0]]),
            "y_tr": np.array([0, 1, 0, 1]),
            "y_va": np.array([0, 1]),
        }
    ]

    model = TrainOnlyClassifier()
    runner._run_cv(lambda _: model, {}, use_scaled=True)

    assert model.fit_size == 4


def test_processed_splits_no_leakage_and_stratification() -> None:
    (
        X_train_raw,
        X_test_raw,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        folds,
        preprocessor,
    ) = DataPreprocessor.load_processed_data()

    # Shapes & feature count
    assert X_train_raw.shape[1] == 16
    assert X_test_raw.shape[1] == 16
    assert len(folds) == 5

    # 80/20 split check
    total = len(y_train) + len(y_test)
    assert abs(len(y_train) / total - 0.80) < 0.005
    assert abs(len(y_test) / total - 0.20) < 0.005

    # Stratified class proportions match within 0.2%
    tr_props = np.bincount(y_train) / len(y_train)
    te_props = np.bincount(y_test) / len(y_test)
    assert np.allclose(tr_props, te_props, atol=0.003)

    # Zero exact duplicate rows shared across Train and Test
    tr_set = set(map(tuple, np.round(X_train_raw, 8)))
    te_set = set(map(tuple, np.round(X_test_raw, 8)))
    assert len(tr_set.intersection(te_set)) == 0

    # StandardScaler fitted strictly on Train -> Train mean ≈ 0, std ≈ 1
    assert np.allclose(np.mean(X_train_scaled, axis=0), 0.0, atol=1e-10)
    assert np.allclose(np.std(X_train_scaled, axis=0), 1.0, atol=1e-10)

    # Preprocessor transform matches saved scaled test
    re_scaled = preprocessor.transform_features(X_test_raw, scale=True)
    assert np.allclose(re_scaled, X_test_scaled, atol=1e-10)


def test_opencv_feature_extraction_on_synthetic_calibrated_image() -> None:
    sample_means = {
        "BOMBAY": {"MajorAxisLength": 593.0, "MinorAxisLength": 374.0},
        "SEKER": {"MajorAxisLength": 251.0, "MinorAxisLength": 201.0},
        "HOROZ": {"MajorAxisLength": 372.0, "MinorAxisLength": 184.0},
    }
    img, scale_factor = generate_synthetic_demo_image(sample_means, scale_down=0.5)
    extractor = BeanImageFeatureExtractor(
        min_contour_area=300, background_mode="dark", pixel_scale_factor=scale_factor
    )
    mask, beans = extractor.extract_from_image(img)
    assert mask.shape[:2] == img.shape[:2]
    assert len(beans) == 3
    for b in beans:
        assert b.feature_vector.shape == (16,)
        assert np.all(np.isfinite(b.feature_vector))
        assert b.features["AspectRation"] >= 1.0
        assert 0.0 <= b.features["Eccentricity"] <= 1.0
        assert 0.0 < b.features["Solidity"] <= 1.01


def test_opencv_watershed_dense_touching_bright_beans() -> None:
    """Verify auto polarity & Watershed splits touching bright beans instead of segmenting dark gaps."""
    import cv2

    # Build a synthetic dense pile of 9 bright beans touching each other and the frame border
    canvas = np.full((300, 300, 3), (35, 35, 35), dtype=np.uint8)
    centers = [
        (50, 50), (150, 50), (250, 50),
        (50, 150), (150, 150), (250, 150),
        (50, 250), (150, 250), (250, 250),
    ]
    for cx, cy in centers:
        cv2.ellipse(canvas, (cx, cy), (54, 42), 15, 0, 360, (230, 226, 215), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx, cy), (54, 42), 15, 0, 360, (90, 88, 82), 2, cv2.LINE_AA)

    extractor = BeanImageFeatureExtractor(min_contour_area=300, background_mode="auto", separate_touching=None)
    mask, beans = extractor.extract_from_image(canvas)
    assert extractor.last_used_watershed_ is True
    assert "Nền tối / hạt sáng" in extractor.last_detected_mode_
    # Should detect the bright beans (not tiny dark triangular gaps!)
    assert 6 <= len(beans) <= 12
    assert float(np.median([b.raw_area for b in beans])) > 2500.0


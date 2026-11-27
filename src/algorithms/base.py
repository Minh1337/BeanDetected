"""Base abstract classifier interface for all models in the project."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Union
import joblib
import numpy as np


class BaseClassifier(ABC):
    """Unified OOP interface for custom ML algorithms and Deep Learning MLP."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "BaseClassifier":
        """Train the classifier on feature matrix X and integer labels y."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for samples in X."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probability estimates for samples in X."""

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute classification accuracy."""
        preds = self.predict(X)
        return float(np.mean(preds == np.asarray(y)))

    def get_params(self) -> Dict[str, Any]:
        """Return model hyperparameters."""
        return {
            k: v
            for k, v in self.__dict__.items()
            if not k.endswith("_") and not k.startswith("_")
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Serialize model to disk via joblib."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BaseClassifier":
        """Load serialized model from disk."""
        return joblib.load(path)

"""JSON, filesystem, and memory/model-size measurement helpers."""

import io
import json
import os
from pathlib import Path
from typing import Any, Optional, Union
import joblib
import numpy as np


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure a directory exists and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder supporting NumPy scalars, arrays, and Path objects."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def save_json(data: Any, path: Union[str, Path]) -> Path:
    """Save a Python object to a UTF-8 JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, cls=_NumpyEncoder)
    return p


def load_json(path: Union[str, Path]) -> Any:
    """Load JSON data from file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def measure_memory_mb() -> float:
    """Return current process RSS memory usage in megabytes."""
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        return float(proc.memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def measure_model_size_mb(model: Any, saved_path: Optional[Union[str, Path]] = None) -> float:
    """Measure exact serialized model footprint in megabytes (fair across ML and PyTorch models)."""
    if saved_path is not None:
        p = Path(saved_path)
        if p.exists():
            return float(p.stat().st_size) / (1024.0 * 1024.0)

    buf = io.BytesIO()
    if hasattr(model, "model_") and hasattr(model, "save"):
        import torch

        payload = {
            "state_dict": model.model_.state_dict() if model.model_ is not None else None,
            "classes_": model.classes_.tolist() if getattr(model, "classes_", None) is not None else None,
        }
        torch.save(payload, buf)
    else:
        joblib.dump(model, buf)
    return float(buf.tell()) / (1024.0 * 1024.0)

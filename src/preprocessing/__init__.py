"""Data loading, EDA, and leak-free preprocessing pipeline."""

from .loader import load_raw_dataset, inspect_data_integrity, FEATURE_METADATA

__all__ = [
    "load_raw_dataset",
    "inspect_data_integrity",
    "FEATURE_METADATA",
    "DataPreprocessor",
    "run_full_eda",
]


def __getattr__(name: str):
    """Load heavier preprocessing modules only when their public APIs are used."""
    if name == "DataPreprocessor":
        from .pipeline import DataPreprocessor

        return DataPreprocessor
    if name == "run_full_eda":
        from .eda import run_full_eda

        return run_full_eda
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

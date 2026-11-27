"""Configuration loading and path resolution utilities."""

from pathlib import Path
from typing import Any, Dict, Union
import yaml


def get_project_root() -> Path:
    """Return the root directory of the project dynamically (no hard-coded paths)."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """Load YAML configuration file."""
    if config_path is None:
        cfg_file = get_project_root() / "configs" / "config.yaml"
    else:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = get_project_root() / cfg_file
    with open(cfg_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_or_abs: Union[str, Path]) -> Path:
    """Resolve a path relative to the project root if not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (get_project_root() / p)

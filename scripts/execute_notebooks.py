"""Execute every generated notebook with the active Python environment."""

import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def main() -> None:
    notebooks = sorted(NOTEBOOK_DIR.glob("0*.ipynb"))
    if not notebooks:
        raise FileNotFoundError(f"No notebooks found in {NOTEBOOK_DIR}")

    with tempfile.TemporaryDirectory(prefix="beandetected-kernel-") as temp_dir:
        temp_root = Path(temp_dir)
        kernel_name = "beandetected"
        kernel_dir = temp_root / "kernels" / kernel_name
        kernel_dir.mkdir(parents=True)
        kernel_spec = {
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python (BeanDetected)",
            "language": "python",
        }
        (kernel_dir / "kernel.json").write_text(
            json.dumps(kernel_spec, indent=2), encoding="utf-8"
        )
        os.environ["JUPYTER_PATH"] = str(temp_root)

        for notebook_path in notebooks:
            notebook = nbformat.read(notebook_path, as_version=4)
            NotebookClient(
                notebook,
                kernel_name=kernel_name,
                timeout=600,
                resources={"metadata": {"path": str(PROJECT_ROOT)}},
            ).execute()
            nbformat.write(notebook, notebook_path)
            print(f"Executed {notebook_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

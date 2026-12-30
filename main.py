"""Main CLI entrypoint for the Dry Bean Classification research project.

Usage:
    python main.py --stage all          # Run full end-to-end pipeline
    python main.py --stage eda          # Exploratory Data Analysis & 300-DPI EDA charts
    python main.py --stage preprocess   # Leak-free preprocessing, 80/20 split & 5-Fold CV
    python main.py --stage verify       # Verify 3 custom ML models (KNN, SVM, RF) against Scikit-learn
    python main.py --stage train        # 5-Fold CV tuning + final 4-model training + Test eval
    python main.py --stage visualize    # Generate all 16 model figures (23 total with 7 EDA) at 300 DPI
"""

import argparse
from src.preprocessing import DataPreprocessor, run_full_eda
from src.training import ExperimentRunner
from src.utils import get_logger, load_config, set_global_seed
from src.visualization import generate_all_report_figures

logger = get_logger("main")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dry Bean Classification – ML (From Scratch) & Deep Learning (MLP) Pipeline"
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "eda", "preprocess", "verify", "train", "visualize"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional custom path to config.yaml.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg["project"]["random_seed"]))
    logger.info("Running pipeline stage='%s' with seed=%d", args.stage, cfg["project"]["random_seed"])

    if args.stage in ("all", "eda"):
        run_full_eda(cfg)

    if args.stage in ("all", "preprocess"):
        DataPreprocessor(cfg).run_and_save()

    if args.stage in ("all", "verify"):
        from experiments.verify_against_sklearn import run_sklearn_verification

        run_sklearn_verification(cfg)

    if args.stage in ("all", "train"):
        ExperimentRunner(cfg).run_all_experiments()

    if args.stage in ("all", "visualize"):
        generate_all_report_figures(cfg)

    logger.info("Pipeline stage='%s' completed successfully.", args.stage)


if __name__ == "__main__":
    main()

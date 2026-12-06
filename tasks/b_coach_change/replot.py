import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

import config
from evaluate import plot_evaluation_graphs

LOG_FILE = config.LOG_DIR / "output.log"

MODELS_TO_INCLUDE: list[str] = [
    "baseline_1",
    "baseline_2",
    "baseline_3",
    "model_14",
    "model_14_lookback1",
    "model_14_lookback1",
    "model_14_lookback2",
    "model_14_lookback3",
    "model_14_lookback5",
    "model_14_lookback7",
    "model_14_logistic",
    "model_14_random_forest",
]


def setup_logging() -> logging.Logger:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("b_coach_change_replot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(LOG_FILE, mode="a")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)

    logger.info(f"\n##### Replot started {datetime.now():%Y-%m-%d %H:%M:%S} #####")
    return logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate evaluation plots from an existing results.csv file."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(config.RESULTS_CSV),
        help=f"Path to results CSV (default: {config.RESULTS_CSV})",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=Path(config.PLOTS_DIR),
        help=f"Output directory for generated plots (default: {config.PLOTS_DIR})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging()

    results_path: Path = args.results
    plots_dir: Path = args.plots_dir

    if not results_path.exists():
        msg = f"Results file not found: {results_path}"
        log.error(msg)
        raise FileNotFoundError(msg)

    results_df = pd.read_csv(results_path)
    if results_df.empty:
        msg = f"Results file is empty, nothing to plot: {results_path}"
        log.warning(msg)
        print(msg)
        return

    log.info(f"Loaded {len(results_df)} rows from {results_path}")

    if MODELS_TO_INCLUDE:
        if "model" not in results_df.columns:
            raise ValueError(f"'model' column not found in {results_path}")

        available_models = sorted(results_df["model"].dropna().unique().tolist())
        missing = [m for m in MODELS_TO_INCLUDE if m not in available_models]
        if missing:
            warn_msg = (
                f"Warning: models not found in CSV: {missing}. "
                f"Available models: {available_models}"
            )
            log.warning(warn_msg)
            print(warn_msg)

        results_df = results_df[results_df["model"].isin(MODELS_TO_INCLUDE)].copy()
        log.info(
            f"Filtered to {len(results_df)} rows for models: "
            f"{sorted(results_df['model'].unique().tolist())}"
        )

        if results_df.empty:
            msg = "No matching rows left after filtering by MODELS_TO_INCLUDE; skipping plots."
            log.warning(msg)
            print(msg)
            return

    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = plot_evaluation_graphs(results_df, plots_dir)

    for path in plot_paths:
        log.info(f"Saved graph: {path}")
        print(f"Saved graph: {path}")

    print(f"\nLog written to {LOG_FILE}")


if __name__ == "__main__":
    main()
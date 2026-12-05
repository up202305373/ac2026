import config
import logging
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from evaluate import evaluate_pim
from models import MODELS
from src.sampler import sampler

LOG_DIR = config.LOG_DIR
LOG_FILE = LOG_DIR / "output.log"
TEST_YEARS = config.TEST_YEARS

def indent(text, spaces: int) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line for line in str(text).splitlines())

def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("c_pim")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(LOG_FILE, mode="a")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)

    logger.info(f"\n##### Run started {datetime.now():%Y-%m-%d %H:%M:%S} #####")
    return logger

def load_actual_players(year: int) -> pd.DataFrame:
    with sqlite3.connect(config.DATABASE) as connection:
        return pd.read_sql_query(
            'SELECT * FROM "Scoring" WHERE year = ? AND lgID = \'NHL\' AND stint = 1',
            connection,
            params=(year,),
        )


def load_training_scoring(train_from: int, train_until: int) -> pd.DataFrame:
    with sqlite3.connect(config.DATABASE) as connection:
        return pd.read_sql_query(
            'SELECT * FROM "Scoring" WHERE year >= ? AND year <= ? AND lgID = \'NHL\'',
            connection,
            params=(train_from, train_until),
        )

def log_summary(log, header: str, results: list) -> None:
    summary = pd.DataFrame(results)
    log.info(f"\n ===== Overall: {header} =====")
    log.info("  Mean absolute error: {:.2f} PIM (sd {:.2f})".format(
        summary["mae"].mean(), summary["mae"].std()))
    log.info("  Mean RMSE: {:.2f} PIM (sd {:.2f})".format(
        summary["rmse"].mean(), summary["rmse"].std()))
    log.info("  Mean spearman: {:.3f} (sd {:.3f})".format(
        summary["spearman"].mean(), summary["spearman"].std()))
    log.info("  Players evaluated: {}/{}".format(
        summary["evaluated"].sum(), summary["total"].sum()))

def main() -> None:
    log = setup_logging()
    normal_exps = [e for e in config.EXPERIMENTS if not e.get("moodle")]
    moodle_exps = [e for e in config.EXPERIMENTS if e.get("moodle")]
    results_by_model = {exp["name"]: [] for exp in normal_exps}
    data_cache = {}

    def get_data(year: int, train_from: int):
        """Sampler output for one (test year, training window) pair."""
        key = (year, train_from)
        if key not in data_cache:
            sampler(train_from, train_until=year - 1, test_year=year)
            data_cache[key] = (
                pd.read_csv(ROOT / "data" / "train" / "Scoring.csv"),
                pd.read_csv(ROOT / "data" / "test" / "Scoring.csv"),
            )
        return data_cache[key]

    if normal_exps:
        for test_year in TEST_YEARS:
            actual_test = load_actual_players(test_year)
            log.info(f"\n ===== Year: {test_year} =====")

            for exp in normal_exps:
                name = exp["name"]
                train_from = exp.get("train_from", config.TRAIN_FROM)
                predict = MODELS[exp["model"]]
                extra = {k: v for k, v in exp.items()
                         if k not in ("name", "model", "moodle", "train_from")}
                log.info(f"\n  ===== Model: {name} (train_from={train_from}) =====")
                train_data, test_data = get_data(test_year, train_from)
                if train_data["year"].nunique() < 2:
                    log.info("   Skipped: no usable training window before this year")
                    continue
                predictions = predict(train_data, test_data, **extra)
                if "selected_alpha" in predictions.attrs:
                    log.info("   Selected alpha (validation): {}".format(
                        predictions.attrs["selected_alpha"]))
                log.info("   Predictions:")
                log.info(indent(predictions.to_string(index=False), 4))
                log.info("\n   Test metrics:")
                result = evaluate_pim(predictions, actual_test, name, test_year, indent="    ")
                results_by_model[name].append({"model": name, "year": test_year, **result})

        for exp in normal_exps:
            name = exp["name"]
            log_summary(log, name, results_by_model[name])

    if moodle_exps:
        moodle_dir = Path(config.MOODLE_DIR)
        test_data = pd.read_csv(moodle_dir / "Scoring.csv")
        test_year = int(test_data["year"].iloc[0])
        log.info(f"\n ===== Moodle blind test: {test_year} =====")
        log.info(f"  Test data: {moodle_dir}")

        for exp in moodle_exps:
            name = exp["name"]
            train_from = exp.get("train_from", config.TRAIN_FROM)
            train_data = load_training_scoring(train_from, test_year - 1)
            log.info(f"  Training: {train_from}-{test_year - 1} from database")
            predict = MODELS[exp["model"]]
            extra = {k: v for k, v in exp.items()
                     if k not in ("name", "model", "moodle", "train_from")}
            log.info(f"\n  ===== Model: {name} =====")
            predictions = predict(train_data, test_data, **extra)
            if "selected_alpha" in predictions.attrs:
                log.info("   Selected alpha (validation): {}".format(
                    predictions.attrs["selected_alpha"]))
            log.info("   Predictions:")
            log.info(indent(predictions.to_string(index=False), 4))

            phi = predictions.merge(
                test_data[["playerID", "tmID"]], on="playerID", how="left")
            phi = phi[phi["tmID"] == "PHI"][["year", "playerID", "predicted_pim"]]
            log.info("\n   PHI predictions (assignment deliverable):")
            log.info(indent(phi.to_string(index=False), 4))

            predictions_dir = Path(config.PREDICTIONS_DIR)
            predictions_dir.mkdir(parents=True, exist_ok=True)
            pred_out = predictions_dir / f"moodle_{test_year}_{name}.csv"
            phi_out = predictions_dir / f"moodle_{test_year}_{name}_phi.csv"
            predictions.to_csv(pred_out, index=False)
            phi.to_csv(phi_out, index=False)
            log.info(f"\n   Wrote predictions to {pred_out}")
            log.info(f"   Wrote PHI predictions to {phi_out}")

    print(f"\nlog written to {LOG_FILE}")

if __name__ == "__main__":
    main()

import logging
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

import config
from evaluate import evaluate_coach_change, plot_evaluation_graphs
from models import MODELS
from src.sampler import sampler

LOG_FILE = config.LOG_DIR / "output.log"


def setup_logging() -> logging.Logger:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("b_coach_change")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(LOG_FILE, mode="a")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)

    logger.info(f"\n##### Run started {datetime.now():%Y-%m-%d %H:%M:%S} #####")
    return logger


def load_actual_coach_changes(year: int) -> pd.DataFrame:
    """In-season coach change: team had more than one coaching stint in year Y."""
    with sqlite3.connect(config.DATABASE) as connection:
        df = pd.read_sql_query(
            "SELECT year, tmID, coachID, stint FROM Coaches WHERE lgID = 'NHL' AND year = ?",
            connection,
            params=(year,),
        )

    if df.empty:
        return pd.DataFrame(columns=["year", "tmID", "Coach_Changed"])

    df = df.sort_values(["tmID", "stint"])
    summary = (
        df.groupby(["tmID", "year"], as_index=False)
        .agg(n_stints=("coachID", "count"), n_coaches=("coachID", "nunique"))
    )
    summary["Coach_Changed"] = (summary["n_stints"] > 1).astype(float)
    return summary[["year", "tmID", "Coach_Changed"]]


def load_csv_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()


def load_training_data_from_db(train_from: int, train_until: int) -> dict[str, pd.DataFrame]:
    tables = ["Teams", "Coaches", "TeamSplits", "AwardsCoaches", "Scoring",
              "AwardsPlayers", "Goalies", "Master", "TeamsHalf", "TeamsPost"]
    data = {}
    with sqlite3.connect(config.DATABASE) as conn:
        for table in tables:
            try:
                if table == "Master":
                    data[table] = pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
                else:
                    data[table] = pd.read_sql_query(
                        f'SELECT * FROM "{table}" WHERE year >= ? AND year <= ?',
                        conn, params=(train_from, train_until))
            except Exception:
                data[table] = pd.DataFrame()
    return data


def _merged_coach_team(coaches: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    nhl_teams = teams[teams["lgID"] == "NHL"] if "lgID" in teams.columns else teams
    return pd.merge(coaches, nhl_teams, on=["year", "tmID"])


def main() -> None:
    log = setup_logging()
    normal_exps = [e for e in config.EXPERIMENTS if not e.get("moodle")]
    moodle_exps = [e for e in config.EXPERIMENTS if e.get("moodle")]
    results: list[dict] = []
    actual_by_year: dict[int, pd.DataFrame] = {}
    data_cache = {}
    default_diff = getattr(config, "DIFFS", [2])[0]

    def get_data(year: int, diff: int):
        """Sampler output for one (test year, training window) pair."""
        key = (year, diff)
        if key not in data_cache:
            train_from = year - diff
            log.info(f"  Sampling train_from={train_from}, train_until={year - 1}")
            sampler(train_from=train_from, train_until=year - 1, test_year=year)

            train_teams = pd.read_csv(ROOT / "data" / "train" / "Teams.csv")
            train_coaches = pd.read_csv(ROOT / "data" / "train" / "Coaches.csv")
            train_data = _merged_coach_team(train_coaches, train_teams)

            test_teams = pd.read_csv(ROOT / "data" / "test" / "Teams.csv")
            test_coaches = pd.read_csv(ROOT / "data" / "test" / "Coaches.csv")
            test_data = _merged_coach_team(test_coaches, test_teams)

            aux = {
                "train_splits": pd.read_csv(ROOT / "data" / "train" / "TeamSplits.csv"),
                "train_awards": pd.read_csv(ROOT / "data" / "train" / "AwardsCoaches.csv"),
                "test_splits": pd.read_csv(ROOT / "data" / "test" / "TeamSplits.csv"),
                "test_awards": pd.read_csv(ROOT / "data" / "test" / "AwardsCoaches.csv"),
                "train_scoring": load_csv_safe(ROOT / "data" / "train" / "Scoring.csv"),
                "test_scoring": load_csv_safe(ROOT / "data" / "test" / "Scoring.csv"),
                "train_awards_players": load_csv_safe(ROOT / "data" / "train" / "AwardsPlayers.csv"),
                "test_awards_players": load_csv_safe(ROOT / "data" / "test" / "AwardsPlayers.csv"),
                "train_goalies": load_csv_safe(ROOT / "data" / "train" / "Goalies.csv"),
                "test_goalies": load_csv_safe(ROOT / "data" / "test" / "Goalies.csv"),
                "train_master": load_csv_safe(ROOT / "data" / "train" / "Master.csv"),
                "test_master": load_csv_safe(ROOT / "data" / "test" / "Master.csv"),
                "train_teams_half": load_csv_safe(ROOT / "data" / "train" / "TeamsHalf.csv"),
                "test_teams_half": load_csv_safe(ROOT / "data" / "test" / "TeamsHalf.csv"),
                "train_teams_post": load_csv_safe(ROOT / "data" / "train" / "TeamsPost.csv"),
                "test_teams_post": load_csv_safe(ROOT / "data" / "test" / "TeamsPost.csv"),
            }
            actual = load_actual_coach_changes(year)
            data_cache[key] = (train_data, test_data, aux, actual)
        return data_cache[key]

    try:
        if normal_exps:
            for test_year in config.TEST_YEARS:
                log.info(f"\n===== Year: {test_year} =====")
                for exp in normal_exps:
                    name = exp["name"]
                    diff = int(exp.get("diff", default_diff))
                    train_data, test_data, aux, actual_test = get_data(test_year, diff)
                    if diff == default_diff:
                        actual_by_year[test_year] = actual_test

                    predict = MODELS[exp["model"]]
                    extra = {k: v for k, v in exp.items()
                             if k not in ("name", "model", "moodle", "diff")}
                    log.info(f"\n===== Model: {name} (test_year={test_year}, diff={diff}) =====")
                    try:
                        predictions = predict(
                            train_data=train_data, test_data=test_data, **aux, **extra)
                        log.info(f"\nTest metrics ({test_year}):")
                        metrics = evaluate_coach_change(predictions, actual_test)
                    except ValueError as exc:
                        log.warning(f"Skipping {name} (test_year={test_year}, diff={diff}): {exc}")
                        continue

                    results.append({"test_year": test_year, "diff": diff, "model": name, **metrics})

                print(f"Completed test_year={test_year}")

        if moodle_exps:
            moodle_dir = Path(config.MOODLE_DIR)
            test_teams = pd.read_csv(moodle_dir / "Teams.csv")
            test_coaches = pd.read_csv(moodle_dir / "Coaches.csv")
            test_data = _merged_coach_team(test_coaches, test_teams)
            test_year = int(test_data["year"].max())
            train_from = getattr(config, "MOODLE_TRAIN_FROM", 1950)
            train_raw = load_training_data_from_db(train_from, test_year - 1)
            train_data = _merged_coach_team(train_raw.get("Coaches", pd.DataFrame()),
                                            train_raw.get("Teams", pd.DataFrame()))

            aux = {
                "train_splits": train_raw.get("TeamSplits", pd.DataFrame()),
                "train_awards": train_raw.get("AwardsCoaches", pd.DataFrame()),
                "test_splits": load_csv_safe(moodle_dir / "TeamSplits.csv"),
                "test_awards": load_csv_safe(moodle_dir / "AwardsCoaches.csv"),
                "train_scoring": train_raw.get("Scoring", pd.DataFrame()),
                "test_scoring": load_csv_safe(moodle_dir / "Scoring.csv"),
                "train_awards_players": train_raw.get("AwardsPlayers", pd.DataFrame()),
                "test_awards_players": load_csv_safe(moodle_dir / "AwardsPlayers.csv"),
                "train_goalies": train_raw.get("Goalies", pd.DataFrame()),
                "test_goalies": load_csv_safe(moodle_dir / "Goalies.csv"),
                "train_master": train_raw.get("Master", pd.DataFrame()),
                "test_master": load_csv_safe(moodle_dir / "Master.csv"),
                "train_teams_half": train_raw.get("TeamsHalf", pd.DataFrame()),
                "test_teams_half": load_csv_safe(moodle_dir / "TeamsHalf.csv"),
                "train_teams_post": train_raw.get("TeamsPost", pd.DataFrame()),
                "test_teams_post": load_csv_safe(moodle_dir / "TeamsPost.csv"),
            }

            log.info(f"\n ===== Moodle blind test: {test_year} =====")
            log.info(f"  Test data: {moodle_dir}")
            log.info(f"  Training: {train_from}-{test_year - 1} from database")

            predictions_dir = Path(config.PREDICTIONS_DIR)
            predictions_dir.mkdir(parents=True, exist_ok=True)

            for exp in moodle_exps:
                name = exp["name"]
                predict = MODELS[exp["model"]]
                extra = {k: v for k, v in exp.items()
                         if k not in ("name", "model", "moodle", "diff")}
                log.info(f"\n  ===== Model: {name} =====")
                predictions = predict(train_data=train_data, test_data=test_data, **aux, **extra)
                if hasattr(predictions, "attrs") and "cutoff_info" in predictions.attrs:
                    log.info(f"   Cutoff: {predictions.attrs['cutoff_info']}")
                log.info("   Predictions:")
                log.info("    " + predictions.to_string(index=False).replace("\n", "\n    "))

                out = predictions_dir / f"moodle_{test_year}_{name}.csv"
                predictions.to_csv(out, index=False)
                log.info(f"   Wrote predictions to {out}")

    finally:
        if results:
            results_df = pd.DataFrame(results)
            config.RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
            results_df.to_csv(config.RESULTS_CSV, index=False)
            config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
            plot_paths = plot_evaluation_graphs(results_df, config.PLOTS_DIR)
            for path in plot_paths:
                log.info(f"Saved graph: {path}")
            log.info(f"Saved results: {config.RESULTS_CSV}")

    print(f"\nlog written to {LOG_FILE}")


if __name__ == "__main__":
    main()

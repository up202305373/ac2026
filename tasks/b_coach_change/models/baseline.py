"""Baselines for coach-change prediction.

Strategies
----------
- no_change: predict no team changes coach.
- repeat_firers: flag teams whose coach was fired before and coaches who were fired before.
- bottom30: flag bottom 30% teams by prior-season points percentage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_train_test(train_data: pd.DataFrame, test_data: pd.DataFrame) -> None:
    if train_data.empty or test_data.empty:
        raise ValueError("train_data and test_data must not be empty")
    required_columns = {"year", "tmID"}
    for name, data in (("train_data", train_data), ("test_data", test_data)):
        missing = required_columns - set(data.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def _test_rows(test_data: pd.DataFrame) -> pd.DataFrame:
    filtered = test_data
    league_col = next(
        (col for col in ("lgID", "lgID_y", "lgID_x") if col in test_data.columns),
        None,
    )
    if league_col is not None:
        filtered = test_data.loc[test_data[league_col] == "NHL"]
    predictions = (
        filtered[["year", "tmID"]]
        .dropna(subset=["year", "tmID"])
        .drop_duplicates(subset=["year", "tmID"])
        .copy()
    )
    if predictions.empty:
        raise ValueError("No valid NHL team-seasons found in test_data")
    return predictions


def train_and_predict(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    strategy: str = "no_change",
    *_args,
    **_kwargs,
) -> pd.DataFrame:
    _validate_train_test(train_data, test_data)
    predictions = _test_rows(test_data)

    if strategy == "no_change":
        predictions["predicted_change"] = 0
        predictions["change_probability"] = 0.0
        return predictions[["year", "tmID", "change_probability", "predicted_change"]]

    if strategy == "repeat_firers":
        return _predict_repeat_firers(train_data, predictions)

    if strategy == "bottom30":
        return _predict_bottom30(train_data, predictions)

    raise ValueError(f"Unknown baseline strategy: {strategy}")


def _predict_repeat_firers(train_data: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    df = train_data.copy().sort_values(["tmID", "year", "stint"] if "stint" in train_data.columns else ["tmID", "year"])
    df["coachID"] = df["coachID"].astype(str).str.strip()
    df["tmID"] = df["tmID"].astype(str).str.strip()

    team_year = df.groupby(["tmID", "year"]).agg(
        n_stints=("coachID", "count"),
        last_coach=("coachID", "last"),
    ).reset_index()
    team_year["changed"] = team_year["n_stints"] > 1

    changed_rows = team_year[team_year["changed"]]
    fired_teams = set(changed_rows["tmID"])

    changed_keys = changed_rows[["tmID", "year"]]
    involved = df.merge(changed_keys, on=["tmID", "year"], how="inner")
    fired_coaches = set(involved["coachID"])

    current_coach = (
        team_year.sort_values(["tmID", "year"])
        .groupby("tmID")["last_coach"]
        .last()
        .rename("coachID")
        .reset_index()
    )
    predictions = predictions.merge(current_coach, on="tmID", how="left")
    predictions["coachID"] = predictions["coachID"].astype(str).str.strip().fillna("")
    predictions["tmID"] = predictions["tmID"].astype(str).str.strip()

    predictions["predicted_change"] = (
        predictions["coachID"].isin(fired_coaches)
        | predictions["tmID"].isin(fired_teams)
    ).astype(int)
    predictions["change_probability"] = predictions["predicted_change"].astype(float)
    return predictions[["year", "tmID", "change_probability", "predicted_change"]]


def _predict_bottom30(train_data: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    test_year = int(predictions["year"].max())

    nhl = train_data.copy()
    league_col = next(
        (col for col in ("lgID", "lgID_y", "lgID_x") if col in nhl.columns),
        None,
    )
    if league_col is not None:
        nhl = nhl[nhl[league_col] == "NHL"]
    nhl = nhl.drop_duplicates(["year", "tmID"]).copy()

    nhl["pts_pct"] = pd.to_numeric(nhl["Pts"], errors="coerce") / (
        2.0 * pd.to_numeric(nhl["G"], errors="coerce").replace(0, np.nan)
    )
    prev = nhl[nhl["year"] == test_year - 1][["tmID", "pts_pct"]].rename(
        columns={"pts_pct": "prev_pts_pct"}
    )

    out = predictions[["year", "tmID"]].merge(prev, on="tmID", how="left")
    # Lower prior-season points% -> higher firing probability (continuous rank risk).
    rank_risk = 1.0 - out["prev_pts_pct"].rank(pct=True).fillna(0.5)

    n_flags = max(3, int(round(0.30 * len(out))))
    n_flags = min(n_flags, len(out))
    cutoff = np.partition(rank_risk.to_numpy(), -n_flags)[-n_flags]

    out["change_probability"] = rank_risk
    out["predicted_change"] = (rank_risk >= cutoff).astype(int)
    return out[["year", "tmID", "change_probability", "predicted_change"]]

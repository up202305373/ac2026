from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POSITIONS = ("C", "D", "G", "L", "R")

FEATURE_GROUPS = {
    "base": (
        "prior_pim",
        "prior_gp",
        "prior_sog",
        "prior_pim_per_gp",
        "has_prior",
    ),
    "pos": tuple(f"pos_{p}" for p in POSITIONS),
}
DEFAULT_FEATURES = ("base",)
DEFAULT_ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
DEFAULT_PREVIOUS_YEARS = 1
DEFAULT_ESTIMATOR = "ridge"

def features_for(groups):
    """Flat column list for the given feature groups."""
    return [col for group in groups for col in FEATURE_GROUPS[group]]

def _require_columns(data: pd.DataFrame, name: str, required: set[str]) -> None:
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")

def _prior_years(years, target_year: int, previous_years: int) -> list[int]:
    prior = sorted({int(y) for y in years if int(y) < int(target_year)})
    return prior[-int(previous_years):]

def _feature_frame(target_year: int, player_ids, scoring: pd.DataFrame,
                   features, previous_years: int = DEFAULT_PREVIOUS_YEARS) -> pd.DataFrame:
    """Build prior-season features for target-season player IDs."""
    ids = pd.DataFrame({"playerID": pd.Index(player_ids).unique()})
    years = _prior_years(scoring["year"].unique(), target_year, previous_years)
    columns = ["playerID", "pos", "GP", "PIM", "SOG"]
    prior_columns = ["playerID", "pos", "prior_gp", "prior_pim", "prior_sog"]

    if not years:
        prior = pd.DataFrame(columns=prior_columns)
    else:
        frames = []
        for year in years:
            season = scoring[scoring["year"] == year][columns].copy()
            for column in ("GP", "PIM", "SOG"):
                season[column] = pd.to_numeric(season[column], errors="coerce")
            # Look-back stints are observed and aggregated across all of them.
            season = season.groupby("playerID", as_index=False).agg(
                pos=("pos", "first"),
                prior_gp=("GP", "sum"),
                prior_pim=("PIM", "sum"),
                prior_sog=("SOG", "sum"),
            )
            season["year"] = year
            frames.append(season)
        combined = pd.concat(frames, ignore_index=True).sort_values(
            ["year", "playerID"], ascending=[False, True])
        # Newest available season supplies position; numeric features are averaged
        # over the available prior seasons, matching task a's lookback behaviour.
        prior = combined.groupby("playerID", as_index=False).agg(
            pos=("pos", "first"),
            prior_gp=("prior_gp", "mean"),
            prior_pim=("prior_pim", "mean"),
            prior_sog=("prior_sog", "mean"),
        )

    out = ids.merge(prior, on="playerID", how="left", validate="one_to_one",
                    indicator=True)
    out["has_prior"] = out["_merge"].eq("both").astype(int)
    out = out.drop(columns="_merge")
    for column in ("prior_gp", "prior_pim", "prior_sog"):
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0)

    # +1 avoids division by zero
    out["prior_pim_per_gp"] = out["prior_pim"] / (out["prior_gp"] + 1.0)

    pos = out["pos"].fillna("UNK")
    for p in POSITIONS:
        out[f"pos_{p}"] = pos.eq(p).astype(int)

    return out[["playerID", *features]]

def _training_examples(train_data: pd.DataFrame, features,
                       previous_years: int = DEFAULT_PREVIOUS_YEARS) -> pd.DataFrame:
    # Labels stay no-trade (stint 1), but prior-season features use all stints.
    target_scoring = train_data[train_data["stint"] == 1].copy()
    rows = []

    for target_year in sorted(target_scoring["year"].unique()):
        target_year = int(target_year)
        if not _prior_years(train_data["year"].unique(), target_year, previous_years):
            continue

        target = (
            target_scoring[target_scoring["year"] == target_year][["playerID", "PIM"]]
            .drop_duplicates("playerID")
            .dropna(subset=["PIM"])
        )
        if target.empty:
            continue

        frame = _feature_frame(target_year, target["playerID"], train_data,
                               features, previous_years)
        labeled = frame.merge(target, on="playerID", how="inner",
                              validate="one_to_one")
        labeled["year"] = target_year
        rows.append(labeled)

    if not rows:
        raise ValueError("No usable training examples with prior-season features")
    return pd.concat(rows, ignore_index=True)

def make_model(alpha: float, estimator: str = DEFAULT_ESTIMATOR,
               l1_ratio: float = 0.5):
    if estimator == "ols":
        model = LinearRegression()
    elif estimator == "elasticnet":
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio,
                           max_iter=10000, random_state=0)
    elif estimator == "ridge":
        model = Ridge(alpha=alpha)
    else:
        raise ValueError(f"Unknown estimator: {estimator}")
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)

def _fit_predict(alpha: float, train: pd.DataFrame, predict: pd.DataFrame,
                 features, estimator: str = DEFAULT_ESTIMATOR,
                 l1_ratio: float = 0.5) -> np.ndarray:
    model = make_model(alpha, estimator, l1_ratio).fit(
        train[features], train["PIM"].to_numpy())
    return np.clip(model.predict(predict[features]), 0.0, None)

def train_and_predict(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    features=DEFAULT_FEATURES,
    alphas=DEFAULT_ALPHAS,
    previous_years: int = DEFAULT_PREVIOUS_YEARS,
    estimator: str = DEFAULT_ESTIMATOR,
    l1_ratio: float = 0.5,
    alpha: float | None = None,
    *_,
    **__,
) -> pd.DataFrame:
    """Regression using prior-season player information only."""
    _require_columns(train_data, "train_data",
                     {"year", "playerID", "stint", "pos", "GP", "PIM", "SOG"})
    _require_columns(test_data, "test_data", {"year", "playerID"})

    active_features = features_for(features)
    alphas = list(alphas) if alphas else list(DEFAULT_ALPHAS)
    previous_years = max(1, int(previous_years))
    examples = _training_examples(train_data, active_features, previous_years)

    if alpha is not None:
        best_alpha = float(alpha)
    elif estimator == "ols":
        best_alpha = 0.0
    else:
        holdout_year = int(examples["year"].max())
        fit_rows = examples[examples["year"] < holdout_year]
        val_rows = examples[examples["year"] == holdout_year]
        if fit_rows.empty or val_rows.empty:
            best_alpha = alphas[0]
        else:
            errors = {}
            for candidate in alphas:
                pred = _fit_predict(candidate, fit_rows, val_rows, active_features,
                                    estimator, l1_ratio)
                errors[candidate] = float(np.mean(np.abs(pred - val_rows["PIM"].to_numpy())))
            best_alpha = min(errors, key=errors.get)

    test_year = int(test_data["year"].iloc[0])
    test_features = _feature_frame(
        test_year, test_data["playerID"], train_data, active_features, previous_years)
    predicted = _fit_predict(best_alpha, examples, test_features, active_features,
                             estimator, l1_ratio)

    predictions = test_data[["year", "playerID"]].copy()
    predictions["predicted_pim"] = predicted
    predictions.attrs["selected_alpha"] = float(best_alpha)
    predictions.attrs["estimator"] = estimator
    return predictions

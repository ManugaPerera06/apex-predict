"""
F1 podium predictor (Kaggle Ergast dataset, 1950-2024)
Target: will a driver finish in the top 3?  (podium = 1, else 0)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
MIN_YEAR = 2005
VALIDATION_LAST_YEAR = 2021
TEST_FIRST_YEAR = 2022


def read_csv(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"{name}.csv", na_values=[r"\N"])


def add_past_rolling(
    frame: pd.DataFrame,
    group: str | list[str],
    column: str,
    window: int,
    output: str,
) -> None:
    """Add a feature using only rows strictly before the current race."""
    frame[output] = (
        frame.groupby(group, sort=False)[column]
        .transform(lambda values: values.shift(1).rolling(window, min_periods=1).mean())
    )


def build_features(data_dir: Path) -> pd.DataFrame:
    races = read_csv(data_dir, "races")
    results = read_csv(data_dir, "results")
    drivers = read_csv(data_dir, "drivers")
    qualifying = read_csv(data_dir, "qualifying")
    status = read_csv(data_dir, "status")

    # Some dataset releases contain repeated qualifying rows for a driver/race.
    # Keep the best recorded qualifying position so the merge remains one-to-one.
    qualifying = (
        qualifying[["raceId", "driverId", "position"]]
        .groupby(["raceId", "driverId"], as_index=False)["position"]
        .min()
    )

    frame = (
        results.merge(
            races[["raceId", "year", "round", "circuitId", "date"]],
            on="raceId",
            validate="many_to_one",
        )
        .merge(drivers[["driverId", "dob"]], on="driverId", validate="many_to_one")
        .merge(
            qualifying.rename(columns={"position": "quali_pos"}),
            on=["raceId", "driverId"],
            how="left",
            validate="many_to_one",
        )
        .merge(status[["statusId", "status"]], on="statusId", how="left", validate="many_to_one")
    )

    frame["date"] = pd.to_datetime(frame["date"])
    frame["dob"] = pd.to_datetime(frame["dob"])
    frame = frame.sort_values(["date", "raceId", "driverId"]).reset_index(drop=True)

    # Target and features available at prediction time.
    frame["podium"] = (frame["positionOrder"] <= 3).astype("int8")
    frame["age"] = (frame["date"] - frame["dob"]).dt.days / 365.25
    frame["dnf"] = ~frame["status"].str.contains("Finished|Lap", na=False)
    frame["dnf"] = frame["dnf"].astype("int8")

    # A grid value of 0 means pit lane/no classified grid position.
    max_grid = frame.groupby("raceId")["grid"].transform("max")
    frame["grid_fixed"] = np.where(frame["grid"].eq(0), max_grid + 1, frame["grid"])
    frame["quali_missing"] = frame["quali_pos"].isna().astype("int8")
    frame["quali_pos"] = frame["quali_pos"].fillna(frame["grid_fixed"])
    frame["grid_quali_gap"] = frame["grid_fixed"] - frame["quali_pos"]

    # Driver form: every transform is shifted before rolling, so current/future results
    # cannot enter the feature for the current race.
    add_past_rolling(frame, "driverId", "positionOrder", 5, "driver_finish_pos_5")
    add_past_rolling(frame, "driverId", "points", 5, "driver_points_5")
    add_past_rolling(frame, "driverId", "podium", 10, "driver_podium_rate_10")
    add_past_rolling(frame, "driverId", "dnf", 10, "driver_dnf_rate_10")
    frame["driver_starts"] = frame.groupby("driverId", sort=False).cumcount()

    # Constructor form must first be collapsed to one row per constructor/race;
    # otherwise a constructor with two drivers would get duplicate time steps.
    constructor_race = (
        frame.groupby(["constructorId", "date", "raceId"], as_index=False)[
            ["points", "podium", "dnf"]
        ]
        .mean()
        .sort_values(["constructorId", "date", "raceId"])
    )
    add_past_rolling(constructor_race, "constructorId", "points", 5, "constructor_points_5")
    add_past_rolling(constructor_race, "constructorId", "podium", 10, "constructor_podium_rate_10")
    add_past_rolling(constructor_race, "constructorId", "dnf", 10, "constructor_dnf_rate_10")
    frame = frame.merge(
        constructor_race[
            [
                "constructorId",
                "raceId",
                "constructor_points_5",
                "constructor_podium_rate_10",
                "constructor_dnf_rate_10",
            ]
        ],
        on=["constructorId", "raceId"],
        how="left",
        validate="many_to_one",
    )

    # Circuit history is also strictly historical.
    add_past_rolling(frame, ["driverId", "circuitId"], "positionOrder", 5, "circuit_finish_pos_5")
    frame["circuit_starts"] = frame.groupby(["driverId", "circuitId"], sort=False).cumcount()

    return frame[frame["year"] >= MIN_YEAR].copy()


FEATURES = [
    "grid_fixed",
    "quali_pos",
    "quali_missing",
    "grid_quali_gap",
    "age",
    "driver_finish_pos_5",
    "driver_points_5",
    "driver_podium_rate_10",
    "driver_dnf_rate_10",
    "driver_starts",
    "constructor_points_5",
    "constructor_podium_rate_10",
    "constructor_dnf_rate_10",
    "circuit_finish_pos_5",
    "circuit_starts",
]


def race_ranking_metrics(frame: pd.DataFrame, probability: np.ndarray) -> dict[str, float]:
    scored = frame[["raceId", "podium", "positionOrder"]].copy()
    scored["probability"] = probability
    scored["predicted_rank"] = scored.groupby("raceId")["probability"].rank(
        ascending=False, method="first"
    )
    top3 = scored[scored["predicted_rank"] <= 3]
    winner = scored[scored["predicted_rank"] == 1]
    return {
        "correct_podiums_out_of_3": top3.groupby("raceId")["podium"].sum().mean(),
        "winner_accuracy": (winner["positionOrder"] == 1).mean(),
        "races": scored["raceId"].nunique(),
    }


def evaluate(name: str, model, train: pd.DataFrame, test: pd.DataFrame) -> None:
    model.fit(train[FEATURES], train["podium"])
    probability = model.predict_proba(test[FEATURES])[:, 1]
    metrics = race_ranking_metrics(test, probability)
    print(
        f"{name:<22} ROC-AUC={roc_auc_score(test['podium'], probability):.3f} "
        f"AP={average_precision_score(test['podium'], probability):.3f} "
        f"Brier={brier_score_loss(test['podium'], probability):.3f} "
        f"podiums/race={metrics['correct_podiums_out_of_3']:.2f} "
        f"winner={metrics['winner_accuracy']:.1%}"
    )


def main(data_dir: Path) -> None:
    frame = build_features(data_dir)
    train = frame[frame["year"] <= VALIDATION_LAST_YEAR].copy()
    test = frame[frame["year"] >= TEST_FIRST_YEAR].copy()

    print(
        f"Rows: train={len(train):,}, test={len(test):,}; "
        f"races: train={train['raceId'].nunique()}, test={test['raceId'].nunique()}"
    )
    print(f"Positive rate: train={train['podium'].mean():.3f}, test={test['podium'].mean():.3f}")

    # Baseline: a driver starting in the first three is predicted to podium.
    # Lower grid numbers are better; use the negative grid as a ranking score.
    baseline_score = -test["grid_fixed"].astype(float).to_numpy()
    baseline = race_ranking_metrics(test, baseline_score)
    print(
        f"Baseline grid<=3       podiums/race={baseline['correct_podiums_out_of_3']:.2f} "
        f"winner={baseline['winner_accuracy']:.1%}"
    )

    imputed_logistic = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=0.5, random_state=RANDOM_STATE),
    )
    gradient_boosting = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.04,
        max_iter=400,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=RANDOM_STATE,
    )

    evaluate("Improved logistic", imputed_logistic, train, test)
    evaluate("Improved boosting", gradient_boosting, train, test)


if __name__ == "__main__":
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "data" / "raw" / "archive",  # script in repository root
        here.parents[1] / "data" / "raw" / "archive",  # script in repository/src
    ]
    default_data = next((path for path in candidates if path.exists()), candidates[0])
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_data
    main(data_path)

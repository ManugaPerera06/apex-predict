"""
F1 podium predictor (Kaggle Ergast dataset, 1950-2024)
Target: will a driver finish in the top 3?  (podium = 1, else 0)
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "archive"
DATA = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
rd = lambda f: pd.read_csv(f"{DATA}/{f}.csv", na_values=["\\N"])

# ---------------------------------------------------------------- 1. LOAD
races, results = rd("races"), rd("results")
drivers, quali = rd("drivers"), rd("qualifying")
status = rd("status")

# ---------------------------------------------------------------- 2. MERGE
df = (results
      .merge(races[["raceId", "year", "round", "circuitId", "date"]], on="raceId")
      .merge(drivers[["driverId", "dob"]], on="driverId")
      .merge(quali[["raceId", "driverId", "position"]]
             .rename(columns={"position": "quali_pos"}), on=["raceId", "driverId"], how="left")
      .merge(status, on="statusId", how="left"))

df["date"] = pd.to_datetime(df["date"])
df["dob"] = pd.to_datetime(df["dob"])
df = df.sort_values(["date", "raceId", "positionOrder"]).reset_index(drop=True)

# ---------------------------------------------------------------- 3. TARGET + SIMPLE FEATURES
df["podium"] = (df["positionOrder"] <= 3).astype(int)
df["age"] = (df["date"] - df["dob"]).dt.days / 365.25
# grid 0 = pit-lane start -> treat as last on the grid
max_grid = df.groupby("raceId")["grid"].transform("max")
df["grid_fixed"] = np.where(df["grid"] == 0, max_grid + 1, df["grid"])
df["quali_pos"] = df["quali_pos"].fillna(df["grid_fixed"])      # older years have no quali data
df["dnf"] = (~df["status"].str.contains("Finished|Lap", na=False)).astype(int)

# ---------------------------------------------------------------- 4. ROLLING "FORM" FEATURES
# shift(1) => only uses PAST races, so the model never sees the future (no leakage)
def past_mean(group_cols, col, window):
    return (df.groupby(group_cols)[col]
              .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean()))

df["drv_form_pos"]    = past_mean("driverId", "positionOrder", 5)
df["drv_form_pts"]    = past_mean("driverId", "points", 5)
df["drv_dnf_rate"]    = past_mean("driverId", "dnf", 10)
df["drv_podium_rate"] = past_mean("driverId", "podium", 10)
team = (df.groupby(["constructorId", "date", "raceId"], as_index=False)[["points", "dnf"]].mean()
        .sort_values(["constructorId", "date"]))
for col, new in [("points", "team_form_pts"), ("dnf", "team_dnf_rate")]:
    team[new] = team.groupby("constructorId")[col].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
df = df.merge(team[["constructorId", "raceId", "team_form_pts", "team_dnf_rate"]],
              on=["constructorId", "raceId"], how="left")
df["drv_circuit_pos"] = (df.groupby(["driverId", "circuitId"])["positionOrder"]
                           .transform(lambda s: s.shift(1).expanding().mean()))
df["drv_career_races"] = df.groupby("driverId").cumcount()

FEATURES = ["grid_fixed", "quali_pos", "age", "drv_form_pos", "drv_form_pts",
            "drv_dnf_rate", "drv_podium_rate", "team_form_pts", "team_dnf_rate",
            "drv_circuit_pos", "drv_career_races"]

# ---------------------------------------------------------------- 5. TIME-BASED SPLIT
# Modern era only (rules/cars changed a lot); train on past, test on the "future"
df = df[df["year"] >= 2005].copy()
train, test = df[df["year"] <= 2021], df[df["year"] >= 2022]
Xtr, ytr = train[FEATURES], train["podium"]
Xte, yte = test[FEATURES], test["podium"]

# ---------------------------------------------------------------- 6. MODELS
# Baseline: "podium if you start in the top 3" -- the model has to beat this
base_pred = (test["grid_fixed"] <= 3).astype(int)

logit = LogisticRegression(max_iter=2000)
Xtr_f, Xte_f = Xtr.fillna(Xtr.median()), Xte.fillna(Xtr.median())
logit.fit((Xtr_f - Xtr_f.mean()) / Xtr_f.std(), ytr)
p_log = logit.predict_proba((Xte_f - Xtr_f.mean()) / Xtr_f.std())[:, 1]

gb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                    l2_regularization=1.0, random_state=42)
gb.fit(Xtr, ytr)                                   # handles NaN natively
p_gb = gb.predict_proba(Xte)[:, 1]

# ---------------------------------------------------------------- 7. EVALUATE
def report(name, proba=None, pred=None):
    pred = (proba >= 0.5).astype(int) if pred is None else pred
    out = f"{name:<26} acc={accuracy_score(yte, pred):.3f}"
    if proba is not None:
        out += f"  AUC={roc_auc_score(yte, proba):.3f}  AP={average_precision_score(yte, proba):.3f}"
    print(out)

print(f"Train rows: {len(train):,} | Test rows: {len(test):,} | podium rate: {ytr.mean():.3f}")
report("Baseline (grid<=3)", pred=base_pred)
report("Logistic Regression", proba=p_log)
report("Gradient Boosting", proba=p_gb)

# Per-race "pick the top 3" accuracy -- the metric that actually matches the task
test = test.assign(p=p_gb)
test["rank_pred"] = test.groupby("raceId")["p"].rank(ascending=False, method="first")
top3 = test[test["rank_pred"] <= 3]
print(f"\nPer-race: avg correct podium drivers out of 3 = "
      f"{top3.groupby('raceId')['podium'].sum().mean():.2f}")
winner = test[test["rank_pred"] == 1]
print(f"Winner picked correctly (top-1 prob driver actually won): "
      f"{(winner['positionOrder'] == 1).mean():.1%}")

# ---------------------------------------------------------------- 8. WHAT MATTERS?
from sklearn.inspection import permutation_importance
imp = permutation_importance(gb, Xte, yte, n_repeats=5, random_state=42, scoring="roc_auc")
print("\nFeature importance (drop in AUC when shuffled):")
for f, v in sorted(zip(FEATURES, imp.importances_mean), key=lambda x: -x[1]):
    print(f"  {f:<18} {v:.4f}")
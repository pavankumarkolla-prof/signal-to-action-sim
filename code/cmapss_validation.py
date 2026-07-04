#!/usr/bin/env python3
"""
C-MAPSS Predictive Maintenance Validation Experiment

Validates the PdM detection rates used in the Signal-to-Action simulation
against the NASA C-MAPSS Turbofan Engine Degradation dataset (FD001).

Approach:
  1. Load C-MAPSS FD001 (single operating condition, single fault mode)
  2. Remove near-constant sensors, normalize, engineer rolling features
  3. Cap RUL at 125 (piecewise linear degradation assumption)
  4. Train Random Forest and Gradient Boosting regressors
  5. Evaluate: RMSE, NASA Score, detection rate at various horizons
  6. Map detection rates to simulation parameters

Reference:
  Saxena et al., "Damage Propagation Modeling for Aircraft Engine Run-to-Failure
  Simulation," PHM 2008.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "data" / "cmapss" / "6. Turbofan Engine Degradation Simulation Data Set"
FIGURES_DIR = SCRIPT_DIR.parent / "figures"
RESULTS_DIR = SCRIPT_DIR.parent / "data"

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Sensors that are near-constant in FD001 (single op condition) -- remove
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                "sensor_16", "sensor_18", "sensor_19"]

USEFUL_SENSORS = [s for s in SENSOR_COLS if s not in DROP_SENSORS]

RUL_CAP = 125
WINDOW = 5


def load_data():
    train = pd.read_csv(DATA_DIR / "train_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS)
    test = pd.read_csv(DATA_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS)
    rul = pd.read_csv(DATA_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["rul"])
    return train, test, rul


def add_rul(df):
    max_c = df.groupby("unit")["cycle"].max().reset_index()
    max_c.columns = ["unit", "max_cycle"]
    df = df.merge(max_c, on="unit")
    df["rul"] = (df["max_cycle"] - df["cycle"]).clip(upper=RUL_CAP)
    df.drop("max_cycle", axis=1, inplace=True)
    return df


def normalize_sensors(train, test):
    """Normalize sensors using training statistics."""
    scaler = StandardScaler()
    train[USEFUL_SENSORS] = scaler.fit_transform(train[USEFUL_SENSORS])
    test[USEFUL_SENSORS] = scaler.transform(test[USEFUL_SENSORS])
    return train, test


def engineer_features(df):
    """Rolling mean and std over a window for each useful sensor."""
    feats = df[INDEX_COLS].copy()
    for s in USEFUL_SENSORS:
        grp = df.groupby("unit")[s]
        feats[f"{s}_mean"] = grp.transform(lambda x: x.rolling(WINDOW, min_periods=1).mean())
        feats[f"{s}_std"] = grp.transform(lambda x: x.rolling(WINDOW, min_periods=1).std().fillna(0))
        feats[s] = df[s]
    if "rul" in df.columns:
        feats["rul"] = df["rul"]
    return feats


def get_feature_cols(df):
    return [c for c in df.columns if c not in ["unit", "cycle", "rul"]]


def extract_test_last(test_feat):
    """Last cycle per engine for test evaluation."""
    idx = test_feat.groupby("unit")["cycle"].idxmax()
    return test_feat.loc[idx].reset_index(drop=True)


def nasa_score(y_true, y_pred):
    diff = y_pred - y_true
    return np.sum(np.where(diff < 0, np.exp(-diff / 13) - 1, np.exp(diff / 10) - 1))


def detection_rate(y_true, y_pred, horizon):
    """Fraction of engines with true RUL <= horizon that are correctly flagged."""
    near_failure = y_true <= horizon
    if near_failure.sum() == 0:
        return np.nan
    flagged = y_pred <= horizon
    return (near_failure & flagged).sum() / near_failure.sum()


def false_alarm_rate(y_true, y_pred, horizon):
    """Fraction of safe engines incorrectly flagged."""
    safe = y_true > horizon
    if safe.sum() == 0:
        return np.nan
    flagged = y_pred <= horizon
    return (safe & flagged).sum() / safe.sum()


def precision_at_horizon(y_true, y_pred, horizon):
    """Of engines flagged as near-failure, fraction that truly are."""
    flagged = y_pred <= horizon
    if flagged.sum() == 0:
        return np.nan
    return (flagged & (y_true <= horizon)).sum() / flagged.sum()


def run():
    print("=" * 70)
    print("C-MAPSS FD001 — Predictive Maintenance Validation")
    print("=" * 70)

    # Load
    print("\n[1/5] Loading data...")
    train, test, rul_true = load_data()
    n_train_engines = train["unit"].nunique()
    n_test_engines = test["unit"].nunique()
    print(f"  Train: {train.shape[0]:,} rows, {n_train_engines} engines")
    print(f"  Test:  {test.shape[0]:,} rows, {n_test_engines} engines")

    # Prep training
    print("\n[2/5] Preprocessing and feature engineering...")
    train = add_rul(train)
    train, test = normalize_sensors(train, test)
    train_feat = engineer_features(train)
    test_feat = engineer_features(test)
    test_last = extract_test_last(test_feat)

    feat_cols = get_feature_cols(train_feat)
    X_train = train_feat[feat_cols].values
    y_train = train_feat["rul"].values
    X_test = test_last[feat_cols].values
    y_test = rul_true["rul"].values

    print(f"  Features: {len(feat_cols)}")
    print(f"  Train samples: {X_train.shape[0]:,}")
    print(f"  Test engines: {X_test.shape[0]}")

    # Train
    print("\n[3/5] Training models...")
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_leaf=5,
            n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            min_samples_leaf=10, subsample=0.8, random_state=42),
    }

    results = {}
    for name, model in models.items():
        print(f"  {name}...", end=" ")
        model.fit(X_train, y_train)
        y_pred = np.clip(model.predict(X_test), 0, RUL_CAP)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        score = nasa_score(y_test, y_pred)

        results[name] = {"y_pred": y_pred, "RMSE": rmse, "MAE": mae, "R2": r2, "Score": score}
        print(f"RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.3f}, Score={score:.0f}")

    # Detection rates
    print("\n[4/5] Detection & false alarm rates...")
    horizons = [10, 15, 20, 30, 50]
    det_rows = []

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_pred = results[best_name]["y_pred"]

    # Per-model detection/false-alarm rates at every horizon (so every row of
    # the paper's C-MAPSS table is reproducible, not just the best model).
    print(f"\n  Per-model detection rate (DR) and false-alarm rate (FAR):")
    print(f"  {'Model':<18}{'DR@30c':>8}{'FAR@30c':>9}{'DR@50c':>8}{'FAR@50c':>9}")
    for name in results:
        p = results[name]["y_pred"]
        print(f"  {name:<18}{detection_rate(y_test,p,30):>7.1%}{false_alarm_rate(y_test,p,30):>8.1%}"
              f"{detection_rate(y_test,p,50):>7.1%}{false_alarm_rate(y_test,p,50):>8.1%}")

    print(f"\n  Best model: {best_name}")
    print(f"  {'Horizon':>8}  {'Detect':>8}  {'FalseAlm':>8}  {'Precision':>9}")
    print(f"  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*9}")
    for h in horizons:
        dr = detection_rate(y_test, best_pred, h)
        far = false_alarm_rate(y_test, best_pred, h)
        prec = precision_at_horizon(y_test, best_pred, h)
        print(f"  {h:>6}c  {dr:>7.1%}  {far:>7.1%}  {prec:>8.1%}")
        det_rows.append({"Horizon": h, "Detection": dr, "FalseAlarm": far, "Precision": prec})

    # Per-model detection rows for the paper table
    for name in results:
        p = results[name]["y_pred"]
        det_rows.append({"Model": name, "DR@30c": detection_rate(y_test, p, 30),
                         "DR@50c": detection_rate(y_test, p, 50)})

    # Mapping to paper params
    print("\n[5/5] Mapping to paper simulation parameters...")
    dr_30 = detection_rate(y_test, best_pred, 30)
    dr_50 = detection_rate(y_test, best_pred, 50)
    print(f"  30-cycle detection rate: {dr_30:.1%}  (paper Partial = 72%)")
    print(f"  50-cycle detection rate: {dr_50:.1%}  (paper Full Stack = 82%)")

    # Save
    pd.DataFrame([{k: v for k, v in r.items() if k != "y_pred"} for r in results.values()],
                 index=results.keys()).to_csv(RESULTS_DIR / "cmapss_results.csv")
    pd.DataFrame(det_rows).to_csv(RESULTS_DIR / "cmapss_detection_rates.csv", index=False)

    # Figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for idx, (name, res) in enumerate(results.items()):
            ax = axes[idx]
            ax.scatter(y_test, res["y_pred"], alpha=0.6, s=40, c="#0066FF", edgecolors="k", linewidths=0.3)
            ax.plot([0, RUL_CAP], [0, RUL_CAP], "r--", lw=1.5, label="Perfect prediction")
            ax.fill_between([0, RUL_CAP], [0-15, RUL_CAP-15], [0+15, RUL_CAP+15],
                            alpha=0.1, color="green", label="±15 cycles")
            ax.set_xlabel("True RUL (cycles)", fontsize=12)
            ax.set_ylabel("Predicted RUL (cycles)", fontsize=12)
            ax.set_title(f"{name}\nRMSE={res['RMSE']:.1f}, R²={res['R2']:.3f}", fontsize=12)
            ax.legend(fontsize=9)
            ax.set_xlim(-5, RUL_CAP + 10)
            ax.set_ylim(-5, RUL_CAP + 10)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "cmapss_rul_prediction.pdf", bbox_inches="tight", dpi=150)
        plt.savefig(FIGURES_DIR / "cmapss_rul_prediction.png", bbox_inches="tight", dpi=150)
        plt.close()

        fig, ax = plt.subplots(figsize=(8, 5))
        for name, res in results.items():
            drs = [detection_rate(y_test, res["y_pred"], h) * 100 for h in horizons]
            ax.plot(horizons, drs, "o-", lw=2, ms=7, label=name)
        ax.axhline(78, color="gray", ls="--", alpha=0.7, label="Paper: Partial (78%)")
        ax.axhline(85, color="gray", ls=":", alpha=0.7, label="Paper: Full Stack (85%)")
        ax.set_xlabel("Failure Horizon (cycles)", fontsize=12)
        ax.set_ylabel("Detection Rate (%)", fontsize=12)
        ax.set_title("PdM Detection Rate vs. Failure Horizon\n(NASA C-MAPSS FD001)", fontsize=12)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "cmapss_detection_rates.pdf", bbox_inches="tight", dpi=150)
        plt.savefig(FIGURES_DIR / "cmapss_detection_rates.png", bbox_inches="tight", dpi=150)
        plt.close()
        print("\n  Figures saved to figures/")
    except ImportError:
        print("\n  matplotlib not found, skipping figures")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    run()

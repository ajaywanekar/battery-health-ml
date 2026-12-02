"""Compare four models for State of Health (SOH) prediction, tested on a battery the model has never seen,
then estimate Remaining Useful Life (RUL).

Validation: leave-one-battery-out. Train on three cells, test on the fourth, repeat for all four.

RUL: end of life (EOL) = SOH 70% (1.4 Ah of the rated 2.0 Ah). At a given cycle, the test battery's
current health is the mean of its last 10 predicted SOH values; remaining cycles = (current SOH - 70%)
divided by the average fade rate (SOH lost per cycle) of the training batteries. Extrapolating each
battery's own short-term trend was tried first and was less stable, because these cells partly
recover capacity after rest periods.

Uncertainty: Gaussian Process standard deviations are rescaled so that, on the training batteries
(inner leave-one-battery-out), 95% of true values fall inside the band. The scale factor never sees
the test battery.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FEATURES = ["t_3v8_3v5_s", "v_mean_first500s", "v_drop_first500s", "temp_rise_first500s", "cc_charge_time_s"]
EOL_SOH = 0.70
RUL_MODEL = "XGBoost"
SMOOTH = 10


def models():
    kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(len(FEATURES))) + WhiteKernel(1e-3)
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0),
        "Gaussian Process": make_pipeline(
            StandardScaler(), GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0)
        ),
    }


def gp_calibration_factor(train):
    """Scale for GP std so 95% of inner-held-out training targets fall inside +/-1.96 std."""
    z = []
    for b in train.battery.unique():
        inner_train, inner_test = train[train.battery != b], train[train.battery == b]
        gp = models()["Gaussian Process"].fit(inner_train[FEATURES], inner_train.soh)
        mu, sd = gp.predict(inner_test[FEATURES], return_std=True)
        z.extend(np.abs(inner_test.soh - mu) / sd)
    return float(np.quantile(z, 0.95) / 1.96)


def leave_one_battery_out(df):
    preds, rows = [], []
    for test_b in sorted(df.battery.unique()):
        train, test = df[df.battery != test_b], df[df.battery == test_b]
        for name, model in models().items():
            model.fit(train[FEATURES], train.soh)
            if name == "Gaussian Process":
                mean, std = model.predict(test[FEATURES], return_std=True)
                std = std * gp_calibration_factor(train)
            else:
                mean, std = model.predict(test[FEATURES]), np.full(len(test), np.nan)
            rows.append({"model": name, "test_battery": test_b,
                         "rmse_pct": 100 * np.sqrt(mean_squared_error(test.soh, mean)),
                         "mae_pct": 100 * mean_absolute_error(test.soh, mean),
                         "r2": r2_score(test.soh, mean)})
            preds.append(pd.DataFrame({"battery": test_b, "cycle": test.cycle.values, "model": name,
                                       "soh_true": test.soh.values, "soh_pred": mean, "soh_std": std}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def fade_rate(train):
    """Average SOH lost per cycle across training batteries (straight-line fit per battery)."""
    return float(np.mean([np.polyfit(g.cycle, g.soh, 1)[0] for _, g in train.groupby("battery")]))


def rul_table(df, preds):
    rows = []
    for b, g in preds[preds.model == RUL_MODEL].groupby("battery"):
        g = g.sort_values("cycle")
        c, y, p = g.cycle.values, g.soh_true.values, g.soh_pred.values
        below = np.where(y <= EOL_SOH)[0]
        if not len(below):
            rows.append({"battery": b, "true_eol_cycle": "not reached in test"})
            continue
        eol, rate = int(c[below[0]]), fade_rate(df[df.battery != b])
        for frac in (0.5, 0.75):
            now = int(round(frac * eol))
            soh_now = p[(c <= now) & (c > now - SMOOTH)].mean()
            pred = (soh_now - EOL_SOH) / -rate
            rows.append({"battery": b, "true_eol_cycle": eol, "predict_at_cycle": now, "true_rul": eol - now,
                         "pred_rul": round(pred, 1), "rul_error_cycles": round(pred - (eol - now), 1)})
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(ROOT / "data" / "features.csv")
    metrics, preds = leave_one_battery_out(df)
    RESULTS.mkdir(exist_ok=True)
    metrics.round(4).to_csv(RESULTS / "metrics_by_battery.csv", index=False)
    preds.to_csv(RESULTS / "predictions.csv", index=False)

    summary = metrics.groupby("model")[["rmse_pct", "mae_pct", "r2"]].mean().sort_values("rmse_pct").round(3)
    summary.to_csv(RESULTS / "metrics_summary.csv")
    print("SOH error on an unseen battery (percentage points), mean of 4 leave-one-battery-out folds:")
    print(summary, "\n")
    print(metrics.pivot(index="model", columns="test_battery", values="rmse_pct").round(2), "\n")

    rul = rul_table(df, preds)
    rul.to_csv(RESULTS / "rul.csv", index=False)
    err = pd.to_numeric(rul.get("rul_error_cycles"), errors="coerce").dropna()
    print(f"RUL from {RUL_MODEL} SOH predictions (EOL = SOH {EOL_SOH:.0%}), predicted at 50% and 75% of life:")
    print(rul.to_string(index=False))
    print(f"Mean absolute RUL error: {err.abs().mean():.1f} cycles\n")

    gp = preds[preds.model == "Gaussian Process"]
    inside = (np.abs(gp.soh_true - gp.soh_pred) <= 1.96 * gp.soh_std).mean()
    print(f"Gaussian Process calibrated 95% band: contains true SOH for {inside:.1%} of cycles, "
          f"average half-width {100 * 1.96 * gp.soh_std.mean():.1f} percentage points")


if __name__ == "__main__":
    main()

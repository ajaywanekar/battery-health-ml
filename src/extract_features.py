"""Read the NASA Ames battery .mat files and build one row of health features per discharge cycle.

Target: State of Health (SOH) = measured discharge capacity / rated capacity (2.0 Ah).

Features avoid the full-discharge capacity itself (that would leak the answer). They use only
signals a battery management system can see during normal use:
  - partial discharge window: time for the voltage to fall from 3.8 V to 3.5 V
  - voltage and temperature behaviour early in the discharge
  - the preceding charge: time in constant-current (CC) charging until 4.2 V
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
OUT = ROOT / "data" / "features.csv"
BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
RATED_AH = 2.0


def _arr(d, key):
    return np.asarray(d[key]).ravel().astype(float)


def time_between(t, v, v_hi, v_lo):
    """Seconds for a falling voltage curve to go from v_hi to v_lo (NaN if never crossed)."""
    i_hi = np.argmax(v <= v_hi) if (v <= v_hi).any() else None
    i_lo = np.argmax(v <= v_lo) if (v <= v_lo).any() else None
    if i_hi is None or i_lo is None or i_lo <= i_hi:
        return np.nan
    return t[i_lo] - t[i_hi]


def cc_charge_time(c):
    """Seconds of constant-current charging before the cell first reaches 4.2 V."""
    t, v = _arr(c, "Time"), _arr(c, "Voltage_measured")
    hit = np.where(v >= 4.2)[0]
    return t[hit[0]] - t[0] if len(hit) else np.nan


def battery_rows(name):
    m = loadmat(RAW / f"{name}.mat")
    cycles = m[name][0, 0]["cycle"][0]
    rows, last_charge, k = [], np.nan, 0
    for cyc in cycles:
        kind = str(cyc["type"][0])
        d = cyc["data"][0, 0]
        if kind == "charge":
            last_charge = cc_charge_time(d)
        elif kind == "discharge":
            t, v, temp = _arr(d, "Time"), _arr(d, "Voltage_measured"), _arr(d, "Temperature_measured")
            cap = float(np.asarray(d["Capacity"]).ravel()[0])
            early = t <= 500
            k += 1
            rows.append(
                {
                    "battery": name,
                    "cycle": k,
                    "ambient_c": float(cyc["ambient_temperature"][0, 0]),
                    "t_3v8_3v5_s": time_between(t, v, 3.8, 3.5),
                    "v_mean_first500s": v[early].mean(),
                    "v_drop_first500s": v[early][0] - v[early][-1],
                    "temp_rise_first500s": temp[early][-1] - temp[early][0],
                    "t_to_peak_temp_s": t[np.argmax(temp)] - t[0],
                    "cc_charge_time_s": last_charge,
                    "capacity_ah": cap,
                    "soh": cap / RATED_AH,
                }
            )
    return rows


def main():
    df = pd.DataFrame([r for b in BATTERIES for r in battery_rows(b)])
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} discharge cycles kept ({before - len(df)} dropped for missing values) -> {OUT}")
    print(df.groupby("battery").agg(cycles=("cycle", "max"), soh_start=("soh", "first"), soh_end=("soh", "last")).round(3))


if __name__ == "__main__":
    main()

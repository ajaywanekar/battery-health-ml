"""Unit tests for the feature and RUL helpers (no NASA data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extract_features import cc_charge_time, time_between  # noqa: E402
from train_evaluate import fade_rate  # noqa: E402


def test_time_between_falling_curve():
    t = np.arange(0, 100.0)
    v = np.round(4.2 - 0.01 * t, 2)           # 3.8 V at t=40, 3.5 V at t=70
    assert time_between(t, v, 3.8, 3.5) == 30


def test_time_between_never_crossed_is_nan():
    t = np.arange(0, 10.0)
    v = np.full(10, 4.0)
    assert np.isnan(time_between(t, v, 3.8, 3.5))


def test_cc_charge_time():
    c = {"Time": np.arange(0, 10.0), "Voltage_measured": np.array([3.9, 4.0, 4.1, 4.2, 4.2, 4.2, 4.2, 4.2, 4.2, 4.2])}
    assert cc_charge_time(c) == 3


def test_cc_charge_time_never_reaches_4v2():
    c = {"Time": np.arange(0, 5.0), "Voltage_measured": np.full(5, 4.0)}
    assert np.isnan(cc_charge_time(c))


def test_fade_rate_is_mean_slope():
    rows = [{"battery": b, "cycle": c, "soh": 1.0 - s * c} for b, s in (("A", 0.002), ("B", 0.004)) for c in range(50)]
    assert abs(fade_rate(pd.DataFrame(rows)) - (-0.003)) < 1e-9

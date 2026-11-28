import numpy as np
import pandas as pd

from src.backtest import diebold_mariano
from src.models import naive_persist, seasonal_naive, yoy_from_path


def toy_panel(growth=0.002, n=60):
    idx = pd.date_range("2015-01-01", periods=n, freq="MS")
    return pd.DataFrame({"cpi_overall": 100 * np.exp(growth * np.arange(n))}, index=idx)


def test_naive_keeps_inflation_constant():
    p = toy_panel()
    y = np.log(p["cpi_overall"])
    yoy = yoy_from_path(p, naive_persist(y, 12))
    expected = (np.exp(0.002 * 12) - 1) * 100
    assert np.allclose(yoy, expected)


def test_seasonal_naive_repeats_last_year():
    p = toy_panel()
    y = np.log(p["cpi_overall"])
    path = seasonal_naive(y, 12)
    assert np.allclose(np.diff(np.concatenate([[y.iloc[-1]], path])), 0.002)


def test_diebold_mariano_detects_better_forecasts():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 0.5, 200), rng.normal(0, 1.0, 200)
    r = diebold_mariano(e_good, e_bad, h=1)
    assert r["statistic"] < 0 and r["p_value"] < 0.01
    assert diebold_mariano(e_good, e_good, h=3)["p_value"] == 1.0

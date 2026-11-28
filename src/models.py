"""Forecasting models for Malaysia's headline CPI.

Every model takes the history up to (and including) the forecast origin and
returns the forecast of log CPI for the next H months. Inflation forecasts are
derived from these paths, so all models are compared on the same quantity.

  Naive (inflation persists)   y/y inflation stays at today's rate
  Seasonal naive               the next h months repeat last year's monthly changes
  ETS                          Holt-Winters: damped additive trend + additive seasonality on log CPI
  SARIMA                       SARIMA(1,1,0)(1,0,0)[12] with drift on log CPI (order chosen by AIC on 2000-2015)
  Ridge (direct)               one regularised linear model per horizon, on lagged monthly changes
                               of headline and the 13 divisions, plus calendar month
  Ridge + PPI (direct)         same, plus lagged producer-price changes
  Gradient boosting + PPI      same features as Ridge + PPI, non-linear trees
  Ensemble                     average of ETS, SARIMA and Ridge + PPI (fixed in advance)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import DIVISIONS, MODEL_START, RANDOM_STATE

warnings.filterwarnings("ignore")

STAT_MODELS = ["Naive (inflation persists)", "Seasonal naive", "ETS", "SARIMA"]
ML_MODELS = ["Ridge (direct)", "Ridge + PPI (direct)", "Gradient boosting + PPI"]
ENSEMBLE = "Ensemble (ETS + SARIMA + Ridge+PPI)"
ENSEMBLE_MEMBERS = ["ETS", "SARIMA", "Ridge + PPI (direct)"]
ALL_MODELS = STAT_MODELS + ML_MODELS + [ENSEMBLE]
SARIMA_ORDER, SARIMA_SEASONAL = (1, 1, 0), (1, 0, 0, 12)  # lowest AIC on 2000-2015 among candidates


def log_cpi(panel: pd.DataFrame) -> pd.Series:
    return np.log(panel["cpi_overall"])


# ---------------- statistical ----------------
def naive_persist(y: pd.Series, H: int) -> np.ndarray:
    growth = y.iloc[-1] - y.iloc[-13]
    return y.iloc[-1] + growth * np.arange(1, H + 1) / 12


def seasonal_naive(y: pd.Series, H: int) -> np.ndarray:
    # log change from t-12 to t-12+h, repeated from today (for h > 12 it wraps around a year)
    base = y.iloc[-13]
    last_year = y.iloc[-12:].to_numpy() - base
    reps = int(np.ceil(H / 12))
    path, level = [], y.iloc[-1]
    for r in range(reps):
        path.extend(level + last_year)
        level = level + last_year[-1]
    return np.array(path[:H])


def ets(y: pd.Series, H: int) -> np.ndarray:
    m = ExponentialSmoothing(y[MODEL_START:], trend="add", damped_trend=True, seasonal="add",
                             seasonal_periods=12, initialization_method="estimated").fit(optimized=True)
    return np.asarray(m.forecast(H))


def sarima(y: pd.Series, H: int, alpha: float | None = None):
    m = SARIMAX(y[MODEL_START:], order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL, trend="c",
                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    f = m.get_forecast(H)
    if alpha is None:
        return np.asarray(f.predicted_mean)
    ci = np.asarray(f.conf_int(alpha=alpha))
    return np.asarray(f.predicted_mean), ci[:, 0], ci[:, 1]


# ---------------- machine learning (direct multi-horizon) ----------------
def features(panel: pd.DataFrame, use_ppi: bool) -> pd.DataFrame:
    lp = np.log(panel["cpi_overall"])
    f = pd.DataFrame(index=panel.index)
    mom = lp.diff() * 100
    for k in range(1, 13):
        f[f"mom_l{k}"] = mom.shift(k - 1)
    f["yoy"] = (lp - lp.shift(12)) * 100
    for d in DIVISIONS:
        dm = np.log(panel[f"cpi_{d}"]).diff() * 100
        f[f"div{d}_mom"] = dm
        f[f"div{d}_3m"] = dm.rolling(3).sum()
    month = panel.index.month
    for mth in range(1, 13):
        f[f"m{mth}"] = (month == mth).astype(float)
    if use_ppi:
        lppi = np.log(panel["ppi"])
        pm = lppi.diff() * 100
        for k in range(1, 7):
            f[f"ppi_mom_l{k}"] = pm.shift(k - 1)
        f["ppi_yoy"] = (lppi - lppi.shift(12)) * 100
    return f


def direct_ml(panel: pd.DataFrame, H: int, kind: str, use_ppi: bool, horizons=None) -> np.ndarray:
    """Forecast log CPI at the requested horizons (others are interpolated in log space)."""
    lp = np.log(panel["cpi_overall"])
    X = features(panel, use_ppi)
    hs = sorted(set(horizons or range(1, H + 1)) | {H})
    out = {}
    for h in hs:
        target = (lp.shift(-h) - lp) * 100
        data = X.join(target.rename("y"))
        train = data.iloc[:-h].dropna() if h > 0 else data.dropna()
        train = train[train.index >= pd.Timestamp(MODEL_START)]
        if kind == "ridge":
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 13)))
        else:
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3,
                                                  min_samples_leaf=15, random_state=RANDOM_STATE)
        model.fit(train.drop(columns="y"), train["y"])
        out[h] = float(model.predict(X.iloc[[-1]])[0]) / 100
    known = np.array(sorted(out))
    path = np.interp(np.arange(1, H + 1), np.concatenate([[0], known]), np.concatenate([[0], [out[k] for k in known]]))
    return lp.iloc[-1] + path


def forecast(name: str, panel: pd.DataFrame, H: int, horizons=None) -> np.ndarray:
    y = log_cpi(panel)
    if name == "Naive (inflation persists)":
        return naive_persist(y, H)
    if name == "Seasonal naive":
        return seasonal_naive(y, H)
    if name == "ETS":
        return ets(y, H)
    if name == "SARIMA":
        return sarima(y, H)
    if name == "Ridge (direct)":
        return direct_ml(panel, H, "ridge", False, horizons)
    if name == "Ridge + PPI (direct)":
        return direct_ml(panel, H, "ridge", True, horizons)
    if name == "Gradient boosting + PPI":
        return direct_ml(panel, H, "gbm", True, horizons)
    if name == ENSEMBLE:
        return np.mean([forecast(m, panel, H, horizons) for m in ENSEMBLE_MEMBERS], axis=0)
    raise ValueError(name)


def yoy_from_path(panel: pd.DataFrame, path: np.ndarray) -> np.ndarray:
    """Turn a forecast log-CPI path into y/y inflation (%) for each forecast month."""
    lp = log_cpi(panel).to_numpy()
    full = np.concatenate([lp, path])
    n = len(lp)
    return (np.exp(full[n:] - full[n - 12: n - 12 + len(path)]) - 1) * 100

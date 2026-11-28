"""CRISP-DM phase 5: rolling-origin backtest.

For every month t from BACKTEST_START to the second-to-last month, each model is
fitted only on data up to t and forecasts the next 12 months. The forecast is
turned into y/y headline inflation at horizons h = 1, 3, 6, 12 and compared with
what DOSM actually published. This mimics forecasting in real time (no future
data, models refitted every month). Data revisions are ignored: the latest
vintage is used for history.

Accuracy is in percentage points (pp) of y/y inflation. The Diebold-Mariano test
(with the Harvey-Leybourne-Newbold small-sample correction) checks whether a
model is significantly more accurate than the naive benchmark.

Usage:
    python -m src.backtest
"""
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

from src.config import BACKTEST_CSV, BACKTEST_JSON, BACKTEST_START, HORIZONS, PANEL_CSV
from src.models import ALL_MODELS, ENSEMBLE, ENSEMBLE_MEMBERS, forecast, yoy_from_path

BENCHMARK = "Naive (inflation persists)"
PERIODS = {"2016–2019 (stable)": ("2016-01-01", "2019-12-31"),
           "2020–2021 (COVID)": ("2020-01-01", "2021-12-31"),
           "2022–2026 (post-COVID)": ("2022-01-01", "2026-12-31")}


def load_panel() -> pd.DataFrame:
    p = pd.read_csv(PANEL_CSV, parse_dates=["date"], index_col="date")
    p.index.freq = "MS"
    return p


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> dict:
    """H0: equal squared-error accuracy. Negative statistic = model 1 is more accurate."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    if np.allclose(d, 0):
        return {"statistic": 0.0, "p_value": 1.0, "n": int(n)}  # identical forecasts
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        var = gamma[0] / n
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"statistic": float(stat), "p_value": float(p), "n": int(n)}


def run() -> pd.DataFrame:
    panel = load_panel()
    actual_yoy = panel["cpi_overall_yoy"]
    origins = panel.index[(panel.index >= pd.Timestamp(BACKTEST_START)) & (panel.index < panel.index[-1])]
    rows = []
    t0 = time.time()
    for i, origin in enumerate(origins):
        hist = panel.loc[:origin]
        paths = {}
        for m in ALL_MODELS:
            if m == ENSEMBLE:
                paths[m] = np.mean([paths[k] for k in ENSEMBLE_MEMBERS], axis=0)
            else:
                paths[m] = forecast(m, hist, 12, horizons=HORIZONS)
        for m, path in paths.items():
            yoy = yoy_from_path(hist, path)
            for h in HORIZONS:
                target = origin + pd.DateOffset(months=h)
                if target in actual_yoy.index:
                    rows.append({"origin": origin, "target": target, "h": h, "model": m,
                                 "forecast": float(yoy[h - 1]), "actual": float(actual_yoy[target])})
        if (i + 1) % 24 == 0:
            print(f"  {i + 1}/{len(origins)} origins ({time.time() - t0:.0f}s)")
    bt = pd.DataFrame(rows)
    bt["error"] = bt["forecast"] - bt["actual"]
    return bt


def summarise(bt: pd.DataFrame) -> dict:
    out = {"benchmark": BENCHMARK, "n_origins": int(bt["origin"].nunique()),
           "first_origin": str(bt["origin"].min().date()), "last_origin": str(bt["origin"].max().date()),
           "by_model_h": [], "by_period": [], "dm_vs_benchmark": []}
    for (m, h), g in bt.groupby(["model", "h"]):
        out["by_model_h"].append({"model": m, "h": int(h), "mae": float(g["error"].abs().mean()),
                                  "rmse": float(np.sqrt((g["error"] ** 2).mean())), "bias": float(g["error"].mean()),
                                  "n": int(len(g))})
    for name, (a, b) in PERIODS.items():
        sub = bt[(bt["target"] >= a) & (bt["target"] <= b)]
        for (m, h), g in sub.groupby(["model", "h"]):
            out["by_period"].append({"period": name, "model": m, "h": int(h), "mae": float(g["error"].abs().mean())})
    for h in HORIZONS:
        base = bt[(bt["model"] == BENCHMARK) & (bt["h"] == h)].set_index("origin")["error"]
        for m in bt["model"].unique():
            if m == BENCHMARK:
                continue
            e = bt[(bt["model"] == m) & (bt["h"] == h)].set_index("origin")["error"].reindex(base.index)
            r = diebold_mariano(e.to_numpy(), base.to_numpy(), h)
            out["dm_vs_benchmark"].append({"model": m, "h": h, **r})
    mae = pd.DataFrame(out["by_model_h"]).pivot(index="model", columns="h", values="mae")
    out["avg_mae_rank"] = mae.mean(axis=1).sort_values().round(4).to_dict()
    out["best_model"] = next(iter(out["avg_mae_rank"]))
    return out


def main() -> None:
    bt = run()
    bt.to_csv(BACKTEST_CSV, index=False)
    s = summarise(bt)
    BACKTEST_JSON.write_text(json.dumps(s, indent=2), encoding="utf-8")
    mae = pd.DataFrame(s["by_model_h"]).pivot(index="model", columns="h", values="mae")
    mae["average"] = mae.mean(axis=1)
    print(f"\nMAE of y/y inflation forecasts (pp), {s['n_origins']} origins "
          f"{s['first_origin']} to {s['last_origin']}:")
    print(mae.sort_values("average").round(3).to_string())
    dm = pd.DataFrame(s["dm_vs_benchmark"]).pivot(index="model", columns="h", values="p_value")
    print("\nDiebold-Mariano p-values vs naive (small = significantly different):")
    print(dm.round(3).to_string())
    print(f"Best on average: {s['best_model']}. Saved {BACKTEST_CSV.name}, {BACKTEST_JSON.name}")


if __name__ == "__main__":
    main()

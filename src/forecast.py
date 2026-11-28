"""CRISP-DM phase 6: forecast the next 12 months of Malaysian headline inflation.

Every model is refitted on all data up to the latest month. Prediction intervals
for each model come from that model's own backtest errors (empirical quantiles
of forecast minus actual at each horizon, interpolated between the evaluated
horizons). They are therefore honest about how wrong the model has been in
practice, including during COVID.

Usage:
    python -m src.forecast
"""
import json

import numpy as np
import pandas as pd

from src.backtest import load_panel
from src.config import BACKTEST_CSV, BACKTEST_JSON, FORECAST_CSV, FORECAST_JSON, FORECAST_MONTHS, HORIZONS, INTERVAL
from src.models import ALL_MODELS, ENSEMBLE, ENSEMBLE_MEMBERS, forecast, yoy_from_path


def error_quantiles(bt: pd.DataFrame, model: str, q: float) -> np.ndarray:
    """Quantile q of backtest errors for months 1..12 (linear interpolation between evaluated horizons)."""
    e = bt[bt["model"] == model].groupby("h")["error"].quantile(q)
    hs = np.array(HORIZONS)
    return np.interp(np.arange(1, FORECAST_MONTHS + 1), np.concatenate([[0], hs]),
                     np.concatenate([[0.0], e.reindex(hs).to_numpy()]))


def main() -> None:
    panel = load_panel()
    bt = pd.read_csv(BACKTEST_CSV)
    summary = json.loads(BACKTEST_JSON.read_text(encoding="utf-8"))
    last = panel.index[-1]
    months = pd.date_range(last + pd.DateOffset(months=1), periods=FORECAST_MONTHS, freq="MS")
    lo_q, hi_q = (1 - INTERVAL) / 2, 1 - (1 - INTERVAL) / 2

    paths = {}
    for m in ALL_MODELS:
        paths[m] = (np.mean([paths[k] for k in ENSEMBLE_MEMBERS], axis=0) if m == ENSEMBLE
                    else forecast(m, panel, FORECAST_MONTHS))
    rows = []
    for m, path in paths.items():
        yoy = yoy_from_path(panel, path)
        # error = forecast - actual  =>  actual = forecast - error
        lo = yoy - error_quantiles(bt, m, hi_q)
        hi = yoy - error_quantiles(bt, m, lo_q)
        for i, d in enumerate(months):
            rows.append({"month": d.date(), "model": m, "h": i + 1, "cpi": round(float(np.exp(path[i])), 2),
                         "yoy": round(float(yoy[i]), 3), "lo": round(float(lo[i]), 3), "hi": round(float(hi[i]), 3)})
    fc = pd.DataFrame(rows)
    fc.to_csv(FORECAST_CSV, index=False)

    best = summary["best_model"]
    b = fc[fc["model"] == best].reset_index(drop=True)
    # Calendar-year 2026 average inflation: 10 published months + forecast for the rest.
    year = last.year
    hist_year = panel.loc[str(year), "cpi_overall"]
    prev_year = panel.loc[str(year - 1), "cpi_overall"].mean()
    fc_year = b[pd.to_datetime(b["month"]).dt.year == year]["cpi"]
    annual = (np.concatenate([hist_year.to_numpy(), fc_year.to_numpy()]).mean() / prev_year - 1) * 100
    out = {
        "last_actual_month": str(last.date()), "last_actual_yoy": round(float(panel["cpi_overall_yoy"].iloc[-1]), 2),
        "model": best, "interval": INTERVAL,
        "next_month": {"month": str(b.loc[0, "month"]), "yoy": b.loc[0, "yoy"], "lo": b.loc[0, "lo"], "hi": b.loc[0, "hi"]},
        "in_6_months": {"month": str(b.loc[5, "month"]), "yoy": b.loc[5, "yoy"], "lo": b.loc[5, "lo"], "hi": b.loc[5, "hi"]},
        "in_12_months": {"month": str(b.loc[11, "month"]), "yoy": b.loc[11, "yoy"], "lo": b.loc[11, "lo"],
                         "hi": b.loc[11, "hi"]},
        "annual_average_current_year": {"year": year, "inflation": round(float(annual), 2),
                                        "months_published": int(len(hist_year))},
        "peak": {"month": str(b.loc[b["yoy"].idxmax(), "month"]), "yoy": float(b["yoy"].max())},
        "all_models_12m": {m: float(fc[(fc["model"] == m) & (fc["h"] == 12)]["yoy"].iloc[0]) for m in ALL_MODELS},
    }
    FORECAST_JSON.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"Latest: {out['last_actual_yoy']}% y/y in {out['last_actual_month']}. Forecast ({best}, "
          f"{INTERVAL:.0%} interval):")
    for k in ["next_month", "in_6_months", "in_12_months"]:
        v = out[k]
        print(f"  {v['month']}: {v['yoy']:.2f}%  [{v['lo']:.2f}, {v['hi']:.2f}]")
    a = out["annual_average_current_year"]
    print(f"  {a['year']} annual average: {a['inflation']:.2f}% ({a['months_published']} months published)")
    print("12-month-ahead by model:", {k: round(v, 2) for k, v in out["all_models_12m"].items()})
    print(f"Saved {FORECAST_CSV.name}, {FORECAST_JSON.name}")


if __name__ == "__main__":
    main()

"""CRISP-DM phases 2-3: load DOSM price data, build one monthly panel, describe it.

Data (Department of Statistics Malaysia, via OpenDOSM / data.gov.my):
  cpi_2d.csv       Consumer Price Index by MCOICOP division, monthly, 2010 = 100
  cpi_2d_core.csv  Core CPI by division (excludes volatile items and administered prices)
  ppi.csv          Producer Price Index (the 'abs' series is the index level)

Usage:
    python -m src.data_prep
"""
import json
import urllib.request

import pandas as pd

from src.config import (
    CORE_CSV, CPI_CSV, DIVISIONS, EDA_JSON, PANEL_CSV, PPI_CSV, PROCESSED_DIR, REPORTS_DIR, SOURCES,
)


def ensure_raw() -> None:
    for path, url in SOURCES.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)


def wide(path, prefix: str) -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["date"])
    w = d.pivot(index="date", columns="division", values="index")
    w.columns = [f"{prefix}_{c}" for c in w.columns]
    return w


def build_panel() -> pd.DataFrame:
    cpi = wide(CPI_CSV, "cpi")
    core = wide(CORE_CSV, "core")[["core_overall"]]
    ppi = pd.read_csv(PPI_CSV, parse_dates=["date"]).query("series == 'abs'").set_index("date")[["index"]]
    ppi.columns = ["ppi"]
    panel = cpi.join(core, how="left").join(ppi, how="left").sort_index()
    panel.index = pd.DatetimeIndex(panel.index, freq="MS")
    for c in [c for c in panel.columns]:
        panel[f"{c}_yoy"] = (panel[c] / panel[c].shift(12) - 1) * 100
    panel["cpi_overall_mom"] = (panel["cpi_overall"] / panel["cpi_overall"].shift(1) - 1) * 100
    return panel


def describe(p: pd.DataFrame) -> dict:
    y = p["cpi_overall_yoy"].dropna()
    annual = p["cpi_overall"].resample("YE").mean()
    annual_infl = (annual / annual.shift(1) - 1).dropna() * 100
    last = p.index.max()
    mom = p["cpi_overall_mom"].dropna()
    seasonal = mom["2000":].groupby(mom["2000":].index.month).mean()
    div_yoy = {k: round(float(p[f"cpi_{k}_yoy"].iloc[-1]), 2) for k in DIVISIONS}
    div_vol = {k: round(float(p[f"cpi_{k}_yoy"]["2010":].std()), 2) for k in DIVISIONS}
    lead = {}
    pp = p[["ppi_yoy", "cpi_overall_yoy"]].dropna()
    for lag in range(0, 13):
        lead[lag] = round(float(pp["ppi_yoy"].shift(lag).corr(pp["cpi_overall_yoy"])), 3)
    return {
        "first_month": str(p.index.min().date()), "last_month": str(last.date()), "n_months": int(len(p)),
        "latest": {"cpi": float(p["cpi_overall"].iloc[-1]), "yoy": round(float(y.iloc[-1]), 2),
                   "core_yoy": round(float(p["core_overall_yoy"].dropna().iloc[-1]), 2),
                   "ppi_yoy": round(float(p["ppi_yoy"].dropna().iloc[-1]), 2)},
        "annual_inflation": {str(k.year): round(float(v), 2) for k, v in annual_infl.items()},
        "yoy_stats_since_2000": {"mean": round(float(y["2000":].mean()), 2), "std": round(float(y["2000":].std()), 2),
                                 "min": round(float(y["2000":].min()), 2), "min_month": str(y["2000":].idxmin().date()),
                                 "max": round(float(y["2000":].max()), 2), "max_month": str(y["2000":].idxmax().date())},
        "seasonal_mom_by_month": {int(k): round(float(v), 3) for k, v in seasonal.items()},
        "division_latest_yoy": div_yoy,
        "division_yoy_volatility_since_2010": div_vol,
        "ppi_cpi_corr_by_lead": lead,
        "largest_monthly_moves": [{"month": str(i.date()), "mom": round(float(v), 2)}
                                  for i, v in mom.abs().sort_values(ascending=False).head(5).items()],
        "missing": {"core_from": str(p["core_overall"].first_valid_index().date()),
                    "ppi_from": str(p["ppi"].first_valid_index().date())},
    }


def main() -> None:
    ensure_raw()
    panel = build_panel()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_CSV, index_label="date")
    eda = describe(panel)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_JSON.write_text(json.dumps(eda, indent=2), encoding="utf-8")
    lt = eda["latest"]
    print(f"{eda['n_months']} months ({eda['first_month']} to {eda['last_month']}). Latest headline inflation "
          f"{lt['yoy']}% y/y, core {lt['core_yoy']}%, PPI {lt['ppi_yoy']}%.")
    s = eda["yoy_stats_since_2000"]
    print(f"Since 2000: mean {s['mean']}%, range {s['min']}% ({s['min_month']}) to {s['max']}% ({s['max_month']})")
    best_lag = max(eda["ppi_cpi_corr_by_lead"], key=lambda k: eda["ppi_cpi_corr_by_lead"][k])
    print(f"PPI inflation leads CPI inflation best at {best_lag} months "
          f"(r = {eda['ppi_cpi_corr_by_lead'][best_lag]})")
    print(f"Saved {PANEL_CSV.name}, {EDA_JSON.name}")


if __name__ == "__main__":
    main()

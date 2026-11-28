<p align="center"><img src="app/assets/logo_wordmark_light.svg" alt="HargaCast logo" width="340"/></p>

# HargaCast: Malaysia Inflation Forecasting

**Forecasting Malaysia's headline consumer price inflation 12 months ahead with statistical and machine-learning models, evaluated on a 10-year rolling backtest that uses only data available at each forecast date. Organised with CRISP-DM.** *Harga* is Malay for *price*.

![Inflation outlook](reports/figures/app_outlook.png)

## Results at a glance (data to October 2026)

| | |
|---|---|
| Latest inflation | **1.92%** y/y (Oct 2026); core 1.48%; producer prices **+14.0%** y/y |
| Forecast (ensemble) | Nov 2026: **2.12%** (80% range 1.81–2.54%) · Oct 2027: **1.72%** (−0.56 to 3.97%) · 2026 average: **1.84%** |
| Backtest | 129 monthly forecast origins (Jan 2016 – Sep 2026), 8 models refitted every month |
| Best model | Ensemble of ETS + SARIMA + Ridge-with-PPI: MAE **0.25 pp** at 1 month, **1.32 pp** at 12 months, **25% less error** than the naive benchmark at 12 months |
| Honest caveat | The gain is statistically significant only at 1 month (Diebold–Mariano p = 0.03). Over a decade that includes COVID, longer-horizon gains are real on average but not provable |

---

## CRISP-DM

| Phase | What was done | Code | In the app |
|---|---|---|---|
| 1. Business Understanding | Planning need, objectives, success criteria | n/a | CRISP-DM → tab 1 |
| 2. Data Understanding | 46 years of CPI, 13 categories, core CPI, PPI; seasonality, shocks, PPI lead | `src/data_prep.py` | Price breakdown, CRISP-DM → tab 2 |
| 3. Data Preparation | One monthly panel, log CPI, lagged features, direct multi-horizon targets | `src/data_prep.py`, `src/models.py` | tab 3 |
| 4. Modeling | 4 statistical + 3 ML models + a pre-specified ensemble | `src/models.py` | tab 4 |
| 5. Evaluation | Rolling-origin backtest, MAE/RMSE/bias, by period, Diebold–Mariano | `src/backtest.py` | Backtest & evaluation |
| 6. Deployment | 12-month forecast with intervals from real backtest errors; dashboard | `src/forecast.py`, `app/` | Inflation outlook, Forecast lab |

### 1. Business Understanding
Businesses, banks and households in Malaysia plan around inflation: wage settlements, pricing, loan rates and budgets. DOSM publishes the CPI monthly, but planning needs a **12-month view with an honest sense of uncertainty**.

**Success criteria:** beat a naive forecast at every horizon ✅ · test statistical significance ✅ (significant at 1 month) · intervals built from real errors ✅ · no look-ahead in evaluation ✅.

### 2. Data Understanding
DOSM data via OpenDOSM / data.gov.my: CPI by MCOICOP division (monthly since 1980, 2010 = 100), core CPI (since 2018) and the Producer Price Index (since 2010).
- Inflation since 2000 averages **2.07%**, ranging from **−2.89%** (Apr 2020, COVID) to **8.52%** (Jul 2008, fuel-price hike).
- **Shocks dominate:** the largest monthly moves line up with fuel-price changes and COVID, which no price-history model can foresee.
- **Seasonality:** January has the largest average monthly increase (+0.51%), March–April the smallest.
- **Producer prices lead consumer prices** by about one month (correlation 0.51). PPI is up 14% y/y in Oct 2026, a pressure signal for the coming months.
- Transport (4.2%) and alcoholic beverages & tobacco (2.9%) lead category inflation in Oct 2026.

### 3. Data Preparation
One monthly panel (headline, 13 divisions, core, PPI); **log CPI** so changes add up; modelling window from **2000**. ML features at each forecast date: the last 12 monthly headline changes, 1- and 3-month changes of every division, calendar month, plus 6 monthly PPI changes and PPI y/y for the PPI models. **Direct multi-horizon** targets (a model per horizon) avoid recursive error build-up.

### 4. Modeling

| Model | Type |
|---|---|
| Naive (today's y/y inflation persists) | benchmark |
| Seasonal naive (repeat last year's monthly changes) | benchmark |
| ETS: Holt-Winters, damped additive trend + additive seasonality on log CPI | statistical |
| SARIMA(1,1,0)(1,0,0)[12] with drift; order chosen by AIC on 2000–2015, before the backtest | statistical |
| Ridge (direct) | machine learning |
| Ridge + PPI (direct) | machine learning |
| Gradient boosting + PPI (direct) | machine learning |
| **Ensemble** = mean of ETS, SARIMA, Ridge + PPI (fixed before seeing results) | combination |

### 5. Evaluation
**Rolling-origin backtest:** for each month from Jan 2016 to Sep 2026, every model is refitted on data up to that month and forecasts the next 12. Errors are in percentage points of y/y inflation.

| MAE (pp) | 1 mo | 3 mo | 6 mo | 12 mo | Average |
|---|---|---|---|---|---|
| **Ensemble** | **0.248** | **0.556** | **0.822** | **1.320** | **0.737** |
| SARIMA | 0.258 | 0.576 | 0.857 | 1.356 | 0.762 |
| Ridge | 0.256 | 0.564 | 0.869 | 1.467 | 0.789 |
| Ridge + PPI | 0.263 | 0.590 | 0.891 | 1.418 | 0.790 |
| ETS | 0.282 | 0.595 | 0.870 | 1.441 | 0.797 |
| Naive | 0.270 | 0.634 | 1.027 | 1.763 | 0.924 |
| Gradient boosting + PPI | 0.277 | 0.688 | 1.075 | 1.741 | 0.945 |
| Seasonal naive | 0.382 | 0.858 | 1.174 | 1.763 | 1.044 |

- **The ensemble wins at every horizon.** Its members' biases partly cancel: ETS under-forecasts (−0.54 pp at 12 months), while SARIMA and Ridge over-forecast slightly.
- **Gradient boosting is worse than naive.** With about 300 monthly observations, flexible trees overfit. Linear and statistical models are the right tool here.
- **Significance (Diebold–Mariano, HLN-corrected):** the ensemble beats naive significantly at 1 month (p = 0.029), and is borderline at 3 months (p = 0.069). At 6–12 months no model is significantly better over the full decade.
- **By period (12 months ahead):** COVID (2020–21) hurt every model. Since 2022 the ensemble (0.74 pp) and SARIMA (0.71 pp) clearly beat naive (1.02 pp).

![Backtest](reports/figures/app_evaluation.png)

### 6. Deployment
The **80% prediction interval** for each model comes from that model's own backtest errors (empirical quantiles by horizon), so it is as wide as the model's real track record, COVID included.

| Page | Purpose |
|---|---|
| **Inflation outlook** | Latest figure, next-month, 2026-average and 12-month forecasts; history + forecast fan chart; all models side by side; PPI pressure note |
| **Price breakdown** | 36-month heatmap of the 13 categories, latest category inflation, PPI vs CPI with lead correlation, seasonality |
| **Forecast lab** | Overlay any models with any interval; forecast table; CSV download |
| **Backtest & evaluation** | MAE by horizon, Diebold–Mariano, by period, forecast vs actual for any model and horizon, rolling errors, bias |
| **CRISP-DM workflow** | All six phases with a live success-criteria check |
| **About the app** | Purpose, data, disclaimer |

| Price breakdown | Forecast lab |
|---|---|
| ![Price breakdown](reports/figures/app_breakdown.png) | ![Forecast lab](reports/figures/app_forecast_lab.png) |

**Monthly refresh:** put the newest DOSM files into `data/raw/` (or delete them to re-download automatically) and run `python run_pipeline.py`.

---

## Run it yourself

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py                        # all phases (~2-3 min, mostly the backtest)
python -m streamlit run app/streamlit_app.py  # dashboard
python -m pytest -q                           # unit tests
```

## Project structure

```
├── .streamlit/config.toml       # theme
├── app/
│   ├── streamlit_app.py         # navigation
│   ├── ui.py                    # shared style and components
│   ├── views/                   # outlook, breakdown, forecast_lab, crisp_dm, evaluation, about
│   └── assets/                  # logo
├── src/
│   ├── config.py                # paths, horizons, MCOICOP division names
│   ├── data_prep.py             # [2][3] monthly panel + data understanding
│   ├── models.py                # [3][4] 8 forecasting models
│   ├── backtest.py              # [5] rolling-origin backtest, Diebold-Mariano
│   └── forecast.py              # [6] 12-month forecast with empirical intervals
├── data/raw/                    # DOSM CSVs (unchanged)
├── data/processed/              # monthly panel
├── reports/                     # backtest results, forecasts, figures
├── tests/
└── run_pipeline.py
```

## Limitations and next steps

- **Revisions ignored:** the backtest uses the latest data vintage, not what was published at the time (CPI is rarely revised, but the PPI can be).
- **No external drivers** such as oil prices, the ringgit, subsidies or policy announcements. These cause the largest errors (2008, 2020) and are the natural next features.
- **Next steps:** add Brent crude and the USD/MYR exchange rate as leading indicators; forecast each category and aggregate with DOSM basket weights; quantile regression for intervals.

## Data and license

Code: MIT (see `LICENSE`). Data: Department of Statistics Malaysia (DOSM) via OpenDOSM / data.gov.my (see `data/ATTRIBUTION.md`). This is an independent portfolio project, not an official forecast of DOSM or Bank Negara Malaysia.

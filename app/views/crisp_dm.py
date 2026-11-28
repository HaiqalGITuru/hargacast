import pandas as pd
import plotly.express as px
import streamlit as st

import ui

eda, s, o = ui.eda(), ui.summary(), ui.outlook()
mae = pd.DataFrame(s["by_model_h"]).pivot(index="model", columns="h", values="mae")
best, naive = s["best_model"], s["benchmark"]

ui.hero("CRISP-DM workflow", "Six phases from a planning question to a forecast tool.", tag="METHODOLOGY")
tabs = st.tabs(["1 · Business Understanding", "2 · Data Understanding", "3 · Data Preparation", "4 · Modeling",
                "5 · Evaluation", "6 · Deployment"])

with tabs[0]:
    a, b = st.columns([1.3, 1], gap="large")
    with a, st.container(border=True):
        st.markdown("#### Problem")
        st.markdown("Businesses, banks and households in Malaysia plan around inflation: wage settlements, pricing, "
                    "loan rates, budgets. DOSM publishes the CPI monthly, but planning needs a view of the **next "
                    "12 months** with an honest sense of uncertainty.")
        st.markdown("#### Objectives")
        st.markdown("1. Forecast headline y/y inflation 1–12 months ahead.\n2. Compare classical statistical models "
                    "with machine learning fairly.\n3. Quantify uncertainty from real past errors.\n4. Explain what is "
                    "driving prices now.")
    with b, st.container(border=True):
        st.markdown("#### Success criteria")
        st.markdown("- Beat a **naive** forecast (today's inflation persists) on mean absolute error at every horizon\n"
                    "- Test whether the gain is **statistically significant** (Diebold–Mariano)\n"
                    "- Prediction intervals that reflect real backtest errors\n"
                    "- Evaluation that only uses data available at each forecast date (no look-ahead)")

with tabs[1]:
    c1, c2, c3, c4 = st.columns(4)
    ui.kpi(c1, "Months of CPI", str(eda["n_months"]), f"{eda['first_month'][:4]} to {eda['last_month'][:7]}", ui.PLUM)
    ui.kpi(c2, "Categories", "13", "MCOICOP divisions + headline", ui.GOLD)
    ys = eda["yoy_stats_since_2000"]
    ui.kpi(c3, "Average since 2000", f"{ys['mean']:.2f}%", f"std {ys['std']:.2f} pp", ui.GREEN)
    ui.kpi(c4, "Range since 2000", f"{ys['min']:.1f}% to {ys['max']:.1f}%",
           f"{ys['min_month'][:7]} / {ys['max_month'][:7]}", ui.ROSE)
    st.write("")
    a, b = st.columns([1.3, 1], gap="medium")
    with a, st.container(border=True):
        st.markdown("#### Annual inflation")
        ai = pd.Series(eda["annual_inflation"]).astype(float)
        ai = ai[ai.index.astype(int) >= 2000]
        fig = px.bar(x=ai.index, y=ai.values)
        fig.update_traces(marker_color=[ui.ROSE if v > 3 else (ui.GOLD if v < 1 else ui.PLUM) for v in ai.values],
                          marker_cornerradius=3)
        fig.update_yaxes(ticksuffix="%", title=None)
        fig.update_xaxes(title=None)
        f = ui.style_fig(fig, 280)
        f.update_layout(hovermode="closest")
        ui.chart(f)
    with b, st.container(border=True):
        st.markdown("#### Key findings")
        mv = eda["largest_monthly_moves"]
        st.markdown(
            f"- Clean, complete series: no missing months; index rebased to 2010 = 100.\n"
            f"- **Shocks dominate:** the largest monthly moves ({', '.join(m['month'][:7] for m in mv[:3])}) line up "
            "with fuel-price changes and COVID, which no price-history model can foresee.\n"
            "- **Strong seasonality:** January carries the biggest monthly increase.\n"
            f"- **Producer prices lead consumer prices** by about a month (r = {eda['ppi_cpi_corr_by_lead']['1']:.2f}).\n"
            f"- Core CPI is only available from {eda['missing']['core_from'][:4]} and PPI from "
            f"{eda['missing']['ppi_from'][:4]}, which limits how far back the PPI models can learn.")
    st.page_link("views/breakdown.py", label="Explore the full price breakdown", icon=":material/category:")

with tabs[2]:
    with st.container(border=True):
        st.markdown("#### Preparation steps (`src/data_prep.py`, `src/models.py`)")
        st.markdown(
            "1. Reshape the long DOSM files into one monthly panel: headline + 13 divisions, core CPI, PPI.\n"
            "2. Compute y/y and m/m changes; work with **log CPI** so changes add up across months.\n"
            "3. Modelling window from **2000**: the 1980s–90s had different monetary regimes.\n"
            "4. ML features at each forecast date: the last 12 monthly changes of headline CPI, 1- and 3-month "
            "changes of every division, calendar month, and (for the PPI models) the last 6 monthly PPI changes "
            "and PPI y/y.\n"
            "5. **Direct multi-horizon targets:** a separate model predicts the cumulative change h months ahead, "
            "avoiding error build-up from recursive forecasting.\n"
            "6. Everything is recomputed at each backtest origin from data up to that month only.")

with tabs[3]:
    a, b = st.columns(2, gap="medium")
    with a, st.container(border=True):
        st.markdown("#### Statistical models")
        st.markdown("- **Naive:** today's y/y inflation persists (benchmark)\n- **Seasonal naive:** repeat last "
                    "year's monthly changes\n- **ETS:** Holt-Winters, damped additive trend + additive seasonality\n"
                    "- **SARIMA(1,1,0)(1,0,0)[12]** with drift; order chosen by AIC on 2000–2015, before the backtest")
    with b, st.container(border=True):
        st.markdown("#### Machine learning + ensemble")
        st.markdown("- **Ridge (direct):** regularised linear model per horizon\n- **Ridge + PPI:** adds producer "
                    "prices\n- **Gradient boosting + PPI:** non-linear trees\n- **Ensemble:** average of ETS, SARIMA "
                    "and Ridge + PPI, chosen *before* seeing backtest results to avoid cherry-picking")

with tabs[4]:
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown("#### Evaluation design")
        st.markdown(f"- **Rolling origin backtest:** {s['n_origins']} monthly origins, {s['first_origin'][:7]} to "
                    f"{s['last_origin'][:7]}; every model refitted each month\n- Horizons 1, 3, 6, 12 months; error in "
                    "percentage points of y/y inflation\n- MAE, RMSE, bias; results by period (stable, COVID, post-COVID)\n"
                    "- **Diebold–Mariano** test vs naive")
    with b, st.container(border=True):
        st.markdown("#### Success criteria check")
        rows = ""
        for h in [1, 3, 6, 12]:
            ok = mae.loc[best, h] < mae.loc[naive, h]
            rows += ui.check_row(ok, f"{h}-month MAE {mae.loc[best, h]:.2f} vs naive {mae.loc[naive, h]:.2f} pp",
                                 f"{1 - mae.loc[best, h] / mae.loc[naive, h]:.0%} less error")
        dm = pd.DataFrame(s["dm_vs_benchmark"]).query("model == @best").set_index("h")["p_value"]
        sig = [h for h, pv in dm.items() if pv < 0.05]
        rows += ui.check_row(bool(sig), "Significant vs naive at " + (", ".join(f"{h} mo" for h in sig) or "no horizon"),
                             "other horizons: better on average but not significant over a decade with COVID")
        st.markdown(rows, unsafe_allow_html=True)

with tabs[5]:
    with st.container(border=True):
        st.markdown("#### Deployment")
        st.markdown("- **This dashboard**: outlook with 80% intervals, category breakdown, forecast lab, full backtest.\n"
                    "- **Monthly refresh:** download the new DOSM files into `data/raw/` and run `python run_pipeline.py` "
                    "(about 2–3 minutes); every model is refitted and re-evaluated.\n"
                    "- **Monitoring:** compare each new release with last month's forecast. If errors drift outside the "
                    "interval for several months, revisit the models.")
ui.footer()

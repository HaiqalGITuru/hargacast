import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.config import HORIZONS

s, bt = ui.summary(), ui.backtest()
best = s["best_model"]
mae = pd.DataFrame(s["by_model_h"]).pivot(index="model", columns="h", values="mae")
mae["average"] = mae.mean(axis=1)
mae = mae.sort_values("average")
naive = s["benchmark"]

ui.hero("Backtest & evaluation",
        f"Each model was refitted every month from {s['first_origin'][:7]} to {s['last_origin'][:7]} "
        f"({s['n_origins']} forecast origins) using only data available at the time, then scored against what DOSM "
        "actually published.", tag="CRISP-DM · PHASE 5")

c1, c2, c3, c4 = st.columns(4)
ui.kpi(c1, "Most accurate", ui.SHORT.get(best, best), "lowest average error across horizons", ui.GOLD)
ui.kpi(c2, "Error at 1 month", f"±{mae.loc[best, 1]:.2f} pp", f"naive ±{mae.loc[naive, 1]:.2f} pp", ui.PLUM)
ui.kpi(c3, "Error at 12 months", f"±{mae.loc[best, 12]:.2f} pp", f"naive ±{mae.loc[naive, 12]:.2f} pp", ui.ROSE)
gain = 1 - mae.loc[best, 12] / mae.loc[naive, 12]
ui.kpi(c4, "Better than naive", f"{gain:.0%}", "less error at 12 months", ui.GREEN)
st.write("")

with st.container(border=True):
    st.markdown("#### Mean absolute error by horizon (percentage points of y/y inflation)")
    a, b = st.columns([1.2, 1], gap="large")
    with a:
        fig = go.Figure()
        for m in mae.index:
            fig.add_scatter(x=HORIZONS, y=mae.loc[m, HORIZONS], name=ui.SHORT.get(m, m), mode="lines+markers",
                            line=dict(color=ui.MODEL_COLORS.get(m, ui.MUTED), width=4 if m == best else 2))
        fig.update_xaxes(title="Months ahead", tickvals=HORIZONS)
        fig.update_yaxes(title="MAE (pp)")
        f = ui.style_fig(fig, 380, legend=True)
        f.update_layout(hovermode="closest")
        ui.chart(f)
    with b:
        t = mae.copy()
        t.index = [ui.SHORT.get(i, i) for i in t.index]
        t.columns = [f"{c} mo" if c != "average" else "Average" for c in t.columns]
        st.dataframe(t, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f") for c in t.columns})
        st.caption("The ensemble (average of ETS, SARIMA and Ridge + PPI, fixed before the backtest) is the most "
                   "accurate on average. Gradient boosting does worse than the naive model: with ~300 monthly "
                   "observations, flexible trees overfit.")

tabs = st.tabs(["Significance (Diebold–Mariano)", "By period", "Forecast vs actual", "Errors over time", "Bias"])
with tabs[0]:
    dm = pd.DataFrame(s["dm_vs_benchmark"])
    st.markdown(f"Is a model **significantly** more accurate than the naive benchmark ({naive})? Diebold–Mariano "
                "test on squared errors, with the Harvey–Leybourne–Newbold small-sample correction and "
                "autocorrelation-robust variance for multi-step forecasts.")
    piv = dm.pivot(index="model", columns="h", values="p_value")
    stat = dm.pivot(index="model", columns="h", values="statistic")
    piv = piv.reindex([m for m in mae.index if m in piv.index])
    lab = piv.copy().astype(object)
    for m in piv.index:
        for h in piv.columns:
            better = stat.loc[m, h] < 0
            lab.loc[m, h] = f"p = {piv.loc[m, h]:.3f} {'✓ better' if better and piv.loc[m, h] < 0.05 else ('better' if better else 'worse')}"
    lab.index = [ui.SHORT.get(i, i) for i in lab.index]
    lab.columns = [f"{c} mo" for c in lab.columns]
    st.dataframe(lab, width="stretch")
    st.caption("✓ = significantly more accurate at the 5% level. Over a decade that includes COVID, only the "
               "ensemble's one-month-ahead advantage is clearly significant. At longer horizons every model's "
               "errors are dominated by shocks nobody forecast, so the gains are real on average but not provable.")
with tabs[1]:
    per = pd.DataFrame(s["by_period"])
    h = st.segmented_control("Horizon", HORIZONS, default=12, format_func=lambda x: f"{x} months", key="per_h")
    d = per[per["h"] == (h or 12)].copy()
    d["model"] = d["model"].map(lambda x: ui.SHORT.get(x, x))
    fig = px.bar(d, x="period", y="mae", color="model", barmode="group",
                 color_discrete_map={ui.SHORT.get(k, k): v for k, v in ui.MODEL_COLORS.items()})
    fig.update_yaxes(title="MAE (pp)")
    fig.update_xaxes(title=None)
    f = ui.style_fig(fig, 380, legend=True)
    f.update_layout(hovermode="closest")
    ui.chart(f)
    st.caption("COVID (2020–21) made every model look bad: deflation from fuel prices and the electricity discount "
               "were not predictable from past prices. Since 2022 the ensemble and SARIMA beat the naive model clearly.")
with tabs[2]:
    a, b = st.columns(2)
    m = a.selectbox("Model", list(mae.index), index=0, format_func=lambda x: ui.SHORT.get(x, x))
    h = b.selectbox("Horizon (months ahead)", HORIZONS, index=3)
    d = bt[(bt["model"] == m) & (bt["h"] == h)].sort_values("target")
    fig = go.Figure()
    fig.add_scatter(x=d["target"], y=d["actual"], name="Actual", line=dict(color=ui.INK, width=3))
    fig.add_scatter(x=d["target"], y=d["forecast"], name=f"Forecast made {h} months earlier",
                    line=dict(color=ui.MODEL_COLORS.get(m, ui.GOLD), width=2, dash="dash"))
    fig.update_yaxes(ticksuffix="%", title=None)
    ui.chart(ui.style_fig(fig, 400, legend=True))
with tabs[3]:
    h = st.segmented_control("Horizon", HORIZONS, default=12, format_func=lambda x: f"{x} months", key="err_h")
    d = bt[(bt["h"] == (h or 12)) & bt["model"].isin([best, "SARIMA", naive])].copy()
    d["abs_error"] = d["error"].abs()
    d["model"] = d["model"].map(lambda x: ui.SHORT.get(x, x))
    roll = d.sort_values("target").groupby("model").rolling(12, on="target")["abs_error"].mean().reset_index()
    fig = px.line(roll, x="target", y="abs_error", color="model",
                  color_discrete_map={ui.SHORT.get(k, k): v for k, v in ui.MODEL_COLORS.items()})
    fig.update_yaxes(title="12-month rolling MAE (pp)")
    fig.update_xaxes(title=None)
    ui.chart(ui.style_fig(fig, 380, legend=True))
with tabs[4]:
    bias = pd.DataFrame(s["by_model_h"]).pivot(index="model", columns="h", values="bias").reindex(mae.index)
    bias.index = [ui.SHORT.get(i, i) for i in bias.index]
    bias.columns = [f"{c} mo" for c in bias.columns]
    st.dataframe(bias, width="stretch", column_config={c: st.column_config.NumberColumn(format="%+.2f pp") for c in bias.columns})
    st.caption("Mean of forecast − actual. ETS tends to under-forecast (its damped trend fades too fast) while Ridge "
               "and SARIMA over-forecast slightly. Their errors partly cancel, one reason the ensemble works.")
ui.footer()

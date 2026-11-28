import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.config import DIVISIONS

p, eda = ui.panel(), ui.eda()
ui.hero("Price breakdown", "Which parts of the consumer basket are driving inflation, and what producer prices "
        "are signalling.")

with st.container(border=True):
    st.markdown("#### Inflation by category, last 36 months")
    cols = [f"cpi_{k}_yoy" for k in DIVISIONS]
    hm = p[cols].iloc[-36:].T
    hm.index = [f"{k} {v}" for k, v in DIVISIONS.items()]
    fig = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=hm.index, zmid=0,
                               colorscale=[[0, "#3A6FB0"], [0.5, "#F7F5FB"], [1, ui.ROSE]],
                               colorbar=dict(title="y/y %", ticksuffix="%"),
                               hovertemplate="%{y}<br>%{x|%b %Y}: %{z:.2f}%<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    f = ui.style_fig(fig, 470)
    f.update_layout(hovermode="closest")
    ui.chart(f)

a, b = st.columns(2, gap="medium")
with a, st.container(border=True):
    st.markdown(f"#### Latest inflation by category ({p.index[-1]:%b %Y})")
    d = pd.DataFrame({"category": [f"{v}" for v in DIVISIONS.values()],
                      "yoy": [eda["division_latest_yoy"][k] for k in DIVISIONS]}).sort_values("yoy")
    fig = px.bar(d, x="yoy", y="category", orientation="h", text_auto=".1f")
    fig.update_traces(marker_color=[ui.ROSE if v > eda["latest"]["yoy"] else ui.PLUM for v in d["yoy"]],
                      marker_cornerradius=4, texttemplate="%{x:.1f}%")
    fig.add_vline(x=eda["latest"]["yoy"], line_dash="dash", line_color=ui.MUTED)
    fig.update_xaxes(ticksuffix="%", title=None)
    fig.update_yaxes(title=None)
    f = ui.style_fig(fig, 430)
    f.update_layout(hovermode="closest")
    ui.chart(f)
    st.caption(f"Dashed line = headline ({eda['latest']['yoy']:.2f}%). Rose = above headline.")
with b, st.container(border=True):
    st.markdown("#### Producer prices vs consumer prices")
    q = p.loc["2012":, ["ppi_yoy", "cpi_overall_yoy"]].dropna()
    fig = go.Figure()
    fig.add_scatter(x=q.index, y=q["ppi_yoy"], name="PPI (producer)", line=dict(color=ui.GOLD, width=2))
    fig.add_scatter(x=q.index, y=q["cpi_overall_yoy"], name="CPI (consumer)", line=dict(color=ui.PLUM, width=3))
    fig.add_hline(y=0, line_color=ui.LINE)
    fig.update_yaxes(ticksuffix="%", title=None)
    ui.chart(ui.style_fig(fig, 300, legend=True))
    lead = pd.Series(eda["ppi_cpi_corr_by_lead"]).astype(float)
    lead.index = lead.index.astype(int)
    fig = px.bar(x=lead.index, y=lead.values)
    fig.update_traces(marker_color=[ui.GOLD if i == lead.idxmax() else "#D9CFF0" for i in lead.index])
    fig.update_xaxes(title="PPI leads CPI by (months)", dtick=1)
    fig.update_yaxes(title="correlation")
    f = ui.style_fig(fig, 160)
    f.update_layout(hovermode="closest")
    ui.chart(f)
    st.caption("Producer prices swing much more than consumer prices, and their changes show up in CPI with a "
               "short lag. The 'Ridge + PPI' model uses this signal.")

with st.container(border=True):
    st.markdown("#### Seasonality: average month-on-month change since 2000")
    sm = pd.Series(eda["seasonal_mom_by_month"])
    fig = px.bar(x=pd.to_datetime(sm.index.astype(int), format="%m").strftime("%b"), y=sm.values, text_auto=".2f")
    fig.update_traces(marker_color=ui.PLUM, marker_cornerradius=4)
    fig.update_yaxes(ticksuffix="%", title=None)
    fig.update_xaxes(title=None)
    f = ui.style_fig(fig, 240)
    f.update_layout(hovermode="closest")
    ui.chart(f)
    st.caption("Prices rise most in January (new-year price revisions) and least in March–April, which is why the "
               "statistical models include a seasonal component and the ML models use calendar-month features.")
ui.footer()

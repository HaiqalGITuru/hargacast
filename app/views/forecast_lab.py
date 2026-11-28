import plotly.graph_objects as go
import streamlit as st

import ui
from src.models import ALL_MODELS

p, fc, o = ui.panel(), ui.forecasts(), ui.outlook()
ui.hero("Forecast lab", "Compare every model's 12-month forecast side by side, look at any model's uncertainty band, "
        "and download the numbers.")

with st.container(border=True):
    a, b = st.columns([3, 1])
    chosen = a.multiselect("Models", ALL_MODELS, default=[o["model"], "SARIMA", "Ridge + PPI (direct)",
                                                          "Naive (inflation persists)"])
    band = b.selectbox("Show interval for", chosen or ALL_MODELS)
    h = p.loc["2021":, "cpi_overall_yoy"]
    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h, name="Actual", line=dict(color=ui.INK, width=3))
    last = h.index[-1]
    if band:
        f = fc[fc["model"] == band]
        x = [last] + list(f["month"])
        fig.add_scatter(x=x + x[::-1], y=[h.iloc[-1]] + list(f["hi"]) + list(f["lo"])[::-1] + [h.iloc[-1]],
                        fill="toself", fillcolor="rgba(91,58,156,.12)", line=dict(width=0),
                        name=f"80% interval ({ui.SHORT.get(band, band)})", hoverinfo="skip")
    for m in chosen:
        f = fc[fc["model"] == m]
        fig.add_scatter(x=[last] + list(f["month"]), y=[h.iloc[-1]] + list(f["yoy"]), name=ui.SHORT.get(m, m),
                        line=dict(color=ui.MODEL_COLORS.get(m, ui.MUTED), width=3 if m == o["model"] else 2, dash="dash"))
    fig.update_yaxes(ticksuffix="%", title=None)
    ui.chart(ui.style_fig(fig, 460, legend=True))

with st.container(border=True):
    st.markdown("#### Forecast table (y/y inflation, %)")
    t = fc[fc["model"].isin(chosen or ALL_MODELS)].pivot(index="month", columns="model", values="yoy")
    t.index = t.index.strftime("%b %Y")
    t.columns = [ui.SHORT.get(c, c) for c in t.columns]
    st.dataframe(t, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f%%") for c in t.columns})
    st.download_button("Download all forecasts (CSV)", fc.to_csv(index=False).encode("utf-8"), "hargacast_forecasts.csv",
                       "text/csv", icon=":material/download:")
    st.caption("`cpi` = forecast index level (2010 = 100); `lo`/`hi` = 80% interval from backtest errors.")
ui.footer()

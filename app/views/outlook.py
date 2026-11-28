import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui

p, fc, o, s, eda = ui.panel(), ui.forecasts(), ui.outlook(), ui.summary(), ui.eda()
best = o["model"]
b = fc[fc["model"] == best]
last = pd.Timestamp(o["last_actual_month"])

ui.hero("Malaysia inflation outlook",
        "Where is consumer price inflation heading? HargaCast forecasts Malaysia's headline CPI for the next 12 months "
        "with the model that was most accurate in a 10-year monthly backtest, and shows how uncertain that is.")

nm, m12, ann = o["next_month"], o["in_12_months"], o["annual_average_current_year"]
c1, c2, c3, c4 = st.columns(4)
ui.kpi(c1, f"Inflation, {last:%b %Y}", ui.pct(o["last_actual_yoy"]), "headline CPI, year on year (DOSM)", ui.PLUM)
ui.kpi(c2, f"Forecast, {pd.Timestamp(nm['month']):%b %Y}", ui.pct(nm["yoy"]),
       f"80% range {nm['lo']:.1f}% to {nm['hi']:.1f}%", ui.GOLD)
ui.kpi(c3, f"{ann['year']} average", ui.pct(ann["inflation"]), f"{ann['months_published']} months published + forecast",
       ui.GREEN)
ui.kpi(c4, f"Forecast, {pd.Timestamp(m12['month']):%b %Y}", ui.pct(m12["yoy"]),
       f"80% range {m12['lo']:.1f}% to {m12['hi']:.1f}%", ui.ROSE)
st.write("")

with st.container(border=True):
    top = st.columns([3, 1])
    top[0].markdown("#### Headline inflation and 12-month forecast")
    start = top[1].selectbox("Show history from", [2015, 2018, 2020, 2022, 2000], index=1)
    h = p.loc[str(start):, "cpi_overall_yoy"]
    core = p.loc[str(start):, "core_overall_yoy"].dropna()
    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h, name="Headline (actual)", line=dict(color=ui.PLUM, width=3))
    fig.add_scatter(x=core.index, y=core, name="Core (actual)", line=dict(color="#8E6CCF", width=1.5, dash="dot"))
    x = [last] + list(b["month"])
    fig.add_scatter(x=x + x[::-1], y=[o["last_actual_yoy"]] + list(b["hi"]) + list(b["lo"])[::-1] + [o["last_actual_yoy"]],
                    fill="toself", fillcolor="rgba(242,177,52,.22)", line=dict(width=0), name="80% interval",
                    hoverinfo="skip")
    fig.add_scatter(x=x, y=[o["last_actual_yoy"]] + list(b["yoy"]), name=f"Forecast ({ui.SHORT.get(best, best)})",
                    line=dict(color=ui.GOLD, width=3, dash="dash"), mode="lines+markers", marker=dict(size=5))
    fig.add_hline(y=0, line_color=ui.LINE)
    fig.add_vline(x=last, line_dash="dot", line_color=ui.MUTED)
    fig.update_yaxes(ticksuffix="%", title=None)
    fig.update_xaxes(title=None)
    ui.chart(ui.style_fig(fig, 430, legend=True))
    st.caption("The shaded band is built from this model's own forecast errors in the backtest (2016–2026), so it "
               "widens with the horizon and includes COVID-era surprises. Core inflation excludes volatile items "
               "and administered prices.")

left, right = st.columns([1.1, 1], gap="medium")
with left, st.container(border=True):
    st.markdown("#### What the models say, 12 months ahead")
    am = pd.Series(o["all_models_12m"]).sort_values()
    mae12 = pd.DataFrame(s["by_model_h"]).query("h == 12").set_index("model")["mae"]
    tbl = pd.DataFrame({"Model": am.index, "Forecast": am.values, "Backtest error (MAE)": mae12.reindex(am.index).values})
    st.dataframe(tbl.sort_values("Backtest error (MAE)"), hide_index=True, width="stretch", column_config={
        "Forecast": st.column_config.NumberColumn(format="%.2f%%"),
        "Backtest error (MAE)": st.column_config.NumberColumn("Typical error at 12 months", format="± %.2f pp")})
    st.caption("Sorted by past accuracy. Models disagree by about a percentage point, which is roughly the size "
               "of a typical 12-month forecast error.")
with right, st.container(border=True):
    st.markdown("#### Reading the outlook")
    lt = eda["latest"]
    st.markdown(f"""<div class="callout">
      <b>Producer prices are surging.</b> The PPI is up <b>{lt['ppi_yoy']:.1f}%</b> on a year ago, while consumer
      inflation is {lt['yoy']:.2f}% and core {lt['core_yoy']:.2f}%. Historically PPI inflation leads CPI inflation by about
      a month (correlation {eda['ppi_cpi_corr_by_lead']['1']:.2f}), so some of the cost pressure may still reach
      consumers.</div>""", unsafe_allow_html=True)
    st.write("")
    st.markdown(f"- Next month: **{nm['yoy']:.2f}%** (80% range {nm['lo']:.2f}–{nm['hi']:.2f}%)\n"
                f"- Peak in the next year: **{o['peak']['yoy']:.2f}%** in {pd.Timestamp(o['peak']['month']):%B %Y}\n"
                f"- {ann['year']} calendar-year average: **{ann['inflation']:.2f}%**\n"
                f"- Long-run average since 2000: {eda['yoy_stats_since_2000']['mean']:.2f}%")
    st.page_link("views/evaluation.py", label="How accurate have these forecasts been?", icon=":material/monitoring:")
ui.footer()

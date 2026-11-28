"""Shared look-and-feel, data loading and components for HargaCast."""
import base64
import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import BACKTEST_CSV, BACKTEST_JSON, EDA_JSON, FORECAST_CSV, FORECAST_JSON, PANEL_CSV

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "assets"
APP_NAME = "HargaCast"
APP_VERSION = "1.0.0"

PLUM, PLUM_D, GOLD, ROSE, GREEN = "#5B3A9C", "#2E1A5C", "#F2B134", "#E0607E", "#2E9E6A"
INK, MUTED, LINE, BG = "#221B33", "#6B6380", "#E2DCF0", "#F6F4FB"
MODEL_COLORS = {
    "Ensemble (ETS + SARIMA + Ridge+PPI)": GOLD, "SARIMA": PLUM, "ETS": "#8E6CCF", "Ridge (direct)": "#2E9E6A",
    "Ridge + PPI (direct)": "#6CC59A", "Gradient boosting + PPI": ROSE, "Naive (inflation persists)": "#9A93AD",
    "Seasonal naive": "#C9C3D6",
}
SHORT = {"Ensemble (ETS + SARIMA + Ridge+PPI)": "Ensemble", "Naive (inflation persists)": "Naive",
         "Gradient boosting + PPI": "Gradient boosting", "Ridge + PPI (direct)": "Ridge + PPI",
         "Ridge (direct)": "Ridge"}

CSS = f"""
<style>
  .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
  h1, h2, h3, h4 {{ color: {PLUM_D}; letter-spacing: -0.01em; }}
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: #C9BDE6; }}
  [data-testid="stSidebar"] a {{ color: #F2B134; }}
  [data-testid="stSidebarLogo"] {{ height: 46px; max-width: 100%; }}
  [data-testid="stSidebarHeader"] {{ padding-bottom: 1.2rem; }}
  [data-testid="stNavSectionHeader"] {{ color: #F2B134 !important; font-weight: 700; letter-spacing: .06em; }}

  .hero {{ background: linear-gradient(120deg, {PLUM_D} 0%, {PLUM} 100%); border-radius: 18px;
          padding: 28px 32px; margin-bottom: 22px; color: #fff; display: flex; align-items: center; gap: 22px;
          position: relative; overflow: hidden; }}
  .hero::after {{ content: ""; position: absolute; right: -50px; bottom: -80px; width: 240px; height: 240px;
                 border-radius: 50%; background: radial-gradient(circle, rgba(242,177,52,.35), transparent 70%); }}
  .hero img {{ width: 68px; height: 68px; border-radius: 16px; box-shadow: 0 6px 18px rgba(0,0,0,.25); }}
  .hero h1 {{ color: #fff; margin: 0; font-size: 1.85rem; padding: 0; }}
  .hero p {{ color: #E2DAF5; margin: 6px 0 0; font-size: .98rem; max-width: 860px; }}
  .hero .tag {{ display:inline-block; background: rgba(242,177,52,.18); color: #FFE3A8; border: 1px solid rgba(242,177,52,.5);
               border-radius: 999px; padding: 1px 10px; font-size: .75rem; font-weight: 700; letter-spacing: .05em;
               margin-bottom: 6px; }}

  .kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px; height: 100%;
         box-shadow: 0 1px 2px rgba(16,24,40,.04); border-left: 5px solid var(--accent); }}
  .kpi .label {{ color: {MUTED}; font-size: .8rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .value {{ color: {PLUM_D}; font-size: 1.95rem; font-weight: 800; line-height: 1.15; margin-top: 4px; }}
  .kpi .sub {{ color: {MUTED}; font-size: .85rem; margin-top: 2px; }}

  .callout {{ background: #FFF8E8; border: 1px solid #FFE3A8; border-left: 5px solid {GOLD}; border-radius: 12px;
             padding: 14px 16px; color: {INK}; font-size: .95rem; }}
  .callout.teal {{ background: #EFEAF8; border-color: #D9CFF0; border-left-color: {PLUM}; }}
  .big {{ font-size: 1.45rem; font-weight: 800; color: {PLUM_D}; }}
  .pill {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700;
          color: #fff; vertical-align: middle; }}
  .bar {{ display:flex; align-items:center; gap:8px; margin: 5px 0; font-size: .88rem; }}
  .bar .name {{ width: 42%; color: {INK}; }}
  .bar .val {{ width: 18%; color: {MUTED}; font-size: .8rem; }}
  .bar .track {{ flex: 1; position: relative; height: 10px; background: #EFEAF8; border-radius: 6px; }}
  .bar .track > div {{ position: absolute; top: 0; height: 100%; border-radius: 6px; }}
  .bar .track .mid {{ position:absolute; left:50%; top:-3px; bottom:-3px; width:1px; background:#B9AED3; }}
  .check {{ display:flex; gap:10px; padding: 9px 0; border-bottom: 1px solid {LINE}; }}
  .check:last-child {{ border-bottom: none; }}
  .check small {{ color: {MUTED}; }}
  .footer {{ color: {MUTED}; font-size: .8rem; text-align: center; margin-top: 36px; }}
</style>
"""


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def panel() -> pd.DataFrame:
    return pd.read_csv(PANEL_CSV, parse_dates=["date"], index_col="date")


@st.cache_data
def backtest() -> pd.DataFrame:
    return pd.read_csv(BACKTEST_CSV, parse_dates=["origin", "target"])


@st.cache_data
def forecasts() -> pd.DataFrame:
    return pd.read_csv(FORECAST_CSV, parse_dates=["month"])


def eda():
    return load_json(EDA_JSON)


def summary():
    return load_json(BACKTEST_JSON)


def outlook():
    return load_json(FORECAST_JSON)


def pct(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}%"


@st.cache_data
def icon_uri() -> str:
    return "data:image/svg+xml;base64," + base64.b64encode((ASSETS / "logo_icon.svg").read_bytes()).decode()


def hero(title: str, subtitle: str, tag: str = "") -> None:
    t = f'<div class="tag">{escape(tag)}</div>' if tag else ""
    st.markdown(f"""<div class="hero"><img src="{icon_uri()}" alt="{APP_NAME} logo"/>
      <div>{t}<h1>{escape(title)}</h1><p>{subtitle}</p></div></div>""", unsafe_allow_html=True)


def kpi(col, label, value, sub, accent=PLUM) -> None:
    col.markdown(f"""<div class="kpi" style="--accent:{accent}"><div class="label">{escape(label)}</div>
      <div class="value">{escape(value)}</div><div class="sub">{escape(sub)}</div></div>""", unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return f'<span class="pill" style="background:{color}">{escape(text)}</span>'


def check_row(ok: bool, title: str, detail: str) -> str:
    return (f'<div class="check"><div>{"✅" if ok else "⚠️"}</div><div><b>{escape(title)}</b><br>'
            f'<small>{detail}</small></div></div>')


def style_fig(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13), showlegend=legend,
                      hoverlabel=dict(bgcolor="#fff", font_color=INK), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(gridcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


def chart(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def footer() -> None:
    st.markdown(f'<div class="footer">{APP_NAME} v{APP_VERSION} · Data: Department of Statistics Malaysia (DOSM) '
                'via OpenDOSM / data.gov.my · Independent portfolio project, not an official forecast.</div>',
                unsafe_allow_html=True)

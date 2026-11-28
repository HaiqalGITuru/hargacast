"""HargaCast: Malaysia inflation outlook.

Run from the project root:
    python -m streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
for p in (str(APP_DIR.parent), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ui  # noqa: E402
from src.config import FORECAST_JSON  # noqa: E402

st.set_page_config(page_title=f"{ui.APP_NAME} · Malaysia inflation outlook", page_icon=str(ui.ASSETS / "logo_icon.png"),
                   layout="wide")
st.logo(str(ui.ASSETS / "logo_wordmark_dark.svg"), icon_image=str(ui.ASSETS / "logo_icon.svg"), size="large")
st.markdown(ui.CSS, unsafe_allow_html=True)

if not FORECAST_JSON.exists():
    st.error("No results yet. Run `python run_pipeline.py` from the project root first.")
    st.stop()

V = APP_DIR / "views"
nav = st.navigation({
    "Main": [
        st.Page(V / "outlook.py", title="Inflation outlook", icon=":material/insights:", default=True),
        st.Page(V / "breakdown.py", title="Price breakdown", icon=":material/category:"),
        st.Page(V / "forecast_lab.py", title="Forecast lab", icon=":material/science:"),
    ],
    "Analysis": [
        st.Page(V / "crisp_dm.py", title="CRISP-DM workflow", icon=":material/account_tree:"),
        st.Page(V / "evaluation.py", title="Backtest & evaluation", icon=":material/monitoring:"),
    ],
    "Other": [st.Page(V / "about.py", title="About the app", icon=":material/info:")],
})
with st.sidebar:
    o = ui.outlook()
    st.caption(f"Latest DOSM data: **{o['last_actual_month'][:7]}**")
    st.caption("Forecasting Malaysia's consumer price inflation with statistical and machine-learning models, "
               "tested month by month on ten years of real-time-style backtests.")
nav.run()

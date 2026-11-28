import streamlit as st

import ui

ui.hero(f"About {ui.APP_NAME}", "A transparent inflation outlook for Malaysia, built on official DOSM data.",
        tag=f"VERSION {ui.APP_VERSION}")
a, b = st.columns([1.4, 1], gap="large")
with a:
    with st.container(border=True):
        st.markdown("#### What it does")
        st.markdown("1. **Forecasts** headline CPI inflation 12 months ahead with eight models.\n"
                    "2. **Picks** the model with the best real-time track record and shows an 80% range built from its "
                    "past errors.\n3. **Breaks down** inflation by the 13 MCOICOP categories and tracks producer prices.\n"
                    "4. **Proves** its accuracy with a 10-year monthly backtest and significance tests.")
    with st.container(border=True):
        st.markdown("#### How to use it")
        st.markdown("- **Inflation outlook:** the headline forecast.\n- **Price breakdown:** which categories drive "
                    "inflation.\n- **Forecast lab:** compare models and download numbers.\n- **Backtest & evaluation:** "
                    "how much to trust the forecasts.")
with b:
    with st.container(border=True):
        st.markdown("#### Logo")
        st.image(str(ui.ASSETS / "logo_wordmark_light.svg"), width=280)
        st.caption("A price line that ends in a forecast fan. *Harga* is Malay for price. Original design, not "
                   "affiliated with DOSM or Bank Negara Malaysia.")
    with st.container(border=True):
        st.markdown("#### Built with")
        st.markdown("- **Python** · pandas · NumPy · SciPy\n- **statsmodels**: ETS, SARIMA\n- **scikit-learn**: Ridge, "
                    "gradient boosting\n- **Streamlit** + **Plotly**\n- **CRISP-DM**")
c, d = st.columns(2, gap="large")
with c, st.container(border=True):
    st.markdown("#### Data")
    st.markdown("Department of Statistics Malaysia (DOSM), published on [OpenDOSM](https://open.dosm.gov.my) and "
                "[data.gov.my](https://data.gov.my): CPI by division (`cpi_2d`), core CPI (`cpi_2d_core`) and the "
                "Producer Price Index (`ppi`). See the portals' terms of use.")
with d, st.container(border=True):
    st.markdown("#### Disclaimer")
    st.markdown("Independent portfolio project. These are model forecasts, **not official projections** of DOSM or "
                "Bank Negara Malaysia, and not financial advice.")
ui.footer()

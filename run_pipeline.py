"""Run every CRISP-DM phase in order.

  1 Business Understanding   README / app (no code)
  2 Data Understanding       src/data_prep.py   (download if missing, describe)
  3 Data Preparation         src/data_prep.py, src/models.py (features)
  4 Modeling                 src/models.py
  5 Evaluation               src/backtest.py    (rolling-origin backtest, Diebold-Mariano)
  6 Deployment               src/forecast.py + app/streamlit_app.py

Monthly refresh: put the latest DOSM files in data/raw/ (or delete them to re-download) and run:
    python run_pipeline.py
"""
import time

from src import backtest, data_prep, forecast


def step(name, fn):
    print(f"\n=== {name} ===")
    t = time.time()
    fn()
    print(f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    step("[Data Understanding + Preparation] Build monthly panel", data_prep.main)
    step("[Evaluation] Rolling-origin backtest of 8 models (~2-3 min)", backtest.main)
    step("[Deployment] 12-month forecast", forecast.main)
    print("\nDone. Start the dashboard with:  python -m streamlit run app/streamlit_app.py")

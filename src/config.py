"""Shared paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CPI_CSV = RAW_DIR / "cpi_2d.csv"
CORE_CSV = RAW_DIR / "cpi_2d_core.csv"
PPI_CSV = RAW_DIR / "ppi.csv"
SOURCES = {
    CPI_CSV: "https://storage.dosm.gov.my/cpi/cpi_2d.csv",
    CORE_CSV: "https://storage.dosm.gov.my/cpi/cpi_2d_core.csv",
    PPI_CSV: "https://storage.dosm.gov.my/ppi/ppi.csv",
}

PROCESSED_DIR = ROOT / "data" / "processed"
PANEL_CSV = PROCESSED_DIR / "monthly_panel.csv"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EDA_JSON = REPORTS_DIR / "data_understanding.json"
BACKTEST_CSV = REPORTS_DIR / "backtest_forecasts.csv"
BACKTEST_JSON = REPORTS_DIR / "backtest_summary.json"
FORECAST_CSV = REPORTS_DIR / "forecast.csv"
FORECAST_JSON = REPORTS_DIR / "forecast_summary.json"

MODEL_START = "2000-01-01"        # modelling window (the series starts in 1980)
BACKTEST_START = "2016-01-01"     # first forecast origin of the rolling backtest
HORIZONS = [1, 3, 6, 12]          # months ahead evaluated in the backtest
FORECAST_MONTHS = 12
INTERVAL = 0.80                   # central prediction interval shown in the app
RANDOM_STATE = 42

# Malaysian Classification of Individual Consumption According to Purpose (MCOICOP), 13 divisions.
DIVISIONS = {
    "01": "Food & non-alcoholic beverages",
    "02": "Alcoholic beverages & tobacco",
    "03": "Clothing & footwear",
    "04": "Housing, water, electricity, gas & fuels",
    "05": "Furnishings & household maintenance",
    "06": "Health",
    "07": "Transport",
    "08": "Information & communication",
    "09": "Recreation, sport & culture",
    "10": "Education",
    "11": "Restaurants & accommodation",
    "12": "Insurance & financial services",
    "13": "Personal care & miscellaneous",
}

"""Project-wide configuration defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MARKET_TIMEZONE = "America/New_York"
DEFAULT_CLEANED_PARQUET = PROCESSED_DATA_DIR / "spy_intraday_cleaned.parquet"
REPORTS_DATA_DIR = PROCESSED_DATA_DIR / "reports"

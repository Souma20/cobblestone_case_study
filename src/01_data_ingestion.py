"""
01_data_ingestion.py
Pulls Day-Ahead prices, Wind forecasts, and Solar forecasts
for Germany (DE_LU) from ENTSO-E API for years 2022-2024.
Saves raw CSVs to data/raw/
API key is loaded securely from .env file.
"""

import pandas as pd
from entsoe import EntsoePandasClient
from pathlib import Path
from dotenv import load_dotenv
import os

# ── Load API key from .env ────────────────────────────────────────────────────
load_dotenv()
API_KEY = os.getenv("ENTSOE_API_KEY")

if not API_KEY:
    raise EnvironmentError(
        "ENTSOE_API_KEY not found. "
        "Make sure your .env file exists and contains: ENTSOE_API_KEY=your_key_here"
    )

# ── Config ────────────────────────────────────────────────────────────────────
COUNTRY = "DE_LU"                                        # Germany-Luxembourg bidding zone
START   = pd.Timestamp("2022-01-01", tz="Europe/Berlin")
END     = pd.Timestamp("2025-01-01", tz="Europe/Berlin")
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── Client ────────────────────────────────────────────────────────────────────
client = EntsoePandasClient(api_key=API_KEY)

# ── Helper ────────────────────────────────────────────────────────────────────
def fetch_and_save(label: str, series) -> None:
    """Convert to DataFrame, reset index, and save as CSV."""
    df = series.to_frame(name="value") if isinstance(series, pd.Series) else series
    df.index.name = "timestamp"
    df.reset_index(inplace=True)
    out_path = RAW_DIR / f"{label}.csv"
    df.to_csv(out_path, index=False)
    print(f"  [saved] {out_path}  ({len(df):,} rows)")

# ── 1. Day-Ahead Prices ───────────────────────────────────────────────────────
print("\nFetching Day-Ahead prices...")
try:
    da_prices = client.query_day_ahead_prices(COUNTRY, start=START, end=END)
    fetch_and_save("day_ahead_prices", da_prices)
except Exception as e:
    print(f"  [error] Day-Ahead prices: {e}")

# ── 2. Wind Generation Forecast ───────────────────────────────────────────────
print("\nFetching Wind generation forecast...")
try:
    wind_onshore = client.query_wind_and_solar_forecast(
        COUNTRY, start=START, end=END, psr_type="B18"   # B18 = Onshore Wind
    )
    wind_offshore = client.query_wind_and_solar_forecast(
        COUNTRY, start=START, end=END, psr_type="B19"   # B19 = Offshore Wind
    )
    wind_combined = wind_onshore.add(wind_offshore, fill_value=0)
    fetch_and_save("wind_forecast", wind_combined)
except Exception as e:
    print(f"  [error] Wind forecast: {e}")

# ── 3. Solar Generation Forecast ─────────────────────────────────────────────
print("\nFetching Solar generation forecast...")
try:
    solar_forecast = client.query_wind_and_solar_forecast(
        COUNTRY, start=START, end=END, psr_type="B16"   # B16 = Solar
    )
    fetch_and_save("solar_forecast", solar_forecast)
except Exception as e:
    print(f"  [error] Solar forecast: {e}")


print("\nData ingestion complete. CSVs saved to data/raw/")
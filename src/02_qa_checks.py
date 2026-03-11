"""
02_qa_checks.py
Loads raw CSVs from data/raw/, performs QA checks, resamples
wind/solar from 15-min to hourly, merges into a single processed
dataset, and writes outputs to data/processed/ + outputs/qa_log.txt
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR   = Path("outputs")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

log_lines = []

def log(msg: str) -> None:
    print(msg)
    log_lines.append(msg)

# ── 1. Load Raw Data ──────────────────────────────────────────────────────────
log("=" * 60)
log("QA LOG — ENTSO-E Data Pipeline")
log("=" * 60)

log("\n[1] Loading raw CSVs...")

prices = pd.read_csv(RAW_DIR / "day_ahead_prices.csv", parse_dates=["timestamp"])
wind   = pd.read_csv(RAW_DIR / "wind_forecast.csv",    parse_dates=["timestamp"])
solar  = pd.read_csv(RAW_DIR / "solar_forecast.csv",   parse_dates=["timestamp"])

log(f"  day_ahead_prices : {len(prices):,} rows")
log(f"  wind_forecast    : {len(wind):,} rows")
log(f"  solar_forecast   : {len(solar):,} rows")

# ── 2. Timezone Normalisation ─────────────────────────────────────────────────
log("\n[2] Normalising timezones to UTC...")

def normalise_tz(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    log(f"  {name}: timezone set to UTC")
    return df

prices = normalise_tz(prices, "prices")
wind   = normalise_tz(wind,   "wind")
solar  = normalise_tz(solar,  "solar")

# ── 3. Resample Wind & Solar from 15-min to Hourly ───────────────────────────
log("\n[3] Resampling wind & solar from 15-min to hourly (mean)...")

wind  = wind.set_index("timestamp").resample("1h").mean().reset_index()
solar = solar.set_index("timestamp").resample("1h").mean().reset_index()

log(f"  wind_forecast  after resample : {len(wind):,} rows")
log(f"  solar_forecast after resample : {len(solar):,} rows")

# ── 4. Set Index & Define Expected Hourly Range ───────────────────────────────
log("\n[4] Checking for missing hours...")

prices = prices.set_index("timestamp")
wind   = wind.set_index("timestamp")
solar  = solar.set_index("timestamp")

expected_idx = pd.date_range(
    start="2022-01-01", end="2024-12-31 23:00", freq="1h", tz="UTC"
)
log(f"  Expected hourly timestamps: {len(expected_idx):,}")

# ── 5. Missing Value Check & Forward-Fill ─────────────────────────────────────
def check_and_fill(df: pd.DataFrame, label: str) -> pd.DataFrame:
    # Reindex to full expected range
    df = df.reindex(expected_idx)

    missing_before = df.isna().sum().sum()
    if missing_before == 0:
        log(f"  {label:20s}: No missing values found.")
    else:
        log(f"  {label:20s}: {missing_before} missing value(s) detected — forward-filling.")
        df = df.ffill()
        # If any NaNs remain at the very start, back-fill
        remaining = df.isna().sum().sum()
        if remaining > 0:
            df = df.bfill()
            log(f"  {label:20s}: {remaining} value(s) back-filled at series start.")

    return df

prices = check_and_fill(prices, "day_ahead_prices")
wind   = check_and_fill(wind,   "wind_forecast")
solar  = check_and_fill(solar,  "solar_forecast")

# ── 6. DST Check ──────────────────────────────────────────────────────────────
log("\n[5] DST check (23-hour and 25-hour days in Europe/Berlin)...")

local_times = expected_idx.tz_convert("Europe/Berlin")
daily_counts = (
    pd.Series(local_times)
    .dt.date
    .value_counts()
    .sort_index()
)

short_days = daily_counts[daily_counts == 23]
long_days  = daily_counts[daily_counts == 25]

if len(short_days) > 0:
    log(f"  23-hour days (clocks forward): {list(short_days.index)}")
else:
    log("  No 23-hour days detected in UTC index (expected — UTC has no DST gaps).")

if len(long_days) > 0:
    log(f"  25-hour days (clocks back): {list(long_days.index)}")
else:
    log("  No 25-hour days detected in UTC index (expected — UTC has no DST duplicates).")

log("  DST handling: pipeline uses UTC throughout. No duplicate or missing hours.")

# ── 7. Negative Price Check ───────────────────────────────────────────────────
log("\n[6] Checking for negative prices (valid in DE but worth logging)...")

neg_prices = (prices["value"] < 0).sum()
log(f"  Negative price hours: {neg_prices:,} ({neg_prices / len(prices) * 100:.1f}% of dataset)")

# ── 8. Merge into Master DataFrame ───────────────────────────────────────────
log("\n[7] Merging all series into master DataFrame...")

master = pd.DataFrame(index=expected_idx)
master.index.name = "timestamp"
master["price_eur_mwh"]    = prices["value"]
master["wind_mw"]          = wind[["Wind Offshore", "Wind Onshore"]].sum(axis=1)
master["solar_mw"]         = solar["Solar"]

# Add time features (useful for forecasting)
master_local              = master.copy()
local                     = master.index.tz_convert("Europe/Berlin")
master_local["hour"]      = local.hour
master_local["dayofweek"] = local.dayofweek          # 0=Monday, 6=Sunday
master_local["month"]     = local.month
master_local["year"]      = local.year

log(f"  Master DataFrame shape: {master_local.shape}")
log(f"  Columns: {list(master_local.columns)}")
log(f"  Date range: {master_local.index.min()} → {master_local.index.max()}")

# Final NaN check
final_nulls = master_local.isna().sum()
if final_nulls.sum() == 0:
    log("\n  Final NaN check: PASSED — no missing values in master DataFrame.")
else:
    log(f"\n  Final NaN check: WARNING — remaining nulls:\n{final_nulls[final_nulls > 0]}")

# ── 9. Save Processed Data ───────────────────────────────────────────────────
out_path = PROCESSED_DIR / "master.csv"
master_local.reset_index().to_csv(out_path, index=False)
log(f"\n[8] Processed data saved to {out_path}")

# ── 10. Write QA Log ──────────────────────────────────────────────────────────
log_path = OUTPUTS_DIR / "qa_log.txt"
with open(log_path, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

print(f"\nQA log written to {log_path}")
print("QA checks complete.")
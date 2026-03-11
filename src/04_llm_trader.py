"""
04_llm_trader.py
Reads the latest XGBoost forecasts from submission.csv, builds a
structured prompt, sends it to a local Ollama (llama3) instance,
and logs all inputs + outputs to outputs/llm_prompts_logs.txt

Purpose: Automates the daily trader briefing — translating raw
         numeric forecasts into human-readable trading recommendations.
"""

import requests
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timezone

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUTS_DIR   = Path("outputs")
SUBMISSION    = OUTPUTS_DIR / "submission.csv"
LOG_FILE      = OUTPUTS_DIR / "llm_prompts_logs.txt"
OLLAMA_URL    = "http://localhost:11434/api/generate"
MODEL         = "llama3"

# ── 1. Load Forecast Data ─────────────────────────────────────────────────────
print("Loading forecast data...")
df = pd.read_csv(SUBMISSION, parse_dates=["id"])
df = df.rename(columns={"id": "timestamp"})
df = df.set_index("timestamp")
df.index = pd.to_datetime(df.index, utc=True)

# Pick the last available forecast day as "tomorrow"
last_date     = df.index.normalize().unique()[-1]
forecast_day  = df[df.index.normalize() == last_date]

avg_forecast  = forecast_day["y_pred"].mean()
peak_forecast = forecast_day["y_pred"].between_time("07:00", "22:00").mean()   # peak hours
base_forecast = forecast_day["y_pred"].between_time("23:00", "06:00").mean()   # baseload hours
min_hour_val  = forecast_day["y_pred"].min()
max_hour_val  = forecast_day["y_pred"].max()
min_hour      = forecast_day["y_pred"].idxmin().strftime("%H:%M UTC")
max_hour      = forecast_day["y_pred"].idxmax().strftime("%H:%M UTC")

# Simulated prompt curve expectation (in real use, pull from broker screen)
# Using a fixed spread to simulate market expectation vs model forecast
PROMPT_CURVE_EXPECTATION = avg_forecast * 1.12   # assume market is 12% above model
spread = avg_forecast - PROMPT_CURVE_EXPECTATION
direction = "BELOW" if spread < 0 else "ABOVE"

print(f"  Forecast date   : {last_date.date()}")
print(f"  Avg forecast    : {avg_forecast:.2f} EUR/MWh")
print(f"  Prompt curve    : {PROMPT_CURVE_EXPECTATION:.2f} EUR/MWh")
print(f"  Model vs market : {spread:.2f} EUR/MWh ({direction})")

# ── 2. Build Prompt ───────────────────────────────────────────────────────────
prompt = f"""You are an expert European power trader specialising in the German (DE) Day-Ahead market.

Your quantitative forecasting model has produced the following estimates for {last_date.date()}:

- Average Day-Ahead price forecast : {avg_forecast:.2f} EUR/MWh
- Peak hours (07:00–22:00) forecast : {peak_forecast:.2f} EUR/MWh
- Base hours (23:00–06:00) forecast : {base_forecast:.2f} EUR/MWh
- Cheapest hour                     : {min_hour} at {min_hour_val:.2f} EUR/MWh
- Most expensive hour               : {max_hour} at {max_hour_val:.2f} EUR/MWh
- Current prompt curve expectation  : {PROMPT_CURVE_EXPECTATION:.2f} EUR/MWh

The model forecast is {abs(spread):.2f} EUR/MWh {direction} the current market prompt curve.

Based on this fair-value analysis, provide:
1. A concise trading recommendation (buy, sell, or hold) with clear reasoning.
2. The key risk that could invalidate this view.
3. A suggested entry level and stop-loss level in EUR/MWh.

Keep your response to 5–7 sentences, professional and actionable.
"""

# ── 3. Call Ollama API ────────────────────────────────────────────────────────
print(f"\nSending prompt to Ollama ({MODEL})...")

payload = {
    "model"  : MODEL,
    "prompt" : prompt,
    "stream" : False,
}

try:
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    result       = response.json()
    llm_response = result.get("response", "").strip()
    print("\n── LLM Trading Recommendation ────────────────────────────────────")
    print(llm_response)
except requests.exceptions.ConnectionError:
    llm_response = "ERROR: Could not connect to Ollama. Make sure 'ollama serve' is running."
    print(f"\n  {llm_response}")
except requests.exceptions.Timeout:
    llm_response = "ERROR: Ollama request timed out."
    print(f"\n  {llm_response}")
except Exception as e:
    llm_response = f"ERROR: {e}"
    print(f"\n  {llm_response}")

# ── 4. Log Everything ─────────────────────────────────────────────────────────
timestamp_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

log_entry = f"""
================================================================================
RUN TIMESTAMP : {timestamp_now}
FORECAST DATE : {last_date.date()}
MODEL         : {MODEL} via Ollama (http://localhost:11434)
================================================================================

── MARKET CONTEXT ──────────────────────────────────────────────────────────────
Avg Forecast        : {avg_forecast:.2f} EUR/MWh
Peak Forecast       : {peak_forecast:.2f} EUR/MWh
Base Forecast       : {base_forecast:.2f} EUR/MWh
Cheapest Hour       : {min_hour} @ {min_hour_val:.2f} EUR/MWh
Most Expensive Hour : {max_hour} @ {max_hour_val:.2f} EUR/MWh
Prompt Curve        : {PROMPT_CURVE_EXPECTATION:.2f} EUR/MWh
Model vs Market     : {spread:.2f} EUR/MWh ({direction})

── PROMPT SENT TO LLM ──────────────────────────────────────────────────────────
{prompt}

── LLM RESPONSE ────────────────────────────────────────────────────────────────
{llm_response}

================================================================================
"""

with open(LOG_FILE, "a", encoding="utf-8") as f:
    f.write(log_entry)

print(f"\nLog written to {LOG_FILE}")
print("LLM trader complete.")
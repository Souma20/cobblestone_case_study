"""
03_forecasting.py
Forecasts next-day hourly DA prices for Germany (DE_LU).
- Baseline  : Naive lag-7 (same hour, 7 days ago)
- Improved  : XGBoost regressor with time + fundamental features
- Validation: Sequential train/test split (train 2022-2023, test 2024)
- Outputs   : MAE comparison table, forecast vs actual plot,
              feature importance plot, submission.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR   = Path("outputs")
FIGURES_DIR   = OUTPUTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Load Master Dataset ────────────────────────────────────────────────────
print("Loading master dataset...")
df = pd.read_csv(PROCESSED_DIR / "master.csv", parse_dates=["timestamp"])
df = df.set_index("timestamp")
df.index = pd.to_datetime(df.index, utc=True)
print(f"  Shape: {df.shape}  |  {df.index.min()} → {df.index.max()}")

# ── 2. Feature Engineering ────────────────────────────────────────────────────
print("\nEngineering features...")

# Lag features (price history)
df["price_lag_24h"]  = df["price_eur_mwh"].shift(24)   # same hour yesterday
df["price_lag_48h"]  = df["price_eur_mwh"].shift(48)
df["price_lag_168h"] = df["price_eur_mwh"].shift(168)  # same hour last week

# Rolling statistics
df["price_roll_24h_mean"] = df["price_eur_mwh"].shift(24).rolling(24).mean()
df["price_roll_7d_mean"]  = df["price_eur_mwh"].shift(24).rolling(168).mean()

# Wind + Solar as share of combined (merit order proxy)
df["renewables_mw"] = df["wind_mw"] + df["solar_mw"]

# Drop NaNs introduced by lags/rolling
df = df.dropna()
print(f"  Shape after feature engineering: {df.shape}")

# ── 3. Define Features & Target ───────────────────────────────────────────────
FEATURES = [
    "wind_mw",
    "solar_mw",
    "renewables_mw",
    "hour",
    "dayofweek",
    "month",
    "price_lag_24h",
    "price_lag_48h",
    "price_lag_168h",
    "price_roll_24h_mean",
    "price_roll_7d_mean",
]

TARGET = "price_eur_mwh"

# ── 4. Sequential Train / Test Split ─────────────────────────────────────────
# Train: 2022-01-01 → 2023-12-31  |  Test: 2024-01-01 → 2024-12-31
print("\nSplitting data (train=2022-2023, test=2024)...")

train = df[df.index.year <= 2023]
test  = df[df.index.year == 2024]

X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

print(f"  Train: {len(train):,} rows  |  Test: {len(test):,} rows")

# ── 5. Baseline Model — Naive Lag-7 ──────────────────────────────────────────
print("\nBaseline model: Naive Lag-7 (same hour, 7 days ago)...")

y_pred_baseline = test["price_lag_168h"]
mae_baseline    = mean_absolute_error(y_test, y_pred_baseline)
print(f"  Baseline MAE : {mae_baseline:.2f} EUR/MWh")

# ── 6. Improved Model — XGBoost ──────────────────────────────────────────────
print("\nTraining XGBoost model...")

xgb_model = XGBRegressor(
    n_estimators     = 500,
    learning_rate    = 0.05,
    max_depth        = 6,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    random_state     = 42,
    n_jobs           = -1,
)
xgb_model.fit(
    X_train, y_train,
    eval_set              = [(X_test, y_test)],
    verbose               = 50,
)

y_pred_xgb = xgb_model.predict(X_test)
mae_xgb    = mean_absolute_error(y_test, y_pred_xgb)
print(f"  XGBoost MAE  : {mae_xgb:.2f} EUR/MWh")

# ── 7. Results Table ──────────────────────────────────────────────────────────
print("\n── Model Comparison ──────────────────────────────────────────────────")
improvement = (mae_baseline - mae_xgb) / mae_baseline * 100
print(f"  {'Model':<25} {'MAE (EUR/MWh)':>15}")
print(f"  {'-'*40}")
print(f"  {'Naive Lag-7 (Baseline)':<25} {mae_baseline:>15.2f}")
print(f"  {'XGBoost (Improved)':<25} {mae_xgb:>15.2f}")
print(f"  {'-'*40}")
print(f"  Improvement: {improvement:.1f}%")

# ── 8. Figure 1 — Forecast vs Actual (Jan 2024 sample) ───────────────────────
print("\nGenerating figures...")

results = test.copy()
results["pred_baseline"] = y_pred_baseline.values
results["pred_xgb"]      = y_pred_xgb

sample = results["2024-01-01":"2024-01-14"]  # 2-week window for clarity

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(sample.index, sample[TARGET],          label="Actual",            color="black",  lw=1.5)
ax.plot(sample.index, sample["pred_xgb"],      label="XGBoost Forecast",  color="#2196F3", lw=1.5, linestyle="--")
ax.plot(sample.index, sample["pred_baseline"], label="Naive Lag-7",       color="#FF5722", lw=1,   linestyle=":")
ax.set_title("Forecast vs Actual — Day-Ahead Price DE (Jan 2024)", fontsize=13)
ax.set_ylabel("EUR/MWh")
ax.set_xlabel("Date")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "forecast_vs_actual.png", dpi=150)
plt.close()
print(f"  Saved: {FIGURES_DIR / 'forecast_vs_actual.png'}")

# ── 9. Figure 2 — Feature Importance ─────────────────────────────────────────
importance = pd.Series(xgb_model.feature_importances_, index=FEATURES).sort_values()

fig, ax = plt.subplots(figsize=(8, 6))
importance.plot(kind="barh", ax=ax, color="#2196F3")
ax.set_title("XGBoost Feature Importance", fontsize=13)
ax.set_xlabel("Importance Score")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
plt.close()
print(f"  Saved: {FIGURES_DIR / 'feature_importance.png'}")

# ── 10. Save Predictions ──────────────────────────────────────────────────────
results[["pred_xgb", TARGET]].reset_index().rename(
    columns={"timestamp": "id", "pred_xgb": "y_pred"}
).to_csv(OUTPUTS_DIR / "submission.csv", index=False)
print(f"  Saved: {OUTPUTS_DIR / 'submission.csv'}")

print("\nForecasting complete.")
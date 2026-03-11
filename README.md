# Cobblestone Energy Case Study
## European Power Fair Value: Day-Ahead Forecasting & Prompt Curve Views

**Author:** Souma Chakraborty  
**Market:** Germany (DE_LU bidding zone)  
**Data:** ENTSO-E Transparency Platform (2022–2024)

---

## Project Structure

```
cobblestone_case_study/
│
├── data/
│   ├── raw/                    # Raw CSVs from ENTSO-E (not tracked in git)
│   └── processed/              # Cleaned master dataset
│
├── src/
│   ├── 01_data_ingestion.py    # Pulls DA prices, wind & solar forecasts
│   ├── 02_qa_checks.py         # QA checks, resampling, merging
│   ├── 03_forecasting.py       # Baseline + XGBoost models, figures
│   └── 04_llm_trader.py        # LLM trading recommendation via Ollama
│
├── outputs/
│   ├── figures/                # forecast_vs_actual.png, feature_importance.png
│   ├── qa_log.txt              # QA check results
│   ├── llm_prompts_logs.txt    # All LLM prompt inputs and outputs
│   └── submission.csv          # Out-of-sample predictions (id, y_pred)
│
├── .env                        # API key (not tracked in git)
├── .gitignore
├── requirements.txt
├── README.md
└── Report.md                   # 1–3 page final write-up
```

---

## Setup & Installation

### 1. Clone the repository
```
git clone https://github.com/Souma20/cobblestone_case_study.git
cd cobblestone_case_study
```

### 2. Create and activate a virtual environment
```
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```
pip install -r requirements.txt
```

### 4. Configure your API key
Create a `.env` file in the project root:
```
ENTSOE_API_KEY=your_entso_e_api_key_here
```
Request a free API key at: https://transparency.entsoe.eu

### 5. Install and start Ollama (for LLM step)
Download Ollama from https://ollama.com and run:
```
ollama pull llama3
ollama serve
```

---

## Running the Pipeline

Run each script in order from the project root:

```
python src/01_data_ingestion.py
python src/02_qa_checks.py
python src/03_forecasting.py
python src/04_llm_trader.py
```

Each script prints progress to the terminal and saves outputs automatically.

---

## Results Summary

| Model | MAE (EUR/MWh) |
|---|---|
| Naive Lag-7 (Baseline) | 32.81 |
| XGBoost (Improved) | 24.02 |
| **Improvement** | **26.8%** |

---

## Key Outputs

| File | Description |
|---|---|
| `outputs/qa_log.txt` | QA check results including missing value handling |
| `outputs/figures/forecast_vs_actual.png` | Forecast vs actual prices (Jan 2024) |
| `outputs/figures/feature_importance.png` | XGBoost feature importance |
| `outputs/submission.csv` | Out-of-sample predictions for 2024 |
| `outputs/llm_prompts_logs.txt` | Logged LLM prompts and trading recommendations |

---

## Notes
- All timestamps are stored and processed in **UTC** to avoid DST ambiguity
- Train/test split is **sequential** (train 2022–2023, test 2024) — never random
- The LLM component runs **fully locally** via Ollama — no external API calls or costs
# Explainable Retail Intelligence

A lightweight, memory-efficient, bilingual (**English + हिंदी**) retail analytics, profit root-cause, leakage-free churn prediction, and voice-enabled intelligence system built to run locally on a Windows 11 laptop (AMD Ryzen 5 7520U, 4 cores, 16 GB RAM, ~4 GB free RAM, CPU-only).

---

## Project Structure
- `config.yaml` — Central settings (data source, `months_to_load`, `assumed_margin`, churn horizon/costs, voice settings)
- `data/raw/` & `data/processed/` — Raw inputs, cleaned Parquet, DuckDB warehouse (`retail_intel.duckdb`), trained model & SHAP outputs
- `sql/` — Star schema (`fact_orders`, `dim_customer`, `dim_product`, `dim_date`) and analytical SQL scripts
- `src/` — Modular packages: `ingest`, `cleaning`, `features`, `models`, `explain`, `charts`, `voice`, `exports`, `utils`
- `app/streamlit_app.py` — 7-page bilingual Streamlit dashboard
- `exports/powerbi/` — Power BI-ready CSV & Parquet tables + `reports/powerbi_guide.md`
- `reports/` — `trust_report.md` and `powerbi_guide.md`
- `tests/` — Pytest suite covering all 10 phases

---

## Windows 11 Setup (Step-by-Step)
1. **Install Python 3.10+** (64-bit) from [python.org](https://www.python.org/downloads/) and check **"Add Python to PATH"**.
2. **Open PowerShell in the project folder** and create a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Install a Hindi Windows Voice (for Offline TTS fallback):**
   - Open **Windows Settings → Time & language → Speech**.
   - Under **Manage voices**, click **Add voices**, search for **Hindi (India)** (e.g., *Microsoft Hemant* / *Kalpana*), and click **Add**.
   - Online TTS uses `edge-tts` (`hi-IN-SwaraNeural` / `en-IN-NeerjaNeural`) automatically and falls back to Windows SAPI5 (`pyttsx3`) offline.

---

## How to Run
- **Run the entire pipeline (Phases 1–5 + 9):**
  ```powershell
  python -m src.run_pipeline
  ```
- **Launch the Streamlit Dashboard (with English/Hindi toggle & Voice Agent):**
  ```powershell
  streamlit run app/streamlit_app.py
  ```
- **Run all automated tests:**
  ```powershell
  pytest -v
  ```

---

## How to Load Your Own Data (or Online Retail II)
1. Place your `.csv`, `.xlsx`, or `.parquet` file inside `data/raw/`.
2. Edit `config.yaml`:
   - Set `data.source_type` to `"custom"` (or `"online_retail_ii"` for the UCI Online Retail II dataset).
   - Set `data.raw_file_path` to your file path (e.g., `"data/raw/my_orders.csv"`).
   - Set `data.months_to_load` between `1` and `12`.
   - If your file has no `cost_price` column, adjust `data.assumed_margin` (default `0.30`); all profit figures will automatically be labeled **ESTIMATED**.
3. Re-run `python -m src.run_pipeline`.
4. **Practical Size Limit (4 GB Free RAM):** Safe up to **~1.5M rows** in pandas (~3.8 GB peak) or **~5M rows** via DuckDB out-of-core execution.

---

## How to Explain This Project in a Viva
1. **Problem:** Business owners don't just want numbers ("Profit fell in March"); they want *why* it fell, *who* is about to leave, *why*, and *what to do*—in simple English and Hindi.
2. **Data & SQL Layer:** Built a DuckDB Star Schema (`fact_orders`, `dim_customer`, `dim_product`, `dim_date`) with automated data-health auditing and exact financial reconciliation.
3. **Root-Cause Waterfall:** Decomposed every month's profit change into 7 drivers (Volume, Price, Discounts, Returns, New vs Repeat, Region, Product Mix) and flagged high-volume money-losing products.
4. **Leakage-Free ML:** Defined churn (`60 days` no purchase) from empirical inter-purchase gaps, enforced strict `< cutoff_date` features and `>= cutoff_date` labels, automated leakage checks (date overlap, single-feature AUC), trained Dummy/LR/RF/LightGBM inside `sklearn` Pipelines, and picked the threshold by **business cost** (`FN=₹1,200` vs `FP=₹150`).
5. **Explainability & Delivery:** Used SHAP for per-customer top-3 reasons, prioritized by `Churn Risk × CLV`, built an offline bilingual Reason Engine + `faster-whisper`/`edge-tts` Voice Agent, a 7-page Streamlit app, and Power BI exports.

# Trust Report — Explainable Retail Intelligence

## 1. What Was Verified
- **Data Quality & Financial Reconciliation:** Every raw row is audited for missing IDs, duplicates, negative quantities/prices, invalid discounts, and extreme outliers. Totals in DuckDB (`fact_orders`), monthly/weekly/daily KPIs, product/region tables, and Power BI exports reconcile to the penny with `clean_orders.parquet`.
- **Zero Data Leakage:** All churn features are strictly computed from orders `< cutoff_date`, and churn labels are strictly computed from orders in `[cutoff_date, cutoff_date + 60 days)`. Automated leakage checks verify zero date overlap, no single-feature AUC > 0.98, and no feature-label correlation > 0.90.
- **Imbalance & Business-Cost Evaluation:** Models are compared against a Dummy ("everyone stays") baseline using ROC-AUC, PR-AUC, F1, Recall, Precision, Calibration Curves, and a business-cost threshold (`FN=₹1,200`, `FP=₹150`) rather than misleading accuracy.
- **Temporal Stability:** Model performance is backtested across multiple historical cutoff dates.

## 2. Important Limitations
- **Statistical Reasons ≠ Proof of Causation:** SHAP explanations and profit waterfall drivers show **statistical associations** and **accounting decompositions** in historical data. They do **not** prove that changing one variable alone will cause a guaranteed outcome (for example, high discount usage may correlate with churn because bargain-hunters only buy on sale, not because discounts caused them to leave).
- **Estimated Margins:** When `cost_price` is absent from raw data, profit is computed from `assumed_margin` in `config.yaml` and clearly marked as **ESTIMATED**.
- **Cold-Start Customers:** Customers with fewer than `min_history_days` (default 60 days) or only 1 order have limited behavioral history, so their churn probabilities carry higher uncertainty.
- **External Shocks:** The model cannot foresee sudden external events (stockouts, competitor price wars, courier strikes, or macroeconomic shifts) not present in past order logs.

## 3. Where the Model Should Not Be Trusted
- Do **not** use churn scores to automate punitive actions (e.g., blocking accounts or denying service).
- Do **not** extrapolate profit projections if product cost structures or tax regimes change abruptly without updating `cost_price` or `config.yaml`.
- Re-run `python -m src.run_pipeline` whenever new months of data are added so cutoffs and thresholds stay calibrated.

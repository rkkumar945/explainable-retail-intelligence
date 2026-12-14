# Power BI Desktop Integration Guide

## 1. Data Import
Open **Power BI Desktop → Get Data → Folder** (or Parquet/CSV) and load all 7 files from `exports/powerbi/`:
- `fact_orders`
- `dim_customer`
- `dim_product`
- `dim_date`
- `churn_predictions`
- `customer_segments`
- `monthly_profit_loss_reasons`

*(Tip: Parquet files load faster and use less RAM than CSV.)*

---

## 2. Star Schema Relationships
Configure these relationships in **Model View**:

| From Table (Many) | Column | To Table (One) | Column | Cardinality | Cross-Filter |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fact_orders` | `customer_id` | `dim_customer` | `customer_id` | Many-to-One (*:1) | Single |
| `fact_orders` | `product_id` | `dim_product` | `product_id` | Many-to-One (*:1) | Single |
| `fact_orders` | `date_key` | `dim_date` | `date_key` | Many-to-One (*:1) | Single |
| `churn_predictions` | `customer_id` | `dim_customer` | `customer_id` | One-to-One / Many-to-One | Single |
| `customer_segments` | `customer_id` | `dim_customer` | `customer_id` | One-to-One | Single |
| `monthly_profit_loss_reasons` | `year_month` | `dim_date` | `year_month` | Many-to-Many (or bridge) | Single |

---

## 3. Essential DAX Measures
Create a `_Measures` table and add:

```dax
Revenue = SUM(fact_orders[revenue])

Total Cost = SUM(fact_orders[cost])

Profit = SUM(fact_orders[profit])

Margin % = DIVIDE([Profit], [Revenue], 0)

Total Orders = DISTINCTCOUNT(fact_orders[order_id])

Return Rate % = DIVIDE(SUM(fact_orders[return_flag]), COUNTROWS(fact_orders), 0)

Churn Rate % =
DIVIDE(
    CALCULATE(COUNTROWS(churn_predictions), churn_predictions[risk_level] = "High"),
    COUNTROWS(churn_predictions),
    0
)

Total CLV = SUM(customer_segments[clv])

At-Risk CLV =
CALCULATE(
    SUM(churn_predictions[clv]),
    churn_predictions[risk_level] IN {"High", "Medium"}
)
```

---

## 4. Recommended 4-Page Dashboard Layout

1. **Page 1 — Executive Overview**
   - Top KPI cards: `Revenue`, `Profit`, `Margin %`, `Total Orders`, `Return Rate %`
   - Line + Column chart: `dim_date[month_label]` vs `Revenue` and `Profit`
   - Slicers: `dim_date[year_month]`, `fact_orders[region]`, `dim_product[category]`
2. **Page 2 — Profit & Loss Drivers (Why)**
   - Waterfall / Clustered Bar from `monthly_profit_loss_reasons` (`volume_effect`, `price_effect`, `discount_effect`, `returns_effect`, `product_mix_effect`)
   - Narrative Table showing `month_label`, `profit_change`, `reason_en`, `reason_hi`
3. **Page 3 — Product & Category Health**
   - Scatter plot: `Units Sold` (X) vs `Profit` (Y) by `dim_product[product_name]` to spot high-volume loss-makers
   - Matrix: `Category → Product` with `Revenue`, `Profit`, `Margin %`, `Return Rate %`
4. **Page 4 — Customer Value & Churn Action**
   - Donut/Bar: `customer_segments[segment]` by `Total CLV`
   - Action Table: `customer_id`, `churn_probability`, `risk_level`, `clv`, `priority`, `top_3_reasons_en`, `suggested_action_en` (sorted by `priority` descending)

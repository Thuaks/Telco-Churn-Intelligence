# Segmentation, lifetime value and offers (Phase 3)

Results are in [`../reports/retention_report.md`](../reports/retention_report.md).

## Segments
K-means on usage behaviour only, never on churn. `k` is the best silhouette among stable solutions (agreement of 0.90 or more across random seeds). Names are generated from each cluster's most distinctive traits.

## Lifetime value
Discounted monthly margin over 36 months, with a constant churn risk. **Value at risk** is the gap between the value if retained and the value at today's risk.

## Offers
All seven offers, their costs, eligibility rules and save rates are invented (`churn/offers.py`). For each customer:

1. Keep the offers they are eligible for.
2. Adjust each save rate: `base × (0.7 + share of risk-raising SHAP the offer addresses)`, capped at 50%.
3. Pick the highest `p × save_rate × value − cost`. Send nothing if none is positive.

With a limited budget, offers go out in order of expected return per shilling.

## Limits
- Save rates are assumptions, so every money figure is a simulation.
- Matching offers to reasons has not been tested. A controlled campaign with a holdout group would test it.
- `value` here is the Phase 2 definition (12 months of margin). The 36-month lifetime value is used to prioritise customers, not to choose offers.

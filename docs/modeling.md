# Modelling decisions (Phase 2)

Numbers are in [`../reports/model_report.md`](../reports/model_report.md).

| Decision | Reason |
|---|---|
| 80/20 split, test used once | Tuning, model choice and the global threshold use training data only |
| PR-AUC to choose | Churners are a small minority, and ranking them well is the job |
| Simplest model within 0.005 PR-AUC | Extra complexity has to earn its place |
| No SMOTE or class weights | They distort probabilities, and the money rules need honest ones |
| `bonga_points` excluded | Derived from tenure and spend, added nothing, muddied explanations |
| Per-customer threshold | Losing a high-spend customer costs more than losing a low-spend one |

## The contact rule

Contact a customer when `p × save_rate × monthly_spend × margin × horizon > offer_cost`.

## Limits

- The data is synthetic. Scores show how well the model recovers the generator.
- Offer cost, save rate, margin and horizon are assumptions (`churn/config.py`). Every KES figure depends on them.
- The per-customer rule maximises *expected* value under those assumptions, so some advantage over a single threshold is expected by design.
- The model predicts who will leave, not who an offer will persuade. Measuring that needs a controlled campaign with a holdout group.
- SHAP reasons describe what moved the model's score. They are not proof of cause.
- Rows marked `train` in `scored_customers.csv` were seen during fitting. Evaluate on `test` rows only.

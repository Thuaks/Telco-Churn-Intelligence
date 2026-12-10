# Telco Churn Intelligence

> An interactive churn-prediction and retention platform for a Kenyan mobile operator, inspired by Safaricom.

**All data is synthetic.** There are no real customer records here and nothing comes from Safaricom. Product names (M-Pesa, Okoa Jahazi, Bonga Points) only make the features recognisable. See [`docs/data_dictionary.md`](docs/data_dictionary.md) for every column and for how the generator was tuned.

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Project scaffold, synthetic customer base, data validation | Done |
| 2 | Churn models, cross-validated comparison, SHAP explanations, cost-based thresholds | Next |
| 3 | Customer segmentation, lifetime value, retention-offer recommender | Planned |
| 4 | FastAPI scoring service, with mock SMS for retention messages | Planned |
| 5 | Interactive Streamlit dashboard | Planned |
| 6 | Deployment | Planned |

## Run Phase 1

Use Python 3.11. Newer versions (3.14 included) lack prebuilt wheels for some of these packages.

```bash
pip install -r requirements.txt
python scripts/generate_data.py     # writes data/processed/customers.csv
python scripts/validate_data.py     # behavioural checks + baseline model sanity check
```

## What the validation checks

Beyond null and uniqueness checks, `validate_data.py` confirms the data behaves as designed: dual-SIM users, customers whose spend is falling and new customers churn more, accepting offers lowers churn, and a baseline model reaches a realistic but not trivial AUC.

Built by Alex Thuku.

# Telco Churn Intelligence

> An interactive churn-prediction and retention platform for a Kenyan mobile operator, inspired by Safaricom.

**All data is synthetic.** There are no real customer records here and nothing comes from Safaricom. Product names (M-Pesa, Okoa Jahazi, Bonga Points) only make the features recognisable. See [`docs/data_dictionary.md`](docs/data_dictionary.md) for every column and for how the generator was tuned.

**[Open the live demo](https://telco-churn-intelligence-dnrs9hpmf6refmvocrdrqd.streamlit.app/)** (free hosting, so it may need waking)

## What it does

- Predicts which subscribers are likely to leave within 90 days, and shows why
- Values each customer and picks a retention offer worth its cost
- Plans a campaign within a budget, with simulated SMS
- Lets you change a customer's behaviour and watch the risk respond

## Results on synthetic data

On 4,000 held-out customers the model scores 0.824 ROC-AUC and 0.501 PR-AUC (14% churn). A per-customer contact rule gave a simulated net value of KES 323,663, against 179,474 for the best single risk threshold. The money figures depend on assumed offer costs and save rates.

![Overview](docs/screenshots/overview.png)
![Customer explorer](docs/screenshots/explorer.png)
![Campaign planner](docs/screenshots/campaign.png)

**Built with:** Python, scikit-learn, XGBoost, SHAP, FastAPI, Streamlit, Plotly

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Project scaffold, synthetic customer base, data validation | Done |
| 2 | Churn models, cross-validated comparison, SHAP explanations, cost-based thresholds | Done |
| 3 | Customer segmentation, lifetime value, retention-offer recommender | Done |
| 4 | FastAPI scoring service, with mock SMS for retention messages | Done |
| 5 | Interactive Streamlit dashboard | Done |
| 6 | Deployment (dashboard on Streamlit) | Done |

## Run it

Use Python 3.11. Newer versions (3.14 included) lack prebuilt wheels for some of these packages.

```bash
pip install -r requirements.txt
python scripts/generate_data.py     # writes data/processed/customers.csv
python scripts/validate_data.py     # behavioural checks + baseline model sanity check
python scripts/train_models.py      # tunes, compares, explains, scores (several minutes)
python scripts/validate_models.py   # checks the trained model and scored file
python scripts/build_retention.py   # segments, lifetime value, offers
python scripts/validate_retention.py
pytest                              # API and dashboard tests
uvicorn api.main:app --reload       # http://127.0.0.1:8000/docs
streamlit run dashboard/app.py
```

## Models

Four candidates are compared with repeated cross-validation, explained with SHAP, and turned into a contact list by weighing each customer's churn risk against what they are worth. See the [model report](reports/model_report.md) and [modelling decisions](docs/modeling.md).

## Retention

Customers are segmented by behaviour, valued over their lifetime and matched to a synthetic retention offer. See the [retention report](reports/retention_report.md) and [method](docs/retention.md).

## API

A FastAPI service scores customers, explains each score and runs simulated SMS campaigns. See [the API notes](docs/api.md).

## What the data validation checks

Beyond null and uniqueness checks, `validate_data.py` confirms the data behaves as designed: dual-SIM users, customers whose spend is falling and new customers churn more, accepting offers lowers churn, and a baseline model reaches a realistic but not trivial AUC.

Built by Alex Thuku.

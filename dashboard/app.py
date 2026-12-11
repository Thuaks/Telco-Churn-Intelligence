"""Interactive dashboard.  Run:  streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import churn  # noqa: E402,F401
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from dashboard import style  # noqa: E402

from churn import config as C  # noqa: E402
from churn.explain import LABELS  # noqa: E402
from churn.service import ChurnService  # noqa: E402
from churn.sms import MockSMS  # noqa: E402

from dashboard.style import AMBER, GREEN, MIST, PANEL, RED, hero  # noqa: E402

st.set_page_config(page_title="Telco Churn Intelligence", page_icon="📶", layout="wide")
style.apply()


@st.cache_resource
def load():
    return ChurnService(), json.loads(C.METRICS_JSON.read_text(encoding="utf-8"))


def show(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=30, r=35, t=50, b=20),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    with st.container(border=True):
        st.plotly_chart(fig, use_container_width=True, theme=None)


def verdict(r: dict):
    """The signature view: churn risk against this customer's own break-even line."""
    p, line = r["churn_probability"] * 100, r["break_even_probability"] * 100
    show(go.Figure(go.Indicator(
        mode="gauge", value=p,
        title={"text": f"90-day churn risk (offer pays off near {line:.0f}%)"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if p > line else GREEN},
               "bgcolor": PANEL,
               "threshold": {"line": {"color": AMBER, "width": 5}, "value": line}}))
         .add_annotation(text=f"<b>{p:.1f}%</b>", x=0.5, y=0.18, showarrow=False,
                         font={"size": 40}), 280)
    a, b, c = st.columns(3)
    a.metric("Lifetime value (KES)", f"{r['clv_kes']:,}")
    b.metric("Value at risk (KES)", f"{r['value_at_risk_kes']:,}")
    c.metric("Priority", r["priority_group"])
    st.write(f"**Segment:** {r['segment']}")
    st.write("**Pushing risk up:** " + ("; ".join(r["reasons"]) or "nothing notable"))
    if r["sms"]:
        st.success(f"**{r['offer']}** (KES {r['offer_cost_kes']:,.0f})\n\n💬 {r['sms']}")
    else:
        st.info("No offer: none is expected to repay its cost.")


def overview(svc, metrics):
    hero("Who is about to leave, and who is worth keeping?",
         "Churn risk, customer value and the right offer for each subscriber")
    regions = st.multiselect("Regions", sorted(svc.customers.region.unique()),
                             placeholder="All regions")
    df = svc.customers.join(svc.plan.drop(columns=C.ID_COL))
    if regions:
        df = df[df.region.isin(regions)]
    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{len(df):,}")
    b.metric("Average churn risk", f"{df.churn_probability.mean():.1%}")
    c.metric("Value at risk (KES)", f"{df.value_at_risk_kes.sum() / 1e6:,.1f}M")
    d.metric("Worth contacting", f"{(df.offer != 'No offer').sum():,}")
    left, right = st.columns(2)
    with left:
        t = df.groupby("segment", as_index=False).churn_probability.mean()
        show(px.bar(t, x="churn_probability", y="segment", orientation="h",
                    title="Churn risk by segment", color_discrete_sequence=[GREEN],
                    labels={"churn_probability": "Average risk", "segment": ""}))
    with right:
        t = df.groupby("priority_group", as_index=False).value_at_risk_kes.sum()
        show(px.pie(t, names="priority_group", values="value_at_risk_kes", hole=0.55,
                    title="Where the value at risk sits", color="priority_group",
                    color_discrete_map={"Protect now": RED, "At risk": AMBER,
                                        "Keep close": GREEN, "Maintain": MIST}))
    left, right = st.columns(2)
    with left:
        fig = px.histogram(df, x="churn_probability", nbins=40, title="How risk is spread",
                           color_discrete_sequence=[GREEN],
                           labels={"churn_probability": "Churn risk"})
        fig.update_yaxes(title="Customers")
        show(fig)
    with right:
        t = (df.groupby("region", as_index=False).value_at_risk_kes.sum()
             .sort_values("value_at_risk_kes"))
        show(px.bar(t, x="value_at_risk_kes", y="region", orientation="h",
                    title="Value at risk by region", color="value_at_risk_kes",
                    color_continuous_scale=[GREEN, AMBER, RED],
                    labels={"value_at_risk_kes": "KES", "region": ""}
                    ).update_coloraxes(showscale=False))


def explorer(svc, metrics):
    hero("Customer explorer",
         "See why a customer is at risk and what to offer them")
    a, b = st.columns(2)
    group = a.selectbox("Priority group", ["Protect now", "At risk", "Keep close", "Maintain"])
    query = b.text_input("Or find an id", placeholder="TCI-000002").strip().upper()
    rows = (svc.plan.loc[[query]] if query in svc.plan.index else
            svc.plan[svc.plan.priority_group == group]
            .sort_values("value_at_risk_kes", ascending=False).head(200))
    if query and query not in svc.plan.index:
        st.warning("No customer has that id. Showing the priority group instead.")
    st.caption("Select a row to inspect that customer.")
    picked = st.dataframe(
        rows[["customer_id", "segment", "churn_probability", "value_at_risk_kes", "offer"]],
        hide_index=True, use_container_width=True, height=240,
        column_config={"customer_id": "Customer", "segment": "Segment", "offer": "Offer",
                       "churn_probability": st.column_config.NumberColumn("Churn risk", format="%.2f"),
                       "value_at_risk_kes": "Value at risk (KES)"},
        on_select="rerun", selection_mode="single-row")
    chosen = picked.selection.rows
    cid = rows.customer_id.iloc[chosen[0] if chosen and chosen[0] < len(rows) else 0]
    st.session_state.customer = cid
    st.subheader(cid)
    verdict(svc.score(svc.customers.loc[[cid]])[0])


def what_if(svc, metrics):
    hero("What if their behaviour changed?",
         "Move a slider and watch the risk respond")
    cid = st.session_state.get("customer", svc.customers.index[0])
    row = svc.customers.loc[[cid]].copy()
    base = svc.score(row)[0]
    st.caption(f"Starting from {cid}. Pick someone else in the customer explorer.")
    left, right = st.columns([1, 1.3])
    with left:
        for col, lo, hi in [("spend_change_pct_3m", -90, 150), ("days_since_last_activity", 0, 90),
                            ("tenure_months", 1, 120), ("dropped_call_rate_pct", 0.0, 15.0),
                            ("support_calls_90d", 0, 10), ("offers_accepted_90d", 0, 10)]:
            kind = type(lo)
            start = min(max(kind(row[col].iat[0]), lo), hi)
            value = st.slider(LABELS[col], lo, hi, start, key=f"{cid}-{col}")
            if value != start:
                row[col] = value
        for col in ["dual_sim", "competitor_promo_exposure"]:
            row[col] = int(st.toggle(LABELS[col], bool(row[col].iat[0]), key=f"{cid}-{col}"))
    with right:
        new = svc.score(row)[0]
        change = (new["churn_probability"] - base["churn_probability"]) * 100
        st.metric("Change in churn risk", f"{change:+.1f} points")
        verdict(new)
    st.caption("This shows how the model reacts. It does not prove cause and effect.")


def campaign(svc, metrics):
    hero("Campaign planner",
         "Spend the retention budget where it returns most")
    full = float(svc.plan.offer_cost_kes.sum())
    budget = st.slider("Budget (KES)", 5_000, int(full), 50_000, step=5_000)
    chosen = svc.campaign(budget)
    cost, net = chosen.offer_cost_kes.sum(), chosen.expected_net_value_kes.sum()
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(chosen):,}")
    b.metric("Spend", f"KES {cost:,.0f}")
    c.metric("Expected net value", f"KES {net:,.0f}")
    t = chosen.offer.value_counts().rename_axis("offer").reset_index(name="customers")
    show(px.bar(t, x="customers", y="offer", orientation="h", labels={"offer": ""},
                color_discrete_sequence=[GREEN], title="Offer mix"))
    st.caption("Offers, costs and save rates are assumptions, so these are simulations.")
    st.download_button("Download target list", chosen.to_csv(index=False),
                       "campaign.csv", "text/csv")
    name = st.text_input("Campaign name", "demo-campaign").strip() or "demo-campaign"
    if st.button("Simulate SMS to the top 100", type="primary"):
        sms = MockSMS()
        new = chosen[~chosen.customer_id.isin(sms.already_sent(name))].head(100)
        sent = sms.send(name, new.to_dict("records"))
        st.success(f"Simulated {sent} messages. Nothing was actually sent.")
        st.dataframe(pd.DataFrame(sms.outbox(name, 10)), hide_index=True)


def model(svc, metrics):
    hero("How far to trust the model",
         "Test results, drivers and calibration")
    t = metrics["test"]
    a, b, c = st.columns(3)
    a.metric("Test ROC-AUC", f"{t['roc_auc']:.3f}")
    b.metric("Test PR-AUC", f"{t['pr_auc']:.3f}", help=f"Base rate {t['base_rate']:.3f}")
    c.metric("Brier score", f"{t['brier']:.3f}", help="Lower is better")
    left, right = st.columns(2)
    with left:
        imp = pd.DataFrame(metrics["importance"]).head(10).iloc[::-1]
        show(px.bar(imp, x="mean_abs_shap", y=imp.feature.map(LABELS), orientation="h",
                    title="What drives predictions", color_discrete_sequence=[GREEN],
                    labels={"mean_abs_shap": "Mean SHAP impact", "y": ""}), 400)
    with right:
        cal = pd.DataFrame(metrics["calibration"])
        fig = px.line(cal, x="predicted", y="actual", markers=True,
                      title="Predicted vs actual churn", color_discrete_sequence=[GREEN])
        top = max(cal.predicted.max(), cal.actual.max())
        fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line={"dash": "dot"})
        show(fig, 400)
    table = pd.DataFrame(metrics["policies"])
    table[["recall", "precision"]] *= 100
    percent = st.column_config.NumberColumn
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        "policy": "Policy", "contacted": "Contacted", "churners_reached": "Churners reached",
        "recall": percent("Recall", format="%.0f%%"),
        "precision": percent("Precision", format="%.0f%%"),
        "cost_kes": "Cost (KES)", "net_value_kes": "Net value (KES)"})
    st.caption("Net value by contact policy on the test set, under one KES 200 offer.")


PAGES = {"Overview": overview, "Customer explorer": explorer, "What-if": what_if,
         "Campaign planner": campaign, "Model": model}

style.brand()
page = st.sidebar.radio("Go to", list(PAGES))
st.sidebar.caption("All customers are synthetic. Inspired by Safaricom, not affiliated.")
try:
    service, report = load()
except (RuntimeError, FileNotFoundError) as error:
    st.error(str(error))
    st.stop()
PAGES[page](service, report)

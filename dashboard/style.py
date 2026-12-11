"""Look and feel: Safaricom-inspired greens and red. No logos or brand assets."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

GREEN, AMBER, RED, MIST, PANEL = "#A48FC2", "#C9A86A", "#D9776B", "#6A6F7A", "#162426"

pio.templates["telco"] = go.layout.Template(layout=dict(
    font=dict(family="Plus Jakarta Sans, sans-serif", color="#E8EDEA"),
    colorway=[GREEN, AMBER, RED, MIST],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#243639", zeroline=False, automargin=True),
    yaxis=dict(gridcolor="#243639", zeroline=False, automargin=True)))
pio.templates.default = "telco"

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,600;1,400&family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
html, body, .stApp, h1, h2, h3 {font-family:'Plus Jakarta Sans',sans-serif;}
.stApp {background:radial-gradient(1100px 600px at 85% -10%,#1B3133 0%,#0F1A1C 60%) fixed;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#0B1416; border-right:1px solid #243639;}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%;padding:.6rem .8rem;border-radius:10px;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#1B2E30;box-shadow:inset 3px 0 0 #C9A86A;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {color:#E8EDEA;font-weight:600;}
[data-testid="stMetric"] {background:#162426;border:1px solid #243639;border-top:2px solid #C9A86A;
  border-radius:14px;padding:1rem 1.2rem;}
[data-testid="stMetricValue"] {font-weight:800;font-size:1.7rem;}
[data-testid="stMetricValue"] > div {white-space:normal;overflow:visible;}
.hero {background:linear-gradient(120deg,#1A2E30,#132224);border:1px solid #243639;border-radius:18px;
  padding:1.6rem 2rem;margin-bottom:1.2rem;}
.hero h1 {color:#F2F0E9;font-family:'Fraunces',Georgia,serif;font-size:2.1rem;font-weight:600;margin:0;padding:0;}
.hero small {color:#C9A86A;letter-spacing:.35em;font-weight:600;}
.hero p {color:#A9BDB8;margin:.4rem 0 0;}
.brand {font-family:'Fraunces',Georgia,serif;line-height:1;padding:0 0 1.2rem;border-bottom:1px solid #243639;}
.brand b {display:block;font-size:3rem;font-weight:600;color:#F2F0E9;}
.brand i {display:block;font-size:2rem;font-weight:400;color:#C9A86A;}
.bars {display:flex;align-items:flex-end;gap:5px;height:34px;margin-bottom:.7rem;}
.bars span {width:8px;border-radius:3px;background:#A48FC2;}
.bars span:last-child {background:#D9776B;animation:drop 2.8s ease-in-out infinite;}
@keyframes drop {50% {opacity:.15;transform:translateY(8px);}}
@media (prefers-reduced-motion:reduce) {.bars span:last-child {animation:none;}}
</style>"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def brand():
    """Signal bars with the last one slipping away: a subscriber about to leave."""
    bars = "".join(f'<span style="height:{h}px"></span>' for h in (10, 16, 22, 28, 34))
    st.sidebar.markdown(f'<div class="brand"><div class="bars">{bars}</div>'
                        '<small style="display:block;font-size:1.25rem;font-weight:600;letter-spacing:.4em;margin-bottom:.3rem">TELCO</small><b>Churn</b><i>Intelligence</i></div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    """Only ever called with fixed text, never user input."""
    st.markdown(f'<div class="hero"><small>TELCO CHURN INTELLIGENCE</small><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)

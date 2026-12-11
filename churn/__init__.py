"""Telco Churn Intelligence: modelling package shared by scripts, API and dashboard."""
import os

# Lesson from earlier deployments: unconstrained thread pools can stall on
# throttled cloud CPUs. Pin before numpy / sklearn / xgboost load.
os.environ.setdefault("OMP_NUM_THREADS", "1")

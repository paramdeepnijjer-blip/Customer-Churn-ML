import ast
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_application_syntax():
    ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))


def test_dataset_schema():
    data = pd.read_csv(ROOT / "Telco-Customer-Churn.csv")
    assert {"customerID", "Churn", "tenure", "TotalCharges", "MonthlyCharges"} <= set(data.columns)
    assert set(data["Churn"].dropna().str.strip()) == {"Yes", "No"}
    assert data["customerID"].is_unique


def test_break_even_value():
    threshold = 100 / (0.30 * 800)
    assert abs(threshold * 0.30 * 800 - 100) < 1e-9

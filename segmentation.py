import numpy as np
import pandas as pd

FEATURES = ["age", "annual_income", "spending_score", "account_balance",
            "transactions_per_month", "tenure_years"]

def create_sample_customers(n=1200, random_state=42):
    rng = np.random.default_rng(random_state)
    groups = rng.choice(4, size=n, p=[.25, .30, .25, .20])
    params = {
        0: (25, 18000, 35, 12000, 8, 2.5),
        1: (42, 65000, 78, 95000, 18, 8.0),
        2: (58, 38000, 30, 125000, 10, 14.0),
        3: (34, 42000, 88, 28000, 25, 5.0)}
    rows = []
    for g in groups:
        age, income, spend, balance, tx, tenure = params[g]
        rows.append([int(np.clip(rng.normal(age, 7), 18, 85)),
          max(5000, rng.normal(income, income*.22)),
          np.clip(rng.normal(spend, 10), 1, 100),
          max(0, rng.normal(balance, max(balance*.25, 3000))),
          max(0, rng.normal(tx, 3.5)), np.clip(rng.normal(tenure, 2.5), 0, 40)])
    df = pd.DataFrame(rows, columns=FEATURES)
    df.insert(0, "customer_id", [f"C{i:05d}" for i in range(1, n+1)])
    return df

def prepare_data(frame):
    required = ["customer_id"] + FEATURES
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    data = frame[required].copy()
    for col in FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data[FEATURES] = data[FEATURES].replace([np.inf, -np.inf], np.nan)
    data[FEATURES] = data[FEATURES].fillna(data[FEATURES].median())
    data = data.dropna(subset=FEATURES).drop_duplicates(subset="customer_id")
    if len(data) < 3:
        raise ValueError("At least 3 valid customers are required.")
    return data.reset_index(drop=True)

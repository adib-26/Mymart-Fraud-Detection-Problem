"""Shared pieces for the audit experiments. Feature code is copied from Section A."""
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent              # audit/scripts
CSV = str(HERE.parents[1] / "mymart_transactions_v1.csv")
RESULTS = HERE.parent / "results"                   # audit/results
RESULTS.mkdir(exist_ok=True)
SEED = 42
TARGET = "chargeback"

NUMERIC_FEATURES = [
    "order_value_myr", "num_items", "is_new_customer", "account_age_days",
    "account_age_missing", "order_value_per_item", "log_order_value",
    "txn_hour_sin", "txn_hour_cos", "txn_dayofweek_sin", "txn_dayofweek_cos",
    "is_weekend", "customer_prior_txn_count", "customer_days_since_prev_txn",
    "customer_prior_avg_order_value", "customer_prior_max_order_value",
    "order_value_vs_prior_avg", "customer_history_missing",
]
CATEGORICAL_FEATURES = [
    "state", "product_category", "payment_method", "device_type",
    "payment_customer_segment",
]
HISTORY_FEATURES = [
    "customer_prior_txn_count", "customer_days_since_prev_txn",
    "customer_prior_avg_order_value", "customer_prior_max_order_value",
    "order_value_vs_prior_avg", "customer_history_missing",
]
CORE_FEATURES = [
    "is_new_customer", "state", "product_category", "payment_method",
    "device_type", "payment_customer_segment",
]


def load_features():
    """Exact copy of the notebook's causal feature engineering (cell 14)."""
    df = pd.read_csv(CSV, parse_dates=["txn_date"])
    data = df.sort_values(["txn_date", "transaction_id"], kind="stable").copy()
    hour = data["txn_date"].dt.hour + data["txn_date"].dt.minute / 60
    day_of_week = data["txn_date"].dt.dayofweek
    data["txn_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["txn_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["txn_dayofweek_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    data["txn_dayofweek_cos"] = np.cos(2 * np.pi * day_of_week / 7)
    data["is_weekend"] = (day_of_week >= 5).astype(int)
    data["account_age_missing"] = data["account_age_days"].isna().astype(int)
    data["order_value_per_item"] = data["order_value_myr"] / data["num_items"]
    data["log_order_value"] = np.log1p(data["order_value_myr"])
    customer_segment = np.where(data["is_new_customer"].eq(1), "new", "existing")
    data["payment_customer_segment"] = (
        data["payment_method"].fillna("Unknown").astype(str) + "__" + customer_segment
    )
    groups = data.groupby("customer_id", sort=False)
    data["customer_prior_txn_count"] = groups.cumcount().astype(float)
    data["customer_days_since_prev_txn"] = groups["txn_date"].diff().dt.total_seconds().div(86_400)
    prior_sum = groups["order_value_myr"].cumsum() - data["order_value_myr"]
    data["customer_prior_avg_order_value"] = prior_sum.div(
        data["customer_prior_txn_count"].replace(0, np.nan)
    )
    data["customer_prior_max_order_value"] = groups["order_value_myr"].transform(
        lambda v: v.cummax().shift()
    )
    data["order_value_vs_prior_avg"] = data["order_value_myr"].div(
        data["customer_prior_avg_order_value"]
    ).replace([np.inf, -np.inf], np.nan)
    data["customer_history_missing"] = (data["customer_prior_txn_count"] == 0).astype(int)
    event_time = data["txn_date"].copy().reset_index(drop=True)
    data = data.drop(columns=["transaction_id", "customer_id", "txn_date"])
    X = data.drop(columns=[TARGET]).reset_index(drop=True)
    y = data[TARGET].astype(int).to_numpy()
    return X, y, event_time


def split_points(n, train_frac=0.60, val_frac=0.20):
    return int(n * train_frac), int(n * (train_frac + val_frac))


def preprocess(X_train, others, columns=None):
    """Notebook cell 16: train medians, train one-hot vocabulary, train scaler."""
    columns = list(X_train.columns) if columns is None else [c for c in X_train.columns if c in columns]
    num = [c for c in columns if c in NUMERIC_FEATURES]
    cat = [c for c in columns if c in CATEGORICAL_FEATURES]
    medians = X_train[num].median(numeric_only=True)

    def impute(part):
        part = part[columns].copy()
        part[num] = part[num].fillna(medians)
        for c in cat:
            part[c] = part[c].fillna("Unknown").astype(str)
        return part

    tr = impute(X_train)
    enc_tr = pd.get_dummies(tr, columns=cat, dtype=np.float32)
    names = list(enc_tr.columns)
    enc_others = [
        pd.get_dummies(impute(o), columns=cat, dtype=np.float32).reindex(columns=names, fill_value=0.0)
        for o in others
    ]
    scaler = StandardScaler().fit(enc_tr)
    return (
        scaler.transform(enc_tr).astype(np.float32),
        [scaler.transform(e).astype(np.float32) for e in enc_others],
        names,
    )


def ap(y, p):
    return float(average_precision_score(y, p))


def auc(y, p):
    return float(roc_auc_score(y, p))


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        print(f"[time] {self.label}: {self.seconds:.1f}s", flush=True)


def peak_rss_mb():
    import resource
    import sys
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)

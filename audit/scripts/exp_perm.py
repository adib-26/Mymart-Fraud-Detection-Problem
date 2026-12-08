"""Permutation importance: notebook method vs grouped, direct-call method (timing + values)."""
import time

import numpy as np
import pandas as pd

from common import CATEGORICAL_FEATURES, SEED, Timer, ap, load_features, peak_rss_mb, preprocess, split_points

import tensorflow as tf
from tensorflow.keras import layers, models

try:
    tf.config.experimental.enable_op_determinism()
except (AttributeError, RuntimeError):
    pass

X, y, _ = load_features()
a, b = split_points(len(X))
tr, (va, te), names = preprocess(X.iloc[:a], [X.iloc[a:b], X.iloc[b:]])
y_tr, y_va = y[:a], y[a:b]

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(SEED)
model = models.Sequential([
    layers.Input(shape=(tr.shape[1],)),
    layers.Dense(128), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.3),
    layers.Dense(64), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc", curve="PR")])
model.fit(tr, y_tr, validation_data=(va, y_va), epochs=60, batch_size=128, verbose=0, callbacks=[
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=3, min_lr=1e-5),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=7, restore_best_weights=True)])


def score(x):
    return np.asarray(model(x, training=False)).reshape(-1)


base_ap = ap(y_va, score(va))
print(f"validation AP of re-trained notebook model: {base_ap:.4f} (notebook: 0.0424)")

# --- timing of the call styles (61 columns x 10 repeats = 610 calls in the notebook)
with Timer("20 x model.predict (notebook wrapper style)") as t_pred:
    for _ in range(20):
        model.predict(va, verbose=0)
with Timer("20 x model(x, training=False) direct call") as t_call:
    for _ in range(20):
        score(va)
print(f"per call: predict {t_pred.seconds / 20 * 1000:.0f} ms vs direct {t_call.seconds / 20 * 1000:.0f} ms")


def source_feature(col):
    for c in CATEGORICAL_FEATURES:
        if col.startswith(c + "_"):
            return c
    return col


FAMILY = {
    "payment x new-customer (payment_method, is_new_customer, payment_customer_segment)":
        ["payment_method", "is_new_customer", "payment_customer_segment"],
    "state": ["state"],
    "product_category": ["product_category"],
    "device_type": ["device_type"],
    "order value / items (5 cols)": ["order_value_myr", "log_order_value", "order_value_per_item", "num_items"],
    "account age (+ missing flag)": ["account_age_days", "account_age_missing"],
    "time of day / week (5 cols)": ["txn_hour_sin", "txn_hour_cos", "txn_dayofweek_sin",
                                    "txn_dayofweek_cos", "is_weekend"],
    "customer history (6 cols)": ["customer_prior_txn_count", "customer_days_since_prev_txn",
                                  "customer_prior_avg_order_value", "customer_prior_max_order_value",
                                  "order_value_vs_prior_avg", "customer_history_missing"],
}
col_source = [source_feature(c) for c in names]


def grouped_importance(groups, n_repeats=10):
    rng = np.random.default_rng(SEED)
    out = {}
    for gname, sources in groups.items():
        idx = [i for i, s in enumerate(col_source) if s in sources]
        drops = []
        for _ in range(n_repeats):
            xp = va.copy()
            perm = rng.permutation(len(xp))
            xp[:, idx] = xp[perm][:, idx]  # shuffle the whole group jointly: one-hot rows stay valid
            drops.append(base_ap - ap(y_va, score(xp)))
        out[gname] = (np.mean(drops), np.std(drops))
    return pd.DataFrame(out, index=["mean AP drop", "std"]).T.sort_values("mean AP drop", ascending=False)


with Timer("grouped permutation importance: 8 families x 10 repeats") as t_fam:
    fam = grouped_importance(FAMILY)
raw_groups = {s: [s] for s in dict.fromkeys(col_source)}
with Timer(f"grouped permutation importance: {len(raw_groups)} raw features x 10 repeats") as t_raw:
    raw = grouped_importance(raw_groups)
print("\nFamily-level importance (validation AP drop when the whole family is shuffled):")
print(fam.round(5).to_string())
print("\nRaw-feature importance (each categorical shuffled as one block):")
print(raw.round(5).to_string())
print(f"\npeak RSS {peak_rss_mb():.0f} MB")

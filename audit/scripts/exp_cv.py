"""Rolling-origin (expanding window) CV inside the first 80% of time only.

Outer blocks: [40-50%), [50-60%), [60-70%), [70-80%) of the chronologically
sorted rows. For each block, the model trains on everything earlier; the last
15% of that training window is an inner early-stopping / C-selection slice.
The final 20% test period is never touched.
"""
import time

import numpy as np
import pandas as pd

from common import (
    CATEGORICAL_FEATURES, CORE_FEATURES, HISTORY_FEATURES, RESULTS, SEED, Timer, ap,
    load_features, peak_rss_mb, preprocess,
)

import lightgbm as lgb
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.utils import class_weight
from tensorflow.keras import layers, models

try:
    tf.config.experimental.enable_op_determinism()
except (AttributeError, RuntimeError):
    pass

X, y, _ = load_features()
n = len(X)
BLOCKS = [(0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80)]
MLP_SEEDS = [42, 1, 2]
FS = {
    "full": list(X.columns),
    "no_history": [c for c in X.columns if c not in HISTORY_FEATURES],
    "core": [c for c in X.columns if c in CORE_FEATURES],
}


def build(input_dim):
    return models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.3),
        layers.Dense(64), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])


def fit_mlp(tr, ytr, es, yes, seed, cw=None):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    m = build(tr.shape[1])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc", curve="PR")])
    m.fit(tr, ytr, validation_data=(es, yes), epochs=60, batch_size=128, class_weight=cw, verbose=0,
          callbacks=[
              tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5,
                                                   patience=3, min_lr=1e-5, verbose=0),
              tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=7,
                                               restore_best_weights=True, verbose=0)])
    return m


preds = {}
truth = []
fold_rows = []
timing = {}
t_start = time.perf_counter()
for k, (lo, hi) in enumerate(BLOCKS):
    s, e = int(n * lo), int(n * hi)
    inner = int(s * 0.85)
    Xw, yw = X.iloc[:s], y[:s]
    Xo, yo = X.iloc[s:e], y[s:e]
    truth.append(yo)
    for fs_name, cols in FS.items():
        tr_all, (tr_in, es_in, out), _ = preprocess(Xw, [Xw.iloc[:inner], Xw.iloc[inner:], Xo], cols)
        y_in, y_es = yw[:inner], yw[inner:]

        # logistic regression: choose C on the inner slice, refit on the full window
        t0 = time.perf_counter()
        best_c = max([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], key=lambda C: ap(
            y_es, LogisticRegression(C=C, max_iter=5000).fit(tr_in, y_in).predict_proba(es_in)[:, 1]))
        p = LogisticRegression(C=best_c, max_iter=5000).fit(tr_all, yw).predict_proba(out)[:, 1]
        preds.setdefault(f"LogReg {fs_name}", []).append(p)
        timing[f"LogReg {fs_name}"] = timing.get(f"LogReg {fs_name}", 0) + time.perf_counter() - t0

        # MLP (notebook architecture/training), 3 seeds; also report the seed ensemble
        if fs_name in ("full", "core"):
            cw_vals = class_weight.compute_class_weight("balanced", classes=np.array([0, 1]), y=y_in)
            variants = {"MLP": None}
            if fs_name == "core":
                variants["MLP class-weighted"] = {0: float(cw_vals[0]), 1: float(cw_vals[1])}
            for vname, cw in variants.items():
                key = f"{vname} {fs_name}"
                t0 = time.perf_counter()
                seed_preds = []
                for seed in MLP_SEEDS:
                    m = fit_mlp(tr_in, y_in, es_in, y_es, seed, cw)
                    pp = np.asarray(m(out, training=False)).reshape(-1)
                    seed_preds.append(pp)
                    preds.setdefault(f"{key} (single seed {seed})", []).append(pp)
                preds.setdefault(f"{key} (3-seed ensemble)", []).append(np.mean(seed_preds, axis=0))
                timing[key] = timing.get(key, 0) + time.perf_counter() - t0

    # LightGBM on core / full with native categoricals
    for fs_name in ("full", "core"):
        cols = FS[fs_name]
        cats = {c: sorted(Xw[c].fillna("Unknown").astype(str).unique())
                for c in cols if c in CATEGORICAL_FEATURES}

        def conv(part):
            part = part[cols].copy()
            for c in cats:
                part[c] = pd.Categorical(part[c].fillna("Unknown").astype(str), categories=cats[c])
            return part

        t0 = time.perf_counter()
        gbm = lgb.LGBMClassifier(objective="binary", learning_rate=0.02, n_estimators=3000,
                                 num_leaves=7, min_child_samples=200, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, reg_lambda=5.0, cat_smooth=50,
                                 min_data_per_group=200, random_state=SEED, n_jobs=4, verbose=-1)
        gbm.fit(conv(Xw.iloc[:inner]), yw[:inner], eval_set=[(conv(Xw.iloc[inner:]), yw[inner:])],
                eval_metric="average_precision", callbacks=[lgb.early_stopping(200, verbose=False)])
        preds.setdefault(f"LightGBM {fs_name}", []).append(gbm.predict_proba(conv(Xo))[:, 1])
        timing[f"LightGBM {fs_name}"] = timing.get(f"LightGBM {fs_name}", 0) + time.perf_counter() - t0
    print(f"fold {k + 1}/4 done ({time.perf_counter() - t_start:.0f}s elapsed), "
          f"block rows={e - s}, chargebacks={int(yo.sum())}", flush=True)

y_all = np.concatenate(truth)
rows = []
for key, plist in preds.items():
    fold_aps = [ap(t, p) for t, p in zip(truth, plist)]
    rows.append({"model": key, **{f"fold{i + 1}": v for i, v in enumerate(fold_aps)},
                 "mean fold AP": np.mean(fold_aps), "pooled AP": ap(y_all, np.concatenate(plist)),
                 "lift vs no-skill": np.mean(fold_aps) / np.mean([t.mean() for t in truth])})
res = pd.DataFrame(rows).sort_values("mean fold AP", ascending=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))
print("no-skill AP per fold:", [round(float(t.mean()), 4) for t in truth])
print("\ncumulative fit time over 4 folds (s):", {k: round(v, 1) for k, v in timing.items()})
print(f"TOTAL CV wall: {time.perf_counter() - t_start:.1f}s | peak RSS {peak_rss_mb():.0f} MB")
res.to_csv(RESULTS / "cv_results.csv", index=False)

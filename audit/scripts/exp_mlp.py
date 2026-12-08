"""Multi-seed MLP experiments on the notebook's exact split and preprocessing.

Test metrics are recorded for the audit only; the notebook itself should keep
selecting on validation / time-series CV.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from common import (
    CATEGORICAL_FEATURES, CORE_FEATURES, HISTORY_FEATURES, RESULTS, SEED, Timer, ap, auc,
    load_features, peak_rss_mb, preprocess, split_points,
)

import tensorflow as tf
from imblearn.over_sampling import SMOTENC
from sklearn.utils import class_weight
from tensorflow.keras import layers, models

try:
    tf.config.experimental.enable_op_determinism()
except (AttributeError, RuntimeError):
    pass

SEEDS = [42, 1, 2, 3, 4]
OUT = str(RESULTS / "mlp_runs")

X, y, event_time = load_features()
a, b = split_points(len(X))
X_tr, X_va, X_te = X.iloc[:a], X.iloc[a:b], X.iloc[b:]
y_tr, y_va, y_te = y[:a], y[a:b], y[b:]

FEATURE_SETS = {
    "full": list(X.columns),
    "no_history": [c for c in X.columns if c not in HISTORY_FEATURES],
    "core": [c for c in X.columns if c in CORE_FEATURES],
}
MATRICES = {}
for name, cols in FEATURE_SETS.items():
    tr, (va, te), names = preprocess(X_tr, [X_va, X_te], cols)
    MATRICES[name] = (tr, va, te, names)
    print(f"feature set {name}: {tr.shape[1]} encoded columns")

w = class_weight.compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
CLASS_WEIGHTS = {0: float(w[0]), 1: float(w[1])}

# ---- SMOTENC exactly as notebook cell 19 (full feature set) -----------------
def impute_like_notebook(part, medians, num_cols):
    part = part.copy()
    part[num_cols] = part[num_cols].fillna(medians)
    for c in CATEGORICAL_FEATURES:
        part[c] = part[c].fillna("Unknown").astype(str)
    return part

num_cols = [c for c in X.columns if c not in CATEGORICAL_FEATURES]
medians = X_tr[num_cols].median(numeric_only=True)
X_tr_imp = impute_like_notebook(X_tr, medians, num_cols)
smote_input = X_tr_imp.copy()
levels = {}
for c in CATEGORICAL_FEATURES:
    lv = sorted(smote_input[c].astype(str).unique())
    levels[c] = lv
    smote_input[c] = smote_input[c].astype(str).map({v: i for i, v in enumerate(lv)}).astype(int)
cat_idx = [smote_input.columns.get_loc(c) for c in CATEGORICAL_FEATURES]
with Timer("SMOTENC fit_resample"):
    Xs_raw, ys = SMOTENC(categorical_features=cat_idx, sampling_strategy=0.5,
                         random_state=SEED).fit_resample(smote_input, y_tr)
Xs_raw = pd.DataFrame(Xs_raw, columns=X_tr.columns)
for c, lv in levels.items():
    Xs_raw[c] = Xs_raw[c].round().clip(0, len(lv) - 1).astype(int).map(dict(enumerate(lv)))
Xs_raw.to_pickle(RESULTS / "smote_rows.pkl")  # for the validity audit
full_names = MATRICES["full"][3]
enc = pd.get_dummies(Xs_raw, columns=CATEGORICAL_FEATURES, dtype=np.float32).reindex(
    columns=full_names, fill_value=0.0)
# re-fit the same train scaler the notebook uses
from sklearn.preprocessing import StandardScaler
scaler_full = StandardScaler().fit(
    pd.get_dummies(X_tr_imp, columns=CATEGORICAL_FEATURES, dtype=np.float32))
X_smote = scaler_full.transform(enc).astype(np.float32)


class SklearnAP(tf.keras.callbacks.Callback):
    """Exact average precision on validation, written into logs as val_ap."""

    def __init__(self, x, y_true):
        super().__init__()
        self.x, self.y_true = x, y_true

    def on_epoch_end(self, epoch, logs=None):
        p = np.asarray(self.model(self.x, training=False)).reshape(-1)
        logs["val_ap"] = ap(self.y_true, p)


def build(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.3),
        layers.Dense(64), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


CONFIGS = {
    # notebook strategies (seed 42 must reproduce the notebook)
    "nb_baseline": dict(features="full"),
    "nb_class_weights": dict(features="full", class_weight=True),
    "nb_smotenc": dict(features="full", smote=True),
    "nb_focal": dict(features="full", focal=True),
    # audit variants of the selected baseline
    "baseline_exactAP_es": dict(features="full", monitor="val_ap"),
    "baseline_valloss_es": dict(features="full", monitor="val_loss"),
    "no_history": dict(features="no_history"),
    "core": dict(features="core"),
    "core_exactAP_es": dict(features="core", monitor="val_ap"),
}
only = sys.argv[1:]  # optional subset of configs
records = []
store = {}
t_all = time.perf_counter()
for cname, cfg in CONFIGS.items():
    if only and cname not in only:
        continue
    tr, va, te, names = MATRICES[cfg["features"]]
    x_fit, y_fit = (X_smote, ys) if cfg.get("smote") else (tr, y_tr)
    monitor = cfg.get("monitor", "val_auc")
    mode = "min" if monitor == "val_loss" else "max"
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model = build(tr.shape[1])
        loss = (tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0, alpha=0.75, apply_class_balancing=True)
                if cfg.get("focal") else "binary_crossentropy")
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss,
                      metrics=[tf.keras.metrics.AUC(name="auc", curve="PR")])
        callbacks = []
        if monitor == "val_ap":
            callbacks.append(SklearnAP(va, y_va))
        callbacks += [
            tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode=mode, factor=0.5, patience=3,
                                                 min_lr=1e-5, verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=7,
                                             restore_best_weights=True, verbose=0),
        ]
        t0 = time.perf_counter()
        hist = model.fit(x_fit, y_fit, validation_data=(va, y_va), epochs=60, batch_size=128,
                         class_weight=CLASS_WEIGHTS if cfg.get("class_weight") else None,
                         callbacks=callbacks, verbose=0)
        fit_s = time.perf_counter() - t0
        p_va = model.predict(va, verbose=0).reshape(-1)
        p_te = model.predict(te, verbose=0).reshape(-1)
        h = pd.DataFrame(hist.history)
        best_epoch = int(h[monitor].idxmax() if mode == "max" else h[monitor].idxmin())
        rec = dict(
            config=cname, seed=seed, val_ap=ap(y_va, p_va), val_auc=auc(y_va, p_va),
            test_ap=ap(y_te, p_te), test_auc=auc(y_te, p_te), epochs=len(h), best_epoch=best_epoch + 1,
            keras_val_prauc_at_best=float(h["val_auc"].iloc[best_epoch]),
            val_score_buckets=int(len(np.unique(np.clip(np.floor(p_va * 199), 0, 199)))),
            val_score_p01=float(np.quantile(p_va, 0.01)), val_score_p99=float(np.quantile(p_va, 0.99)),
            fit_s=fit_s,
        )
        records.append(rec)
        store[f"{cname}|{seed}|val"] = p_va
        store[f"{cname}|{seed}|test"] = p_te
        print(f"{cname:22s} seed={seed:<3d} valAP={rec['val_ap']:.4f} testAP={rec['test_ap']:.4f} "
              f"kerasValPR={rec['keras_val_prauc_at_best']:.4f} ep={rec['epochs']:>2d} "
              f"best={rec['best_epoch']:>2d} buckets={rec['val_score_buckets']:>3d} fit={fit_s:.1f}s",
              flush=True)

total = time.perf_counter() - t_all
suffix = "_".join(only) if only else "all"
pd.DataFrame(records).to_csv(f"{OUT}_{suffix}.csv", index=False)
np.savez_compressed(f"{OUT}_{suffix}.npz", **store)
np.savez_compressed(RESULTS / "labels.npz", y_va=y_va, y_te=y_te, y_tr=y_tr)
print(f"TOTAL training loop: {total:.1f}s | peak RSS {peak_rss_mb():.0f} MB")

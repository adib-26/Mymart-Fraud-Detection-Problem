"""Follow-up tests, fixed before looking at results:

A. Is the SMOTENC collapse caused by the implementation? (correct-dtype SMOTENC)
B. Can a more regularised MLP close the gap to logistic regression?
   - nb_arch_raw_onehot : notebook architecture, scale numeric columns only
   - small_l2           : 32-16 ReLU, L2 1e-3, batch 512, exact-AP early stopping
   - wide_deep          : small_l2 deep branch + linear (wide) logit, same training
Evaluated on the notebook split (5 seeds) and the rolling-origin CV (3 seeds).
"""
import sys
import time

import numpy as np
import pandas as pd

from common import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, RESULTS, SEED, Timer, ap, load_features, peak_rss_mb,
    split_points,
)

import tensorflow as tf
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, regularizers

try:
    tf.config.experimental.enable_op_determinism()
except (AttributeError, RuntimeError):
    pass

X, y, _ = load_features()
n = len(X)
COLS = list(X.columns)
NUM = [c for c in COLS if c in NUMERIC_FEATURES]


def encode(train, others, scale_onehot=True):
    """Same as notebook preprocessing; optionally leave one-hot columns as 0/1."""
    med = train[NUM].median(numeric_only=True)

    def imp(p):
        p = p[COLS].copy()
        p[NUM] = p[NUM].fillna(med)
        for c in CATEGORICAL_FEATURES:
            p[c] = p[c].fillna("Unknown").astype(str)
        return p

    tr = pd.get_dummies(imp(train), columns=CATEGORICAL_FEATURES, dtype=np.float32)
    names = list(tr.columns)
    oth = [pd.get_dummies(imp(o), columns=CATEGORICAL_FEATURES, dtype=np.float32)
           .reindex(columns=names, fill_value=0.0) for o in others]
    cols = names if scale_onehot else NUM
    sc = StandardScaler().fit(tr[cols])
    out = []
    for m in [tr] + oth:
        m = m.copy()
        m[cols] = sc.transform(m[cols])
        out.append(m.to_numpy(np.float32))
    return out[0], out[1:], names, med, sc


class ExactAP(tf.keras.callbacks.Callback):
    def __init__(self, x, yy):
        super().__init__()
        self.x, self.yy = x, yy

    def on_epoch_end(self, epoch, logs=None):
        logs["val_ap"] = ap(self.yy, np.asarray(self.model(self.x, training=False)).reshape(-1))


def nb_arch(d):
    return models.Sequential([
        layers.Input(shape=(d,)),
        layers.Dense(128), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.3),
        layers.Dense(64), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])


def small_l2(d):
    r = regularizers.l2(1e-3)
    return models.Sequential([
        layers.Input(shape=(d,)),
        layers.Dense(32, activation="relu", kernel_regularizer=r), layers.Dropout(0.3),
        layers.Dense(16, activation="relu", kernel_regularizer=r), layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid", kernel_regularizer=r),
    ])


def wide_deep(d):
    r = regularizers.l2(1e-3)
    inp = layers.Input(shape=(d,))
    wide = layers.Dense(1, kernel_regularizer=r)(inp)
    h = layers.Dense(32, activation="relu", kernel_regularizer=r)(inp)
    h = layers.Dropout(0.3)(h)
    h = layers.Dense(16, activation="relu", kernel_regularizer=r)(h)
    h = layers.Dropout(0.2)(h)
    deep = layers.Dense(1, kernel_regularizer=r)(h)
    out = layers.Activation("sigmoid")(layers.Add()([wide, deep]))
    return models.Model(inp, out)


VARIANTS = {
    "nb_arch_raw_onehot": dict(builder=nb_arch, scale_onehot=False, batch=128, monitor="val_auc",
                               patience=7, epochs=60),
    "small_l2": dict(builder=small_l2, scale_onehot=False, batch=512, monitor="val_ap",
                     patience=10, epochs=100),
    "wide_deep": dict(builder=wide_deep, scale_onehot=False, batch=512, monitor="val_ap",
                      patience=10, epochs=100),
}


def fit(cfg, tr, ytr, va, yva, seed, x_fit=None, y_fit=None):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    m = cfg["builder"](tr.shape[1])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc", curve="PR")])
    cbs = [ExactAP(va, yva)] if cfg["monitor"] == "val_ap" else []
    cbs += [tf.keras.callbacks.ReduceLROnPlateau(monitor=cfg["monitor"], mode="max", factor=0.5,
                                                 patience=3, min_lr=1e-5),
            tf.keras.callbacks.EarlyStopping(monitor=cfg["monitor"], mode="max", patience=cfg["patience"],
                                             restore_best_weights=True)]
    h = m.fit(tr if x_fit is None else x_fit, ytr if y_fit is None else y_fit,
              validation_data=(va, yva), epochs=cfg["epochs"], batch_size=cfg["batch"],
              verbose=0, callbacks=cbs)
    return m, len(h.history["loss"])


def predict(m, x):
    return np.asarray(m(x, training=False)).reshape(-1)


part = sys.argv[1] if len(sys.argv) > 1 else "all"
SEEDS5 = [42, 1, 2, 3, 4]
a, b = split_points(n)
X_tr, X_va, X_te = X.iloc[:a], X.iloc[a:b], X.iloc[b:]
y_tr, y_va, y_te = y[:a], y[a:b], y[b:]

# ------------------------------------------------------------------ A. SMOTENC done correctly
if part in ("all", "smote"):
    print("=== A. SMOTENC with correct dtypes + derived features recomputed after resampling")
    tr_s, (va_s, te_s), names, med, sc = encode(X_tr, [X_va, X_te], scale_onehot=True)
    base_cols = ["order_value_myr", "num_items", "account_age_days", "txn_hour_sin", "txn_hour_cos",
                 "txn_dayofweek_sin", "txn_dayofweek_cos", "customer_prior_txn_count",
                 "customer_days_since_prev_txn", "customer_prior_avg_order_value",
                 "customer_prior_max_order_value", "order_value_vs_prior_avg"]
    cat_cols = ["state", "product_category", "payment_method", "device_type", "is_new_customer",
                "account_age_missing"]
    raw = X_tr.copy()
    raw[NUM] = raw[NUM].fillna(med)
    for c in CATEGORICAL_FEATURES:
        raw[c] = raw[c].fillna("Unknown").astype(str)
    inp = raw[base_cols + cat_cols].copy()
    inp[base_cols] = inp[base_cols].astype(float)          # float in -> no integer truncation out
    for c in cat_cols:
        inp[c] = inp[c].astype(str)                        # binary flags are categories, not numbers
    with Timer("correct SMOTENC"):
        sm = SMOTENC(categorical_features=[inp.columns.get_loc(c) for c in cat_cols],
                     sampling_strategy=0.5, random_state=SEED)
        Xr, yr = sm.fit_resample(inp, y_tr)
    Xr = pd.DataFrame(Xr, columns=inp.columns)
    Xr["is_new_customer"] = Xr["is_new_customer"].astype(int)
    Xr["account_age_missing"] = Xr["account_age_missing"].astype(int)
    Xr["num_items"] = Xr["num_items"].astype(float).round().clip(lower=1)
    Xr["customer_prior_txn_count"] = Xr["customer_prior_txn_count"].astype(float).round().clip(lower=0)
    for s_col, c_col in [("txn_hour_sin", "txn_hour_cos"), ("txn_dayofweek_sin", "txn_dayofweek_cos")]:
        r = np.hypot(Xr[s_col].astype(float), Xr[c_col].astype(float)).replace(0, 1)
        Xr[s_col], Xr[c_col] = Xr[s_col].astype(float) / r, Xr[c_col].astype(float) / r
    dow = np.round(np.mod(np.arctan2(Xr["txn_dayofweek_sin"], Xr["txn_dayofweek_cos"]), 2 * np.pi)
                   / (2 * np.pi) * 7) % 7
    Xr["txn_dayofweek_sin"], Xr["txn_dayofweek_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    Xr["is_weekend"] = (dow >= 5).astype(int)
    Xr["order_value_per_item"] = Xr["order_value_myr"] / Xr["num_items"]
    Xr["log_order_value"] = np.log1p(Xr["order_value_myr"].astype(float))
    Xr["customer_history_missing"] = (Xr["customer_prior_txn_count"] == 0).astype(int)
    Xr["payment_customer_segment"] = Xr["payment_method"] + "__" + np.where(
        Xr["is_new_customer"].eq(1), "new", "existing")
    syn = Xr.iloc[len(X_tr):]
    print(f"  synthetic chargebacks with is_new_customer=1: {syn['is_new_customer'].mean():.3f} "
          f"(real chargebacks: {X_tr['is_new_customer'][y_tr == 1].mean():.3f})")
    enc = pd.get_dummies(Xr[COLS], columns=CATEGORICAL_FEATURES, dtype=np.float32).reindex(
        columns=names, fill_value=0.0)
    x_sm = sc.transform(enc).astype(np.float32)
    cfg = dict(builder=nb_arch, monitor="val_auc", patience=7, epochs=60, batch=128)
    rows = []
    for seed in SEEDS5:
        m, ep = fit(cfg, tr_s, y_tr, va_s, y_va, seed, x_fit=x_sm, y_fit=yr)
        rows.append(dict(seed=seed, val_ap=ap(y_va, predict(m, va_s)), test_ap=ap(y_te, predict(m, te_s)),
                         epochs=ep))
        print(f"  correct SMOTENC seed={seed:<3d} valAP={rows[-1]['val_ap']:.4f} "
              f"testAP={rows[-1]['test_ap']:.4f} epochs={ep}", flush=True)
    r = pd.DataFrame(rows)
    print(f"  correct SMOTENC: val {r.val_ap.mean():.4f} ± {r.val_ap.std():.4f} | "
          f"test {r.test_ap.mean():.4f} ± {r.test_ap.std():.4f}  "
          f"(notebook SMOTENC: val 0.0319, test 0.0327; baseline: val 0.0447, test 0.0450)")

# ------------------------------------------------------------------ B1. notebook split, 5 seeds
if part in ("all", "split"):
    print("\n=== B1. Regularised MLP variants on the notebook split (5 seeds)")
    tr_r, (va_r, te_r), *_ = encode(X_tr, [X_va, X_te], scale_onehot=False)
    for vname, cfg in VARIANTS.items():
        recs, pv_all, pt_all = [], [], []
        t0 = time.perf_counter()
        for seed in SEEDS5:
            m, ep = fit(cfg, tr_r, y_tr, va_r, y_va, seed)
            pv, pt = predict(m, va_r), predict(m, te_r)
            pv_all.append(pv)
            pt_all.append(pt)
            recs.append(dict(val_ap=ap(y_va, pv), test_ap=ap(y_te, pt), epochs=ep))
        r = pd.DataFrame(recs)
        print(f"  {vname:20s} val {r.val_ap.mean():.4f} ± {r.val_ap.std():.4f} | test {r.test_ap.mean():.4f} "
              f"± {r.test_ap.std():.4f} | 5-seed ensemble val {ap(y_va, np.mean(pv_all, 0)):.4f} test "
              f"{ap(y_te, np.mean(pt_all, 0)):.4f} | mean epochs {r.epochs.mean():.1f} | "
              f"{(time.perf_counter() - t0) / 5:.1f}s per fit", flush=True)
        np.savez_compressed(RESULTS / f"variant_{vname}.npz", val=np.array(pv_all), test=np.array(pt_all))

# ------------------------------------------------------------------ B2. rolling-origin CV, 3 seeds
if part in ("all", "cv"):
    print("\n=== B2. Same variants, rolling-origin CV inside the first 80% (3 seeds, ensemble)")
    BLOCKS = [(0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80)]
    res = {k: [] for k in VARIANTS}
    single = {k: [] for k in VARIANTS}
    truth = []
    t0 = time.perf_counter()
    for lo, hi in BLOCKS:
        s, e = int(n * lo), int(n * hi)
        inner = int(s * 0.85)
        Xw, yw = X.iloc[:s], y[:s]
        _, (tr_in, es_in, out), *_ = encode(Xw, [Xw.iloc[:inner], Xw.iloc[inner:], X.iloc[s:e]],
                                            scale_onehot=False)
        truth.append(y[s:e])
        for vname, cfg in VARIANTS.items():
            preds = []
            for seed in [42, 1, 2]:
                m, _ = fit(cfg, tr_in, yw[:inner], es_in, yw[inner:], seed)
                preds.append(predict(m, out))
                single[vname].append(ap(y[s:e], preds[-1]))
            res[vname].append(ap(y[s:e], np.mean(preds, 0)))
    for vname in VARIANTS:
        print(f"  {vname:20s} folds {np.round(res[vname], 4)} mean (3-seed ensemble) {np.mean(res[vname]):.4f}"
              f" | mean single seed {np.mean(single[vname]):.4f}")
    print(f"  CV wall {time.perf_counter() - t0:.0f}s")
    print("  reference from exp_cv: LogReg full 0.0560 | LightGBM full 0.0514 | MLP full (notebook) "
          "3-seed ensemble 0.0455, single seeds 0.0430-0.0452")
print(f"\npeak RSS {peak_rss_mb():.0f} MB")

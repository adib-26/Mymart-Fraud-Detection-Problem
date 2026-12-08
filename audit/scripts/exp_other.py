"""Benchmarks, data/feature diagnostics, calibration and policy (Section B table) audit."""
import time

import numpy as np
import pandas as pd

from common import (
    CATEGORICAL_FEATURES, CORE_FEATURES, HISTORY_FEATURES, RESULTS, SEED, Timer, ap, auc,
    load_features, peak_rss_mb, preprocess, split_points,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_curve

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
RM = 85

X, y, event_time = load_features()
a, b = split_points(len(X))
X_tr, X_va, X_te = X.iloc[:a], X.iloc[a:b], X.iloc[b:]
y_tr, y_va, y_te = y[:a], y[a:b], y[b:]

# ---------------------------------------------------------------- 1. drift
print("\n=== 1. History-feature drift across chronological splits")
rows = []
for name, part, yy in [("train", X_tr, y_tr), ("validation", X_va, y_va), ("test", X_te, y_te)]:
    rows.append({
        "split": name,
        "mean prior txn count": part["customer_prior_txn_count"].mean(),
        "share with no history": part["customer_history_missing"].mean(),
        "median days since prev": part["customer_days_since_prev_txn"].median(),
        "CB rate | no history": yy[part["customer_history_missing"].to_numpy() == 1].mean(),
        "CB rate | has history": yy[part["customer_history_missing"].to_numpy() == 0].mean(),
    })
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. SMOTENC validity
print("\n=== 2. Validity of SMOTENC synthetic rows (notebook settings)")
S = pd.read_pickle(RESULTS / "smote_rows.pkl")
syn = S.iloc[len(X_tr):].copy()
for c in ["is_new_customer", "account_age_missing", "is_weekend", "customer_history_missing", "num_items"]:
    v = syn[c].astype(float)
    print(f"  {c:28s} non-integer values: {np.mean(np.abs(v - v.round()) > 1e-6):6.1%}")
new_flag = syn["is_new_customer"].astype(float).round().eq(1)
expected_seg = syn["payment_method"].astype(str) + "__" + np.where(new_flag, "new", "existing")
print(f"  payment_customer_segment inconsistent with payment_method/is_new: "
      f"{np.mean(expected_seg != syn['payment_customer_segment']):.1%}")
r_hour = np.hypot(syn["txn_hour_sin"].astype(float), syn["txn_hour_cos"].astype(float))
print(f"  hour (sin,cos) radius off unit circle by >5%: {np.mean(np.abs(r_hour - 1) > 0.05):.1%}")
lov = np.log1p(syn["order_value_myr"].astype(float))
print(f"  log_order_value != log1p(order_value) (>1%): "
      f"{np.mean(np.abs(lov - syn['log_order_value'].astype(float)) > 0.01 * lov):.1%}")
hist_flag = (syn["customer_prior_txn_count"].astype(float) == 0).astype(int)
print(f"  history flag inconsistent with prior count: "
      f"{np.mean(hist_flag != syn['customer_history_missing'].astype(float).round()):.1%}")

# ---------------------------------------------------------------- 3. benchmarks
print("\n=== 3. Simple benchmarks on the notebook split (validation-selected)")
bench = []
store = {}

# 3a. lookup table: smoothed train chargeback rate per payment x new-customer segment
with Timer("lookup table") as t:
    base = y_tr.mean()
    seg_tr = X_tr["payment_customer_segment"].to_numpy()
    tab = pd.DataFrame({"seg": seg_tr, "y": y_tr}).groupby("seg")["y"].agg(["sum", "size"])
    m = 50
    rate = (tab["sum"] + m * base) / (tab["size"] + m)
    lv = X_va["payment_customer_segment"].map(rate).fillna(base).to_numpy()
    lt = X_te["payment_customer_segment"].map(rate).fillna(base).to_numpy()
bench.append(dict(model="Lookup: train CB rate per payment x new (10 cells)", features=2,
                  val_ap=ap(y_va, lv), test_ap=ap(y_te, lt), val_auc=auc(y_va, lv),
                  test_auc=auc(y_te, lt), fit_s=t.seconds))
store["lookup"] = (lv, lt)

# 3b. logistic regression, C chosen on validation AP
for fs_name, cols in [("full", list(X.columns)),
                      ("no_history", [c for c in X.columns if c not in HISTORY_FEATURES]),
                      ("core", [c for c in X.columns if c in CORE_FEATURES])]:
    tr, (va, te), names = preprocess(X_tr, [X_va, X_te], cols)
    with Timer(f"logreg {fs_name} (7 C values)") as t:
        best = None
        for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
            lr = LogisticRegression(C=C, max_iter=5000).fit(tr, y_tr)
            pv = lr.predict_proba(va)[:, 1]
            if best is None or ap(y_va, pv) > best[0]:
                best = (ap(y_va, pv), C, lr)
        _, C, lr = best
        pv, pt = lr.predict_proba(va)[:, 1], lr.predict_proba(te)[:, 1]
    bench.append(dict(model=f"Logistic regression ({fs_name}, C={C})", features=tr.shape[1],
                      val_ap=ap(y_va, pv), test_ap=ap(y_te, pt), val_auc=auc(y_va, pv),
                      test_auc=auc(y_te, pt), fit_s=t.seconds))
    store[f"logreg_{fs_name}"] = (pv, pt)

# 3c. LightGBM with native categoricals, early stopping on validation AP
import lightgbm as lgb


def to_lgb(part, cols, cats):
    part = part[cols].copy()
    for c in cats:
        part[c] = pd.Categorical(part[c].fillna("Unknown").astype(str), categories=cats[c])
    return part


for fs_name, cols in [("full", list(X.columns)), ("core", [c for c in X.columns if c in CORE_FEATURES])]:
    cats = {c: sorted(X_tr[c].fillna("Unknown").astype(str).unique())
            for c in cols if c in CATEGORICAL_FEATURES}
    ltr, lva, lte = (to_lgb(p, cols, cats) for p in (X_tr, X_va, X_te))
    with Timer(f"lightgbm {fs_name}") as t:
        gbm = lgb.LGBMClassifier(
            objective="binary", learning_rate=0.02, n_estimators=3000, num_leaves=7,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, cat_smooth=50, min_data_per_group=200, random_state=SEED,
            n_jobs=4, verbose=-1,
        )
        gbm.fit(ltr, y_tr, eval_set=[(lva, y_va)], eval_metric="average_precision",
                callbacks=[lgb.early_stopping(200, verbose=False)])
        pv, pt = gbm.predict_proba(lva)[:, 1], gbm.predict_proba(lte)[:, 1]
    bench.append(dict(model=f"LightGBM ({fs_name}, {gbm.best_iteration_} trees)", features=len(cols),
                      val_ap=ap(y_va, pv), test_ap=ap(y_te, pt), val_auc=auc(y_va, pv),
                      test_auc=auc(y_te, pt), fit_s=t.seconds))
    store[f"lgbm_{fs_name}"] = (pv, pt)

print(pd.DataFrame(bench).round(4).to_string(index=False))
print(f"no-skill AP: validation {y_va.mean():.4f} | test {y_te.mean():.4f}")
np.savez_compressed(RESULTS / "bench_preds.npz",
                    **{f"{k}|val": v[0] for k, v in store.items()},
                    **{f"{k}|test": v[1] for k, v in store.items()})

# ---------------------------------------------------------------- 4. calibration
print("\n=== 4. Calibration of the notebook's final model (baseline MLP, seed 42)")
runs = np.load(RESULTS / "mlp_runs_all.npz")
p_val, p_test = runs["nb_baseline|42|val"], runs["nb_baseline|42|test"]
eps = 1e-6
logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_val).reshape(-1, 1), y_va)
p_platt = platt.predict_proba(logit(p_test).reshape(-1, 1))[:, 1]
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_val, y_va)
p_iso = iso.predict(p_test)
ref_trainval = np.full_like(p_test, np.r_[y_tr, y_va].mean(), dtype=float)
cal_rows = []
for name, p in [("raw MLP score", p_test), ("Platt (fit on validation)", p_platt),
                ("isotonic (fit on validation)", p_iso),
                ("constant = train+val base rate", ref_trainval)]:
    brier = brier_score_loss(y_te, p)
    cal_rows.append(dict(scores=name, brier=brier,
                         brier_skill_vs_constant=1 - brier / brier_score_loss(y_te, ref_trainval),
                         mean_score=p.mean(), test_rate=y_te.mean(),
                         test_ap=ap(y_te, p) if p.std() > 0 else np.nan))
print(pd.DataFrame(cal_rows).round(5).to_string(index=False))
print(f"raw score range on test: p01={np.quantile(p_test, .01):.4f}  p50={np.median(p_test):.4f}  "
      f"p99={np.quantile(p_test, .99):.4f}")

# ---------------------------------------------------------------- 5. policy table (Section B output)
print("\n=== 5. Section B output policy table, extended")


def thresholds_from_validation(pv, yv, target_recall=0.90):
    prec, rec, thr = precision_recall_curve(yv, pv)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    t_bal = float(thr[int(np.nanargmax(f1[:-1]))])
    elig = np.flatnonzero(rec[:-1] >= target_recall)
    t_hr = float(thr[int(elig[-1])])
    return t_bal, t_hr


def top_k(scores, frac):
    n = max(1, int(np.ceil(len(scores) * frac)))
    idx = np.argsort(-scores, kind="mergesort")
    pred = np.zeros(len(scores), dtype=int)
    pred[idx[:n]] = 1
    return pred


def policy_table(pv, pt, label):
    t_bal, t_hr = thresholds_from_validation(pv, y_va)
    t_cap_val = float(np.quantile(pv, 0.90))  # deployable: cutoff fixed from validation scores
    policies = {
        "Naive (always legitimate)": np.zeros_like(y_te),
        "Balanced (validation max-F1)": (pt >= t_bal).astype(int),
        "Capacity top 10% (ranked on test, as notebook)": top_k(pt, 0.10),
        "Capacity 10% (cutoff fixed on validation)": (pt >= t_cap_val).astype(int),
        "High recall (validation 90%)": (pt >= t_hr).astype(int),
    }
    n_cb = int(y_te.sum())
    rows = []
    for name, pred in policies.items():
        flagged = int(pred.sum())
        tp = int((pred & y_te).sum())
        random_tp = flagged * y_te.mean()
        rows.append({
            "policy": name,
            "flag rate": flagged / len(pred),
            "flagged": flagged,
            "TP": tp,
            "FP": flagged - tp,
            "recall": tp / n_cb,
            "precision": tp / flagged if flagged else 0.0,
            "random-review TP at same flag rate": random_tp,
            "extra TP vs random": tp - random_tp,
            "gross RM (notebook column)": tp * RM,
            "RM vs random review": (tp - random_tp) * RM,
            "break-even RM per review": tp * RM / flagged if flagged else np.nan,
            "net RM @ RM2/review": tp * RM - 2 * flagged,
            "net RM @ RM5/review": tp * RM - 5 * flagged,
        })
    out = pd.DataFrame(rows).set_index("policy")
    print(f"\n--- {label}")
    print(out.round(3).to_string())
    print(f"random review breaks even at RM {y_te.mean() * RM:.2f} per review "
          f"(= test chargeback rate x RM {RM})")
    return out


policy_table(p_val, p_test, "Notebook final model (baseline MLP, seed 42)")
for key in ["logreg_core", "lookup"]:
    policy_table(store[key][0], store[key][1], f"Benchmark: {key}")

# ---------------------------------------------------------------- 6. paired bootstrap
print("\n=== 6. Paired bootstrap of test AP difference vs notebook model (2,000 resamples)")
rng = np.random.default_rng(SEED)
idx_all = [rng.integers(0, len(y_te), len(y_te)) for _ in range(2000)]
for key in ["logreg_core", "lookup", "lgbm_core", "logreg_full"]:
    pt = store[key][1]
    diffs = []
    for idx in idx_all:
        yy = y_te[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(ap(yy, pt[idx]) - ap(yy, p_test[idx]))
    diffs = np.array(diffs)
    print(f"  {key:12s} - notebook MLP: mean {diffs.mean():+.4f}  95% CI "
          f"[{np.quantile(diffs, .025):+.4f}, {np.quantile(diffs, .975):+.4f}]  "
          f"P(diff>0)={np.mean(diffs > 0):.2f}")
print(f"\npeak RSS {peak_rss_mb():.0f} MB")

# MyMart Fraud Detection

An end-to-end, production-minded fraud-triage project for a fictional Malaysian e-commerce retailer. The core deliverable is [`Section A.ipynb`](Section%20A.ipynb), which develops a Multi-Layer Perceptron (MLP) for ranking likely chargebacks into a human-review queue.

The project addresses the classic failure mode of imbalanced fraud detection: a model can report roughly 97% accuracy by predicting every transaction as legitimate while preventing **RM 0** in chargeback losses.

## What Is Improved

- **Future-facing evaluation:** transactions are split chronologically into 60% training, 20% validation, and the latest 20% out-of-time test period.
- **Causal customer features:** history features use only earlier transactions, never future events or labels.
- **Leakage-safe preprocessing:** numeric medians, category vocabulary, and scaling statistics are fit on the training period only.
- **Honest model selection:** imbalance treatments are compared by mean validation PR-AUC across five seeds; architecture and history features are compared by rolling-origin cross-validation inside the first 80% of time. The test period is scored once, after that choice.
- **Simple benchmarks:** a lookup table, logistic regression, and LightGBM are reported beside the MLP.
- **Operational policy analysis:** policies include a random-review baseline, an explicit review cost (`REVIEW_COST_RM`), a validation-fixed cutoff, and a within-day queue. Gross “loss prevented” is not the decision figure.
- **Decision-ready reporting:** the shipped score is a five-seed ensemble. Test PR-AUC has a bootstrap interval, and probabilities are Platt-scaled on validation before any cost rule uses them.

## Repository Structure

```text
Mymart-Fraud-Detection-Problem-main/
├── Section A.ipynb                 # Main modelling notebook
├── mymart_transactions_v1.csv      # Source transaction data (not modified)
├── README.md                       # Project guide
├── Section_B_Diagnosis.pdf         # Pipeline audit report
├── Section_B_output.png            # Policy table written by Section A.ipynb
├── Section_C_BusinessBrief.pdf     # Non-technical business brief
└── Section_D_AILog.pdf             # AI interaction log
```

## Dataset

`mymart_transactions_v1.csv` contains 42,000 transactions from January 2023 to June 2024. The binary target is `chargeback`, where `1` means a confirmed chargeback.

| Field | Role |
|---|---|
| `transaction_id`, `customer_id` | Unique identifiers; excluded from the model |
| `txn_date` | Event time; used for chronological splitting and causal time features |
| `state`, `product_category`, `payment_method`, `device_type` | Categorical transaction context |
| `order_value_myr`, `num_items`, `account_age_days` | Numeric transaction / customer signals |
| `is_new_customer` | Customer-status flag as supplied. It is not “first purchase in this file” |
| `chargeback` | Target label (`0` legitimate, `1` chargeback) |

The source data is intentionally left unchanged. The notebook validates its schema and fails early for duplicate IDs, invalid labels, invalid timestamps, or invalid monetary / item values.

## Notebook Workflow

1. **EDA and data contract** — class imbalance, missingness, categorical risk, interaction effects, and time stability.
2. **Causal feature engineering** — cyclic time features, order-value features, payment × customer interaction, and prior customer behaviour derived only from earlier events.
3. **Time-aware preparation** — chronological split and train-only imputation, encoding, and scaling. SMOTENC is not a candidate: on this table it truncates integer flags and leaves derived columns inconsistent.
4. **MLP comparison** — baseline, class weights, and focal loss, plus a smaller L2 network and a wide-and-deep network. Each fit is repeated across seeds. Logistic regression and LightGBM are the benchmarks. Rolling-origin cross-validation chooses the MLP recipe.
5. **Final out-of-time evaluation** — one score of the five-seed ensemble, with a bootstrap PR-AUC interval, Platt calibration, and the review-policy table.
6. **Model insight and business value** — grouped permutation importance, Brier skill against a constant, and review-budget results net of `REVIEW_COST_RM`.

## Run It

### Local Jupyter

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open `Section A.ipynb` and run all cells from top to bottom. Keep `mymart_transactions_v1.csv` in the same directory as the notebook. A full run is expected to take about 5–8 minutes.

### Google Colab

1. Upload `Section A.ipynb` and `mymart_transactions_v1.csv`.
2. Open the notebook in Colab.
3. Run all cells. The first code cell installs the pinned versions in `requirements.txt` when anything else is present.

The notebook averages seeds `42, 1, 2, 3, 4` and attempts deterministic TensorFlow operations where the runtime supports them. Small numerical variation across hardware is still normal. Dependencies are pinned, including `tensorflow==2.22.0` and `keras==3.16.0`.

## Key Configuration

Near the top of the notebook, adjust these settings to model MyMart's actual operating conditions:

| Setting | Default | Meaning |
|---|---:|---|
| `RM_PER_CHARGEBACK` | `85` | Direct cost assumed for one missed chargeback |
| `TARGET_RECALL` | `0.90` | Recall target for the high-recall policy scenario |
| `REVIEW_BUDGET_FRACTION` | `0.10` | Share of a day’s transactions routed to manual review when the constraint is headcount |
| `REVIEW_COST_RM` | `5` | Assumed cost of reviewing one transaction. This chooses the cost-based policy |
| `N_BOOTSTRAPS` | `1000` | Resamples used for the held-out PR-AUC interval |

Use the cost-based rule when the review cost is real. Use the within-day top fraction, or a cutoff fixed on validation, when the constraint is headcount. Do not rank an entire future period with a cutoff taken from that same period’s scores. Set both knobs from operations, not from the test table.

## Metrics That Matter

| Metric | Why it is used |
|---|---|
| PR-AUC | Primary model-selection metric for a rare positive class; its no-skill reference is the chargeback rate |
| Recall | Share of chargebacks sent to intervention |
| Precision / lift | Quality and concentration of the review queue |
| Flag rate / review capacity | Operational workload created by a policy |
| Brier skill | Whether scores beat a constant equal to the training chargeback rate |
| Bootstrap PR-AUC interval | Uncertainty around the final out-of-time ranking estimate |
| Net RM after review cost | Caught chargebacks at `RM_PER_CHARGEBACK`, minus `REVIEW_COST_RM` per review |

Accuracy is reported only to show why an always-legitimate rule looks strong. It is not a column in the policy table and it is not used to select the model.

## Business Interpretation

The MLP should be treated as a **risk-ranking tool**, not an autonomous decline engine. A caught chargeback is valued at `RM_PER_CHARGEBACK` only if review actually stops it. The policy table then subtracts review cost and shows what a random review of the same volume would have caught. Customer friction and imperfect intervention still belong in a live pilot.

Raw scores are not calibrated probabilities. The notebook fits Platt scaling on the validation period, which preserves ranking, and reports Brier skill on the test period against a constant equal to the training chargeback rate. A negative skill score means the raw scores are worse probabilities than that constant.

## Sections B–D

- `Section_B_Diagnosis.pdf` documents the original pipeline audit: leakage, unsuitable accuracy reporting, and missing imbalance handling.
- `Section_B_output.png` is the review-policy table, written by `Section A.ipynb` on a white background.
- `Section_C_BusinessBrief.pdf` communicates the business case to non-technical stakeholders.
- `Section_D_AILog.pdf` records AI-assisted development interactions for the assignment disclosure.

## Limitations and Next Steps

- The available data has limited behavioural depth, so no result should be interpreted as a safe automatic-blocking policy.
- `is_new_customer` and `account_age_days` are inconsistent with a literal reading. The notebook warns on both and still uses `is_new_customer` as supplied.
- Customer-history features drift because the extract starts in January 2023: early rows have no past, later rows do. They are kept only if rolling-origin cross-validation prefers them.
- Historical features assume the transaction stream is complete and available in real time.
- Feature importance is predictive association, not causal explanation; assess fairness, availability, and policy feedback before production use.
- The highest-value next data sources are device fingerprints, payment / address relationships, velocity features, and manual-review dispositions.
- Retrain and re-evaluate when new labels arrive, the schema changes, or monitoring indicates drift.

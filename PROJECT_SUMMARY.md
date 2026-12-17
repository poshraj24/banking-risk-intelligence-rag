# Banking Risk Intelligence: Fraud Detection Project Summary

> Interview prep: the whole story from problem to conclusion. Every number below comes from the notebooks
> (`01_dataset_understanding`, `02_dataset_cleaning`, `03_modelling`) and `models/model_card.json`.

---

## 0. The 30-second pitch

> "I built a fraud-scoring model on ~590k real card-not-present transactions from the IEEE-CIS / Vesta dataset.
> The data was hard: 3.5% fraud, 434 mostly anonymised columns, and 414 of them with missing values, missing in
> structured blocks. I treated missingness as signal, engineered card-level features, and split by **time**, not at random,
> so the evaluation looks like real deployment. A LightGBM model reached **0.90 ROC-AUC and 0.54 PR-AUC** on the
> last six weeks of data it never saw (a random ranker gets 0.034 PR-AUC). I set the alert threshold with a cost
> model instead of using 0.5: it catches **71% of fraud while reviewing ~10% of transactions** and cuts expected fraud
> cost by **~52%** on the holdout. Every score comes with SHAP reason codes so an analyst, or an AI assistant, can
> explain *why* a transaction was flagged."

---

## 1. Problem statement

A bank or payment processor needs to decide, for each online transaction, **how likely it is to be fraud** and
**whether to send it to manual review**.

- Missing a fraud costs the **full transaction amount** (chargeback).
- Flagging a legitimate transaction costs **analyst time and customer friction**.
- Analysts have a limited review budget, so the model must **rank** transactions well. A yes/no answer is not enough.
- In a regulated setting, decisions must be **explainable**.

**Goal:** a calibrated fraud-probability score, a threshold based on cost, risk bands (Low / Medium / High / Critical),
and per-transaction reasons. These feed a downstream risk portal and RAG assistant.

---

## 2. The data situation (what I was given)

**Source:** IEEE-CIS Fraud Detection (Kaggle, data from Vesta Corporation). Real e-commerce transactions.

| Table | Rows | Columns |
|---|---|---|
| `train_transaction` | 590,540 | 394 |
| `train_identity` | 144,233 | 41 |
| **Merged (left join on `TransactionID`)** | **590,540** | **434** |

**Key findings from the EDA (notebook 01):**

| Finding | Number | Why it matters |
|---|---|---|
| Severe class imbalance | 3.5% fraud, **27.6 : 1** | Accuracy is useless: "always legit" scores 96.5%. Use PR-AUC / ROC-AUC. |
| Missing values everywhere | 414 / 434 columns have NaNs; **every row** has at least one; 168 transaction columns are >60% missing | Can't just drop rows or columns. |
| Missingness is **structured (MNAR)** | 339 V-columns show only **237** distinct missing patterns; they go missing in blocks | "Missing" carries information. Don't blindly impute. |
| Identity coverage is predictive | Only 24% of transactions have identity data; fraud rate **7.8% with identity vs 2.1% without** | Presence of identity data is a feature in itself (`has_identity`). |
| Mostly anonymised | Feature families C (counts), D (time deltas), M (match flags), V (339 Vesta-engineered), id_ | No column semantics, so I treated each family as a block. |
| Extreme skew | `TransactionAmt` skew **14.4**, kurtosis 1,124; 278 / 379 numerics have \|skew\| > 5 | Matters for linear models; irrelevant for trees. |
| Time-ordered data | `TransactionDT` spans ~6 months, sorted; fraud rate varies by hour | **A random split would leak the future.** Must split by time. |
| ID-like column | `card1` has **13,553** unique values | Behaves like a card ID. Aggregate over it rather than encode it. |
| No single strong predictor | Best \|correlation\| with target ≈ **0.38** (V257) | Signal is spread across many interactions, which suits gradient-boosted trees. |

---

## 3. Why the data had to be cleaned

Raw, this data cannot go into a model correctly:

1. **Two tables** need joining without losing the 76% of transactions that have no identity row.
2. **29 text categorical columns** (email domains, device strings, T/F flags) must become numbers.
3. **Dead columns:** 9 identity columns are >97% missing after the join, and 2 V-columns are constant.
4. **Missingness must be kept as information**, not erased by imputation.
5. **Leakage risk:** anything computed on the full table (encodings, aggregates, medians) can leak future information into training.
6. **Two model families need different inputs.** Trees handle NaNs and skew natively. Logistic regression needs no NaNs, scaled inputs and one-hot categories.

---

## 4. What I did in cleaning, and why (notebook 02)

**Guiding principle: the model family decides how much cleaning is needed.** I committed to gradient-boosted trees as the
main model and a linear model as a baseline, so I built **two feature branches** instead of forcing one representation.

| Step | What | Why |
|---|---|---|
| 1. Integrity checks | Asserted unique `TransactionID`, identity IDs ⊂ transaction IDs, binary target with no NaNs, time sorted | Catch silent join or label bugs before anything else |
| 2. Left join | Kept all 590,540 transactions | Rows without identity data are 76% of traffic and have their own fraud profile |
| 3. Missingness flags | Added **287 `_isnan` indicator columns** (for numerics 5–97% missing) | Keeps "this was missing" as an explicit signal |
| 4. Pruning | Dropped **11 columns**: 2 near-zero-variance V-features + 9 columns >97% missing | Removes noise and memory without losing signal. I did *not* use a blanket "drop if >50% missing" rule, because that would discard signal-bearing blocks |
| 5. Feature engineering | `hour_of_day`, `day_of_week` (plus sin/cos for linear), `has_identity`, `card1_txn_count`, `card1_mean_amt` | Time-of-day fraud pattern, the identity-presence effect, and card-level behaviour |
| 6. Encoding by cardinality | **Low (≤10):** label-encode (tree) / one-hot (linear). **Mid/high:** frequency-encode | One-hot on 1,000s of device strings would explode width. Frequency encoding is compact and needs no labels (so no target leakage) |
| 7. Tree branch | NaNs **left in place**, no log, no scaling → **712 features** | LightGBM/XGBoost learn the best direction for NaNs at each split. Trees are invariant to monotonic transforms and scale |
| 8. Linear branch | Median impute, `"missing"` category, one-hot, `log1p(amount)` → **770 features, 0 NaNs** | Logistic regression needs complete, roughly symmetric inputs |
| 9. **Time-based split, built last** | First 80% of time = train (472,432), last 20% = holdout (118,108); asserted `val_min ≥ train_max` | Mimics "train on the past, score the future". A random split would inflate the scores |

---

## 5. What I did in modelling, and why (notebook 03)

### 5.1 Fixing leakage before training
The `card1` aggregates had been computed on the full table, so holdout rows influenced their own features.
I **recomputed them from training rows only**. Cards never seen in training get `count = 0, mean = NaN`,
which is exactly what a production scorer would see.

### 5.2 Validation protocol (three time-ordered windows)

```
|<──────────── train (80% of time) ────────────>|<── holdout (20%) ──>|
|<──── fit (85% of train) ────>|<── ES (15%) ──>|
     401,567 rows                  70,865 rows        118,108 rows
```

- **fit**: models are trained here.
- **ES slice**: the most recent part of training. Used for early stopping, **model selection, threshold and risk bands**.
- **holdout**: touched **once**, at the very end, after every decision was made. Its numbers are an honest forward estimate.

**Primary metric: PR-AUC (average precision).** It measures quality in the high-score region where alerts are raised.
ROC-AUC is reported for comparability. A random model scores PR-AUC ≈ fraud rate (0.034).

### 5.3 Models compared

| Model | Branch | Why included |
|---|---|---|
| **Logistic regression** (L2, C=0.05) | linear | Transparent baseline that sets the bar. Trained on all frauds + 25% of legit rows to fit in memory (ranking unaffected) |
| **LightGBM** | tree | Fast, native NaN handling, strong on wide tabular data |
| **XGBoost** (hist) | tree | Second GBM to check that the result isn't library-specific |

Key hyper-parameter choices:
- `feature_fraction / colsample = 0.4`: the V-blocks are highly redundant, so strong column subsampling reduces overfitting.
- Early stopping on **ES PR-AUC** (patience 200, up to 4,000 rounds).
- **No class reweighting.** I originally planned `scale_pos_weight`, but reweighting distorts probabilities and does not
  improve ranking metrics. Unweighted log-loss keeps scores **calibrated**, and the portal reads them as probabilities.

### 5.4 Results

| Model | ES PR-AUC | **Holdout PR-AUC** | **Holdout ROC-AUC** | Brier | Train time |
|---|---|---|---|---|---|
| **LightGBM (champion)** | **0.668** | **0.545** | **0.897** | 0.023 | 302 s (3,148 trees) |
| XGBoost | 0.645 | 0.531 | 0.887 | 0.022 | 580 s |
| Logistic regression | 0.464 | 0.198 | 0.829 | 0.046 | 22 s |

- LightGBM was chosen on **ES PR-AUC**, not on holdout. The holdout confirmed the same ranking.
- Holdout PR-AUC 0.545 is **~16× better than random** (0.034) and **~2.7× the linear baseline**.
- Trees beat linear by a wide margin, which matches the EDA: the signal sits in interactions and missingness patterns.

### 5.5 Turning a score into a business decision

**Cost-based threshold (fitted on ES, applied unchanged to holdout):**
- Each alert costs **$10** review (assumption). Each missed fraud costs its **transaction amount**.
- Searched thresholds to minimise total cost → **t ≈ 0.003**. It is low because a fraud averages much more than $10, so it pays to review generously.

**Holdout outcome at that threshold:**

| | Approve | Alert |
|---|---|---|
| **Legit** | 105,335 | 8,709 |
| **Fraud** | 1,178 | **2,886** |

- Alerts **9.8%** of transactions, catches **71% of fraud** (71% of fraud dollars), precision 24.9% (**~7× the base rate**).
- **Total cost: $292k with the model vs $610k approving everything → saves ~$318k (≈52%)** on six weeks of holdout.
- Reviewing everything would cost $1.18M, so the model beats both naive strategies.

**Recall at a fixed review budget** (what a fraud-ops manager asks for):

| Review top… | 0.5% | 1% | 2% | 5% |
|---|---|---|---|---|
| Fraud caught | 13.6% | 25.8% | 41.5% | 59.5% |

**Risk bands on holdout:**

| Band | Transactions | Observed fraud rate |
|---|---|---|
| Critical | 1,407 | **85.8%** (catches ~30% of all fraud) |
| High | 4,704 | 26.4% |
| Low | 111,997 | 1.4% |

### 5.6 Reliability checks
- **Calibration:** Brier 0.023. Mean predicted probability tracks the observed fraud rate, so the scores can be read as probabilities.
- **Stability over time:** weekly holdout ROC-AUC stays at ~0.89–0.91 and PR-AUC at ~0.50–0.60, with **no downward trend** across 6 weeks.
- **Drift:** score PSI (ES → holdout) = **0.002**, far below the 0.10 "monitor" level.

### 5.7 Explainability (SHAP)
Exact Tree-SHAP for every holdout transaction:
- **Global top features:** `C13`, `TransactionAmt`, `C1`, **`card1_mean_amt`**, **`card1_txn_count`**, `C14`, `card1`, `card2`, `addr1`.
  Two of my **engineered card aggregates are in the top 5**, which validates the feature engineering.
- **Local reason codes:** the top 3 features pushing each score *up* are stored next to the score, e.g.
  `C1=86 (+3.17) · V45=9 (+0.99) · C11=54 (+0.96)`. This payload lets the portal or RAG assistant answer
  "why was this flagged?" from facts.

### 5.8 Reproducibility / MLOps
Saved: the LightGBM booster, `card1_stats.parquet` (needed to score new data), a **model card** (features, params,
metrics, thresholds, data windows, limitations), the scored holdout with reason codes, comparison CSV, figures, and an
**MLflow run** logging params, metrics and artefacts.

---

## 6. Conclusion

1. **The model works and is useful.** 0.90 ROC-AUC / 0.54 PR-AUC on future data. It catches 71% of fraud while reviewing about 10% of traffic and roughly halves fraud cost.
2. **Gradient-boosted trees are the right tool** for this data. They beat logistic regression by 2.7× on PR-AUC because they use NaN patterns and feature interactions directly.
3. **The biggest wins came from data handling, not model tuning:** keeping missingness as signal, card-level aggregation and a strict time split. LightGBM and XGBoost ended up close; the feature work was the difference.
4. **The evaluation is honest.** All decisions were made on the ES slice, the holdout was used once, and leakage was repaired and documented. That is why the holdout number is lower than ES (0.545 vs 0.668). That gap is what the model really loses on data further in the future.
5. **It is deployable in principle:** calibrated, stable over 6 weeks, low drift, explainable per transaction, and documented with a model card.

---

## 7. Limitations and next steps (good to raise yourself in an interview)

| Limitation | What I'd do next |
|---|---|
| Frequency encodings and linear-branch medians were fitted on train+holdout (mild, label-free leakage) | Refit them on training rows only |
| **The Medium risk band came out empty.** Band edges were stacked as [top 5% → cost threshold → 90% precision], but the cost threshold (0.003) fell *below* the top-5% cut (0.012), so the edges collapsed. About half the alerts sit in the "Low" band | Re-define the bands so that High = the alert threshold and Medium sits below it |
| Flat $10 review cost; missed fraud = full amount | Use real ops costs; per-segment thresholds |
| Hyper-parameters are a sensible default, not tuned | Optuna search on the ES slice |
| No user/entity reconstruction: top Kaggle solutions gained most by building a client ID from card + address + D-features | Build a UID and add rolling per-user aggregates (velocity, amount deviation) |
| Final model is trained on 85% of training data | Refit on all labelled data with the chosen iteration count before production |
| V/C/D/M features are anonymised, so reason codes name them but can't describe them | With a real bank's data, map them to business meaning |
| Portal / RAG assistant not built yet (`app/`, `rag/` are scaffolding) | Next phase: consume `holdout_scored.parquet` + reason codes + model card |

---

## 8. Likely interview questions with short answers

**Why not accuracy?** At 96.5% legit, predicting "never fraud" gets 96.5% accuracy and catches nothing.

**Why PR-AUC over ROC-AUC?** ROC-AUC counts true negatives, which are plentiful here and make it look optimistic. PR-AUC only looks at how pure and complete the flagged set is, which is what fraud ops care about.

**Why a time-based split?** Fraud patterns change, and in production you always score the future. A random split lets the model see later behaviour of the same cards, which inflates the scores.

**Why not impute missing values?** The missingness is structured (block-wise, MNAR) and predictive. Imputing a median would hide that. Trees handle NaNs natively, and I added `_isnan` flags as well.

**Why no SMOTE / class weights?** Reweighting or resampling distorts predicted probabilities, and I needed calibrated scores for thresholds and expected-loss estimates. Ranking (AUC) is unaffected by imbalance for GBMs, and I handled imbalance at the **decision** level with a cost-based threshold.

**Why is the threshold 0.003 and not 0.5?** 0.5 is arbitrary. Missing a fraud costs about $150 on average and a review costs $10, so it pays to review anything with even a small fraud probability. The cost curve picks the point that minimises total cost.

**How do you prevent leakage?** I built the split last, recomputed card aggregates on training rows only, made all tuning decisions on the ES slice, used the holdout once, used frequency rather than target encoding, and documented the remaining small leak.

**How would you monitor it in production?** Score PSI and feature PSI weekly, weekly PR-AUC once chargeback labels arrive, alert rate and precision. Retrain on drift or on a schedule.

**Why LightGBM over XGBoost?** Better ES PR-AUC (0.668 vs 0.645), half the training time, and it was chosen *before* looking at holdout.

**What does the top feature `C13` mean?** C-columns are anonymised counts (e.g., how many addresses or cards are linked to the payment). Vesta doesn't disclose exact meanings. That is a real limitation for explainability with this dataset.

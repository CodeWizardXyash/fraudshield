# Model Card: FraudShield

## Overview

FraudShield scores card transactions at authorisation time and routes risky events to manual review (`review` vs `approve`). It is a portfolio engineering project: the serving pipeline, registry, and monitoring are production-style, and the model is benchmarked on **both** a seeded synthetic simulator and the public **ULB Credit Card Fraud** dataset.

## 1. Synthetic Transaction Simulator (`fraudshield.data.simulate`)

- **Size & split:** 254,355 transactions across 2,000 customers and 180 days (1.17% fraud overall; 1.27% on the final 20% test split), split chronologically 60% train / 10% selection / 10% calibration / 20% test.
- **Model selected:** `hist_gb_shallow` (15 leaf nodes, 200 iterations, sigmoid calibration) with selection PR-AUC **0.9189** (vs `hist_gb_deep` 0.9147, `lightgbm` 0.9114, `random_forest` 0.8927, `logistic_regression` 0.8044).
- **Test metrics (threshold = 0.0414, `review_cost = 5.0`):**
  - PR-AUC: **0.9474** (95% day-level bootstrap CI: 0.9279 – 0.9629) vs rules baseline **0.4713**
  - ROC-AUC: **0.9979**
  - Precision: **62.3%** | Recall: **95.2%** | Alerts: **989 / 50,871 (1.94%)**
  - Cost reduction vs no screening: **85.9%** (\$7,661.19 vs \$54,373.85)
  - Recall by pattern: card testing **99.0%**, stolen card **97.5%**, account takeover **74.7%** (hardest because it stays in the home country and mimics normal spending).

## 2. Real Public Dataset Benchmark: ULB Credit Card Fraud (`scripts/benchmark_ulb.py`)

To verify that the training, calibration, and cost-thresholding pipeline holds up on real, heavily imbalanced card traffic (and not just synthetic patterns), I benchmarked the exact same chronological 60/10/10/20 pipeline on the **ULB Credit Card Fraud** dataset (284,807 European cardholder transactions over two days, 492 frauds = **0.1727%** fraud rate, features `V1`–`V28` + `Amount`).

> **Schema note:** ULB provides anonymised PCA components (`V1`–`V28`) and `Amount`, with no `customer_id`, `merchant_id`, or `device_id`. Because `FeatureStore`'s rolling velocity and novelty features cannot be computed without entity IDs, `benchmark_ulb.py` runs the identical split, candidate selection, Platt calibration, and cost-matrix thresholding directly on `V1`–`V28` + `Amount`.

### Class Imbalance & Non-Stationarity Quirks

1. **Extreme imbalance (0.1727% vs 1.17% synthetic):** Fraud is nearly 7× rarer than in the simulator. On the test split (56,962 rows), there are only **75 frauds** (`0.1317%`). A naive "approve everything" model gets **99.87% accuracy**—which is why accuracy and ROC-AUC (**0.9789**) are misleading and PR-AUC is the primary metric.
2. **Non-stationary fraud rate across time:** Because the split is strictly chronological:
   - `train` (first 60%): **0.2107%** fraud
   - `selection` (next 10%): **0.0843%** fraud (~24 positives in 28,481 rows)
   - `calibration` (next 10%): **0.1159%** fraud
   - `test` (last 20%): **0.1317%** fraud (75 positives)
   Having only ~24 positives in `selection` makes validation PR-AUC noisy and rewards simpler, better-regularised trees.
3. **Why shallower trees won on real data:** On ULB selection PR-AUC:
   - `hist_gb_shallow` (15 leaves, 200 trees): **0.7110**
   - `hist_gb_deep` (63 leaves, 300 trees): **0.7028**
   - `lightgbm` (15 leaves, 300 trees): **0.6947**
   - `random_forest`: **0.6704**
   - `logistic_regression`: **0.6099**
   Deeper/more-complex ensembles overfit the early 0.21% regime and dropped slightly when fraud thinned out in `selection`.

### Precision-Recall & Cost-Matrix Trade-Offs (ULB Test Split)

- **PR-AUC:** **0.7875** (vs 0.9474 on synthetic—expected given real-world label noise and no customer history).
- **Chosen threshold:** **0.0831** (minimising `5.0 * alerts + missed_fraud_value` on the calibration split).
- **Operating point:** **72 alerts** out of 56,962 transactions (**0.126% alert rate**), **79.2% precision** (57 true frauds, 15 false alarms), **76.0% recall** (57/75 frauds caught), **68.9% fraud value recall**.
- **Cost impact:** Total cost drops **64.2%** from **\$7,729.26** (no screening) to **\$2,765.91** (\$360 in review cost + \$2,405.91 in missed fraud).
- **Trade-off takeaway:** Unlike the synthetic dataset where `threshold = 0.0414` flagged 1.94% of traffic for 95.2% recall, ULB's lower fraud rate and lower average fraud value mean the cost-optimal threshold rises to `0.0831`, trading 19 points of recall (76.0% vs 95.2%) to keep false-positive review volume tiny (0.126% alert rate, 79.2% precision).

### Feature Importance Findings (ULB Permutation PR-AUC Drop)

Top features on the ULB selection split:
1. **`V10`** (0.4627) and **`V14`** (0.4377) — overwhelmingly dominate PR-AUC. Shuffling either one collapses ranking quality by ~0.44–0.46 PR-AUC.
2. **`V4`** (0.0461), **`V8`** (0.0249), **`V21`** (0.0229), **`V12`** (0.0188), **`V2`** (0.0186), **`V17`** (0.0175) — secondary separating components.
3. **`Amount`** had near-zero standalone permutation importance, which makes sense: fraudsters on real cards often blend into normal ticket sizes, so transaction amount alone is a weak signal without behavioural context (velocity, new device, or PCA projections).

## Caveats & Limitations

- **Cost model:** Assumes a flat \$5.00 review cost and `1.0 × amount` for missed fraud (configurable via `ThresholdTuner`), ignoring customer friction / churn from false declines and network chargeback fees.
- **Shared calibration/threshold split:** Platt scaling and threshold selection both use the 10% calibration split.
- **Label delay:** Both datasets assume labels are known immediately; in production, chargebacks arrive weeks later, requiring label-delay-aware training windows.

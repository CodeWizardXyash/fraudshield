# FraudShield

Real-time card transaction fraud scoring service built around a single point-in-time `FeatureStore` shared between training and serving, chronological evaluation, Platt probability calibration, cost-matrix threshold optimisation, exact TreeSHAP explanations, SQLite state persistence, and PSI drift monitoring.

## Benchmarks: Synthetic Simulator vs. Real Public Data (ULB)

I benchmarked the pipeline on both the seeded synthetic simulator (`254,355` rows, `1.17%` fraud) and the public **ULB Credit Card Fraud** dataset (`284,807` rows, `0.1727%` fraud) using the same chronological 60% / 10% / 10% / 20% split and `review_cost = $5.00`:

| Metric | Synthetic (`fraudshield train`) | Real ULB (`scripts/benchmark_ulb.py`) |
|---|---|---|
| Fraud rate (overall / test) | 1.17% / 1.27% | 0.173% / 0.132% (75 frauds) |
| Winning model (selection PR-AUC) | `hist_gb_shallow` (0.9189) | `hist_gb_shallow` (0.7110) |
| Test PR-AUC | **0.9474** (95% CI 0.928–0.963) | **0.7875** |
| Test ROC-AUC | 0.9979 | 0.9789 |
| Chosen cost-optimal threshold | 0.0414 | 0.0831 |
| Precision / Recall at threshold | 62.3% / 95.2% | 79.2% / 76.0% |
| Alert rate | 1.94% (989 / 50,871) | 0.126% (72 / 56,962) |
| Cost reduction vs. no screening | 85.9% | 64.2% |

Full precision-recall trade-offs, class imbalance observations, and feature importance findings are in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

![Precision-recall](reports/precision_recall.png)

## Key Engineering Decisions

### 1. Why LightGBM / Histogram GBDT (`HistGradientBoostingClassifier` & `LGBMClassifier`) over XGBoost
- **Native categorical handling:** `category_code` is handled natively via optimal bitset partitioning without one-hot encoding inflating tree depth or feature count.
- **Fast single-row inference & lightweight footprint:** Histogram-based leaf-wise trees (`15` leaves) score a single transaction in under a millisecond and keep `scikit-learn` as the only required ML runtime (zero C++ OpenMP / `libomp` headaches across Python 3.12 and 3.13 CI). When `lightgbm` is installed (`pip install -e ".[lightgbm]"`), `LGBMClassifier` automatically joins the candidate pool (`0.9114` selection PR-AUC on synthetic, `0.6947` on ULB) alongside `HistGradientBoostingClassifier` (`0.9189` synthetic, `0.7110` ULB).
- **Why shallow trees won:** On both datasets, `hist_gb_shallow` (`max_leaf_nodes=15`) beat deeper trees (`63` leaves) and `lightgbm` (`300` trees) on the chronological selection split—fewer leaves regularise better when fraud is rare (`0.08%–1.2%`) and shifts across time.

### 2. How the Cost-Matrix Threshold is Picked (`tuner.py` & `evaluate.py`)
- Accuracy is useless at `<1%` fraud, and a fixed `0.5` cut-off ignores that reviewing an alert costs `~$5` while missing a fraudulent transaction costs its dollar amount (plus optional chargeback multiplier).
- `best_threshold()` in [evaluate.py](src/fraudshield/models/evaluate.py) and `ThresholdTuner` in [threshold_tuner.py](src/fraudshield/models/threshold_tuner.py) minimise:
  $$\text{Cost}(t) = \text{review\_cost} \times \text{alerts}(t) + \text{multiplier} \times \sum_{y_i=1,\, p_i < t} \text{amount}_i$$
- Instead of grid search, it sorts calibrated probabilities once and sweeps every distinct score cut-off in $O(n \log n)$ on the **calibration** split—never touching the test split.

### 3. Exact TreeSHAP Explainability (`explain.py`)
- Flagged transactions (`decision == "review"`) return top-3 positive feature contributions computed via exact **TreeSHAP** (Lundberg et al. Algorithm 2) implemented in pure NumPy in [explain.py](src/fraudshield/models/explain.py) for `HistGradientBoostingClassifier` (including categorical bitsets) and `LGBMClassifier` (`pred_contrib=True`)—no heavy `shap` dependency required.
- Verified in `tests/test_explain.py` to satisfy the SHAP efficiency axiom (`base_value + sum(shap_values) == decision_function`) to `< 1e-9`. Approvals skip SHAP computation to keep p50 latency low.

### 4. Leakage-Free Features & Persistent State
- One `FeatureStore` implementation runs both offline (chronological replay) and online (`POST /v1/predict`), enforced by `test_offline_online_parity`.
- Optional `--state-db state/customers.db` persists customer rolling state and idempotency keys in SQLite within a single transaction per request.

## Measured MacBook Latency (`POST /v1/predict`)

Measured locally on Apple Silicon MacBook (single `uvicorn` worker, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, 500 requests per run via `scripts/load_test.py`):

| Concurrency | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|
| 1 | 202.0 req/s | 4.8 ms | 5.2 ms | 5.5 ms |
| 4 | 237.3 req/s | 16.7 ms | 18.7 ms | 20.8 ms |
| 16 | 234.6 req/s | 67.8 ms | 70.4 ms | 71.6 ms |

Scoring is serialised by `ScoringService._lock` to guarantee per-customer state consistency; higher concurrency saturates the single worker and adds queueing latency rather than throughput.

## Quick Start

Requires Python ≥ 3.11 (tested on 3.12 and 3.13).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .

fraudshield simulate                 # writes data/transactions.csv.gz
fraudshield train                    # trains, calibrates, registers & promotes champion
pytest -q                            # 61 unit & black-box API tests
fraudshield serve                    # http://127.0.0.1:8000
python scripts/demo.py               # sends normal history + card-testing burst
```

### Real Dataset Benchmark (ULB Credit Card Fraud)
```bash
python scripts/benchmark_ulb.py --data data/ulb_creditcard.csv.gz
```

### Threshold Tuning & Drift Monitoring
```bash
fraudshield tune-threshold --review-cost 10 --missed-fraud-multiplier 2.0
fraudshield monitor --data data/transactions.csv.gz --since 2026-06-01
```

### Persistent State & Docker
```bash
fraudshield serve --state-db state/customers.db
export FRAUDSHIELD_API_KEY=choose-a-long-random-value
docker compose up --build
```

## API Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /health`, `GET /ready` | Liveness and loaded champion model version |
| `POST /v1/predict` | Score one transaction; returns `fraud_probability`, `decision`, `threshold`, `reasons` (TreeSHAP), `explanation_method`, `model_version`, `duplicate` |
| `GET /v1/drift` | PSI drift report over recent traffic (500+ requests) |
| `GET /metrics` | Prometheus text-format counters & latency histogram |

## Known Limitations

- Single-worker lock serialises scoring; scaling horizontally requires externalising `FeatureStore` to Redis partitioned by `customer_id`.
- Idempotency cache retains the last 10,000 requests.
- Labels are assumed available at split boundaries; production chargebacks arrive with a multi-week delay.
- No TLS or rate limiting built in; deploy behind an API gateway.

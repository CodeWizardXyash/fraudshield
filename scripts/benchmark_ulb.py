"""Benchmark the FraudShield training/calibration/cost-threshold pipeline on the ULB dataset.

The ULB Credit Card Fraud dataset (284,807 transactions, 0.1727% fraud) provides
anonymised PCA features (V1..V28) plus Amount, with no customer_id or merchant_id,
so it cannot use FeatureStore's behavioural history.  Instead, this script runs the
same chronological 60/10/10/20 split, candidate selection, sigmoid calibration,
cost-matrix thresholding, and permutation importance directly on V1..V28 + Amount.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudshield.config import load_config
from fraudshield.models.evaluate import best_threshold, decision_metrics, ranking_metrics
from fraudshield.models.train import split_slices


def build_candidates(seed: int) -> dict:
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=seed
        ),
        "hist_gb_shallow": HistGradientBoostingClassifier(
            max_leaf_nodes=15, max_iter=200, learning_rate=0.05,
            l2_regularization=1.0, min_samples_leaf=50, early_stopping=False, random_state=seed,
        ),
        "hist_gb_deep": HistGradientBoostingClassifier(
            max_leaf_nodes=63, max_iter=300, learning_rate=0.05,
            l2_regularization=1.0, min_samples_leaf=50, early_stopping=False, random_state=seed,
        ),
    }
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        pass
    else:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=300, num_leaves=15, learning_rate=0.03, min_child_samples=50,
            reg_lambda=1.0, random_state=seed, n_jobs=1, verbose=-1,
        )
    return models


def run_benchmark(data_path: Path, config_path: Path, out_path: Path) -> dict:
    config = load_config(config_path)
    df = pd.read_csv(data_path)
    feature_cols = [c for c in df.columns if c != "Class"]
    x_all = df[feature_cols]
    y_all = df["Class"].astype(int).to_numpy()
    amounts = df["Amount"].astype(float).to_numpy()

    parts = split_slices(len(df), config)
    x = {name: x_all.iloc[part] for name, part in parts.items()}
    y = {name: y_all[part] for name, part in parts.items()}

    fitted, comparison = {}, {}
    for name, model in build_candidates(config.seed).items():
        fitted[name] = model.fit(x["train"], y["train"])
        scores = model.predict_proba(x["selection"])[:, 1]
        comparison[name] = float(average_precision_score(y["selection"], scores))
        print(f"  {name:22s} selection PR-AUC = {comparison[name]:.4f}")

    best_name = max(comparison, key=comparison.get)
    calibrated = CalibratedClassifierCV(FrozenEstimator(fitted[best_name]), method="sigmoid")
    calibrated.fit(x["calibration"], y["calibration"])
    cal_scores = calibrated.predict_proba(x["calibration"])[:, 1]

    review_cost = config.cost.review_cost
    threshold = best_threshold(
        y["calibration"], cal_scores, amounts[parts["calibration"]], review_cost
    )

    test_scores = calibrated.predict_proba(x["test"])[:, 1]
    metrics = {
        **ranking_metrics(y["test"], test_scores),
        **decision_metrics(y["test"], amounts[parts["test"]], test_scores, threshold, review_cost),
    }

    perm = permutation_importance(
        calibrated, x["selection"], y["selection"],
        scoring="average_precision", n_repeats=3, random_state=config.seed,
    )
    importance = dict(
        sorted(
            zip(feature_cols, map(float, perm.importances_mean), strict=True),
            key=lambda kv: -kv[1],
        )
    )

    split_fraud_rates = {name: float(np.mean(y[name])) for name in parts}
    summary = {
        "dataset": str(data_path),
        "rows": len(df),
        "fraud_rate": float(y_all.mean()),
        "split_fraud_rates": split_fraud_rates,
        "best_algorithm": best_name,
        "selection_comparison": comparison,
        "threshold": threshold,
        "test_metrics": metrics,
        "top_10_features": dict(list(importance.items())[:10]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ulb_creditcard.csv.gz")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="reports/ulb_benchmark.json")
    args = parser.parse_args()
    summary = run_benchmark(Path(args.data), Path(args.config), Path(args.out))
    print("\nBest:", summary["best_algorithm"])
    print("Test metrics:", json.dumps(summary["test_metrics"], indent=2))
    print("Top 5 features:", list(summary["top_10_features"].items())[:5])


if __name__ == "__main__":
    main()

"""Evaluation metrics and the cost-based decision rule.

A transaction is flagged when ``probability >= threshold``. Every alert costs
``review_cost`` and every missed fraud costs its transaction amount.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

# Above any probability: "flag nothing".
NO_ALERTS = 1.01


def total_cost(y, amounts, flagged, review_cost: float) -> float:
    """Review cost of all alerts plus the value of the fraud that was not flagged."""
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=float)
    flagged = np.asarray(flagged, dtype=bool)
    return float(review_cost * flagged.sum() + amounts[(y == 1) & ~flagged].sum())


def best_threshold(y, probability, amounts, review_cost: float) -> float:
    """The cost-minimising threshold over every distinct score, in O(n log n)."""
    y = np.asarray(y)
    probability = np.asarray(probability, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    if probability.size == 0:
        raise ValueError("cannot choose a threshold from an empty batch")
    order = np.argsort(-probability, kind="stable")
    scores = probability[order]
    caught = np.cumsum(np.where(y[order] == 1, amounts[order], 0.0))
    cost = review_cost * np.arange(1, scores.size + 1) + (caught[-1] - caught)
    # Tied scores are flagged together, so only the last row of each group is a cut.
    cuts = np.flatnonzero(np.append(scores[1:] != scores[:-1], True))
    best = cuts[np.argmin(cost[cuts])]
    return float(scores[best]) if cost[best] < caught[-1] else NO_ALERTS


def decision_metrics(y, amounts, probability, threshold: float, review_cost: float) -> dict:
    """Operating-point metrics at a fixed threshold."""
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=float)
    flagged = np.asarray(probability) >= threshold
    fraud = y == 1
    hits = int((flagged & fraud).sum())
    fraud_value = float(amounts[fraud].sum())
    with_model = total_cost(y, amounts, flagged, review_cost)
    return {
        "threshold": float(threshold),
        "alerts": int(flagged.sum()),
        "precision": hits / max(int(flagged.sum()), 1),
        "recall": hits / max(int(fraud.sum()), 1),
        "fraud_value_recall": float(amounts[flagged & fraud].sum()) / max(fraud_value, 1e-9),
        "cost_with_model": round(with_model, 2),
        "cost_without_model": round(fraud_value, 2),
        "cost_reduction": 1 - with_model / fraud_value if fraud_value else 0.0,
    }


def ranking_metrics(y, probability) -> dict:
    """Threshold-free metrics, plus recall within the riskiest 0.5% of traffic."""
    y = np.asarray(y)
    probability = np.asarray(probability, dtype=float)
    top = max(int(round(y.size * 0.005)), 1)
    riskiest = np.argsort(-probability, kind="stable")[:top]
    return {
        "rows": int(y.size),
        "frauds": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "recall_at_top_0_5pct": float(y[riskiest].sum() / max(y.sum(), 1)),
    }


def bootstrap_pr_auc(y, probability, days, rounds: int = 300, seed: int = 0) -> list[float]:
    """95% interval for PR-AUC, resampling whole days to keep fraud episodes together."""
    y = np.asarray(y)
    probability = np.asarray(probability)
    days = np.asarray(days)
    groups = [np.flatnonzero(days == day) for day in np.unique(days)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        sample = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[sample].sum():
            values.append(average_precision_score(y[sample], probability[sample]))
    if not values:
        raise ValueError("no bootstrap sample contained fraud")
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def rules_score(features) -> np.ndarray:
    """A hand-written rules baseline: points for common warning signs."""
    score = (
        2.0 * (features["small_count_1h"] >= 2)
        + 1.0 * (features["count_1h"] >= 3)
        + 1.0 * (features["amount_ratio"] >= 3)
        + 1.0 * (features["amount"] >= 200)
        + 1.0 * features["is_new_device"]
        + 1.0 * features["is_new_country"]
        + 0.5 * features["is_new_merchant"]
    )
    return np.asarray(score, dtype=float)

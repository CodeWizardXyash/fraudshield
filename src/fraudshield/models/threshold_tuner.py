"""Explore the precision-recall trade-off under different business costs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from fraudshield.models.evaluate import best_threshold, decision_metrics

DEFAULT_THRESHOLDS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9)


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    alerts: int
    precision: float
    recall: float
    fraud_value_recall: float
    cost_with_model: float
    cost_without_model: float
    cost_reduction: float

    def to_dict(self) -> dict:
        return asdict(self)


class ThresholdTuner:
    """Cost = review_cost * alerts + multiplier * value of missed fraud."""

    def __init__(self, review_cost: float = 5.0, missed_fraud_multiplier: float = 1.0) -> None:
        if not np.isfinite(review_cost) or review_cost < 0:
            raise ValueError("review_cost must be a non-negative number")
        if not np.isfinite(missed_fraud_multiplier) or missed_fraud_multiplier <= 0:
            raise ValueError("missed_fraud_multiplier must be a positive number")
        self.review_cost = review_cost
        self.missed_fraud_multiplier = missed_fraud_multiplier

    def _weighted(self, amounts) -> np.ndarray:
        return np.asarray(amounts, dtype=float) * self.missed_fraud_multiplier

    def evaluate(self, y, probability, amounts, threshold: float) -> ThresholdResult:
        """Metrics and cost at a given threshold."""
        metrics = decision_metrics(
            y, self._weighted(amounts), probability, threshold, self.review_cost
        )
        # Value recall is unchanged by the multiplier, which scales every fraud equally.
        return ThresholdResult(**metrics)

    def find_optimal(self, y, probability, amounts) -> ThresholdResult:
        """The cheapest threshold on this data.

        Choose it on validation data, then report it on later data with `evaluate`.
        """
        threshold = best_threshold(y, probability, self._weighted(amounts), self.review_cost)
        return self.evaluate(y, probability, amounts, threshold)

    def sweep(self, y, probability, amounts,
              thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> list[dict]:
        return [self.evaluate(y, probability, amounts, t).to_dict() for t in sorted(thresholds)]

    def report(self, y, probability, amounts, threshold: float | None = None) -> dict:
        """Full report. Without `threshold`, the optimum is chosen on this same data."""
        chosen = (self.find_optimal(y, probability, amounts) if threshold is None
                  else self.evaluate(y, probability, amounts, threshold))
        return {
            "review_cost": self.review_cost,
            "missed_fraud_multiplier": self.missed_fraud_multiplier,
            "pr_auc": float(average_precision_score(y, probability)),
            "optimal": chosen.to_dict(),
            "sweep": self.sweep(y, probability, amounts),
        }

    def print_comparison(self, y, probability, amounts, threshold: float | None = None) -> None:
        report = self.report(y, probability, amounts, threshold)
        print(f"{'threshold':>10}{'alerts':>9}{'precision':>11}{'recall':>9}{'cost':>13}")
        for row in [*report["sweep"], report["optimal"]]:
            mark = "  <- chosen" if row is report["optimal"] else ""
            print(f"{row['threshold']:>10.4f}{row['alerts']:>9}{row['precision']:>11.1%}"
                  f"{row['recall']:>9.1%}{row['cost_with_model']:>13,.2f}{mark}")

    def save_report(self, y, probability, amounts, path: Path,
                    threshold: float | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(y, probability, amounts, threshold), indent=2),
                        encoding="utf-8")

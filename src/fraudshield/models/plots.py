"""Report figures written after each training run."""

from __future__ import annotations

from pathlib import Path

import matplotlib
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_plots(y, probability, baseline, importances: dict, folder: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    for label, scores in (("model", probability), ("rules baseline", baseline)):
        precision, recall, _ = precision_recall_curve(y, scores)
        axis.step(recall, precision, where="post", label=label)
    axis.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test split)")
    axis.legend()
    _save(figure, folder / "precision_recall.png")

    figure, axis = plt.subplots(figsize=(6, 4))
    observed, predicted = calibration_curve(y, probability, n_bins=10, strategy="quantile")
    limit = max(predicted.max(), observed.max()) * 1.05
    axis.plot([0, limit], [0, limit], "--", color="grey", label="perfect")
    axis.plot(predicted, observed, marker="o", label="model")
    axis.set(xlabel="Mean predicted probability", ylabel="Observed fraud rate",
             title="Calibration (test split)")
    axis.legend()
    _save(figure, folder / "calibration.png")

    figure, axis = plt.subplots(figsize=(6, 5))
    ranked = sorted(importances.items(), key=lambda item: item[1])
    axis.barh([name for name, _ in ranked], [value for _, value in ranked])
    axis.set(xlabel="Drop in PR-AUC when shuffled", title="Feature importance (selection split)")
    _save(figure, folder / "feature_importance.png")

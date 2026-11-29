"""Chronological training pipeline: select, calibrate, threshold, test, register."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraudshield.config import Config
from fraudshield.features.store import CATEGORICAL_FEATURES, FEATURE_NAMES, build_features
from fraudshield.models import registry
from fraudshield.models.evaluate import (
    best_threshold,
    bootstrap_pr_auc,
    decision_metrics,
    ranking_metrics,
    rules_score,
)
from fraudshield.models.plots import save_plots
from fraudshield.monitoring.drift import reference_profile
from fraudshield.schema import validate_frame

log = logging.getLogger(__name__)


def candidates(seed: int) -> dict:
    """Unfitted candidate models. LightGBM joins only when it is installed."""
    numeric = [name for name in FEATURE_NAMES if name not in CATEGORICAL_FEATURES]
    models = {
        "logistic_regression": make_pipeline(
            ColumnTransformer([
                ("numeric", StandardScaler(), numeric),
                ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ]),
            LogisticRegression(max_iter=2000),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, n_jobs=1, random_state=seed
        ),
    }
    for name, leaves, iterations in (("hist_gb_shallow", 15, 200), ("hist_gb_deep", 63, 300)):
        models[name] = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=iterations,
            learning_rate=0.05,
            l2_regularization=1.0,
            min_samples_leaf=50,
            categorical_features=CATEGORICAL_FEATURES,
            early_stopping=False,
            random_state=seed,
        )
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        log.info("lightgbm is not installed; skipping that candidate")
    else:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=300, num_leaves=15, learning_rate=0.03, min_child_samples=50,
            reg_lambda=1.0, random_state=seed, n_jobs=1, verbose=-1,
        )
    return models


def split_slices(rows: int, config: Config) -> dict[str, slice]:
    """Chronological row ranges for a time-sorted dataset."""
    split = config.split
    a, b, c = (int(rows * f) for f in
               (split.train_end, split.selection_end, split.calibration_end))
    return {
        "train": slice(0, a),
        "selection": slice(a, b),
        "calibration": slice(b, c),
        "test": slice(c, rows),
    }


def data_fingerprint(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes()
                          ).hexdigest()


def train(frame: pd.DataFrame, config: Config, models_dir: Path, reports_dir: Path) -> dict:
    """Run the full pipeline and return the summary that is also written to metrics.json."""
    validate_frame(frame)
    features, store = build_features(frame)
    labels = frame["is_fraud"].to_numpy()
    amounts = frame["amount"].to_numpy()
    parts = split_slices(len(frame), config)
    for name, part in parts.items():
        if len(set(labels[part])) < 2:
            raise ValueError(f"the {name} split needs both fraud and legitimate transactions")
    x = {name: features.iloc[part] for name, part in parts.items()}
    y = {name: labels[part] for name, part in parts.items()}

    fitted, comparison = {}, {}
    for name, model in candidates(config.seed).items():
        fitted[name] = model.fit(x["train"], y["train"])
        scores = model.predict_proba(x["selection"])[:, 1]
        comparison[name] = float(average_precision_score(y["selection"], scores))
        log.info("%s: selection PR-AUC %.4f", name, comparison[name])
    algorithm = max(comparison, key=comparison.get)

    model = CalibratedClassifierCV(FrozenEstimator(fitted[algorithm]), method="sigmoid")
    model.fit(x["calibration"], y["calibration"])
    calibration_scores = model.predict_proba(x["calibration"])[:, 1]
    review_cost = config.cost.review_cost
    threshold = best_threshold(
        y["calibration"], calibration_scores, amounts[parts["calibration"]], review_cost
    )

    # The test split is used only from here on, for reporting.
    probability = model.predict_proba(x["test"])[:, 1]
    test = frame.iloc[parts["test"]]
    metrics = {
        **ranking_metrics(y["test"], probability),
        **decision_metrics(y["test"], test["amount"], probability, threshold, review_cost),
        "pr_auc_95ci": bootstrap_pr_auc(
            y["test"], probability, test["timestamp"].dt.date.astype(str), seed=config.seed
        ),
        "rules_baseline_pr_auc": float(
            average_precision_score(y["test"], rules_score(x["test"]))
        ),
    }
    if "scenario" in test.columns:
        flagged = pd.Series(probability >= threshold, index=test.index)
        fraud = test["is_fraud"] == 1
        recall = flagged[fraud].groupby(test.loc[fraud, "scenario"]).mean()
        metrics["recall_by_scenario"] = {k: float(v) for k, v in recall.items()}

    importance = permutation_importance(
        model, x["selection"], y["selection"], scoring="average_precision",
        n_repeats=3, random_state=config.seed,
    )
    importances = dict(zip(FEATURE_NAMES, map(float, importance.importances_mean), strict=True))

    # Drift is measured against recent, out-of-sample behaviour.
    reference = x["calibration"].assign(score=calibration_scores)
    bundle = {
        "model": model,
        "threshold": threshold,
        "profiles": {name: reference_profile(reference[name]) for name in reference.columns},
        "reference_values": x["train"].median().to_dict(),
        "feature_store": store,
    }
    summary = {
        "algorithm": algorithm,
        "features": FEATURE_NAMES,
        "threshold": threshold,
        "data_sha256": data_fingerprint(frame),
        "selection_pr_auc": comparison[algorithm],
        "selection_comparison": comparison,
        "splits": {
            name: [str(frame["timestamp"].iloc[part.start]),
                   str(frame["timestamp"].iloc[part.stop - 1])]
            for name, part in parts.items()
        },
        "test_metrics": metrics,
        "feature_importance": importances,
        "config": config.model_dump(),
    }
    version = registry.register(models_dir, bundle, summary)
    promoted, reason = registry.promote(models_dir, version, config.gate)
    summary.update(version=version, promoted=promoted, gate_reason=reason)

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_plots(y["test"], probability, rules_score(x["test"]), importances, reports_dir)
    return summary

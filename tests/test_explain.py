"""Tests for exact TreeSHAP explanations and service integration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator

from conftest import make_txn
from fraudshield.models.explain import compute_shap
from fraudshield.serving.service import ScoringService


def test_tree_shap_additivity_with_categoricals():
    rng = np.random.default_rng(7)
    n = 300
    x = pd.DataFrame(
        {
            "num_a": rng.normal(size=n),
            "num_b": rng.uniform(0, 10, size=n),
            "cat": rng.integers(0, 6, size=n).astype(float),
        }
    )
    y = ((x["num_a"] > 0.5) | (x["cat"] >= 4)).astype(int)
    clf = HistGradientBoostingClassifier(
        max_iter=15, max_leaf_nodes=7, categorical_features=["cat"], random_state=7
    ).fit(x, y)
    calibrated = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(x, y)

    for i in range(10):
        row = x.iloc[i : i + 1]
        base, shap_map, method = compute_shap(calibrated, row, ["num_a", "num_b", "cat"])
        assert method == "tree_shap"
        margin = float(clf.decision_function(row)[0])
        assert base + sum(shap_map.values()) == pytest.approx(margin, abs=1e-9)


def test_tree_shap_lightgbm_if_installed():
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(11)
    x = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = (x["a"] - x["b"] > 0).astype(int)
    clf = lgb.LGBMClassifier(n_estimators=10, num_leaves=7, random_state=11, verbose=-1).fit(x, y)
    base, shap_map, method = compute_shap(clf, x.iloc[:1], ["a", "b"])
    assert method == "tree_shap_lgbm"
    raw = float(clf.predict(x.iloc[:1], raw_score=True)[0])
    assert base + sum(shap_map.values()) == pytest.approx(raw, abs=1e-6)


def test_service_returns_shap_reasons_when_flagged(trained):
    service = ScoringService.from_registry(trained[0] / "models")
    # Normal history first, then a rapid card-testing burst from a new device/country.
    for i in range(5):
        service.score(make_txn(4900 + i, minutes=i * 60, customer_id="shap-cust"))
    for i in range(6):
        res = service.score(
            make_txn(
                5000 + i,
                minutes=500 + i * 0.5,
                customer_id="shap-cust",
                amount=1.5,
                merchant_id=f"M-digital_goods-{i:03d}",
                category="digital_goods",
                channel="online",
                device_id="new-dev",
                country="SG",
            )
        )
    assert res["decision"] == "review"
    assert res["explanation_method"] in {"tree_shap", "tree_shap_lgbm", "reference_sensitivity"}
    assert res["reasons"]
    assert "shap_value" in res["reasons"][0]
    assert res["reasons"][0]["shap_value"] > 0

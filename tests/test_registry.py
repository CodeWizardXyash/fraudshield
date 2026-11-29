import json

import pytest

from fraudshield.models import registry
from fraudshield.models.evaluate import NO_ALERTS, best_threshold
from fraudshield.models.train import candidates


def test_missing_champion_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="no champion"):
        registry.load_champion(tmp_path)


def test_library_mismatch_is_refused(tmp_path):
    version = registry.register(tmp_path, {}, {"algorithm": "x"})
    (tmp_path / registry.CHAMPION).write_text(version)
    path = tmp_path / version / registry.METADATA
    metadata = json.loads(path.read_text())
    metadata["libraries"]["numpy"] = "0.0.0"
    path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="numpy"):
        registry.load_champion(tmp_path)


def test_champion_pointer_cannot_leave_the_registry(tmp_path):
    (tmp_path / registry.CHAMPION).write_text("../elsewhere")
    with pytest.raises(RuntimeError, match="corrupted"):
        registry.load_champion(tmp_path)


def test_flags_nothing_when_review_costs_more_than_fraud():
    assert best_threshold([0, 1], [0.2, 0.9], [10.0, 10.0], 100.0) == NO_ALERTS


def test_core_candidates_are_always_available():
    expected = {"logistic_regression", "random_forest", "hist_gb_shallow", "hist_gb_deep"}
    assert expected <= set(candidates(0))

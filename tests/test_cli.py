import json

from fraudshield.cli import main


def test_tune_threshold_never_chooses_on_the_test_split(frame, trained, tmp_path):
    """Changing test labels must not move the chosen threshold."""
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    thresholds = []
    cut = int(len(frame) * 0.8)
    flipped = frame.copy()
    flipped.loc[flipped.index[cut:], "is_fraud"] = 1 - flipped["is_fraud"].iloc[cut:]
    for name, data in (("a", frame), ("b", flipped)):
        data.to_csv(tmp_path / f"{name}.csv", index=False)
        report = tmp_path / f"{name}.json"
        assert main([
            "tune-threshold", "--data", str(tmp_path / f"{name}.csv"), "--config", str(config),
            "--models", str(trained[0] / "models"), "--report", str(report),
        ]) == 0
        thresholds.append(json.loads(report.read_text())["optimal"]["threshold"])
    assert thresholds[0] == thresholds[1]

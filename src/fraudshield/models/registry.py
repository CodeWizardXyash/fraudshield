"""A small file-based model registry with integrity checks and a promotion gate.

Layout::

    <root>/<version>/model.joblib     pickled model bundle
    <root>/<version>/metadata.json    metrics, checksum and library versions
    <root>/CHAMPION                   name of the version that is served

Bundles are pickles: only load registries that you created yourself.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from importlib.metadata import version as library_version
from pathlib import Path

import joblib

from fraudshield.config import GateConfig

BUNDLE = "model.joblib"
METADATA = "metadata.json"
CHAMPION = "CHAMPION"
PINNED_LIBRARIES = ("numpy", "scikit-learn")
_VERSION_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    """Readers see either the old or the new content, never a partial file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _read_metadata(root: Path, version: str) -> dict:
    return json.loads((root / version / METADATA).read_text(encoding="utf-8"))


def register(root: Path, bundle: dict, metadata: dict) -> str:
    """Save a new version (not yet promoted) and return its name."""
    version = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / version
    folder.mkdir(parents=True)
    joblib.dump(bundle, folder / BUNDLE, compress=3)
    libraries = {name: library_version(name) for name in PINNED_LIBRARIES}
    # Models from optional libraries can only be unpickled where that library matches.
    if metadata.get("algorithm") == "lightgbm":
        libraries["lightgbm"] = library_version("lightgbm")
    record = {
        **metadata,
        "version": version,
        "bundle_sha256": _sha256(folder / BUNDLE),
        "libraries": libraries,
    }
    _write_atomic(folder / METADATA, json.dumps(record, indent=2))
    return version


def champion_version(root: Path) -> str | None:
    pointer = root / CHAMPION
    if not pointer.exists():
        return None
    version = pointer.read_text(encoding="utf-8").strip()
    if not _VERSION_NAME.match(version):
        raise RuntimeError("champion pointer is corrupted")
    return version


def promote(root: Path, version: str, gate: GateConfig) -> tuple[bool, str]:
    """Make `version` the champion if it passes the quality gate."""
    candidate = _read_metadata(root, version)
    score = candidate["selection_pr_auc"]
    if score < gate.min_pr_auc:
        return False, f"rejected: PR-AUC {score:.3f} is below the minimum {gate.min_pr_auc:.3f}"
    current = champion_version(root)
    if current:
        champion = _read_metadata(root, current)
        # Scores are only comparable when both models saw the same data.
        if champion["data_sha256"] == candidate["data_sha256"]:
            floor = champion["selection_pr_auc"] - gate.max_regression
            if score < floor:
                return False, f"rejected: PR-AUC {score:.3f} regresses below {floor:.3f}"
    _write_atomic(root / CHAMPION, version)
    return True, "promoted"


def load_champion(root: Path) -> tuple[dict, dict]:
    """Load the served bundle, refusing altered files or mismatched libraries."""
    version = champion_version(root)
    if version is None:
        raise RuntimeError(f"no champion model in {root}; run `fraudshield train` first")
    metadata = _read_metadata(root, version)
    path = root / version / BUNDLE
    if _sha256(path) != metadata["bundle_sha256"]:
        raise RuntimeError(f"checksum mismatch for model {version}")
    for name, expected in metadata["libraries"].items():
        installed = library_version(name)
        if installed != expected:
            raise RuntimeError(
                f"model {version} needs {name} {expected}, but {installed} is installed"
            )
    return joblib.load(path), metadata

"""Scoring logic, independent of the web framework."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from pathlib import Path

import pandas as pd

from fraudshield.features.store import FEATURE_NAMES, FeatureStore
from fraudshield.models import registry
from fraudshield.models.explain import compute_shap
from fraudshield.monitoring.drift import drift_report
from fraudshield.schema import Transaction

log = logging.getLogger(__name__)


class DuplicateConflictError(ValueError):
    """The same transaction_id was reused with a different payload."""


class ScoringService:
    def __init__(self, bundle: dict, metadata: dict, cache_size: int = 10_000,
                 window: int = 5_000) -> None:
        self.model = bundle["model"]
        self.threshold = bundle["threshold"]
        self.profiles = bundle["profiles"]
        self.reference = bundle["reference_values"]
        self.store = bundle["feature_store"]
        self.version = metadata["version"]
        self._seen: OrderedDict[str, tuple[Transaction, dict]] = OrderedDict()
        self._recent: deque = deque(maxlen=window)
        self._cache_size = cache_size
        self._lock = threading.Lock()

    @classmethod
    def from_registry(cls, root: str | Path, state_db: str | None = None) -> ScoringService:
        """Load champion model, optionally with SQLite-backed state persistence.

        When ``state_db`` is set, the in-memory FeatureStore is replaced with a
        SQLiteFeatureStore that writes through to the given database path.  On
        restart the service resumes from the persisted customer history instead
        of falling back to the training snapshot.
        """
        bundle, metadata = registry.load_champion(Path(root))
        if state_db:
            from fraudshield.features.sqlite_store import SQLiteFeatureStore

            # Persist training-time state; customers already in the database win.
            training_store: FeatureStore = bundle["feature_store"]
            sqlite_store = SQLiteFeatureStore(state_db)
            sqlite_store.seed(training_store.customers)
            bundle["feature_store"] = sqlite_store
            log.info(
                "using SQLite persistence at %s (%d customers loaded)",
                state_db, sqlite_store.customer_count(),
            )
        return cls(bundle, metadata)

    def score(self, txn: Transaction) -> dict:
        """Score and record one transaction. Retries of the same request are idempotent."""
        with self._lock:
            seen = (self._seen.get(txn.transaction_id)
                    or self.store.saved_response(txn.transaction_id))
            if seen:
                original, response = seen
                if original != txn:
                    raise DuplicateConflictError("transaction_id reused with a different payload")
                return {**response, "duplicate": True}
            features = self.store.compute(txn)
            probability, reasons, method = self._predict(features)
            response = {
                "transaction_id": txn.transaction_id,
                "fraud_probability": probability,
                "decision": "review" if probability >= self.threshold else "approve",
                "threshold": self.threshold,
                "reasons": reasons,
                "explanation_method": method,
                "model_version": self.version,
                "duplicate": False,
            }
            # Persist first: if this fails, nothing else records the request.
            self.store.record(txn, response, keep=self._cache_size)
            self._recent.append({**features, "score": probability})
            self._seen[txn.transaction_id] = (txn, response)
            if len(self._seen) > self._cache_size:
                self._seen.popitem(last=False)
            return response

    def _predict(self, features: dict) -> tuple[float, list[dict], str | None]:
        """Score one transaction and compute exact local SHAP reasons when flagged."""
        row = pd.DataFrame([features], columns=FEATURE_NAMES)
        probability = float(self.model.predict_proba(row)[:, 1][0])
        if probability < self.threshold:
            return probability, [], None
        _base, shap_map, method = compute_shap(self.model, row, FEATURE_NAMES, self.reference)
        ranked = sorted(
            ((val, f) for f, val in shap_map.items() if val > 0),
            reverse=True,
        )
        reasons = [
            {
                "feature": f,
                "value": features[f],
                "shap_value": round(val, 6),
                "impact": round(val, 6),
            }
            for val, f in ranked[:3]
        ]
        return probability, reasons, method

    def close(self) -> None:
        """Flush and release persistent state."""
        with self._lock:
            self.store.close()

    def drift(self, min_rows: int = 500) -> dict:
        with self._lock:
            rows = list(self._recent)
        if len(rows) < min_rows:
            return {"status": "insufficient_data", "rows": len(rows), "required": min_rows}
        return drift_report(self.profiles, pd.DataFrame(rows))

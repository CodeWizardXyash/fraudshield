"""Tests for SQLite-backed feature store persistence."""

import copy

import pytest

from conftest import make_txn
from fraudshield.features.sqlite_store import SQLiteFeatureStore
from fraudshield.features.store import FEATURE_NAMES
from fraudshield.serving.service import DuplicateConflictError, ScoringService


def test_sqlite_store_persists_across_instances(tmp_path):
    db = tmp_path / "state.db"

    # First instance: score and update two transactions
    store1 = SQLiteFeatureStore(db)
    txn1 = make_txn(0, minutes=0)
    txn2 = make_txn(1, minutes=5)
    store1.compute(txn1)
    store1.update(txn1)
    store1.compute(txn2)
    store1.update(txn2)
    assert store1.customer_count() == 1
    store1.close()

    # Second instance: should load persisted state
    store2 = SQLiteFeatureStore(db)
    assert store2.customer_count() == 1
    # A third transaction should see the history from the first two
    txn3 = make_txn(2, minutes=10)
    f3 = store2.compute(txn3)
    assert f3["count_1h"] == 2.0  # saw 2 previous transactions within the hour
    assert f3["history_length"] == 2.0
    store2.close()


def test_sqlite_store_multiple_customers(tmp_path):
    db = tmp_path / "multi.db"
    store = SQLiteFeatureStore(db)

    txn_a = make_txn(0, minutes=0, customer_id="alice")
    txn_b = make_txn(1, minutes=1, customer_id="bob")
    store.compute(txn_a)
    store.update(txn_a)
    store.compute(txn_b)
    store.update(txn_b)
    assert store.customer_count() == 2
    store.close()

    # Reload and verify both customers present
    store2 = SQLiteFeatureStore(db)
    assert store2.customer_count() == 2
    store2.close()


def test_sqlite_features_match_memory_store(tmp_path):
    """SQLite store should produce identical features to the in-memory store."""
    from fraudshield.features.store import FeatureStore

    db = tmp_path / "parity.db"
    mem = FeatureStore()
    sql = SQLiteFeatureStore(db)

    txns = [make_txn(i, minutes=i * 5) for i in range(10)]
    for txn in txns:
        f_mem = mem.compute(txn)
        f_sql = sql.compute(txn)
        for key in FEATURE_NAMES:
            assert f_mem[key] == pytest.approx(f_sql[key]), f"mismatch on {key}"
        mem.update(txn)
        sql.update(txn)
    sql.close()


def test_sqlite_store_idempotent_update(tmp_path):
    """Updating the same customer twice should work (upsert, not insert)."""
    db = tmp_path / "upsert.db"
    store = SQLiteFeatureStore(db)
    txn1 = make_txn(0, minutes=0)
    txn2 = make_txn(1, minutes=5)
    store.compute(txn1)
    store.update(txn1)
    store.compute(txn2)
    store.update(txn2)
    assert store.customer_count() == 1  # same customer, upserted
    store.close()


def test_retry_after_restart_is_not_counted_twice(trained, tmp_path):
    db = str(tmp_path / "state.db")
    txn = make_txn(0, customer_id="restart")
    first_service = ScoringService.from_registry(trained[0] / "models", state_db=db)
    first = first_service.score(txn)
    first_service.close()

    service = ScoringService.from_registry(trained[0] / "models", state_db=db)
    retry = service.score(txn)
    assert retry == {**first, "duplicate": True}
    assert service.store.customers["restart"].count == 1
    with pytest.raises(DuplicateConflictError):
        service.score(make_txn(0, customer_id="restart", amount=999))
    service.close()


def test_training_history_is_persisted_on_first_start(trained, tmp_path):
    db = tmp_path / "state.db"
    service = ScoringService.from_registry(trained[0] / "models", state_db=str(db))
    seeded = len(service.store.customers)
    service.close()
    store = SQLiteFeatureStore(db)
    assert seeded > 0
    assert store.customer_count() == seeded
    store.close()


def test_only_recent_responses_are_kept(tmp_path):
    store = SQLiteFeatureStore(tmp_path / "state.db")
    for i in range(5):
        store.record(make_txn(i, minutes=i), {"n": i}, keep=2)
    assert [store.saved_response(f"t{i}") is not None for i in range(5)] == [
        False, False, False, True, True,
    ]
    store.close()


@pytest.mark.parametrize("known_customer", [False, True])
def test_failed_write_leaves_state_unchanged(tmp_path, known_customer):
    store = SQLiteFeatureStore(tmp_path / "state.db")
    if known_customer:
        store.record(make_txn(0), {}, keep=10)
    before = copy.deepcopy(store.customers)
    # An unserialisable response fails after the state row has been written.
    with pytest.raises(TypeError):
        store.record(make_txn(1, minutes=5), {"bad": object()}, keep=10)
    assert store.customers == before
    assert store.customer_count() == int(known_customer)
    assert store.saved_response("t1") is None
    store.close()

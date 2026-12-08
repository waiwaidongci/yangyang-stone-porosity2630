"""Focused checks for high-porosity (censored) coupon review.

The engineering brief: reads that stop at the 55 cap are true-porosity >= 55 but
must not pass the saturation-bench gate at zero error; every coupon in the batch
must keep an estimate and a disposition; re-importing in a different order keeps
all ids; re-running the same batch must not mint a new document.
"""
import sys
import types

# This environment ships psycopg but not psycopg_pool; service modules import the
# pool at module load. Provide a minimal stand-in so pure-domain tests can import.
if "psycopg_pool" not in sys.modules:
    stub = types.ModuleType("psycopg_pool")
    stub.ConnectionPool = type("ConnectionPool", (), {"__init__": lambda self, *a, **k: None})
    stub.PoolTimeout = type("PoolTimeout", (Exception,), {})
    sys.modules["psycopg_pool"] = stub

import numpy as np
import pytest

from src.domain.algorithm import evaluate
from src.domain.contract import Parameters, READING_CAP_PCT
from src.domain.decision import handoff, meets
from src.services.datasets import prepare
from src.domain.fixture import sample_rows
from src.schemas.datasets import DatasetInput


def batch_with_high(high=20, routine=100, seed=3):
    rows = sample_rows()[:routine]
    rng = np.random.default_rng(seed)
    for i in range(high):
        rows.append({
            "id": f"high-{i:03d}",
            "dry_density": float(rng.uniform(1.6, 2.0)),
            "echo_speed": float(rng.uniform(1800, 2400)),
            "capillary_rate": float(rng.uniform(8.5, 11.5)),
            "fissure_mm": float(rng.uniform(1.0, 1.8)),
            "porosity_pct": READING_CAP_PCT,
        })
    return rows


def test_capped_coupons_are_censored_and_never_dispatch():
    rows = batch_with_high()
    result = evaluate(rows, Parameters())
    records = result["records"]
    assert len(records) == len(rows)
    assert {record["id"] for record in records} == {row["id"] for row in rows}
    censored = [record for record in records if record["censored"]]
    assert len(censored) == 20
    for record in censored:
        assert record["reading_state"] == "at_cap"
        assert record["disposition"] == "repeat_capillary_measurement"
        assert record["review"] is True


def test_censored_coupons_do_not_pass_gate_at_zero_error():
    rows = batch_with_high()
    result = evaluate(rows, Parameters())
    decision = handoff(result)
    # Gate is scored only on uncensored reference coupons.
    assert decision["basis"]["excluded_censored"] == 20
    assert decision["basis"]["scoring_policy"] == "exclude_censored"
    assert decision["censoring"]["count"] == 20
    # Censored coupons are removed from the routine release; still present for re-measurement.
    assert decision["release_scope"]["censored_total"] == 20
    assert set(decision["release_scope"]["repeat_ids"]) == {f"high-{i:03d}" for i in range(20)}
    assert not (set(decision["release_scope"]["routine_ids"]) & set(decision["release_scope"]["repeat_ids"]))
    # All uncensored coupons keep flowing to dispatch/inspect.
    assert len(decision["release_scope"]["routine_ids"]) + len(decision["release_scope"]["inspect_ids"]) == 100


def test_every_coupon_has_estimate_and_disposition_including_import_order():
    rows = batch_with_high()
    forward = evaluate(rows, Parameters())["records"]
    shuffled = list(rows)
    np.random.default_rng(9).shuffle(shuffled)
    backward = evaluate(shuffled, Parameters())["records"]
    assert len(forward) == len(backward) == len(rows)
    assert [r["id"] for r in backward] == [row["id"] for row in shuffled]
    estimates_forward = {r["id"]: r["estimated_porosity_pct"] for r in forward}
    estimates_backward = {r["id"]: r["estimated_porosity_pct"] for r in backward}
    assert estimates_forward == estimates_backward
    for record in forward:
        assert "estimated_porosity_pct" in record
        assert record["disposition"] in {"routine", "inspect", "repeat_capillary_measurement"}


def test_decision_basis_is_readable_after_handoff():
    rows = batch_with_high()
    decision = handoff(evaluate(rows, Parameters()))
    basis = meets({"handoff": decision})
    assert basis["metric"] == "holdout_mae"
    assert basis["reading_cap_pct"] == 55.0
    assert basis["censoring_policy"] == "exclude_censored"
    assert basis["excluded_censored"] == 20


def test_capped_readings_are_same_batch_regardless_of_row_order():
    rows = batch_with_high()
    _, forward = prepare(DatasetInput(name="batch-a23", rows=rows))
    _, backward = prepare(DatasetInput(name="batch-a23", rows=list(reversed(rows))))
    assert forward == backward


def test_reusing_same_batch_parameters_fingerprints_identically():
    # A re-run must map to the same document; the unique (dataset, fingerprint) index
    # is what stops a new row from being minted, whatever the caller's idempotency key.
    from src.services.runs import fingerprint

    assert fingerprint("ds-1", {"meta_alpha": 2.0}) == fingerprint("ds-1", {"meta_alpha": 2.0})
    assert fingerprint("ds-1", {"meta_alpha": 2.0}) != fingerprint("ds-1", {"meta_alpha": 3.0})

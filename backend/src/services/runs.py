"""Submit a calculation; re-submitting the same batch reuses its existing document."""
import hashlib
import json

from src.cache import wake_worker
from src.database import pool
from src.errors import Problem
from src.models import audit, datasets, runs


def fingerprint(dataset_id, parameters):
    """Same batch + same parameters must map to one run document, whatever the key."""
    return hashlib.sha256(
        json.dumps(
            {"dataset_id": str(dataset_id), "parameters": parameters},
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode(),
    ).hexdigest()


def submit(data, actor_id, key):
    signature = fingerprint(data.dataset_id, data.parameters.model_dump())
    created = False
    with pool.connection() as conn:
        if datasets.retrieve(conn, data.dataset_id) is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        run, created = runs.enqueue(conn, data, actor_id, key, signature)
        if run is None:
            # Same batch submitted concurrently: the unique fingerprint picks one document.
            run, created = runs.enqueue(conn, data, actor_id, key, signature)
        if run["dataset_id"] != data.dataset_id or run["parameters"] != data.parameters.model_dump():
            raise Problem(409, "request_key_conflict", "Use a different idempotency key for this run.")
        if created:
            audit.record(conn, actor_id, "run.queued", run["id"], {"dataset_id": str(data.dataset_id)})
    if created:
        wake_worker()
    return run


def detail(run_id):
    with pool.connection() as conn:
        run = runs.retrieve(conn, run_id)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    return run


def list_runs(state, limit, offset):
    with pool.connection() as conn:
        return runs.latest(conn, state.value if state else None, limit, offset)

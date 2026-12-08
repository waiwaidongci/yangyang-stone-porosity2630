import json
import logging

from src.database import pool
from src.domain import algorithm, decision
from src.domain.contract import Parameters
from src.models import audit, datasets, runs


logger = logging.getLogger(__name__)


def process_one():
    with pool.connection() as conn:
        job = runs.claim(conn)
        if job is None:
            return False
        dataset = datasets.retrieve(conn, job["dataset_id"])
    report = None
    failure = None
    try:
        parameters = Parameters.model_validate(job["parameters"])
        result = algorithm.evaluate(dataset["rows"], parameters)
        records = result["records"]
        if not records or any(set(record) != set(records[0]) for record in records):
            raise ValueError("Calculation returned inconsistent output rows.")
        # 整批每片都要有记录：片号集合必须与导入时完全一致，乱序导入也不丢片。
        expected = {row["id"] for row in dataset["rows"]}
        if {record["id"] for record in records} != expected:
            raise ValueError("Every imported coupon must receive an estimate and a disposition.")
        handoff = decision.handoff(result)
        report = {
            "dataset_sha256": dataset["checksum"],
            "observations": dataset["row_count"],
            "metrics": result["metrics"],
            "diagnostics": result["diagnostics"],
            "handoff": handoff,
            "decision_basis": handoff["basis"],
            "artifact": {"columns": list(records[0]), "records": records},
        }
        json.dumps(report, allow_nan=False)
    except ValueError as error:
        failure = str(error)[:300]
        report = None
    except Exception:
        logger.exception("Run %s failed", job["id"])
        failure = "Calculation failed. Review the runtime log and submit a new run."
        report = None
    with pool.connection() as conn:
        saved = runs.finish(conn, job["id"], job["claim_token"], report, failure)
        if saved:
            audit.record(conn, job["created_by"], "run.failed" if failure else "run.succeeded", job["id"], {"attempt": job["attempts"]})
    return True

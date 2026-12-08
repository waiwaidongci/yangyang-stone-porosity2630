import csv
import io

from src.database import pool
from src.domain.contract import CENSORED_READING, PRIMARY_OUTPUT, RESOURCE
from src.enums import Verdict
from src.errors import Problem
from src.models import reviews, runs


def publication(run_id):
    with pool.connection() as conn:
        run = runs.retrieve(conn, run_id)
        if run is None:
            raise Problem(404, "run_missing", "Run was not found.")
        review = reviews.retrieve(conn, run_id)
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "release_not_approved", "Publication requires reviewer approval.")
    handoff = run["report"]["handoff"]
    # Reports saved before the censoring rework carry no basis; fall back to the rule fields.
    basis = handoff.get("basis") or {
        "rule": {key: handoff[key] for key in ("metric", "operator", "threshold", "success_action", "fallback_action")},
        "observed": handoff["observed"],
        "reading_cap_pct": None,
        "censoring_policy": "not_recorded",
    }
    return {
        "release_id": run_id,
        "resource": RESOURCE,
        "dataset_id": run["dataset_id"],
        "dataset_sha256": run["report"]["dataset_sha256"],
        "handoff": handoff,
        "decision_basis": basis,
        "diagnostics": run["report"]["diagnostics"],
        "artifact": run["report"]["artifact"],
        "review": review,
    }


def render_csv(release):
    artifact = release["artifact"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=artifact["columns"])
    writer.writeheader()
    for row in artifact["records"]:
        # Untrusted sample IDs and categories must not become spreadsheet formulas.
        safe = {
            key: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value
            for key, value in row.items()
        }
        writer.writerow(safe)
    return buffer.getvalue()


def disposition(row):
    """Censored coupons are never released as routine; they must be re-measured."""
    if row.get("censored") or row.get("reading_state") == CENSORED_READING:
        return "repeat_capillary_measurement"
    return "inspect" if row["review"] else "routine"


def artifact_slice(run_id, mode, limit, offset):
    """Read a release's lineage and matching rows in their published order."""
    release = publication(run_id)
    artifact = release["artifact"]
    rows = artifact["records"]
    censored = [row for row in rows if row.get("censored")]
    scored = [row for row in rows if not row.get("censored")]
    if mode == "review":
        rows = [row for row in scored if row["review"]]
    elif mode == "routine":
        rows = [row for row in scored if not row["review"]]
    return release, artifact["columns"], rows, censored, rows[offset:offset + limit]


def view_metadata(release, total, offset):
    basis = release["decision_basis"]
    return {"run_id": release["release_id"], "dataset_sha256": release["dataset_sha256"],
            "action": release["handoff"]["action"], "total": total, "offset": offset,
            "decision_basis": basis, "reading_cap_pct": basis["reading_cap_pct"],
            "censoring_policy": basis["censoring_policy"]}


def workflow_view(run_id, mode, limit, offset, selecting):
    """Expose an approved prediction as a bounded worklist for the receiving shift."""
    release, _, rows, censored, page = artifact_slice(run_id, mode, limit, offset)
    all_records = release["artifact"]["records"]
    if selecting and selecting != PRIMARY_OUTPUT:
        raise Problem(422, "invalid_work_plan_field", "Use this workflow's primary result for work planning.")
    inspect = sum(1 for row in all_records if not row.get("censored") and disposition(row) == "inspect")
    routine = sum(1 for row in all_records if not row.get("censored") and disposition(row) == "routine")
    return {**view_metadata(release, len(rows), offset), "estimate_field": PRIMARY_OUTPUT,
            "inspect_total": inspect, "routine_total": routine,
            "repeat_total": len(censored),
            "censored_ids": [row["id"] for row in censored],
            "items": [{"id": row["id"], "estimate": row[PRIMARY_OUTPUT],
                       "censored": bool(row.get("censored")),
                       "disposition": disposition(row)} for row in page]}

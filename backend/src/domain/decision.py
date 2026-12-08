"""Handoff criterion for 石材切片开放孔隙率外推.

门槛只对未删失读数计分：读数停在量程顶的样片，真实孔隙率只会更高，不能把
55 当作真值去算「零误差」。这类高孔隙片一律记为下界估计、转复测复核车道，
不进入饱水岗的合格放行；其余样片照常发料。复核依据随报告落盘，交班可回读。
"""
from src.domain.contract import CENSORED_READING, READING_CAP_PCT


RULE = {"metric": 'holdout_mae', "operator": '<=', "threshold": 3.5,
        "success_action": 'assign_saturation_bench', "fallback_action": 'repeat_capillary_measurement'}

CENSORING = {
    "reading_cap_pct": READING_CAP_PCT,
    "reading_state": CENSORED_READING,
    "scoring": 'exclude_censored',
    "disposition": 'repeat_capillary_measurement',
    "pass_as_zero_error": False,
    "reason": 'A reading at the cap only lower-bounds true porosity; it cannot be scored as an exact value.',
}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    records = result["records"]
    censored = [row for row in records if row["censored"]]
    scored = [row for row in records if not row["censored"]]
    eligible = value <= RULE["threshold"]
    basis = {
        "rule": RULE,
        "observed": value,
        "scored_holdout": result["metrics"].get("scored_holdout"),
        "censored_holdout": result["metrics"].get("censored_holdout", 0),
        "scored_records": len(scored),
        "excluded_censored": len(censored),
        "reading_cap_pct": READING_CAP_PCT,
        "censoring_policy": CENSORING["scoring"],
        "scoring_policy": CENSORING["scoring"],
        "eligibility_scope": 'uncensored_reference_population',
    }
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "basis": basis,
        "censoring": {
            **CENSORING,
            "count": len(censored),
            "ids": [row["id"] for row in censored],
        },
        "release_scope": {
            "scored_total": len(scored),
            "censored_total": len(censored),
            "routine_ids": [row["id"] for row in scored if not row["review"]],
            "inspect_ids": [row["id"] for row in scored if row["review"]],
            "repeat_ids": [row["id"] for row in censored],
        },
        "review_ids": [row["id"] for row in records if row["review"]],
    }


def meets(report):
    """Read the recorded decision basis back for a shift handover."""
    basis = report["handoff"]["basis"]
    return {
        "eligible": report["handoff"]["eligible"],
        "action": report["handoff"]["action"],
        "basis": basis,
        "metric": basis["rule"]["metric"],
        "operator": basis["rule"]["operator"],
        "threshold": basis["rule"]["threshold"],
        "observed": basis["observed"],
        "reading_cap_pct": basis["reading_cap_pct"],
        "censoring_policy": basis["censoring_policy"],
        "excluded_censored": basis["excluded_censored"],
    }

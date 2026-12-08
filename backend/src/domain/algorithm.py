"""Stack a linear physical baseline with a nonlinear saturation estimator.

参考读数在 55 处右删失：读数等于量程顶的样片真实孔隙率只会更高。若把 55
当作真值，高孔隙片会以近乎零误差进入指标，整批门槛被虚高读数放行。这里把
删失片从连续标定集和误差指标中剔除，改由模型外推并用量程顶兜底给出下界
估计，同时强制进入复测复核车道，使高孔隙片无法以 0 误差通过饱水岗。

每片样片都会返回估值、基模型分歧和去向，而不只是留出集里的那一小部分。
拟合顺序按片号固定，因此同一批观测无论以什么行序导入，估值与去向都一致。
"""
import numpy as np
from sklearn.ensemble import StackingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.domain.contract import CENSORED_READING, OBSERVED_READING, READING_CAP_PCT
from src.domain.numeric import matrix, number


FIELDS = ("dry_density", "echo_speed", "capillary_rate", "fissure_mm")
REPEAT_DISAGREEMENT = 2.7
PRIORITY_POROSITY = 28.0


def reading_states(rows):
    return [
        CENSORED_READING if value >= READING_CAP_PCT else OBSERVED_READING
        for value in matrix(rows, ["porosity_pct"]).ravel()
    ]


def _models(alpha):
    linear = make_pipeline(StandardScaler(), Ridge(alpha=1.4))
    local = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance"))
    stacked = StackingRegressor(
        estimators=[("linear", linear), ("local", local)],
        final_estimator=Ridge(alpha=alpha),
        cv=KFold(n_splits=5, shuffle=True, random_state=36),
        n_jobs=1,
    )
    return linear, local, stacked


def evaluate(rows, params):
    # Fixed fitting order by coupon id: import order cannot change estimates.
    ordered = sorted(rows, key=lambda row: row["id"])
    readings = matrix(ordered, FIELDS)
    pore_space = matrix(ordered, ["porosity_pct"]).ravel()
    states = reading_states(ordered)
    censored = pore_space >= READING_CAP_PCT
    observed = ~censored

    # 连续标定与误差指标只用未删失读数；55 不是删失片的真值。
    usable = np.flatnonzero(observed)
    if len(usable) < 12:
        raise ValueError("At least twelve uncensored observations are required")
    if np.ptp(pore_space[observed]) < 1:
        raise ValueError("Reference porosity must span at least one percentage point.")
    train_index, test_index = train_test_split(usable, test_size=0.25, random_state=51)

    linear, local, model = _models(params.meta_alpha)
    model.fit(readings[train_index], pore_space[train_index])
    linear.fit(readings[train_index], pore_space[train_index])
    local.fit(readings[train_index], pore_space[train_index])

    linear_holdout = linear.predict(readings[test_index])
    local_holdout = local.predict(readings[test_index])
    combined = np.clip(model.predict(readings[test_index]), 0, 100)
    disagreement = np.abs(linear_holdout - local_holdout)

    # 全体样片的堆叠估值，删失片用量程顶兜底成下界。
    fitted = np.clip(model.predict(readings), 0, 100)
    estimates = np.where(censored, np.maximum(fitted, READING_CAP_PCT), fitted)
    base_difference = np.abs(linear.predict(readings) - local.predict(readings))
    base_difference[test_index] = disagreement

    records = [
        _record(row, index, estimate, pore_space, states, censored, base_difference, test_index)
        for index, (row, estimate) in enumerate(zip(ordered, estimates))
    ]
    # Return in import order, complete: every coupon keeps its id and disposition.
    by_id = {record["id"]: record for record in records}
    return {
        "metrics": {
            "holdout_mae": number(mean_absolute_error(pore_space[test_index], combined)),
            "linear_only_mae": number(mean_absolute_error(pore_space[test_index], linear_holdout)),
            "neighbors_only_mae": number(mean_absolute_error(pore_space[test_index], local_holdout)),
            "repeat_measurements": int(np.count_nonzero(disagreement >= REPEAT_DISAGREEMENT)),
            "scored_holdout": int(len(test_index)),
            "censored_measurements": int(np.count_nonzero(censored)),
        },
        "diagnostics": {
            "base_meta_weights": dict(zip(("linear", "local"), map(number, model.final_estimator_.coef_))),
            "meta_intercept": number(model.final_estimator_.intercept_),
            "out_of_fold_splits": 5,
            "repeat_above_difference_pct": REPEAT_DISAGREEMENT,
            "priority_at_porosity_pct": PRIORITY_POROSITY,
            "reading_cap_pct": READING_CAP_PCT,
        },
        "records": [by_id[row["id"]] for row in rows],
    }


def _record(row, index, estimate, pore_space, states, censored, base_difference, test_index):
    censored_row = bool(censored[index])
    difference = number(base_difference[index])
    if censored_row or difference >= REPEAT_DISAGREEMENT:
        lane = "repeat_capillary"
        disposition = "repeat_capillary_measurement"
    elif estimate >= PRIORITY_POROSITY:
        lane = "priority_saturation"
        disposition = "inspect"
    else:
        lane = "routine_saturation"
        disposition = "routine"
    return {
        "id": row["id"],
        "estimated_porosity_pct": number(estimate),
        "measured_porosity_pct": number(pore_space[index]),
        "base_disagreement_pct": difference,
        "reading_state": states[index],
        "censored": censored_row,
        "holdout": index in test_index,
        "bench_lane": lane,
        "disposition": disposition,
        "review": disposition != "routine",
    }

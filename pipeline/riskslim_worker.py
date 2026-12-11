"""Solve one RiskSLIM problem for pipeline/card.py, in the RiskSLIM environment (Python 3.12, NumPy 1.26,
CPLEX from PyPI, RiskSLIM's source at commit b767a5e; see the README):

    <RiskSLIM env>/bin/python pipeline/riskslim_worker.py <problem dir>

The problem dir holds problem.json and data.npz; result.json is written next to them. Only numpy, cplex
and RiskSLIM are imported here. RiskSLIM's own code is not modified.

How FasterRisk's point size is imposed. A card says risk = sigmoid((intercept + points . x) / m), with
integer points and an integer intercept in points. RiskSLIM fits sigmoid(sum of integer coefficients x
columns), so the feature columns are divided by m. RiskSLIM requires its "(Intercept)" column to be all
ones, which would put the intercept on whole log-odds steps; so RiskSLIM's own intercept is fixed at 0
and the intercept in points is a constant column 1/m ("offset_points") with bounds INTERCEPT_RANGE.

That column must behave like an intercept: it must never trade off against a real feature. RiskSLIM
cannot leave it unpenalized: only its own "(Intercept)" may be (its support indicator is deleted), and
giving another variable c0 = 0 breaks RiskSLIM's callback, which assumes one penalty per support
indicator. So the column keeps the default penalty, and its support indicator is fixed at 1 after
setup: every card then pays the same 1e-6 for it in the search, a constant that shifts every objective
equally and changes no choice between cards (tests/test_card.py checks this against brute force, with a
zero and a nonzero intercept). RiskSLIM's reported objective is recomputed from the coefficients
afterwards, so it shows that 1e-6 only when the intercept is nonzero.
RiskSLIM always adds its L0 constraint (include_auxillary_variable_for_L0_norm defaults to True) over
all support indicators, with the limit min(L0_max, number of penalized variables); the column fills one
slot, so L0_max is k + 1, and an added constraint keeps the real features to at most k. When the
shortlist has d <= k features, L0_max is d + 1 instead (RiskSLIM's setup does not accept more than
the number of penalized variables), so every feature is still allowed and the size limit simply does
not bind; pipeline/card.py logs that case so it can be reported.

"One memory version per concept" is another added constraint per group: the group's support indicators
sum to at most 1. Both are added to RiskSLIM's MIP after setup_lattice_cpa, as in RiskSLIM's
examples/ex_03_constraints.py, and, as there, the rounding, polishing, chained-update and initialization
heuristics are off, since they do not see added constraints.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

OFFSET = "offset_points"


def main(problem_dir):
    d = Path(problem_dir)
    spec = json.loads((d / "problem.json").read_text())
    arrays = np.load(d / "data.npz")
    src = Path(spec["riskslim_src"])
    sys.path[:0] = [str(src), str(src / "riskslim" / "loss_functions")]
    import cplex
    import riskslim

    m, features, k = float(spec["multiplier"]), list(spec["features"]), int(spec["k"])
    X = np.asarray(arrays["X"], float)
    n = X.shape[0]
    names = ["(Intercept)", OFFSET] + features
    data = {"X": np.column_stack([np.ones(n), np.full(n, 1.0 / m), X / m]),
            "Y": np.where(np.asarray(arrays["y"]) == 1, 1.0, -1.0).reshape(-1, 1),
            "variable_names": names, "outcome_name": "malicious", "sample_weights": np.ones(n)}
    lo, hi = spec["intercept_range"]
    coef_set = riskslim.CoefficientSet(variable_names=names, lb=[0, int(lo)] + spec["lb"],
                                       ub=[0, int(hi)] + spec["ub"], sign=0)
    # RiskSLIM's setup indexes the penalties by L0_max, so it may not exceed the penalized variables (d + 1)
    constraints = {"L0_min": 0, "L0_max": min(k, len(features)) + 1, "coef_set": coef_set}
    settings = {"c0_value": 1e-6, "w_pos": 1.0, "max_runtime": float(spec["time_limit"]),
                "max_tolerance": np.finfo("float").eps, "display_cplex_progress": False,
                "loss_computation": "fast", "drop_variables": False,
                "round_flag": False, "polish_flag": False, "chained_updates_flag": False,
                "initialization_flag": False, "add_cuts_at_heuristic_solutions": True,
                "cplex_randomseed": 0, "cplex_mipemphasis": 0}

    t0 = time.time()
    mip_objects = riskslim.setup_lattice_cpa(data, constraints, settings)
    mip = mip_objects["mip"]
    mip.variables.set_lower_bounds(f"alpha_{names.index(OFFSET)}", 1.0)   # the intercept's slot, always taken
    alpha = lambda j: f"alpha_{names.index(features[j])}"  # noqa: E731  (RiskSLIM's naming, as in ex_03)
    mip.linear_constraints.add(names=["at_most_k_features"],
                               lin_expr=[cplex.SparsePair(ind=[alpha(j) for j in range(len(features))],
                                                          val=[1.0] * len(features))],
                               senses="L", rhs=[float(k)])
    for g, group in enumerate(spec["groups"]):
        mip.linear_constraints.add(names=[f"one_version_{g}"],
                                   lin_expr=[cplex.SparsePair(ind=[alpha(j) for j in group], val=[1.0] * len(group))],
                                   senses="L", rhs=[1.0])
    mip_objects["mip"] = mip
    model_info, mip_info, lcpa_info = riskslim.finish_lattice_cpa(data, constraints, mip_objects, settings)

    sol = np.asarray(model_info["solution"], float)
    out = {"intercept": float(sol[names.index(OFFSET)]),
           "points": {f: float(sol[names.index(f)]) for f in features},
           "status": mip_info["risk_slim_mip"].solution.get_status_string(),
           "gap": float(model_info.get("optimality_gap", float("nan"))),
           "loss": float(model_info.get("loss_value", float("nan"))),
           "objective": float(model_info.get("objective_value", float("nan"))),
           "run_time_s": round(time.time() - t0, 2),
           "nodes": int(model_info.get("nodes_processed", -1)),
           "cuts": int(lcpa_info.get("n_cuts", -1)) if isinstance(lcpa_info, dict) else -1}
    (d / "result.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])

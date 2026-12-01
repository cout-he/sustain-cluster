"""Solve and independently validate bounded binary linear programs."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
import time


@dataclass(frozen=True)
class ConstraintRow:
    coefficients: tuple[tuple[int, float], ...]
    lower: float
    upper: float


@dataclass(frozen=True)
class SolverResult:
    backend: str
    status: str
    selection: tuple[int, ...] | None
    n_variables: int
    n_constraints: int
    elapsed_s: float
    mip_gap: float | None
    reason: str | None


@dataclass(frozen=True)
class _Attempt:
    status: str
    values: Sequence[float] | None = None
    mip_gap: float | None = None
    reason: str | None = None


def _validated_selection(values, n_variables, rows):
    if len(values) != n_variables:
        return None
    integer_tolerance = 1e-6
    binary = []
    for value in values:
        if math.isclose(value, 0.0, abs_tol=integer_tolerance):
            binary.append(0)
        elif math.isclose(value, 1.0, abs_tol=integer_tolerance):
            binary.append(1)
        else:
            return None

    for row in rows:
        value = math.fsum(weight for col, weight in row.coefficients if binary[col])
        if value < row.lower - 1e-6 or value > row.upper + 1e-6:
            return None
    return tuple(col for col, selected in enumerate(binary) if selected)


def _solve_highs(costs, rows, time_limit_s, mip_rel_gap):
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except (ImportError, OSError) as error:
        return _Attempt("unavailable", reason=f"HiGHS could not be imported: {error}")

    row_indices, col_indices, weights = [], [], []
    for row_index, row in enumerate(rows):
        for col, weight in row.coefficients:
            row_indices.append(row_index)
            col_indices.append(col)
            weights.append(weight)

    matrix = coo_matrix((weights, (row_indices, col_indices)), shape=(len(rows), len(costs))).tocsc()
    constraints = LinearConstraint(matrix, [row.lower for row in rows], [row.upper for row in rows]) if rows else None
    try:
        result = milp(
            np.asarray(costs),
            integrality=np.ones(len(costs), dtype=int),
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"time_limit": time_limit_s, "mip_rel_gap": mip_rel_gap},
        )
    except (RuntimeError, ValueError) as error:
        return _Attempt("error", reason=f"HiGHS failed: {error}")
    status = {0: "optimal", 1: "limit", 2: "infeasible"}.get(result.status, "error")
    return _Attempt(status, result.x, getattr(result, "mip_gap", None), None if status == "optimal" else result.message)


@lru_cache(maxsize=1)
def _gurobi_environment():
    import gurobipy as gp

    environment = gp.Env(empty=True)
    environment.setParam("OutputFlag", 0)
    try:
        environment.start()
    except gp.GurobiError:
        environment.dispose()
        raise
    return environment


def _solve_gurobi(costs, rows, time_limit_s, mip_rel_gap):
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except (ImportError, OSError) as error:
        return _Attempt("unavailable", reason=f"Gurobi could not be imported: {error}")

    try:
        environment = _gurobi_environment()
        with gp.Model(env=environment) as model:
            model.Params.TimeLimit = time_limit_s
            model.Params.MIPGap = mip_rel_gap
            model.Params.IntFeasTol = 1e-8
            model.Params.FeasibilityTol = 1e-7
            variables = list(model.addVars(len(costs), vtype=GRB.BINARY).values())
            model.setObjective(gp.LinExpr(list(costs), variables), GRB.MINIMIZE)
            for row in rows:
                lhs = gp.LinExpr([weight for _, weight in row.coefficients], [variables[col] for col, _ in row.coefficients])
                if row.lower == row.upper:
                    model.addConstr(lhs == row.lower)
                elif row.lower == -math.inf and row.upper < math.inf:
                    model.addConstr(lhs <= row.upper)
                elif row.upper == math.inf and row.lower > -math.inf:
                    model.addConstr(lhs >= row.lower)
                elif row.lower > -math.inf and row.upper < math.inf:
                    model.addRange(lhs, row.lower, row.upper)
            model.optimize()

            code = model.Status
            if code == GRB.OPTIMAL:
                return _Attempt("optimal", model.getAttr("X", variables), model.MIPGap)
            if code == GRB.INFEASIBLE:
                return _Attempt("infeasible", reason="Gurobi found the model infeasible")
            limits = {
                GRB.TIME_LIMIT: "time limit",
                GRB.NODE_LIMIT: "node limit",
                GRB.ITERATION_LIMIT: "iteration limit",
                GRB.SOLUTION_LIMIT: "solution limit",
                GRB.INTERRUPTED: "interrupted",
                GRB.SUBOPTIMAL: "suboptimal termination",
            }
            if code in limits:
                values = model.getAttr("X", variables) if model.SolCount else None
                gap = model.MIPGap if model.SolCount else None
                return _Attempt("limit", values, gap, f"Gurobi {limits[code]}")
            return _Attempt("error", reason=f"Gurobi returned status {code}")
    except gp.GurobiError as error:
        # License and model-size failures let the caller select a configured fallback.
        status = "unavailable" if error.errno in (10009, 10010) else "error"
        return _Attempt(status, reason=f"Gurobi error {error.errno}: {error}")


def solve_binary(costs, rows, *, backend: str, time_limit_s: float, mip_rel_gap: float) -> SolverResult:
    """Minimize costs with binary variables, returning only verified selections."""
    started = time.perf_counter()
    costs = tuple(float(cost) for cost in costs)
    rows = tuple(rows)
    n_variables = len(costs)
    solver = {"highs": _solve_highs, "gurobi": _solve_gurobi}.get(backend)
    if solver is None:
        raise ValueError(f"Unknown binary solver backend: {backend}")
    if not math.isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError("time_limit_s must be finite and positive")
    if not math.isfinite(mip_rel_gap) or mip_rel_gap < 0:
        raise ValueError("mip_rel_gap must be finite and nonnegative")
    if not all(math.isfinite(cost) for cost in costs):
        raise ValueError("Each binary variable must have a finite cost")
    for row in rows:
        if not row.lower <= row.upper or row.lower == math.inf or row.upper == -math.inf:
            raise ValueError("A constraint has invalid bounds")
        if any(not 0 <= col < n_variables or not math.isfinite(weight) for col, weight in row.coefficients):
            raise ValueError("A constraint contains an invalid column or weight")

    selection = None
    if any(not row.coefficients and not row.lower <= 0 <= row.upper for row in rows):
        outcome = _Attempt("infeasible", reason="A constant row excludes zero")
    elif n_variables == 0:
        outcome = _Attempt("optimal", mip_gap=0.0)
        selection = ()
    else:
        outcome = solver(costs, rows, time_limit_s, mip_rel_gap)
        if outcome.status in ("optimal", "limit") and outcome.values is not None:
            selection = _validated_selection(outcome.values, n_variables, rows)

    status, reason = outcome.status, outcome.reason
    if selection is None and (status == "optimal" or (status == "limit" and outcome.values is not None)):
        if status == "optimal":
            status = "error"
        reason = f"{reason}; incumbent failed binary or constraint validation" if reason else "Incumbent failed binary or constraint validation"
    gap = outcome.mip_gap
    return SolverResult(
        backend, status, selection, n_variables, len(rows), time.perf_counter() - started,
        gap if gap is not None and math.isfinite(gap) else None, reason,
    )

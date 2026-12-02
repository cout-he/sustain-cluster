"""Mixed binary and continuous solver for linearized physical objectives."""

from dataclasses import dataclass
import math
from numbers import Integral
from time import perf_counter

from schedulers.milp_solver import SolverResult, _Attempt, _gurobi_environment


_FEASIBILITY_TOL = 1e-6


@dataclass(frozen=True)
class Variable:
    lower: float
    upper: float
    binary: bool = False


@dataclass(frozen=True)
class MixedResult(SolverResult):
    objective: float | None


def _verified_values(values, bounds, rows):
    if len(values) != len(bounds):
        return None
    canonical = []
    for value, variable in zip(values, bounds, strict=True):
        if not math.isfinite(value):
            return None
        if variable.binary:
            integer = round(value)
            if integer not in (0, 1) or abs(value - integer) > _FEASIBILITY_TOL:
                return None
            value = integer
        if not variable.lower - _FEASIBILITY_TOL <= value <= variable.upper + _FEASIBILITY_TOL:
            return None
        canonical.append(min(variable.upper, max(variable.lower, value)))

    for row in rows:
        total = math.fsum(weight * canonical[column] for column, weight in row.coefficients)
        if not row.lower - _FEASIBILITY_TOL <= total <= row.upper + _FEASIBILITY_TOL:
            return None
    return canonical


def _highs(costs, rows, bounds, deadline, mip_rel_gap):
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except (ImportError, OSError) as error:
        return _Attempt("unavailable", reason=f"HiGHS could not be imported: {error}")

    row_indices, column_indices, weights = [], [], []
    for index, row in enumerate(rows):
        for column, weight in row.coefficients:
            row_indices.append(index)
            column_indices.append(column)
            weights.append(weight)
    matrix = coo_matrix((weights, (row_indices, column_indices)), shape=(len(rows), len(costs))).tocsc()
    constraints = LinearConstraint(matrix, [r.lower for r in rows], [r.upper for r in rows]) if rows else None
    time_limit_s = deadline - perf_counter()
    if time_limit_s <= 0:
        return _Attempt("limit", reason="HiGHS model construction reached the decision budget")
    try:
        result = milp(
            np.asarray(costs),
            integrality=np.asarray([int(v.binary) for v in bounds]),
            bounds=Bounds([v.lower for v in bounds], [v.upper for v in bounds]),
            constraints=constraints,
            options={"time_limit": time_limit_s, "mip_rel_gap": mip_rel_gap},
        )
    except (RuntimeError, ValueError) as error:
        return _Attempt("error", reason=f"HiGHS failed: {error}")
    status = {0: "optimal", 1: "limit", 2: "infeasible"}.get(result.status, "error")
    return _Attempt(status, result.x, getattr(result, "mip_gap", None), None if status == "optimal" else result.message)


def _gurobi(costs, rows, bounds, deadline, mip_rel_gap):
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except (ImportError, OSError) as error:
        return _Attempt("unavailable", reason=f"Gurobi could not be imported: {error}")

    try:
        with gp.Model(env=_gurobi_environment()) as model:
            model.Params.MIPGap = mip_rel_gap
            model.Params.IntFeasTol = 1e-8
            model.Params.FeasibilityTol = 1e-7
            variables = [
                model.addVar(
                    lb=-GRB.INFINITY if v.lower == -math.inf else v.lower,
                    ub=GRB.INFINITY if v.upper == math.inf else v.upper,
                    vtype=GRB.BINARY if v.binary else GRB.CONTINUOUS,
                )
                for v in bounds
            ]
            model.setObjective(gp.LinExpr(list(costs), variables), GRB.MINIMIZE)
            for row in rows:
                weights = [weight for _, weight in row.coefficients]
                columns = [variables[column] for column, _ in row.coefficients]
                lhs = gp.LinExpr(weights, columns)
                if row.lower == row.upper:
                    model.addConstr(lhs == row.lower)
                elif row.lower == -math.inf and row.upper < math.inf:
                    model.addConstr(lhs <= row.upper)
                elif row.upper == math.inf and row.lower > -math.inf:
                    model.addConstr(lhs >= row.lower)
                elif row.lower > -math.inf and row.upper < math.inf:
                    model.addRange(lhs, row.lower, row.upper)
            model.update()
            remaining = deadline - perf_counter()
            if remaining <= 0:
                return _Attempt("limit", reason="Gurobi model construction reached the decision budget")
            model.Params.TimeLimit = remaining
            model.optimize()

            code = model.Status
            if code == GRB.OPTIMAL:
                return _Attempt("optimal", model.getAttr("X", variables), model.MIPGap if model.IsMIP else None)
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
                gap = model.MIPGap if model.SolCount and model.IsMIP else None
                return _Attempt("limit", values, gap, f"Gurobi {limits[code]}")
            return _Attempt("error", reason=f"Gurobi returned status {code}")
    except gp.GurobiError as error:
        status = "unavailable" if error.errno in (10009, 10010) else "error"
        return _Attempt(status, reason=f"Gurobi error {error.errno}: {error}")


def solve_mixed(costs, rows, bounds, *, n_choices: int, backend: str,
                time_limit_s: float, mip_rel_gap: float) -> MixedResult:
    """Solve one model and expose only independently verified scheduling choices."""
    started = perf_counter()
    costs = tuple(float(cost) for cost in costs)
    rows, bounds = tuple(rows), tuple(bounds)
    n_variables = len(costs)
    solver = {"gurobi": _gurobi, "highs": _highs}.get(backend)
    if solver is None:
        raise ValueError(f"Unknown mixed solver backend: {backend}")
    if not isinstance(n_choices, Integral) or not 0 <= n_choices <= n_variables or len(bounds) != n_variables:
        raise ValueError("Expected bounds for every column and a valid number of choice columns")
    if not all(v.binary for v in bounds[:n_choices]):
        raise ValueError("The scheduling choice columns must be binary")
    if not math.isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError("time_limit_s must be finite and positive")
    if not math.isfinite(mip_rel_gap) or mip_rel_gap < 0:
        raise ValueError("mip_rel_gap must be finite and nonnegative")
    if not all(math.isfinite(cost) for cost in costs):
        raise ValueError("Expected finite variable costs")
    for variable in bounds:
        lo, hi = variable.lower, variable.upper
        if not lo <= hi or lo == math.inf or hi == -math.inf:
            raise ValueError("A variable has invalid bounds")
        if variable.binary and (lo not in (0, 1) or hi not in (0, 1)):
            raise ValueError("Binary variable bounds must be 0 or 1")
    for row in rows:
        if not row.lower <= row.upper or row.lower == math.inf or row.upper == -math.inf:
            raise ValueError("A constraint has invalid bounds")
        if any(not isinstance(col, Integral) or not 0 <= col < n_variables or not math.isfinite(weight)
               for col, weight in row.coefficients):
            raise ValueError("A constraint contains an invalid column or weight")

    values = None
    if any(not row.coefficients and not row.lower <= 0 <= row.upper for row in rows):
        attempt = _Attempt("infeasible", reason="A constant row excludes zero")
    elif n_variables == 0:
        attempt = _Attempt("optimal", mip_gap=0.0)
        values = ()
    else:
        attempt = solver(costs, rows, bounds, started + time_limit_s, mip_rel_gap)
        if attempt.status in ("optimal", "limit") and attempt.values is not None:
            values = _verified_values(attempt.values, bounds, rows)

    status, reason = attempt.status, attempt.reason
    if values is None and (status == "optimal" or (status == "limit" and attempt.values is not None)):
        status = "error" if status == "optimal" else status
        message = "Incumbent failed mixed bounds, integrality or constraint validation"
        reason = f"{reason}; {message}" if reason else message
    selection = tuple(col for col in range(n_choices) if values[col] == 1) if values is not None else None
    objective = math.fsum(cost * value for cost, value in zip(costs, values, strict=True)) if values is not None else None
    gap = attempt.mip_gap
    return MixedResult(
        backend, status, selection, n_variables, len(rows), perf_counter() - started,
        gap if gap is not None and math.isfinite(gap) else None, reason, objective,
    )

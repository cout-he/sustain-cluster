import math
from types import SimpleNamespace

import pytest

from schedulers.milp_solver import ConstraintRow, SolverResult
from schedulers import mixed_milp_solver
from schedulers.mixed_milp_solver import Variable, solve_mixed


def solve(costs, rows, variables, n_choices):
    return solve_mixed(costs, rows, variables, n_choices=n_choices, backend="highs",
                       time_limit_s=5, mip_rel_gap=0)


def test_mixed_model_returns_canonical_choice_and_continuous_objective():
    variables = [Variable(0, 1, True), Variable(0, 1, True), Variable(0, 12)]
    rows = [
        ConstraintRow(((0, 1), (1, 1)), 1, 1),
        ConstraintRow(((2, 1), (0, -10), (1, -4)), 0, math.inf),
    ]

    result = solve([0, 0, 1], rows, variables, n_choices=2)

    assert isinstance(result, SolverResult)
    assert (result.status, result.selection) == ("optimal", (1,))
    assert result.objective == pytest.approx(4)
    assert (result.n_variables, result.n_constraints) == (3, 2)


def test_auxiliary_binaries_are_verified_but_excluded_from_selection():
    variables = [Variable(0, 1, True), Variable(0, 1, True), Variable(-4, 6)]
    rows = [
        ConstraintRow(((0, 1),), 1, 1),
        ConstraintRow(((1, 1),), 1, 1),
        ConstraintRow(((2, 1), (1, 4)), 0, 2),
    ]

    result = solve([0, 0, 1], rows, variables, n_choices=1)

    assert result.selection == (0,)
    assert result.objective == pytest.approx(-4)


@pytest.mark.parametrize(
    "incumbent,selection",
    [([1, 1, 2], (0,)), ([1, 0.6, 2], None), ([1, 1, 11], None), ([1, 1, 1.5], None),
     ([1, 1, math.nan], None), ([1, 1], None)],
)
def test_mixed_time_limit_requires_a_valid_full_incumbent(monkeypatch, incumbent, selection):
    import scipy.optimize

    def timeout(*args, **kwargs):
        return SimpleNamespace(status=1, x=incumbent, mip_gap=0.3, message="time limit")

    monkeypatch.setattr(scipy.optimize, "milp", timeout)
    variables = [Variable(0, 1, True), Variable(0, 1, True), Variable(0, 10)]
    rows = [ConstraintRow(((2, 1),), 2, math.inf)]

    result = solve([0, 0, 1], rows, variables, n_choices=1)

    assert result.status == "limit"
    assert result.selection == selection
    assert result.objective == (None if selection is None else pytest.approx(2))


def test_mixed_infeasible_returns_no_incumbent():
    variables = [Variable(0, 1, True), Variable(0, 1)]
    rows = [ConstraintRow(((1, 1),), 2, math.inf)]

    result = solve([0, 1], rows, variables, n_choices=1)

    assert (result.status, result.selection, result.objective) == ("infeasible", None, None)
    assert result.reason


def test_all_reported_choice_columns_must_be_binary():
    with pytest.raises(ValueError, match="choice columns must be binary"):
        solve([1], [], [Variable(0, 1)], n_choices=1)


def test_gurobi_infeasible_and_expired_budget(monkeypatch):
    variables = [Variable(0, 1, True)]
    rows = [ConstraintRow(((0, 1),), 2, math.inf)]
    options = dict(n_choices=1, backend="gurobi", time_limit_s=5, mip_rel_gap=0)
    result = solve_mixed([1], rows, variables, **options)
    if result.status == "unavailable":
        pytest.skip(result.reason)
    assert (result.status, result.selection) == ("infeasible", None)

    times = iter((0, 6, 6))
    monkeypatch.setattr(mixed_milp_solver, "perf_counter", lambda: next(times))
    result = solve_mixed([1], [], variables, **options)
    assert (result.status, result.selection) == ("limit", None)
    assert "construction" in result.reason

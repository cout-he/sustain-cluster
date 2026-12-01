import math
from types import SimpleNamespace

import pytest

from schedulers.milp_solver import ConstraintRow, solve_binary


def solve(costs, constraints):
    return solve_binary(costs, constraints, backend="highs", time_limit_s=5, mip_rel_gap=0)


def test_one_task_chooses_cheaper_of_two_sites():
    model = [ConstraintRow(((0, 1), (1, 1)), 1, 1)]

    result = solve([3.2, 1.5], model)

    assert result.status == "optimal"
    assert result.selection == (1,)
    assert result.n_variables == 2
    assert result.n_constraints == 1
    assert result.elapsed_s >= 0
    assert result.mip_gap == pytest.approx(0)


@pytest.mark.parametrize("demand,capacity", [(2.1, 4), (1, 1), (32.5, 64)])
def test_capacity_moves_the_task_with_smallest_carbon_penalty(demand, capacity):
    constraints = [
        ConstraintRow(((0, 1), (1, 1)), 1, 1),
        ConstraintRow(((2, 1), (3, 1)), 1, 1),
        ConstraintRow(((0, demand), (2, demand)), -math.inf, capacity),
    ]

    result = solve([1, 5, 1, 2], constraints)

    assert result.status == "optimal"
    assert result.selection == (0, 3)


def test_infeasible_rows_do_not_return_a_selection():
    model = [ConstraintRow(((0, 1),), 1, 1), ConstraintRow(((0, 1),), -math.inf, 0)]

    result = solve([1], model)

    assert result.status == "infeasible"
    assert result.selection is None
    assert result.reason


@pytest.mark.parametrize(
    "values,selected",
    [([0.0, 1.0], (1,)), ([0.5, 0.5], None), ([1.0, 1.0], None), ([0.0, 2.0], None), ([0.0], None)],
)
def test_time_limit_returns_only_a_validated_integer_incumbent(monkeypatch, values, selected):
    import scipy.optimize

    def reached_time_limit(*args, **kwargs):
        return SimpleNamespace(status=1, message="time limit", x=values, mip_gap=0.2)

    monkeypatch.setattr(scipy.optimize, "milp", reached_time_limit)
    model = [ConstraintRow(((0, 1), (1, 1)), 1, 1)]

    result = solve([3.2, 1.5], model)

    assert result.status == "limit"
    assert result.selection == selected
    assert result.mip_gap == pytest.approx(0.2)
    assert result.reason


def test_empty_model_is_only_feasible_if_every_constant_row_allows_zero():
    assert solve([], []).selection == ()
    impossible = solve([], [ConstraintRow((), 1, 1)])
    assert impossible.status == "infeasible"
    assert impossible.selection is None

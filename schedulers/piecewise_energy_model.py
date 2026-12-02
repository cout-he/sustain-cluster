"""Embed adjacent piecewise-affine functions in the shared sparse MILP rows."""

from dataclasses import dataclass
import math

import numpy as np

from schedulers.milp_solver import ConstraintRow
from schedulers.mixed_milp_solver import Variable


@dataclass(frozen=True)
class Affine:
    terms: dict[int, float]
    constant: float = 0.0

    def __add__(self, other):
        terms = self.terms.copy()
        for col, weight in other.terms.items():
            terms[col] = terms.get(col, 0.0) + weight
        return Affine(terms, self.constant + other.constant)

    def scale(self, weight):
        return Affine({col: value * weight for col, value in self.terms.items()}, self.constant * weight)


class PiecewiseProgram:
    def __init__(self, n_choices, rows):
        self.variables = [Variable(0, 1, True) for _ in range(n_choices)]
        self.rows = list(rows)

    def variable(self, lower, upper, binary=False):
        index = len(self.variables)
        self.variables.append(Variable(lower, upper, binary))
        return Affine({index: 1.0})

    def constrain(self, expr, lower, upper):
        terms = tuple((i, a) for i, a in expr.terms.items() if a != 0)
        self.rows.append(ConstraintRow(terms, lower - expr.constant, upper - expr.constant))

    def vector(self, expr):
        return tuple(expr.terms.get(i, 0.0) for i in range(len(self.variables)))

    def curve(self, expr, x, y, lower, upper):
        """Clip to the reachable range and fill adjacent segments in order."""
        points = points_in_range(x, lower, upper)
        values = np.interp(points, x, y)
        if len(points) == 1:
            return Affine({}, float(values[0]))
        widths = tuple(hi - lo for lo, hi in zip(points, points[1:]))
        slopes = tuple(float((b - a) / w) for a, b, w in zip(values, values[1:], widths))
        if len(widths) == 1:
            return expr.scale(slopes[0]) + Affine({}, values[0] - points[0] * slopes[0])

        increments = [self.variable(0, width) for width in widths]
        self.constrain(sum_affine(increments) + expr.scale(-1), -points[0], -points[0])
        for i in range(len(widths) - 1):
            advance = self.variable(0, 1, binary=True)
            self.constrain(increments[i] + advance.scale(-widths[i]), 0, math.inf)
            self.constrain(increments[i + 1] + advance.scale(-widths[i + 1]), -math.inf, 0)
        return sum_affine((inc.scale(slope) for inc, slope in zip(increments, slopes)), values[0])


def sum_affine(expressions, constant=0.0):
    terms = {}
    for expr in expressions:
        constant += expr.constant
        for index, coefficient in expr.terms.items():
            terms[index] = terms.get(index, 0.0) + coefficient
    return Affine(terms, constant)


def points_in_range(knots, lo, hi):
    if lo < knots[0] - 1e-9 or hi > knots[-1] + 1e-9 or hi < lo - 1e-9:
        raise ValueError(f"Reachable bounds [{lo}, {hi}] exceed the piecewise domain [{knots[0]}, {knots[-1]}]")
    if hi - lo <= 1e-12:
        return (lo,)
    return (lo, *(point for point in knots if lo < point < hi), hi)

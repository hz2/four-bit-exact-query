"""Rational certificates that no T-query exact algorithm exists, from sums of squares.

An exact T-query algorithm accepts with probability p(x) = sum_j |alpha_j(x)|^2, where every
amplitude is a polynomial of degree at most T (Beals et al.). Splitting each amplitude into real
and imaginary parts, f and 1 - f must both be sums of squares of real multilinear polynomials of
degree at most T on {0,1}^n. So it is enough to show one of them is not.

g is such a sum of squares exactly when g(x) = v(x)^T A v(x) on the cube for some A >= 0, where v
lists the monomials of degree at most T. If a rational weight y on the cube has
M(y) = sum_x y(x) v(x) v(x)^T positive semidefinite and sum_x y(x) g(x) < 0, no such A exists,
because sum_x y(x) g(x) = <A, M(y)> >= 0 for every A >= 0. The certificate is y; `check` verifies
it in exact rational arithmetic. This is a necessary condition only, so it can prove lower bounds
but never shows an algorithm exists.
"""

from fractions import Fraction
from itertools import combinations


def monomials(n, t):
    """Subsets of at most t variables, as bit masks."""
    return [sum(1 << b for b in subset) for k in range(t + 1) for subset in combinations(range(n), k)]


def features(x, basis):
    """Values of the monomials at the cube point x."""
    return [1 if x & m == m else 0 for m in basis]


def moment(y, n, basis):
    """M(y) = sum_x y(x) v(x) v(x)^T with exact entries."""
    size = len(basis)
    matrix = [[Fraction(0)] * size for _ in range(size)]
    for x in range(1 << n):
        if y[x] == 0:
            continue
        v = features(x, basis)
        for i in range(size):
            if v[i]:
                for j in range(size):
                    if v[j]:
                        matrix[i][j] += y[x]
    return matrix


def positive_semidefinite(matrix):
    """Exact test by symmetric Gaussian elimination (LDL^T) over the rationals."""
    a = [row[:] for row in matrix]
    size = len(a)
    if any(len(row) != size for row in a):
        return False
    if any(a[i][j] != a[j][i] for i in range(size) for j in range(i)):
        return False
    for k in range(size):
        pivot = a[k][k]
        if pivot < 0:
            return False
        if pivot == 0:
            # a zero pivot needs a zero row, otherwise a 2x2 minor is negative
            if any(a[k][j] != 0 for j in range(k + 1, size)):
                return False
            continue
        for i in range(k + 1, size):
            factor = a[i][k] / pivot
            if factor:
                for j in range(k + 1, size):
                    a[i][j] -= factor * a[k][j]
    return True


def check(table, n, t, side, y):
    """Verify a certificate that `side` (f or 1 - f) is not a degree-t sum of squares."""
    basis = monomials(n, t)
    values = [((table >> x) & 1) if side == "f" else 1 - ((table >> x) & 1) for x in range(1 << n)]
    total = sum(y[x] * values[x] for x in range(1 << n))
    return total < 0 and positive_semidefinite(moment(y, n, basis))


def find(table, n, t, side, scale=10**6):
    """Search numerically for a certificate and return an exactly verified rational one, or None."""
    import cvxpy as cp
    import numpy as np

    basis = monomials(n, t)
    values = np.array(
        [((table >> x) & 1) if side == "f" else 1 - ((table >> x) & 1) for x in range(1 << n)]
    )
    vectors = [np.array(features(x, basis), dtype=float) for x in range(1 << n)]
    y = cp.Variable(1 << n)
    matrix = sum(y[x] * np.outer(vectors[x], vectors[x]) for x in range(1 << n))
    problem = cp.Problem(cp.Minimize(values @ y), [matrix >> 0, cp.sum(cp.abs(y)) <= 1])
    try:
        problem.solve(solver="CLARABEL")
    except cp.SolverError:
        return None
    if problem.status != cp.OPTIMAL or problem.value > -1e-6:
        return None
    # round, then add a small uniform weight: it makes M strictly positive and keeps the sum negative
    rounded = [Fraction(round(float(v) * scale), scale) for v in y.value]
    gap = -sum(r * int(values[x]) for x, r in enumerate(rounded))
    for shift in (gap / (4 * (1 << n)), gap / (64 * (1 << n)), Fraction(0)):
        candidate = [r + shift for r in rounded]
        if check(table, n, t, side, candidate):
            return candidate
    return None

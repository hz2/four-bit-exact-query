"""Exact rational dual certificates for the Barnum-Saks-Szegedy SDP with zero error.

The primal (sdp.py, Definition 1 of Montanaro et al.) asks for PSD matrices M[t][i], t < T and
i in 0..n, with sum_i M[0][i] = J, sum_i M[t][i] = sum_i S_i o M[t-1][i] for t >= 1, and
F = sum_i S_i o M[T-1][i] zero wherever f(x) != f(y). Here o is the entrywise product and S_i the
sign pattern of query index i (S_0 = J for the idle index).

Pair the equalities with symmetric Y[t] and with Z supported on {f(x) != f(y)}. For every primal
feasible point, sum over t, i of <C[t][i], M[t][i]> = <Y[0], J>, where
C[t][i] = Y[t] - S_i o Y[t+1] for t < T - 1 and C[T-1][i] = Y[T-1] + S_i o Z. So if every C is
PSD and the entries of Y[0] sum to a negative number, no exact T-query algorithm exists. `check`
verifies exactly that, with rational arithmetic and an exact LDL^T test, and nothing else.
"""

from fractions import Fraction

from .sos import positive_semidefinite


def signs(n):
    size = 1 << n
    rows = [[[1] * size for _ in range(size)]]
    for bit in range(n):
        phase = [1 - 2 * ((x >> bit) & 1) for x in range(size)]
        rows.append([[phase[x] * phase[y] for y in range(size)] for x in range(size)])
    return rows


def slack(n, t_queries, ys, z):
    """All C[t][i] matrices of the certificate, exactly."""
    patterns = signs(n)
    size = 1 << n
    out = []
    for t in range(t_queries):
        nxt = ys[t + 1] if t + 1 < t_queries else z
        sign = -1 if t + 1 < t_queries else 1
        for s in patterns:
            out.append([[ys[t][x][y] + sign * s[x][y] * nxt[x][y] for y in range(size)]
                        for x in range(size)])  # fmt: skip
    return out


def check(table, n, t_queries, ys, z):
    """True when (ys, z) proves that no exact t_queries-query algorithm computes table."""
    size = 1 << n
    values = [(table >> x) & 1 for x in range(size)]
    for x in range(size):
        for y in range(size):
            if z[x][y] != z[y][x] or (values[x] == values[y] and z[x][y] != 0):
                return False
            if any(m[x][y] != m[y][x] for m in ys):
                return False
    if sum(sum(row) for row in ys[0]) >= 0:
        return False
    return all(positive_semidefinite(c) for c in slack(n, t_queries, ys, z))


def find(table, n, t_queries, margin=1e-6, scale=10**9):
    """Solve the dual numerically with a PSD margin, round, and return a checked certificate."""
    import cvxpy as cp
    import numpy as np

    size = 1 << n
    values = np.array([(table >> x) & 1 for x in range(size)])
    different = np.not_equal.outer(values, values).astype(float)
    patterns = [np.array(s, dtype=float) for s in signs(n)]
    ys = [cp.Variable((size, size), symmetric=True) for _ in range(t_queries)]
    z = cp.Variable((size, size), symmetric=True)
    eye = np.eye(size)
    constraints = [cp.multiply(1 - different, z) == 0]
    for t in range(t_queries):
        for s in patterns:
            if t + 1 < t_queries:
                c = ys[t] - cp.multiply(s, ys[t + 1])
            else:
                c = ys[t] + cp.multiply(s, z)
            constraints.append(c - margin * eye >> 0)
    # the certificate is scale free, so bound it to keep the problem bounded
    constraints += [cp.abs(ys[0]) <= 1]
    problem = cp.Problem(cp.Minimize(cp.sum(ys[0])), constraints)
    try:
        problem.solve(solver="CLARABEL")
    except cp.SolverError:
        return None
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or problem.value > -1e-6:
        return None

    def rational(matrix, mask=None):
        out = [[Fraction(round(float(matrix[x, y]) * scale), scale) for y in range(size)]
               for x in range(size)]  # fmt: skip
        for x in range(size):
            for y in range(x + 1, size):
                out[y][x] = out[x][y]
                if mask is not None and not mask[x, y]:
                    out[x][y] = out[y][x] = Fraction(0)
            if mask is not None and not mask[x, x]:
                out[x][x] = Fraction(0)
        return out

    exact_ys = [rational(y.value) for y in ys]
    exact_z = rational(z.value, different.astype(bool))
    return (exact_ys, exact_z) if check(table, n, t_queries, exact_ys, exact_z) else None

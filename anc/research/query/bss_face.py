"""Exact upper bounds Q_E <= T from feasible points of the BSS SDP, by facial reduction.

A rational point that satisfies the zero-error BSS SDP exactly proves that an exact T-query
algorithm exists (Barnum, Saks and Szegedy). Every feasible point lies on the boundary of the PSD
cone, so a rounded numerical solution is never feasible as it stands. Two reductions fix that:

1. After t queries every amplitude is a polynomial of degree at most t (Beals et al.), so each
   layer-t Gram matrix has the form M = V_t^T X V_t, with V_t the +-1 Fourier characters of
   degree at most t. The characters are rational, so the face is too.
2. Directions that every solution still leaves in the kernel (forced by the output condition) are
   found numerically, rounded to rational vectors with small denominators, and removed. This is
   repeated until a point with a positive margin exists.

Then the point is rounded, the linear constraints are restored exactly by solving for a set of
pivot coordinates in rational arithmetic, and `bss_primal.check` style verification is done
exactly on the 2^n x 2^n matrices. Only that last check is trusted.
"""

from fractions import Fraction
from itertools import combinations

import numpy as np

from .bss_dual import signs
from .sos import positive_semidefinite


def characters(n, degree):
    """Rows of +-1 Fourier characters chi_S(x) = (-1)^{|S & x|} for |S| <= degree."""
    subsets = [s for k in range(degree + 1) for s in
               (sum(1 << b for b in c) for c in combinations(range(n), k))]  # fmt: skip
    return [[(-1) ** (s & x).bit_count() for x in range(1 << n)] for s in subsets]


def complement(vectors, dim):
    """Exact rational basis of the orthogonal complement of the given rational vectors."""
    rows = [list(v) for v in vectors]
    pivots, r = [], 0
    for c in range(dim):
        p = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        lead = rows[r][c]
        rows[r] = [v / lead for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                factor = rows[i][c]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
    free = [c for c in range(dim) if c not in pivots]
    basis = []
    for f in free:
        v = [Fraction(0)] * dim
        v[f] = Fraction(1)
        for i, c in enumerate(pivots):
            v[c] = -rows[i][f]
        basis.append(v)
    return basis


def rationalize(vectors, limit=8, tol=2e-2):
    """Round a numerical basis of a subspace to rational vectors, via reduced row echelon form."""
    a = np.array(vectors, dtype=float)
    out = []
    # reduce numerically, then round each entry to a small denominator
    q, r = np.linalg.qr(a.T)
    basis = q.T
    rank = basis.shape[0]
    m = basis.copy()
    cols = []
    row = 0
    # pivot on the largest remaining entries so solver noise is divided by large numbers
    order = np.argsort(-np.abs(m).max(axis=0))
    for c in order:
        if row == rank:
            break
        p = row + int(np.argmax(np.abs(m[row:, c])))
        if abs(m[p, c]) < 0.1:
            continue
        m[[row, p]] = m[[p, row]]
        m[row] /= m[row, c]
        for i in range(rank):
            if i != row:
                m[i] -= m[i, c] * m[row]
        cols.append(c)
        row += 1
    for vec in m[:row]:
        exact = [Fraction(float(v)).limit_denominator(limit) for v in vec]
        if max(abs(float(e) - v) for e, v in zip(exact, vec)) > tol:
            return None
        out.append(exact)
    return out


class Face:
    """Gram matrices M[t][i] = W[t][i]^T Y[t][i] W[t][i] with rational W rows."""

    def __init__(self, n, t_queries):
        self.n, self.t = n, t_queries
        self.w = [[[[Fraction(v) for v in row] for row in characters(n, t)] for _ in range(n + 1)]
                  for t in range(t_queries)]  # fmt: skip

    def size(self, t, i):
        return len(self.w[t][i])


def _solve(table, n, face, margin_cap=1.0):
    """Maximize the PSD margin of the reduced variables; return (margin, Y values)."""
    import cvxpy as cp

    size = 1 << n
    values = np.array([(table >> x) & 1 for x in range(size)])
    patterns = [np.array(s, dtype=float) for s in signs(n)]
    ws = [[np.array(face.w[t][i], dtype=float).reshape(-1, size) for i in range(n + 1)]
          for t in range(face.t)]  # fmt: skip
    # a face of dimension zero means that gram matrix is identically zero
    ys = [[cp.Variable((face.size(t, i),) * 2, symmetric=True) if face.size(t, i) else None
           for i in range(n + 1)] for t in range(face.t)]  # fmt: skip
    zero = np.zeros((size, size))
    ms = [[ws[t][i].T @ ys[t][i] @ ws[t][i] if ys[t][i] is not None else zero
           for i in range(n + 1)] for t in range(face.t)]  # fmt: skip
    margin = cp.Variable()
    cons = [y - margin * np.eye(y.shape[0]) >> 0 for layer in ys for y in layer if y is not None]
    cons.append(sum(ms[0]) == np.ones((size, size)))
    for t in range(1, face.t):
        cons.append(sum(ms[t]) == sum(cp.multiply(patterns[i], ms[t - 1][i]) for i in range(n + 1)))
    final = sum(cp.multiply(patterns[i], ms[-1][i]) for i in range(n + 1))
    cons += [final[np.not_equal.outer(values, values)] == 0, margin <= margin_cap]
    problem = cp.Problem(cp.Maximize(margin), cons)
    try:
        problem.solve(solver="CLARABEL")
    except cp.SolverError:
        return None, None
    if problem.status not in ("optimal", "optimal_inaccurate"):
        return None, None
    return float(margin.value), [
        [y.value if y is not None else np.zeros((0, 0)) for y in layer] for layer in ys
    ]


def reduce(table, n, t_queries, rounds=6, threshold=1e-6):
    """Shrink the face until a strictly feasible point exists; return (face, Y) or (face, None)."""
    face = Face(n, t_queries)
    for _ in range(rounds):
        margin, ys = _solve(table, n, face)
        if margin is None:
            return face, None
        if margin > threshold:
            return face, ys
        changed = False
        for t in range(t_queries):
            for i in range(n + 1):
                if face.size(t, i) == 0:
                    continue
                vals, vecs = np.linalg.eigh(ys[t][i])
                null = vecs[:, vals < 1e-5]
                if null.shape[1] == 0:
                    continue
                exact = rationalize(null.T)
                if exact is None:
                    continue
                keep = complement(exact, face.size(t, i))
                w = face.w[t][i]
                face.w[t][i] = [[sum(k[a] * w[a][x] for a in range(len(w))) for x in range(1 << n)]
                                for k in keep]  # fmt: skip
                changed = True
        if not changed:
            return face, None
    return face, None


def _integer_rows(rows):
    """Scale each rational row to integers; the Gram variable absorbs the scale."""
    from math import lcm

    out = []
    for row in rows:
        scale = lcm(*(v.denominator for v in row))
        out.append([int(v * scale) for v in row])
    return out


def _system(table, n, face):
    """Sparse exact constraints A z = b over the upper triangles of every Y[t][i]."""
    size = 1 << n
    values = [(table >> x) & 1 for x in range(size)]
    patterns = signs(n)
    ws = [[_integer_rows(face.w[t][i]) for i in range(n + 1)] for t in range(face.t)]
    index = {}
    for t in range(face.t):
        for i in range(n + 1):
            k = len(ws[t][i])
            for a in range(k):
                for b in range(a, k):
                    index[(t, i, a, b)] = len(index)

    def entry(t, i, x, y, scale_by=1):
        # coefficients of M[t][i][x][y] in the variables, times scale_by
        w, out = ws[t][i], {}
        k = len(w)
        for a in range(k):
            if w[a][x] == 0 and w[a][y] == 0:
                continue
            for b in range(a, k):
                c = w[a][x] * w[b][y] + (w[b][x] * w[a][y] if a != b else 0)
                if c:
                    key = index[(t, i, a, b)]
                    out[key] = out.get(key, 0) + c * scale_by
        return out

    rows, rhs = [], []
    for t in range(face.t):
        for x in range(size):
            for y in range(x, size):
                row = {}
                for i in range(n + 1):
                    for key, c in entry(t, i, x, y).items():
                        row[key] = row.get(key, 0) + c
                    if t > 0:
                        for key, c in entry(t - 1, i, x, y, -patterns[i][x][y]).items():
                            row[key] = row.get(key, 0) + c
                rows.append({k: v for k, v in row.items() if v})
                rhs.append(1 if t == 0 else 0)
    for x in range(size):
        for y in range(x + 1, size):
            if values[x] != values[y]:
                row = {}
                for i in range(n + 1):
                    for key, c in entry(face.t - 1, i, x, y, patterns[i][x][y]).items():
                        row[key] = row.get(key, 0) + c
                rows.append({k: v for k, v in row.items() if v})
                rhs.append(0)
    return ws, index, rows, rhs


def _rref(rows, rhs):
    """Exact sparse reduced row echelon form; returns {pivot: (row, rhs)} or None if inconsistent."""
    rows = [({k: Fraction(v) for k, v in r.items()}, Fraction(b)) for r, b in zip(rows, rhs)]
    pivots = {}
    for row, b in rows:
        # eliminate existing pivots from this row
        for p, (prow, pb) in pivots.items():
            c = row.get(p)
            if c:
                for k, v in prow.items():
                    row[k] = row.get(k, 0) - c * v
                    if row[k] == 0:
                        del row[k]
                b -= c * pb
        if not row:
            if b != 0:
                return None
            continue
        p = min(row)
        lead = row[p]
        row = {k: v / lead for k, v in row.items()}
        b /= lead
        for q, (qrow, qb) in list(pivots.items()):
            c = qrow.get(p)
            if c:
                for k, v in row.items():
                    qrow[k] = qrow.get(k, 0) - c * v
                    if qrow[k] == 0:
                        del qrow[k]
                pivots[q] = (qrow, qb - c * b)
        pivots[p] = (row, b)
    return pivots


def certify(table, n, t_queries, scale=10**9):
    """Return exact rational Gram matrices proving Q_E <= t_queries, or None."""
    face, ys = reduce(table, n, t_queries)
    if ys is None:
        return None
    return certify_from(table, n, face, ys, scale)


def certify_from(table, n, face, ys, scale=10**9):
    """Round a strictly feasible point `ys` (face basis, nested lists) and make it exact."""
    t_queries = face.t
    ws, index, rows, rhs = _system(table, n, face)
    pivots = _rref(rows, rhs)
    if pivots is None:
        return None
    # y values in the integer-scaled bases: Y_int = Y / s_a s_b for row scales s
    z = [Fraction(0)] * len(index)
    for (t, i, a, b), key in index.items():
        sa = next(ws[t][i][a][x] / face.w[t][i][a][x] for x in range(1 << n) if face.w[t][i][a][x])
        sb = next(ws[t][i][b][x] / face.w[t][i][b][x] for x in range(1 << n) if face.w[t][i][b][x])
        value = Fraction(ys[t][i][a][b]) / (sa * sb)  # floats and Fractions both exact
        z[key] = Fraction(round(value * scale), scale)
    for p, (row, b) in pivots.items():
        z[p] = b - sum(c * z[k] for k, c in row.items() if k != p)
    cert = {"w": ws, "y": []}
    for t in range(t_queries):
        layer = []
        for i in range(n + 1):
            k = len(ws[t][i])
            y = [[Fraction(0)] * k for _ in range(k)]
            for a in range(k):
                for b in range(a, k):
                    y[a][b] = y[b][a] = z[index[(t, i, a, b)]]
            if not positive_semidefinite(y):
                return None
            layer.append(y)
        cert["y"].append(layer)
    return cert if check(table, n, rebuild(n, cert)) else None


def rebuild(n, cert):
    """The 2^n x 2^n Gram matrices M = W^T Y W of a stored certificate, exactly."""
    ms = []
    for ws, ys in zip(cert["w"], cert["y"]):
        layer = []
        for w, y in zip(ws, ys):
            k = len(w)
            layer.append([[sum(w[a][x] * y[a][b] * w[b][yy] for a in range(k) for b in range(k)
                               if w[a][x] and w[b][yy]) for yy in range(1 << n)]
                          for x in range(1 << n)])  # fmt: skip
        ms.append(layer)
    return ms


def check(table, n, ms):
    """Exact feasibility of Gram matrices for the zero-error BSS SDP: the trusted check."""
    size = 1 << n
    values = [(table >> x) & 1 for x in range(size)]
    patterns = signs(n)
    rhs = [[Fraction(1)] * size for _ in range(size)]
    if not ms or any(len(layer) != n + 1 for layer in ms):
        return False
    for layer in ms:
        for x in range(size):
            for y in range(size):
                if sum(m[x][y] for m in layer) != rhs[x][y]:
                    return False
        rhs = [[sum(patterns[i][x][y] * layer[i][x][y] for i in range(n + 1)) for y in range(size)]
               for x in range(size)]  # fmt: skip
    if any(rhs[x][y] != 0 for x in range(size) for y in range(size) if values[x] != values[y]):
        return False
    return all(positive_semidefinite(m) for layer in ms for m in layer)

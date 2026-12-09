"""Explicit exact two-query algorithms for the Q_E = 2 four-bit classes (issue 13).

Model: real space R^d with basis states labelled by a query index q[b] in 0..4 (0 is idle). The
phase oracle is O_x = diag((-1)^{x_{q[b]-1}}) (no phase for q = 0). The algorithm is
U2 O_x U1 O_x U0 e_0, measured in the computational basis; `out[b]` is the answer on state b.

Search (BSS in Gram form): U0 e_0 = a is supported on a few of the basis states that carry the idle
index and indices 1..4 (see SUPPORTS). U1 is described by PSD matrices B_j = sum of lam * v v^T over
a few vectors v with entries in {0, +-1}: each term is one basis state with label j, and the columns
of U1 on the input states are sqrt(lam) * v. The orthogonality of the final states on inputs with
different f is linear in the lam, so a vertex of a small LP finds them. Only terms with lam in Q^2
or 2 Q^2 are kept, so all entries lie in Q(sqrt 2). U2 maps an orthonormal basis of the span of the
final states of one output class (plus idle padding states when the discriminant is not a square)
onto basis states. `python -m research.query.exact_algorithms` writes the JSON files; the trusted
check is `checks/exact_algorithms.py`, which imports nothing from here.

Each U_t is stored as a product of Householder reflections I - 2 w w^T / (w.w), which need no
square roots, so the entries stay in the field.
"""

import itertools
import json
import sys
from fractions import Fraction
from math import gcd
from pathlib import Path

from .qsqrt2 import ONE, Q2, ZERO, fmt

ROOT = Path(__file__).parent
SCHEMA = 1
HALF = Fraction(1, 2)
R2 = Q2(0, 1)
# coordinates 0..4 are the idle index and the four query indices; initial amplitudes before
# normalisation: uniform on four, on a pair, or (1, 1, sqrt 2) on three coordinates
_BASES = ((ONE, ONE, ONE, ONE, ZERO), (ONE, ONE, ZERO, ZERO, ZERO), (ONE, ONE, R2, ZERO, ZERO))
SUPPORTS = sorted({w for base in _BASES for w in itertools.permutations(base)},
                  key=lambda w: (sum(1 for c in w if c), -(w[0] != ZERO), repr(w)))


def signs(x):
    """Phases of the idle index and the four query indices on input x."""
    return [1] + [1 - 2 * ((x >> j) & 1) for j in range(4)]


def square_class(q):
    """1 or 2 when the positive rational q is a square or twice a square, else 0."""
    n = q.numerator * q.denominator
    for c in (1, 2):
        m = n * c
        r = int(round(m ** 0.5))
        if r * r == m:
            return c
    return 0


def root(lam):
    """sqrt(lam) in Q(sqrt 2) for lam in Q^2 or 2 Q^2."""
    c = square_class(lam)
    m = lam.numerator * lam.denominator * c
    r = int(round(m ** 0.5))
    return Q2(Fraction(r, lam.denominator)) if c == 1 else Q2(0, Fraction(r, 2 * lam.denominator))


def dictionary(maxent=1):
    out = []
    for v in itertools.product(range(-maxent, maxent + 1), repeat=5):
        if any(v) and next(c for c in v if c) > 0 and gcd(*[abs(c) for c in v]) == 1:
            out.append(v)
    return out


def lp_terms(table, W, tries=60, seed=1, maxent=1):
    """Sparse term lists (label, vector, lam) with sum_t lam v v^T = I and the Gram conditions."""
    import numpy as np
    from scipy.optimize import linprog

    A = support(W)
    f = [(table >> x) & 1 for x in range(16)]
    S = np.array([signs(x) for x in range(16)], dtype=float)
    psi = S * np.array([float(W[k].a + W[k].b * 2 ** 0.5) for k in range(5)])
    vecs = np.array([v for v in dictionary(maxent) if all(v[k] == 0 for k in range(5) if k not in A)])
    nv = len(vecs)
    rows, rhs = [], []
    for k in A:
        for l in A:
            if l < k:
                continue
            r = np.zeros(5 * nv)
            for j in range(5):
                r[j * nv:(j + 1) * nv] = vecs[:, k] * vecs[:, l]
            rows.append(r)
            rhs.append(1.0 if k == l else 0.0)
    for x in range(16):
        for y in range(x + 1, 16):
            if f[x] != f[y]:
                r = np.zeros(5 * nv)
                for j in range(5):
                    sj = S[x, j] * S[y, j]
                    r[j * nv:(j + 1) * nv] = sj * (vecs @ psi[x]) * (vecs @ psi[y])
                rows.append(r)
                rhs.append(0.0)
    rng = np.random.default_rng(seed)
    found = {}
    for _ in range(tries):
        res = linprog(rng.random(5 * nv), A_eq=np.array(rows), b_eq=np.array(rhs),
                      bounds=(0, None), method="highs-ds")
        if res.status != 0:
            return []
        terms = tuple((int(i // nv), tuple(int(c) for c in vecs[i % nv]),
                       Fraction(res.x[i]).limit_denominator(1000))
                      for i in np.nonzero(res.x > 1e-9)[0])
        if exact_terms(table, terms, W) and all(square_class(l) for _, _, l in terms):
            found[terms] = len(terms)
    return sorted(found, key=lambda t: (len(t), max(l.denominator for _, _, l in t)))


def support(W):
    return tuple(k for k in range(5) if W[k])


def exact_terms(table, terms, W):
    """Exact check of the linear conditions for a term list."""
    A = support(W)
    f = [(table >> x) & 1 for x in range(16)]
    for k in A:
        for l in A:
            if l >= k and sum(lam * v[k] * v[l] for _, v, lam in terms) != (1 if k == l else 0):
                return False
    for x in range(16):
        for y in range(x + 1, 16):
            if f[x] != f[y]:
                sx, sy = signs(x), signs(y)
                tot = ZERO
                for j, v, lam in terms:
                    sj = sx[j] * sy[j]
                    px = sum((W[k] * (sx[k] * v[k]) for k in A), ZERO)
                    py = sum((W[k] * (sy[k] * v[k]) for k in A), ZERO)
                    tot = tot + px * py * (sj * lam)
                if tot:
                    return False
    return True


# vectors are lists of Q2


def dot(u, v):
    return sum((a * b for a, b in zip(u, v)), ZERO)


def reflect(w, v):
    """Apply I - 2 w w^T / (w.w) to v."""
    c = dot(w, v) * 2 / dot(w, w)
    return [a - c * b for a, b in zip(v, w)]


def apply(gates, v):
    for w in gates:
        v = reflect(w, v)
    return v


def reflection_to(x, e):
    """Gate list mapping the unit vector x to e (empty when equal)."""
    if x == e:
        return []
    return [[a - b for a, b in zip(x, e)]]


def unit(d, b):
    return [ONE if i == b else ZERO for i in range(d)]


def isometry_gates(images, targets):
    """Reflections R_1..R_m (applied in this order) with R_m...R_1 images[i] = targets[i]."""
    gates = []
    cur = [list(v) for v in images]
    for i, e in enumerate(targets):
        x = apply(gates, cur[i])
        g = reflection_to(x, e)
        gates += g
    return gates


def build_u0_u1(terms, W):
    """Labels q, input states, a, and the gate lists of U0 and U1 (as applied to vectors)."""
    A = support(W)
    count = [0] * 5
    for j, _, _ in terms:
        count[j] += 1
    slots = [max(count[j], 1 if j in A else 0) for j in range(5)]
    q = [j for j in range(5) for _ in range(slots[j])]
    d = len(q)
    start = [sum(slots[:j]) for j in range(5)]
    inputs = [start[k] for k in A]
    used = [0] * 5
    images = [[ZERO] * d for _ in A]
    for j, v, lam in terms:
        b = start[j] + used[j]
        used[j] += 1
        r = root(lam)
        for i, k in enumerate(A):
            images[i][b] = r * v[k]
    amp = (sum((c * c for c in W), ZERO)).sqrt().inv()
    a = [ZERO] * d
    for b, k in zip(inputs, A):
        a[b] = amp * W[k]
    g0 = reflection_to(unit(d, 0), a)
    g1 = isometry_gates(images, [unit(d, b) for b in inputs])
    # U1 = R_1 R_2 ... so apply the stored list reversed
    return q, d, a, g0, list(reversed(g1))


def oracle(q, x, v):
    s = signs(x)
    return [(-c if s[q[b]] < 0 else c) for b, c in enumerate(v)]


def final_states(q, a, g0, g1):
    f = []
    for x in range(16):
        v = unit(len(q), 0)
        v = apply(g0, v)
        v = oracle(q, x, v)
        v = apply(g1, v)
        v = oracle(q, x, v)
        f.append(v)
    return f


def stage_gram(states, table):
    f = [(table >> x) & 1 for x in range(16)]
    return [(x, y) for x in range(16) for y in range(x + 1, 16)
            if f[x] != f[y] and dot(states[x], states[y])]


def sub(u, v):
    return [a - b for a, b in zip(u, v)]


def scale(c, v):
    return [c * a for a in v]


def independent(vectors):
    """A maximal independent subset, keeping the given order."""
    basis, echelon = [], []
    for v in vectors:
        r = list(v)
        for pivot, e in echelon:
            if r[pivot]:
                r = sub(r, scale(r[pivot] / e[pivot], e))
        piv = next((i for i, c in enumerate(r) if c), None)
        if piv is not None:
            echelon.append((piv, r))
            basis.append(v)
    return basis


def gram_det(vectors):
    """Determinant of the Gram matrix by elimination."""
    n = len(vectors)
    m = [[dot(u, v) for v in vectors] for u in vectors]
    det = ONE
    for c in range(n):
        p = next((i for i in range(c, n) if m[i][c]), None)
        if p is None:
            return ZERO
        if p != c:
            m[c], m[p] = m[p], m[c]
            det = -det
        det = det * m[c][c]
        for i in range(c + 1, n):
            f = m[i][c] / m[c][c]
            m[i] = [a - f * b for a, b in zip(m[i], m[c])]
    return det


def orthonormalize(basis, seed=0, tries=20000):
    """An orthonormal basis of span(basis) over Q(sqrt 2) by Gram-Schmidt on searched combinations."""
    import random

    rng = random.Random(seed)
    coef = [Q2(0), Q2(1), Q2(-1), Q2(0, 1), Q2(0, -1), Q2(2), Q2(-2)]
    out = []
    for _ in range(tries):
        if len(out) == len(basis):
            return out
        v = [ZERO] * len(basis[0])
        for b in basis:
            c = rng.choice(coef)
            v = [x + c * y for x, y in zip(v, b)]
        for o in out:
            v = sub(v, scale(dot(v, o), o))
        n = dot(v, v)
        r = n.sqrt() if n else None
        if r:
            out.append(scale(r.inv(), v))
    return out if len(out) == len(basis) else None


def pad(v, d):
    return list(v) + [ZERO] * (d - len(v))


def final_gates(states, table, spare=3):
    """U2 gates and out labels, adding up to `spare` idle basis states when needed."""
    f = [(table >> x) & 1 for x in range(16)]
    d0 = len(states[0])
    for s in range(spare + 1):
        d = d0 + s
        ws = [independent([pad(states[x], d) for x in range(16) if f[x] == c]) for c in (0, 1)]
        c = 1 if len(ws[1]) <= len(ws[0]) else 0
        gens = ws[c]
        delta = gram_det(gens)
        extras = [[]]
        if delta.sqrt() is None:
            if s < 2:
                continue
            extras = []
            cs = [Q2(0), Q2(1), Q2(0, 1), Q2(2), Q2(1, 1), Q2(1, -1)]
            for tup in itertools.product(cs, repeat=s):
                z = [ZERO] * d0 + list(tup)
                if (delta * dot(z, z)).sqrt():
                    extras.append([z])
        for ex in extras:
            for seed in range(3):
                bas = orthonormalize(gens + ex, seed=seed)
                if bas:
                    return d, c, bas
    return None


def to_gates_u2(d, c, bas):
    """Reflections sending the orthonormal basis onto the first coordinates; out marks them c."""
    targets = [unit(d, b) for b in range(len(bas))]
    gates = isometry_gates(bas, targets)
    out = [1 - c] * d
    for b in range(len(bas)):
        out[b] = c
    return gates, out


def clean(w):
    """Scale a reflection vector to coprime integer coordinates a + b sqrt 2 (reflection is scale free)."""
    from math import lcm

    den = 1
    for c in w:
        den = lcm(den, c.a.denominator, c.b.denominator)
    ints = [(int(c.a * den), int(c.b * den)) for c in w]
    g = 0
    for a, b in ints:
        g = gcd(g, gcd(a, b))
    return [fmt(Q2(a // g, b // g)) for a, b in ints]


def build(table, tries=40):
    """The smallest algorithm found for the table, as a JSON ready dict (or None)."""
    best = None
    cands = [(W, t) for W in SUPPORTS for t in lp_terms(table, W, tries=tries)[:4]]
    for W, terms in cands:
        q, d, a, g0, g1 = build_u0_u1(terms, W)
        final = final_gates(final_states(q, a, g0, g1), table)
        if final is None:
            continue
        dim, c, bas = final
        g2, out = to_gates_u2(dim, c, bas)
        if best is None or dim < best[0]:
            best = (dim, q + [0] * (dim - d), out, g0, g1, g2)
    if best is None:
        return None
    dim, q, out, g0, g1, g2 = best
    return {
        "schema_version": SCHEMA,
        "table": f"{table:04x}",
        "field": "Q(sqrt2)",
        "queries": 2,
        "dim": dim,
        "labels": q,
        "start": 0,
        "out": out,
        "gates": {name: [clean(pad(w, dim)) for w in g]
                  for name, g in (("U0", g0), ("U1", g1), ("U2", g2))},
    }


def main():
    from .yyh24 import F, canonical, table_of

    target = ROOT / "data" / "exact_algorithms"
    target.mkdir(parents=True, exist_ok=True)
    for k in F[4]:
        table = canonical(table_of(k), 4)
        if (target / f"n4-{table:04x}.json").exists() and "--force" not in sys.argv:
            continue
        rec = build(table)
        if rec is None:
            print(f"f{k} {table:04x}: no algorithm found")
            continue
        rec["yyh24"] = f"f{k}"
        (target / f"n4-{table:04x}.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(f"f{k} {table:04x}: dim {rec['dim']}")


if __name__ == "__main__":
    main()

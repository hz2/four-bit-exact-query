"""Check the premise and the finite tables of Ye, Yang and Huang's two-query characterization.

Ye, Yang and Huang (Information and Computation 298, 105166, 2024; library key
ye-yang-huang-exact-two-query-quantum-algorithms-2024) characterize every nondegenerate Boolean
function with Q_E = 2: 27 functions up to NPN equivalence, on 2 to 6 variables. Their one
numerical assumption is Eq. (6): the nondegenerate 4-bit functions with Q_E = 2 are exactly
f13..f24, taken from the numerical tables of Montanaro, Jozsa and Mitchison. Their proofs use
both directions: f13..f24 have Q_E = 2, and every other nondegenerate 4-bit function has
Q_E >= 3 (the step "p in N4/F4, so Q_E(p) >= 3" in Theorems 5 and 6).

`premise` decides Eq. (6), and Eqs. (4) and (5) for 2 and 3 bits, from the proven four-bit
table (data/n4-rigor.csv, every class backed by exact certificates). `tables` rechecks the
finite facts the case analysis relies on: Tables 1 to 4 (expressions, degrees, maximal
monomials, restriction types) and Facts 1 to 6. `upper_five_six` proves Q_E = 2 for f25..f29
without numerics: a depth-2 decision tree over bits and two-bit parities gives Q_E <= 2
(Deutsch), and degree 3 or 4 gives Q_E >= 2.

Variables x1..xn of the paper are truth table bits 0..n-1.
"""

import csv
import json
from functools import cache
from itertools import combinations
from pathlib import Path

from .boolean import orbit, restrict

TABLE = Path(__file__).parent / "data" / "n4-rigor.csv"


def xor(*bits):
    return sum(bits) % 2


def sel(a, b, c):
    """SEL(a, b, c) = b if a = 0 else c."""
    return c if a else b


# the paper's Tables 1 and 2: (arity, expression, degree, maximal monomials {variables: coef})
FUNCTIONS = {
    0: (0, lambda x: 0, 0, {(): 0}),
    1: (1, lambda x: x[1], 1, {(1,): 1}),
    2: (2, lambda x: xor(x[1], x[2]), 2, {(1, 2): -2}),
    3: (2, lambda x: x[1] & x[2], 2, {(1, 2): 1}),
    4: (3, lambda x: xor(x[1], x[2]) & x[3], 3, {(1, 2, 3): -2}),
    5: (3, lambda x: (x[1] | x[2]) & x[3], 3, {(1, 2, 3): -1}),
    6: (3, lambda x: int(x[1] + x[2] + x[3] == 2), 3, {(1, 2, 3): -3}),
    7: (3, lambda x: int(x[1] + x[2] + x[3] >= 2), 3, {(1, 2, 3): -2}),
    8: (3, lambda x: xor(x[1] | x[2], x[3]), 3, {(1, 2, 3): 2}),
    9: (3, lambda x: sel(x[1], x[2], x[3]), 2, {(1, 2): -1, (1, 3): 1}),
    10: (3, lambda x: (x[1] & x[2]) | ((1 - x[1]) & (1 - x[2]) & x[3]), 3, {(1, 2, 3): 1}),
    11: (3, lambda x: xor(x[1], x[2], x[3]), 3, {(1, 2, 3): 4}),
    12: (3, lambda x: int(len({x[1], x[2], x[3]}) == 2), 2,
         {(1, 2): -1, (2, 3): -1, (1, 3): -1}),
    13: (4, lambda x: xor(x[1], x[2]) & xor(x[3], x[4]), 4, {(1, 2, 3, 4): 4}),
    14: (4, lambda x: sel(xor(x[1], x[2]), x[1], xor(x[3], x[4])), 4, {(1, 2, 3, 4): 4}),
    15: (4, lambda x: sel(xor(x[1], x[2]), x[3], x[4]), 3, {(1, 2, 3): 2, (1, 2, 4): -2}),
    16: (4, lambda x: sel(x[4], xor(x[1], x[2]), x[3]), 3, {(1, 2, 4): 2}),
    17: (4, lambda x: sel(xor(x[1], x[2]), x[3], xor(x[3], x[4])), 4, {(1, 2, 3, 4): 4}),
    18: (4, lambda x: xor(x[3], x[4]) & (xor(x[1], x[4]) | xor(x[2], x[4])), 4,
         {(1, 2, 3, 4): 2}),
    19: (4, lambda x: int(x[1] + x[2] + x[3] + x[4] == 2), 4, {(1, 2, 3, 4): 6}),
    20: (4, lambda x: sel(xor(x[1], x[2]), xor(x[1], x[3]), x[4]), 3, {(1, 2, 4): -2}),
    21: (4, lambda x: sel(xor(x[1], x[2]), xor(x[1], x[4]), xor(x[3], x[4])), 4,
         {(1, 2, 3, 4): 4}),
    22: (4, lambda x: sel(xor(x[1], x[2]), xor(x[1], x[3]), xor(x[1], x[4])), 2,
         {(2, 4): 1, (1, 4): -1, (1, 3): -1, (2, 3): -1}),
    23: (4, lambda x: sel(x[4], xor(x[1], x[2]), xor(x[1], x[3])), 3,
         {(1, 2, 4): 2, (1, 3, 4): -2}),
    24: (4, lambda x: xor(x[1], x[2], x[3], x[4]), 4, {(1, 2, 3, 4): -8}),
    25: (5, lambda x: sel(x[5], xor(x[1], x[2]), xor(x[3], x[4])), 3,
         {(1, 2, 5): 2, (3, 4, 5): -2}),
    26: (5, lambda x: sel(xor(x[1], x[2]), x[5], xor(x[3], x[4])), 4, {(1, 2, 3, 4): 4}),
    27: (5, lambda x: sel(xor(x[1], x[2]), xor(x[1], x[5]), xor(x[3], x[4])), 4,
         {(1, 2, 3, 4): 4}),
    28: (5, lambda x: sel(xor(x[1], x[2]), xor(x[4], x[5]), xor(x[3], x[4])), 4,
         {(1, 2, 3, 4): 4, (1, 2, 4, 5): -4}),
    29: (6, lambda x: sel(xor(x[1], x[2]), xor(x[3], x[4]), xor(x[5], x[6])), 4,
         {(1, 2, 5, 6): 4, (1, 2, 3, 4): -4}),
}

F = {2: [3], 3: list(range(4, 13)), 4: list(range(13, 25)), 5: list(range(25, 29)), 6: [29]}

# Table 3 and Table 4: per variable, one function (both restrictions) or (x_i = 0, x_i = 1)
TABLE3 = {
    13: [4, 4, 4, 4], 14: [4, 4, 7, 7], 15: [9, 9, 4, 4], 16: [9, 9, 4, (2, 1)],
    17: [8, 8, 4, (1, 11)], 18: [10, 10, 5, 5], 19: [6, 6, 6, 6], 20: [9, 9, 7, 12],
    21: [8, 8, 8, 7], 22: [9, 9, 9, 9], 23: [9, 8, 8, 2], 24: [11, 11, 11, 11],
}
TABLE4 = {
    25: [16, 16, 16, 16, 2], 26: [16, 16, 15, 15, 13], 27: [16, 16, 20, 20, 14],
    28: [23, 23, 17, 15, 17],
}


def table_of(index, n=None):
    """Truth table of f_index on n >= its arity variables (extra variables are dummies)."""
    arity, expression = FUNCTIONS[index][:2]
    n = arity if n is None else n
    return sum(expression([None] + [(x >> b) & 1 for b in range(n)]) << x for x in range(1 << n))


def pad(table, k, n):
    """A k-variable table as an n-variable table that ignores the extra variables."""
    low = (1 << k) - 1
    return sum(((table >> (x & low)) & 1) << x for x in range(1 << n))


@cache
def canonical(table, n):
    return min(orbit(table, n))


def same(a, ka, b, kb):
    """NPN equivalence of functions given on ka and kb variables."""
    n = max(ka, kb)
    return canonical(pad(a, ka, n), n) == canonical(pad(b, kb, n), n)


def depends(table, n, i):
    return restrict(table, n, i, 0) != restrict(table, n, i, 1)


def nondegenerate(table, n):
    return all(depends(table, n, i) for i in range(n))


def coefficients(table, n):
    """Multilinear coefficients over {0,1}^n (Moebius transform), indexed by subset mask."""
    c = [(table >> x) & 1 for x in range(1 << n)]
    for v in range(n):
        for x in range(1 << n):
            if x >> v & 1:
                c[x] -= c[x ^ (1 << v)]
    return c


def maximal(table, n):
    """(degree, {variables 1-based: coefficient}) of the top-degree monomials."""
    c = coefficients(table, n)
    degree = max((s.bit_count() for s in range(1 << n) if c[s]), default=0)
    top = {tuple(v + 1 for v in range(n) if s >> v & 1): c[s] for s in range(1 << n)
           if c[s] and s.bit_count() == degree}  # fmt: skip
    return degree, top or {(): 0}


@cache
def proven4():
    """Q_E of every 4-bit table from the proven class table."""
    values = {}
    with TABLE.open() as handle:
        for row in csv.DictReader(handle):
            if row["status"] != "proven" or row["lower"] != row["upper"]:
                raise ValueError(f"class {row['class']} is not proven")
            for member in orbit(int(row["table"], 16), 4):
                values[member] = int(row["upper"])
    return values


def q_e(table, k):
    """Proven Q_E of a function of k <= 4 variables."""
    return proven4()[pad(table, k, 4)]


def classes(n):
    """Least representatives of the NPN classes on n <= 4 variables."""
    seen, out = set(), []
    for table in range(1 << (1 << n)):
        if table not in seen:
            seen |= orbit(table, n)
            out.append(table)
    return out


def premise():
    """Eqs. (4) to (6): for n = 2, 3, 4 the nondegenerate classes with Q_E = 2 are F_n."""
    report = {}
    for n in (2, 3, 4):
        nondeg = [t for t in classes(n) if nondegenerate(t, n)]
        two = sorted(t for t in nondeg if q_e(t, n) == 2)
        expected = sorted(canonical(table_of(k), n) for k in F[n])
        if two != expected:
            raise AssertionError(f"n={n}: Q_E = 2 classes differ from F_{n}")
        values = {}
        for t in nondeg:
            values[q_e(t, n)] = values.get(q_e(t, n), 0) + 1
        report[n] = {"nondegenerate_classes": len(nondeg), "q_e": dict(sorted(values.items()))}
    return report


def restriction_cell(index, i):
    """What Tables 3 and 4 should say for variable i (1-based) of f_index."""
    n = FUNCTIONS[index][0]
    t = table_of(index)
    sides = [restrict(t, n, i - 1, b) for b in (0, 1)]
    matches = [[k for k in FUNCTIONS if FUNCTIONS[k][0] <= n - 1
                and same(s, n - 1, table_of(k), FUNCTIONS[k][0])] for s in sides]  # fmt: skip
    return matches


def one_variable(table, n):
    """Classes of the restrictions that fix one variable."""
    return {canonical(restrict(table, n, i, b), n - 1) for i in range(n) for b in (0, 1)}


def broad_fact4():
    """Pairs in F4 for which Fact 4 fails if subfunctions of every size count."""
    bad = []
    for a, b in combinations(F[4], 2):
        ta, tb = table_of(a), table_of(b)
        sa, sb = subfunctions(ta, 4), subfunctions(tb, 4)
        if not any(canonical(restrict(ta, 4, i, 0), 3) not in sb
                   or canonical(restrict(tb, 4, i, 0), 3) not in sa for i in range(4)):  # fmt: skip
            bad.append((a, b))
    return bad


def subfunctions(table, n):
    """Every restriction of f (fix any set of variables), padded back to n - 1 variables."""
    out = set()
    for fixed in range(1, n + 1):
        for chosen in combinations(range(n), fixed):
            for values in range(1 << fixed):
                t, k = table, n
                for pos, v in sorted(zip(chosen, range(fixed)), reverse=True):
                    t, k = restrict(t, k, pos, (values >> v) & 1), k - 1
                out.add(canonical(pad(t, k, n - 1), n - 1))
    return out


def tables():
    """Tables 1 to 4 and Facts 1 to 6, each recomputed."""
    for k, (arity, _, degree, top) in FUNCTIONS.items():
        t = table_of(k)
        if k > 0 and not nondegenerate(t, arity):
            raise AssertionError(f"f{k} is degenerate")
        if maximal(t, arity) != (degree, top):
            raise AssertionError(f"f{k}: maximal monomials {maximal(t, arity)}")
    for n in range(2, 7):
        reps = [canonical(table_of(k), n) for k in F[n]]
        if len(set(reps)) != len(reps):
            raise AssertionError(f"F_{n} has two isomorphic functions")
    for stated, n in ((TABLE3, 4), (TABLE4, 5)):
        for index, row in stated.items():
            for i, cell in enumerate(row, start=1):
                got = restriction_cell(index, i)
                want = [cell, cell] if isinstance(cell, int) else list(cell)
                if any(w not in g for w, g in zip(want, got)):
                    raise AssertionError(f"Table for f{index}, x{i}: {got} vs {cell}")
    # Fact 2 and Fact 5 (second part): which restrictions are nondegenerate
    for index in F[4]:
        t = table_of(index)
        variables = range(3) if index in (16, 17, 23) else range(4)
        if not all(nondegenerate(restrict(t, 4, i, b), 3) for i in variables for b in (0, 1)):
            raise AssertionError(f"Fact 2 fails for f{index}")
    for index in F[5]:
        t = table_of(index)
        for i in range(5):
            r0, r1 = restrict(t, 5, i, 0), restrict(t, 5, i, 1)
            if not same(r0, 4, r1, 4):
                raise AssertionError(f"Fact 5 fails for f{index}, x{i + 1}")
            if nondegenerate(r0, 4) == (index == 25 and i == 4):
                raise AssertionError(f"Fact 5 degeneracy fails for f{index}, x{i + 1}")
    # Fact 3: only f17 and f24 have a subfunction isomorphic to f11
    f11 = canonical(pad(table_of(11), 3, 3), 3)
    having = sorted(k for k in F[4] if f11 in subfunctions(table_of(k), 4))
    if not set(having) <= {17, 24}:
        raise AssertionError(f"Fact 3 fails: {having}")
    # Facts 4 and 6 compare one-variable restrictions, the reading Lemmas 3 and 4 use; with
    # subfunctions of every size Fact 4 fails for f15, f16 (see `broad_fact4`)
    for n in (4, 5):
        for a, b in combinations(F[n], 2):
            ta, tb = table_of(a), table_of(b)
            sa, sb = one_variable(ta, n), one_variable(tb, n)
            if not any(canonical(restrict(ta, n, i, 0), n - 1) not in sb
                       or canonical(restrict(tb, n, i, 0), n - 1) not in sa
                       for i in range(n)):  # fmt: skip
                raise AssertionError(f"Fact {4 if n == 4 else 6} fails: f{a}, f{b}")
    return {"functions": len(FUNCTIONS), "table3_cells": 48, "table4_cells": 20}


def parity_depth_at_most(table, n, depth, domain=None):
    """True when a decision tree over bits and two-bit parities of this depth computes f."""
    if domain is None:
        domain = (1 << (1 << n)) - 1
    values = {(table >> x) & 1 for x in range(1 << n) if domain >> x & 1}
    if len(values) <= 1:
        return True
    if depth == 0:
        return False
    queries = [(i,) for i in range(n)] + list(combinations(range(n), 2))
    for q in queries:
        zero = sum(1 << x for x in range(1 << n)
                   if domain >> x & 1 and sum(x >> b & 1 for b in q) % 2 == 0)  # fmt: skip
        if parity_depth_at_most(table, n, depth - 1, zero) and parity_depth_at_most(
            table, n, depth - 1, domain ^ zero
        ):
            return True
    return False


def upper_five_six():
    """Q_E(f25..f29) = 2: parity trees of depth 2 above, degree 3 or 4 below."""
    for k in F[5] + F[6]:
        arity, _, degree, _ = FUNCTIONS[k]
        if not parity_depth_at_most(table_of(k), arity, 2) or not 3 <= degree <= 4:
            raise AssertionError(f"f{k}")
    return {"proven_q_e_2": [f"f{k}" for k in F[5] + F[6]]}


def main():
    print(json.dumps({"premise": premise(), "tables": tables(), "upper": upper_five_six()}))


if __name__ == "__main__":
    main()

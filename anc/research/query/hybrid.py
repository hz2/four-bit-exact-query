"""Upper bounds on Q_E from one query plus a proven smaller table.

One query can learn x_i exactly (a classical query) or x_i XOR x_j exactly (Deutsch: prepare
(|i> + |j>)/sqrt 2, query, measure in the +/- basis). Either way the rest of the computation is a
function of one fewer variable: f restricted to x_i = c, or f with x_j replaced by x_i XOR c. If
every branch g_c has an exact algorithm with at most q queries, measuring and then running g_c's
algorithm (padded to q queries) is an exact algorithm for f with 1 + q queries. So

    Q_E(f) <= 1 + max_c Q_E(g_c),

and the right side is rigorous whenever the Q_E(g_c) are proven, which the four-bit table is
(data/n4-rigor.csv, every row proven by certificates that `verify` re-checks).
"""

import csv
from functools import cache
from pathlib import Path

from .boolean import orbit, restrict

TABLE = Path(__file__).parent / "data" / "n4-rigor.csv"


@cache
def proven(n=4):
    """Q_E of every n-bit truth table, from the proven class table."""
    if n != 4:
        raise ValueError("only the four-bit table is proven")
    values = {}
    with TABLE.open() as handle:
        for row in csv.DictReader(handle):
            if row["status"] != "proven" or row["lower"] != row["upper"]:
                raise ValueError(f"class {row['class']} is not proven")
            for member in orbit(int(row["table"], 16), n):
                values[member] = int(row["upper"])
    return values


def substitute(table, n, i, j, c):
    """f with x_j replaced by x_i XOR c, as a table on the other n - 1 variables."""
    result = 0
    for y in range(1 << (n - 1)):
        low = y & ((1 << j) - 1)
        x = low | ((y >> j) << (j + 1))
        x |= (((x >> i) & 1) ^ c) << j
        result |= ((table >> x) & 1) << y
    return result


def branches(table, n):
    """Every one-query split: (kind, bits, the two branch tables on n - 1 variables)."""
    for i in range(n):
        yield "bit", (i,), (restrict(table, n, i, 0), restrict(table, n, i, 1))
    for i in range(n):
        for j in range(i + 1, n):
            yield "parity", (i, j), (substitute(table, n, i, j, 0), substitute(table, n, i, j, 1))


def upper(table, n):
    """The best bound 1 + max Q_E(branch) over all one-query splits, with the split behind it."""
    if n != 5:
        raise ValueError("branches must land in the proven four-bit table")
    q = proven(4)
    best = None
    for kind, bits, (g0, g1) in branches(table, n):
        bound = 1 + max(q[g0], q[g1])
        if best is None or bound < best["bound"]:
            best = {"bound": bound, "split": kind, "bits": list(bits),
                    "branches": [f"{g0:04x}", f"{g1:04x}"]}  # fmt: skip
    return best


def check(table, n, cert, q=None):
    """True when the stored split gives cert['bound'] from q, by default the stored class table."""
    q = proven(4) if q is None else q
    kind, bits = cert["split"], tuple(cert["bits"])
    if kind == "bit" and len(bits) == 1:
        tables = (restrict(table, n, bits[0], 0), restrict(table, n, bits[0], 1))
    elif kind == "parity" and len(bits) == 2 and bits[0] != bits[1]:
        tables = tuple(substitute(table, n, bits[0], bits[1], c) for c in (0, 1))
    else:
        return False
    if [f"{g:04x}" for g in tables] != cert["branches"]:
        return False
    return all(g in q for g in tables) and 1 + max(q[g] for g in tables) == cert["bound"]

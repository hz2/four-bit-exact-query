"""Machine check of Theorems 5 and 6 of Ye, Yang and Huang (2024), from their Theorem 4.

Theorem 4 (analytic, uses only Theorem 1 and Table 1): every nondegenerate n-bit h with
Q_E(h) = 2, n >= 4, is up to NPN equivalence SEL(x_n, g0, g1) = g0 if x_n = 0 else g1, with g0
one of the representatives F_{n-1} and Q_E(g1) <= 2. So enumerating g0 in F_{n-1} and every
table g1 with Q_E(g1) <= 2 covers every such h. Each candidate is then filtered by exact
necessary conditions for Q_E(h) <= 2:

- nondegenerate, and degree at most 4 (Q_E >= deg / 2);
- every restriction x_i = b and every substitution x_j := x_i XOR c has Q_E <= 2, because
  neither can raise Q_E (restriction is a special case of a query answer; for the substitution
  see Lemma 2 of the paper, and by symmetry it holds for any pair i, j).

What survives is grouped into NPN classes. Each class is either one of F_n (Q_E = 2 by a
depth-2 parity tree, yyh24.upper_five_six) or gets an exact certificate that Q_E >= 3. The
lower-bound lookups at n - 1 bits come from the proven four-bit table for n = 5 and from the
n = 5 result for n = 6.

Run: nix develop -c python -m research.query.yyh24_theorems
"""

import json
import time
from pathlib import Path

from . import bss_dual, sos
from .boolean import orbit, restrict
from .hybrid import substitute
from .yyh24 import F, canonical, coefficients, nondegenerate, pad, proven4, table_of

DATA = Path(__file__).parent / "data"
CERTS = DATA / "yyh24-certificates"


def degree(table, n):
    c = coefficients(table, n)
    return max((s.bit_count() for s in range(1 << n) if c[s]), default=0)


def at_most_two(n):
    """Every n-bit table with Q_E <= 2, for n = 4 (proven table) or n = 5 (Theorem 5)."""
    if n == 4:
        return {t for t, q in proven4().items() if q <= 2}
    if n == 5:
        tables = set()
        for t in at_most_two(4):
            padded = pad(t, 4, 5)
            if padded not in tables:
                tables |= orbit(padded, 5)
        for k in F[5]:
            tables |= orbit(table_of(k), 5)
        return tables
    raise ValueError("n must be 4 or 5")


def passes(h, n, small):
    """Exact necessary conditions for Q_E(h) <= 2 given the (n-1)-bit tables with Q_E <= 2."""
    if not nondegenerate(h, n) or degree(h, n) > 4:
        return False
    for i in range(n):
        for b in (0, 1):
            if restrict(h, n, i, b) not in small:
                return False
    for i in range(n):
        for j in range(n):
            if i != j:
                for c in (0, 1):
                    if substitute(h, n, i, j, c) not in small:
                        return False
    return True


def lower_certificate(table, n):
    """An exactly checked certificate that Q_E >= 3, as (kind, record), or None."""
    for side in ("f", "1-f"):
        y = sos.find(table, n, 2, side)
        if y is not None:
            return "sos", {"side": side, "y": [str(v) for v in y]}
    dual = bss_dual.find(table, n, 2)
    if dual is not None:
        return "bss_dual", {"ys": [[[str(v) for v in r] for r in m] for m in dual[0]],
                            "z": [[str(v) for v in r] for r in dual[1]]}  # fmt: skip
    return None


def theorem(n, write=True):
    """Classify every candidate of Theorem 4 at n bits; return the counts and the closures."""
    start = time.time()
    small = at_most_two(n - 1)
    size = 1 << (n - 1)
    known = {canonical(table_of(k), n): f"f{k}" for k in F[n]}
    counts = {"g0": len(F[n - 1]), "g1": len(small), "candidates": 0, "after_filters": 0}
    survivors = set()
    for k in F[n - 1]:
        g0 = table_of(k, n - 1)
        for g1 in small:
            counts["candidates"] += 1
            h = g0 | (g1 << size)
            if passes(h, n, small):
                counts["after_filters"] += 1
                survivors.add(h)
    classes = {}
    for h in survivors:
        rep = canonical(h, n)
        classes.setdefault(rep, 0)
        classes[rep] += 1
    closed = {}
    for rep in sorted(classes):
        width = (1 << n) // 4
        name = f"{rep:0{width}x}"
        if rep in known:
            closed[name] = {"closed_by": f"isomorphic to {known[rep]}"}
            continue
        found = lower_certificate(rep, n)
        if found is None:
            closed[name] = {"closed_by": "open"}
            continue
        kind, record = found
        closed[name] = {"closed_by": kind, "lower": 3}
        if write:
            CERTS.mkdir(parents=True, exist_ok=True)
            (CERTS / f"n{n}-{name}-{kind}-t2.json").write_text(
                json.dumps({"table": name, "n": n, "t": 2, "kind": kind, **record}))
    counts["classes"] = len(classes)
    missing = sorted(v for k, v in known.items() if k not in classes)
    return {"n": n, **counts, "survivor_classes": closed, "f_n_not_reached": missing,
            "seconds": round(time.time() - start, 1)}  # fmt: skip


def lemma6_claim():
    """The finite step of Lemma 6: the one remaining 7-bit candidate has a bad subfunction.

    f = SEL(x1 + x2 + x7, x3 + x4 + x7, x5 + x6 + x7) over GF(2). Its restriction x1 = 0 is a
    nondegenerate 6-bit function not isomorphic to f29, so by Theorem 6 it has Q_E >= 3, and
    so does f.
    """
    def f(x):
        a, b, c = (x[0] ^ x[1] ^ x[6]), (x[2] ^ x[3] ^ x[6]), (x[4] ^ x[5] ^ x[6])
        return c if a else b

    table = sum(f([(x >> v) & 1 for v in range(7)]) << x for x in range(1 << 7))
    sub = restrict(table, 7, 0, 0)
    ok = nondegenerate(sub, 6) and sub not in orbit(table_of(29), 6)
    return {"restriction_nondegenerate_and_not_f29": ok}


def main():
    result = {"5": theorem(5), "6": theorem(6), "lemma6": lemma6_claim()}
    (DATA / "yyh24-theorems.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

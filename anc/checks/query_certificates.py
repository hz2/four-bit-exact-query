"""Independent re-check of the exact quantum query complexity results.

A second checker for the four-bit Q_E table and the five-bit sample, so neither result rests on
one program (quantum#26). It reads the stored certificates and data, never imports
`research.query`, and uses different algorithms wherever it can:

- positive semidefiniteness by the signs of the exact characteristic polynomial (Hessenberg
  reduction over the rationals), not by LDL^T elimination;
- sum-of-squares certificates in the +-1 Fourier basis, not the 0/1 monomial basis;
- feasible points by the congruence M = W^T Y W: Y >= 0 implies M >= 0, so only the small Y is
  tested for PSD and the 2^n x 2^n Gram matrices only for the linear constraints;
- NPN classes by its own orbit enumeration;
- the 103 explicit circuits as classical parity decision trees, not by simulating unitaries.

What each bound rests on, with x_0 the least significant input bit of a truth table index:

- Q_E(f) >= ceil(deg f / 2) (Beals et al. 2001, Theorem 4.3 of arXiv:quant-ph/9802049);
- Q_E(f) >= k if a restriction of f is AND or OR of k literals, since Q_E(OR_k) = k
  (Beals et al., Proposition 6.1 of arXiv:quant-ph/9802049: Q_0(OR_k) = k, and Q_E >= Q_0) and
  restriction cannot increase Q_E;
- the zero-error Barnum-Saks-Szegedy SDP (Montanaro, Jozsa and Mitchison 2015, Definition 1):
  an exact T-query algorithm exists iff PSD M[t][i] (t < T, i = 0..n, index 0 idle) satisfy
  sum_i M[0][i] = J, sum_i M[t][i] = sum_i S_i o M[t-1][i], and
  F = sum_i S_i o M[T-1][i] vanishes where f(x) != f(y); S_i[x][y] = (-1)^(x_i + y_i), S_0 = J.
  Complex Hermitian solutions reduce to real ones by taking real parts, so real certificates
  suffice in both directions;
- one exact query computes x_i or x_i XOR x_j (Deutsch), so a decision tree that queries bits
  or two-bit parities with depth T gives Q_E <= T, and so does one such query followed by exact
  algorithms for both branches (the hybrid bound).

Run: nix develop -c python3 -I checks/query_certificates.py [--four | --sample NAME]
(NAME is a five-bit sample under research/query/data, default n5-prove-sample).
"""

import csv
import json
import sys
import time
from fractions import Fraction
from functools import cache
from itertools import combinations, permutations, product
from math import lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERY = ROOT / "research" / "query"


# exact linear algebra


def charpoly(matrix):
    """Coefficients c_0..c_k of det(lambda I - A), c_0 = 1, via Hessenberg form over Q."""
    a = [[Fraction(v) for v in row] for row in matrix]
    k = len(a)
    for col in range(k - 2):
        pivot = next((r for r in range(col + 1, k) if a[r][col] != 0), None)
        if pivot is None:
            continue
        if pivot != col + 1:
            # similarity by a transposition: swap rows, then columns
            a[pivot], a[col + 1] = a[col + 1], a[pivot]
            for row in a:
                row[pivot], row[col + 1] = row[col + 1], row[pivot]
        lead = a[col + 1][col]
        for r in range(col + 2, k):
            m = a[r][col] / lead
            if m == 0:
                continue
            # row r -= m row (col+1), then column (col+1) += m column r
            target, source = a[r], a[col + 1]
            for c in range(col, k):
                target[c] -= m * source[c]
            for row in a:
                row[col + 1] += m * row[r]
    # p_j = (lambda - h_jj) p_{j-1} - sum_{i<j} h_ij (prod_{l=i+1..j} h_{l,l-1}) p_{i-1}
    polys = [[Fraction(1)]]
    for j in range(k):
        p = [Fraction(0)] + polys[j]
        for d, c in enumerate(polys[j]):
            p[d] -= a[j][j] * c
        product_ = Fraction(1)
        for i in range(j - 1, -1, -1):
            product_ *= a[i + 1][i]
            if product_ == 0:
                break
            coeff = a[i][j] * product_
            if coeff:
                for d, c in enumerate(polys[i]):
                    p[d] -= coeff * c
        polys.append(p)
    # stored lowest degree first; return highest degree first
    return polys[k][::-1]


def leading_minors_positive(a):
    """Sylvester's criterion on an integer matrix: every leading principal minor is > 0.

    Fraction-free Bareiss elimination; after step k the pivot a[k][k] is the (k+1)-th leading
    principal minor, and every division is exact.
    """
    a = [row[:] for row in a]
    k, previous = len(a), 1
    for p in range(k):
        if a[p][p] <= 0:
            return False
        for r in range(p + 1, k):
            for c in range(p + 1, k):
                a[r][c] = (a[r][c] * a[p][p] - a[r][p] * a[p][c]) // previous
        previous = a[p][p]
    return True


def is_psd(matrix):
    """Exact PSD test for a symmetric rational matrix.

    Positive definite matrices, which every margin-based certificate gives, pass Sylvester's
    criterion quickly. Otherwise the characteristic polynomial decides: the eigenvalues are real,
    and det(lambda I - A) = sum_j (-1)^j e_j lambda^(k-j) with e_j the elementary symmetric
    functions of the eigenvalues. All eigenvalues are >= 0 iff every (-1)^j c_j >= 0: necessity by
    Vieta, sufficiency because the polynomial then has no root below zero.
    """
    k = len(matrix)
    if any(matrix[r][c] != matrix[c][r] for r in range(k) for c in range(r)):
        return False
    if k == 0:
        return True
    # a positive scale keeps the cone, and integer entries avoid fraction growth
    scale = lcm(*(Fraction(v).denominator for row in matrix for v in row))
    integer = [[int(Fraction(v) * scale) for v in row] for row in matrix]
    if leading_minors_positive(integer):
        return True
    coeffs = charpoly(integer)
    return all((-1) ** j * c >= 0 for j, c in enumerate(coeffs))


# boolean functions


def bit(table, x):
    return (table >> x) & 1


def restrict(table, n, fixed):
    """f with fixed = {variable: value}, the free variables relabelled in increasing order."""
    free = [v for v in range(n) if v not in fixed]
    base = sum(c << v for v, c in fixed.items())
    out = 0
    for y in range(1 << len(free)):
        x = base | sum(((y >> k) & 1) << v for k, v in enumerate(free))
        out |= bit(table, x) << y
    return out


def substitute(table, n, i, j, c):
    """f with x_j := x_i XOR c, as a function of the other n - 1 variables in increasing order."""
    free = [v for v in range(n) if v != j]
    out = 0
    for y in range(1 << (n - 1)):
        x = sum(((y >> k) & 1) << v for k, v in enumerate(free))
        x |= (((x >> i) & 1) ^ c) << j
        out |= bit(table, x) << y
    return out


def degree(table, n):
    """Multilinear degree from the Moebius transform over {0,1}^n."""
    coeffs = [bit(table, x) for x in range(1 << n)]
    for v in range(n):
        for x in range(1 << n):
            if x >> v & 1:
                coeffs[x] -= coeffs[x ^ (1 << v)]
    return max((s.bit_count() for s in range(1 << n) if coeffs[s]), default=0)


def and_bound(table, n):
    """Largest k with a restriction of f to k free variables that is AND or OR of literals."""
    best = 0
    for pattern in product((0, 1, None), repeat=n):
        fixed = {v: c for v, c in enumerate(pattern) if c is not None}
        k = n - len(fixed)
        ones = restrict(table, n, fixed).bit_count()
        if k > best and ones in (1, (1 << k) - 1):
            best = k
    return best


@cache
def deterministic(table, n):
    """D(f): depth of the best decision tree that queries single bits."""
    if table in (0, (1 << (1 << n)) - 1):
        return 0
    return 1 + min(max(deterministic(restrict(table, n, {v: c}), n - 1) for c in (0, 1))
                   for v in range(n))  # fmt: skip


def npn_maps(n):
    """Input maps x -> sigma(x) XOR a for every permutation sigma and negation mask a."""
    maps = []
    for perm in permutations(range(n)):
        for neg in range(1 << n):
            maps.append([sum(((x >> perm[v]) & 1) << v for v in range(n)) ^ neg
                         for x in range(1 << n)])  # fmt: skip
    return maps


@cache
def npn_classes(n):
    """Map from every n-bit truth table to the least table of its NPN class."""
    full = (1 << (1 << n)) - 1
    maps = npn_maps(n)
    rep = {}
    for table in range(full + 1):
        if table in rep:
            continue
        for m in maps:
            image = sum(bit(table, m[x]) << x for x in range(1 << n))
            for member in (image, full ^ image):
                rep.setdefault(member, table)
    return rep


# certificates


def signs(n):
    size = 1 << n
    out = [[[1] * size for _ in range(size)]]
    for i in range(n):
        out.append([[(-1) ** (((x >> i) & 1) + ((y >> i) & 1)) for y in range(size)]
                    for x in range(size)])  # fmt: skip
    return out


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def fits(table, n):
    """True when table is an integer truth table on n variables."""
    return is_int(table) and is_int(n) and 1 <= n <= 5 and 0 <= table < 1 << (1 << n)


def sos_lower(table, n, t, side, y):
    """True when y shows side (f or 1-f) is no sum of squares of degree <= t polynomials.

    A T-query algorithm accepts with probability sum_j |a_j(x)|^2, a_j of degree <= T
    (Beals et al., Lemma 4.1), so f and 1 - f are such sums. In the character basis chi_S,
    |S| <= t, g = sum of squares means g(x) = chi(x)^T A chi(x) with A >= 0 on the cube. Then
    sum_x y(x) g(x) = <A, sum_x y(x) chi(x) chi(x)^T>, which is >= 0 if that matrix is PSD.
    """
    if not fits(table, n) or not is_int(t) or t < 1:
        return False
    size = 1 << n
    g = [bit(table, x) if side == "f" else 1 - bit(table, x) for x in range(size)]
    if sum(y[x] * g[x] for x in range(size)) >= 0:
        return False
    sets = [sum(1 << v for v in c) for k in range(t + 1) for c in combinations(range(n), k)]
    chi = [[(-1) ** (s & x).bit_count() for s in sets] for x in range(size)]
    moment = [[sum(y[x] * chi[x][a] * chi[x][b] for x in range(size) if y[x])
               for b in range(len(sets))] for a in range(len(sets))]  # fmt: skip
    return is_psd(moment)


def dual_lower(table, n, t, ys, z):
    """True when (ys, z) is a dual certificate that no exact t-query algorithm exists.

    For any primal point, pairing the equalities with Y[0..t-1] and the output condition with Z
    gives <Y0, J> = sum_{s<t-1,i} <Y_s - S_i o Y_{s+1}, M[s][i]> + sum_i <Y_{t-1} + S_i o Z,
    M[t-1][i]>, so PSD slack matrices force <Y0, J> >= 0. A negative <Y0, J> rules out every
    primal point.
    """
    if not fits(table, n) or not is_int(t) or t < 1:
        return False
    size = 1 << n
    if len(ys) != t:
        return False
    for x in range(size):
        for w in range(size):
            if bit(table, x) == bit(table, w) and z[x][w] != 0:
                return False
    if sum(map(sum, ys[0])) >= 0:
        return False
    for s in range(t):
        nxt, sign = (ys[s + 1], -1) if s + 1 < t else (z, 1)
        for pattern in signs(n):
            slack = [[ys[s][x][w] + sign * pattern[x][w] * nxt[x][w] for w in range(size)]
                     for x in range(size)]  # fmt: skip
            if not is_psd(slack):
                return False
    return True


def feasible_upper(table, n, t, ws, ys):
    """True when M[s][i] = W^T Y W is a zero-error BSS feasible point with t queries."""
    if not fits(table, n) or not is_int(t) or t < 1:
        return False
    size = 1 << n
    ws, ys = fractions(ws), fractions(ys)
    if len(ws) != t or len(ys) != t or any(len(a) != n + 1 or len(b) != n + 1
                                           for a, b in zip(ws, ys)):  # fmt: skip
        return False
    ms = []
    for layer_w, layer_y in zip(ws, ys):
        layer = []
        for w, y in zip(layer_w, layer_y):
            k = len(w)
            if len(y) != k or any(len(row) != k for row in y) or any(len(r) != size for r in w):
                return False
            # congruence keeps PSD, so only the k x k matrix needs the test
            if not is_psd(y):
                return False
            wy = [[sum(w[a][x] * y[a][b] for a in range(k)) for b in range(k)] for x in range(size)]
            layer.append([[sum(wy[x][b] * w[b][v] for b in range(k)) for v in range(size)]
                          for x in range(size)])  # fmt: skip
        ms.append(layer)
    patterns = signs(n)
    expected = [[1] * size for _ in range(size)]
    for layer in ms:
        for x in range(size):
            for v in range(size):
                if sum(m[x][v] for m in layer) != expected[x][v]:
                    return False
        expected = [[sum(patterns[i][x][v] * layer[i][x][v] for i in range(n + 1))
                     for v in range(size)] for x in range(size)]  # fmt: skip
    return all(expected[x][v] == 0 for x in range(size) for v in range(size)
               if bit(table, x) != bit(table, v))  # fmt: skip


def parity_tree_upper(table, n, record):
    """Depth of a stored parity decision tree if it computes f exactly, else None."""
    stages = record["stages"]
    for stage in stages:
        for bits in stage.values():
            if len(bits) not in (1, 2) or len(set(bits)) != len(bits):
                return None
            if not all(is_int(b) and 0 <= b < n for b in bits):
                return None
    for x in range(1 << n):
        history = 0
        for step, stage in enumerate(stages):
            bits = stage.get(str(history))
            if bits is not None:
                history |= (sum((x >> b) & 1 for b in bits) % 2) << step
        out = record["outputs"].get(str(history))
        if not is_int(out) or out != bit(table, x):
            return None
    return len(stages)


def hybrid_upper(table, n, record, known):
    """The bound 1 + max Q_E(branch) of a stored one-query split, from independently known Q_E."""
    split, bits = record["split"], record["bits"]
    if not fits(table, n) or not all(is_int(b) and 0 <= b < n for b in bits):
        return None
    if split == "bit" and len(bits) == 1:
        branches = [restrict(table, n, {bits[0]: c}) for c in (0, 1)]
    elif split == "parity" and len(bits) == 2 and bits[0] != bits[1]:
        branches = [substitute(table, n, bits[0], bits[1], c) for c in (0, 1)]
    else:
        return None
    rep = npn_classes(n - 1)
    return 1 + max(known[rep[g]] for g in branches)


def fractions(value):
    """Exact numbers from nested lists of ints and strings; floats and bools are rejected."""
    if isinstance(value, list):
        return [fractions(v) for v in value]
    if is_int(value) or isinstance(value, (str, Fraction)):
        return Fraction(value)
    raise AssertionError(f"not an exact number: {value!r}")


def certificate_bound(record, n_known=None, expected_n=None):
    """('lower' | 'upper', value) proven by one stored certificate, or raise if it fails.

    expected_n is the width of the run: 4 without known branch values, 5 with them.
    """
    table, n, t, kind = int(record["table"], 16), record["n"], record["t"], record["kind"]
    if expected_n is None:
        expected_n = 4 if n_known is None else 5
    if n != expected_n or not is_int(n) or not is_int(t) or t < 1 or not fits(table, n):
        raise AssertionError(f"certificate rejected: n={n} {record['table']} t={t} for n={expected_n}")
    if kind == "sos":
        ok = sos_lower(table, n, t, record["side"], fractions(record["y"]))
        result = ("lower", t + 1)
    elif kind == "bss_dual":
        ok = dual_lower(table, n, t, fractions(record["ys"]), fractions(record["z"]))
        result = ("lower", t + 1)
    elif kind == "bss_feasible_point":
        ok = feasible_upper(table, n, t, record["w"], fractions(record["y"]))
        result = ("upper", t)
    elif kind == "hybrid":
        bound = hybrid_upper(table, n, record, n_known)
        ok = bound is not None and bound == record["bound"] == t
        result = ("upper", bound)
    else:
        ok = False
    if not ok:
        raise AssertionError(f"certificate rejected: n={n} {record['table']} {kind} t={t}")
    return result


# the two results


def analytic(table, n):
    lower = max(-(-degree(table, n) // 2), and_bound(table, n))
    return lower, deterministic(table, n)


def tighten(bounds, table, kind, value):
    lower, upper = bounds.get(table)
    bounds[table] = (max(lower, value), upper) if kind == "lower" else (lower, min(upper, value))


def four_bit():
    """Prove Q_E of every 4-bit NPN class; return {class table: Q_E} and certificate counts."""
    n = 4
    rep = npn_classes(n)
    reps = sorted(set(rep.values()))
    with open(QUERY / "data" / "n4-rigor.csv") as handle:
        rows = {int(r["table"], 16): r for r in csv.DictReader(handle)}
    if len(reps) != 222 or set(reps) != set(rows):
        raise AssertionError("NPN classes do not match the stored table")
    bounds = {table: analytic(table, n) for table in reps}
    counts = {}
    for folder, kind in (("sos", "sos"), ("bss", "bss_dual"), ("bss_upper", "bss_feasible_point")):
        for path in sorted((QUERY / folder).glob("n4-*.json")):
            record = {"kind": kind, **json.loads(path.read_text())}
            side, value = certificate_bound(record, expected_n=n)
            tighten(bounds, int(record["table"], 16), side, value)
            counts[kind] = counts.get(kind, 0) + 1
    for path in sorted((QUERY / "exact").glob("n4-*.json")):
        record = json.loads(path.read_text())
        if record["status"] != "exact_found":
            continue
        depth = parity_tree_upper(int(record["table"], 16), n, record)
        if depth is None or depth != record["queries"]:
            raise AssertionError(f"parity tree rejected: {record['table']}")
        tighten(bounds, int(record["table"], 16), "upper", depth)
        counts["parity_tree"] = counts.get("parity_tree", 0) + 1
    known = {}
    for table, (lower, upper) in bounds.items():
        row = rows[table]
        if lower != upper:
            raise AssertionError(f"class {table:04x} open: [{lower}, {upper}]")
        if int(row["lower"]) != lower or int(row["upper"]) != upper:
            raise AssertionError(f"class {table:04x}: table says {row['lower']}..{row['upper']}")
        if row["numeric_q_e"] and int(row["numeric_q_e"]) != lower:
            raise AssertionError(f"class {table:04x}: numerical census disagrees")
        known[table] = lower
    return known, counts


def five_bit(known, sample="n5-prove-sample"):
    """Recheck every interval of the five-bit sample from its certificates alone."""
    n = 5
    data = QUERY / "data"
    rows = [json.loads(line) for line in (data / f"{sample}.jsonl").read_text().splitlines()]
    bounds = {int(r["table"], 16): analytic(int(r["table"], 16), n) for r in rows}
    counts = {}
    for path in sorted((data / f"{sample}-certificates").glob("*.json")):
        record = json.loads(path.read_text())
        side, value = certificate_bound(record, known, n)
        tighten(bounds, int(record["table"], 16), side, value)
        counts[record["kind"]] = counts.get(record["kind"], 0) + 1
    proven = 0
    for row in rows:
        lower, upper = bounds[int(row["table"], 16)]
        if not (is_int(row["lower"]) and is_int(row["upper"])) or (lower, upper) != (
                row["lower"], row["upper"]):  # fmt: skip
            raise AssertionError(f"{row['table']}: [{lower}, {upper}] vs stored "
                                 f"[{row['lower']}, {row['upper']}]")  # fmt: skip
        proven += lower == upper
    return {"classes": len(rows), "proven": proven, **counts}


def main():
    start = time.time()
    known, counts = four_bit()
    histogram = {}
    for value in known.values():
        histogram[value] = histogram.get(value, 0) + 1
    print("n=4", json.dumps({"classes": len(known), "q_e": dict(sorted(histogram.items())),
                             **counts}), f"{time.time() - start:.0f}s", flush=True)  # fmt: skip
    if "--four" in sys.argv:
        return 0
    start = time.time()
    sample = sys.argv[sys.argv.index("--sample") + 1] if "--sample" in sys.argv else "n5-prove-sample"
    print("n=5", sample, json.dumps(five_bit(known, sample)), f"{time.time() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

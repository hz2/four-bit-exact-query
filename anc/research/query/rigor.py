"""Separate proven bounds on exact quantum query complexity from numerical claims.

For each NPN class in a census CSV, a lower bound is proven when it follows from the polynomial
method (Q_E >= ceil(deg/2), Beals et al.) or from a subfunction that is AND of k bits up to
negation (Q_E >= k). An upper bound is proven by D(f), or by an explicit circuit in `exact/` that
`exact.verify` checks in exact arithmetic. The census value from the SDP is numerical evidence
only: a solver at finite tolerance cannot tell an exact algorithm from one with error 1e-9.
"""

import csv
import json
from pathlib import Path

from .boolean import and_restriction_bound

HERE = Path(__file__).parent


def degree(table, n):
    """Exact real multilinear degree of f, from its Fourier coefficients over {0,1}^n."""
    best = 0
    for subset in range(1 << n):
        total = 0
        for x in range(1 << n):
            sign = -1 if (x & subset).bit_count() & 1 else 1
            total += sign * (1 - 2 * ((table >> x) & 1))
        if total != 0:
            best = max(best, subset.bit_count())
    return best


def bounds(table, n, d, circuit_queries=None):
    """Return the proven lower and upper bounds and how each was obtained."""
    deg = degree(table, n)
    polynomial = (deg + 1) // 2
    restriction = and_restriction_bound(table, n)
    lower = max(polynomial, restriction)
    lower_by = "and_restriction" if restriction >= polynomial and restriction > 0 else "degree"
    upper, upper_by = d, "deterministic"
    if circuit_queries is not None and circuit_queries < d:
        upper, upper_by = circuit_queries, "exact_circuit"
    return {"degree": deg, "lower": lower, "lower_by": lower_by, "upper": upper,
            "upper_by": upper_by}


def status(lower, upper, numeric):
    """Classify what is proven about the numerical census value."""
    if numeric is None:
        return "no_numeric"
    if not lower <= numeric <= upper:
        return "inconsistent"
    if lower == upper:
        return "proven"
    if numeric == upper:
        return "lower_open"
    if numeric == lower:
        return "upper_open"
    return "both_open"


def table_rows(n=4):
    """Join the census with the exact circuits and classify every class."""
    circuits = {}
    for path in sorted((HERE / "exact").glob(f"n{n}-*.json")):
        record = json.loads(path.read_text())
        if record["status"] == "exact_found":
            circuits[int(record["class"])] = record["queries"]
    rows = []
    with open(HERE / "data" / f"n{n}-000-of-001.csv") as handle:
        for row in csv.DictReader(handle):
            table = int(row["table"], 16)
            numeric = int(row["q_e"]) if row["q_e"] else None
            found = bounds(table, n, int(row["d"]), circuits.get(int(row["class"])))
            rows.append({"class": int(row["class"]), "table": row["table"], "d": int(row["d"]),
                         "numeric_q_e": numeric, **found,
                         "status": status(found["lower"], found["upper"], numeric)})
    return rows


def write(n=4, output=None):
    """Write the per-class table and return status counts."""
    rows = table_rows(n)
    output = output or HERE / "data" / f"n{n}-rigor.csv"
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


if __name__ == "__main__":
    print(json.dumps(write(), sort_keys=True))

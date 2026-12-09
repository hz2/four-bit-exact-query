"""Re-verify stored certificates in exact arithmetic.

With no argument, every certificate of the four-bit table, then the table itself: each class's
lower bound (degree, AND, or a certificate) must meet its upper bound (D, a parity tree, or a
feasible point) at the stored value. With a directory, every certificate
`prove.sample` wrote there; a hybrid certificate rests on the four-bit table, so both runs are
needed for a five-bit result to count as proven.
"""

import csv
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

from . import exact, hybrid
from .boolean import classes, deterministic, orbit
from .rigor import bounds
from .bss_dual import check as dual_check
from .bss_face import check as face_check
from .bss_face import rebuild
from .sos import check as sos_check

HERE = Path(__file__).parent


class Rejected(Exception):
    """A stored certificate or table failed verification."""


def require(ok, what):
    if not ok:
        raise Rejected(what)


def numbers(value):
    """Fractions from nested lists of ints and strings; floats and bools are rejected."""
    if isinstance(value, list):
        return [numbers(v) for v in value]
    if isinstance(value, (int, str)) and not isinstance(value, bool):
        return Fraction(value)
    raise Rejected(f"not an exact number: {value!r}")


def feasible(r):
    """Check a stored feasible point; it must have exactly t layers, so t is the bound shown."""
    cert = {"w": numbers(r["w"]), "y": numbers(r["y"])}
    if r["t"] < 1 or len(cert["y"]) != r["t"] or len(cert["w"]) != r["t"]:
        return False
    return face_check(int(r["table"], 16), r["n"], rebuild(r["n"], cert))


def class_tables(rows):
    """The row tables, which must be the NPN class representatives, each exactly once."""
    tables = [int(row["table"], 16) for row in rows]
    require(len(set(tables)) == len(tables), "duplicate classes in n4-rigor.csv")
    require(set(tables) == set(classes(4)), "n4-rigor.csv is not the NPN class list")
    return tables


def main():
    """Verify the four-bit table; return ({class table: Q_E}, counts)."""
    start, counts, lower, upper = time.time(), {}, {}, {}

    def tighten(table, low=None, high=None):
        if low is not None:
            lower[table] = max(lower.get(table, 0), low)
        if high is not None:
            upper[table] = min(upper.get(table, high), high)

    for path in sorted((HERE / "sos").glob("n4-*.json")):
        r = json.loads(path.read_text())
        ok = sos_check(int(r["table"], 16), r["n"], r["t"], r["side"], numbers(r["y"]))
        counts["sos"] = counts.get("sos", 0) + ok
        require(ok, path)
        tighten(int(r["table"], 16), low=r["t"] + 1)
    for path in sorted((HERE / "bss").glob("n4-*.json")):
        r = json.loads(path.read_text())
        ys = numbers(r["ys"])
        z = numbers(r["z"])
        ok = dual_check(int(r["table"], 16), r["n"], r["t"], ys, z)
        counts["bss_dual"] = counts.get("bss_dual", 0) + ok
        require(ok, path)
        tighten(int(r["table"], 16), low=r["t"] + 1)
    for path in sorted((HERE / "bss_upper").glob("n4-*.json")):
        r = json.loads(path.read_text())
        ok = feasible(r)
        counts["bss_feasible_point"] = counts.get("bss_feasible_point", 0) + ok
        require(ok, path)
        tighten(int(r["table"], 16), high=r["t"])
    for path in sorted((HERE / "exact").glob("n4-*.json")):
        r = json.loads(path.read_text())
        if r["status"] != "exact_found":
            continue
        # raises unless the circuit is exact on all 16 inputs over Q(sqrt 2)
        exact.verify(int(r["table"], 16), r)
        counts["parity_tree"] = counts.get("parity_tree", 0) + 1
        tighten(int(r["table"], 16), high=r["queries"])
    # assemble each class from the analytic bounds and the checked certificates
    with open(HERE / "data" / "n4-rigor.csv") as handle:
        rows = list(csv.DictReader(handle))
    tables = class_tables(rows)
    for row in rows:
        table = int(row["table"], 16)
        analytic = bounds(table, 4, deterministic(table, 4))
        tighten(table, low=analytic["lower"], high=analytic["upper"])
        value = int(row["upper"])
        require(lower[table] == upper[table] == value == int(row["lower"]), row["table"])
    counts["classes_closed"] = len(rows)
    print(json.dumps(counts), f"{time.time() - start:.0f}s")
    return {table: upper[table] for table in tables}, counts


def check_file(path, q=None):
    """Verify one certificate written by prove.sample, dispatching on its kind."""
    r = json.loads(Path(path).read_text())
    table, n, t = int(r["table"], 16), r["n"], r["t"]
    if r["kind"] == "sos":
        return sos_check(table, n, t, r["side"], numbers(r["y"]))
    if r["kind"] == "bss_dual":
        ys = numbers(r["ys"])
        return dual_check(table, n, t, ys, numbers(r["z"]))
    if r["kind"] == "bss_feasible_point":
        return feasible(r)
    if r["kind"] == "hybrid":
        return r["bound"] == t and hybrid.check(table, n, r, q)
    return False


def directory(path):
    # hybrid branches use the values the four-bit run just proved, not the csv status column
    proved, _ = main()
    q = {member: value for table, value in proved.items() for member in orbit(table, 4)}
    start, counts = time.time(), {}
    for file in sorted(Path(path).glob("*.json")):
        kind = json.loads(file.read_text())["kind"]
        require(check_file(file, q), file)
        counts[kind] = counts.get(kind, 0) + 1
    print(json.dumps(counts), f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            directory(sys.argv[1])
        else:
            main()
    except Rejected as error:
        sys.exit(f"rejected: {error}")

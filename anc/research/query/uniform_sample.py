"""Estimate the open fraction of the five-bit table from a random sample of NPN classes.

Sampling: a uniform random 32-bit truth table lands in class c with probability |orbit(c)| / 2^32,
so a function-uniform draw is NOT uniform over the 616126 classes (small orbits are
under-represented). Each draw is canonicalized to its least representative and stored with its
orbit size s; weight 1/s turns the draws into a class-uniform estimator (Horvitz-Thompson, self
normalized). Both the raw and the weighted counts are reported by `summarize`.

Run (seeded, resumable):  python -m research.query.uniform_sample run SEED N OUTPUT [WORKERS]
Skip comparison:          python -m research.query.uniform_sample compare SEED K OUTPUT [WORKERS]
Dual skip:                python -m research.query.uniform_sample dualskip SEED K OUTPUT [WORKERS [reverse]]
Closed rows, certified:   python -m research.query.uniform_sample closed OUTPUT [WORKERS]
Report:                   python -m research.query.uniform_sample summarize OUTPUT
"""

import json
import math
import random
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from .boolean import orbit
from .prove import EXTENDED, prove

N = 5
SAMPLE = Path(__file__).parent / "data" / "n5-uniform-sample.jsonl"
Z = 1.959964  # two sided 95 percent


def draw(seed, count):
    """Return (least representative, orbit size) for `count` uniform random functions."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        members = orbit(rng.getrandbits(1 << N), N)
        out.append((min(members), len(members)))
    return out


def work(item):
    table, size = item
    start = time.time()
    result = prove(table, N)
    result["orbit"] = size
    result["seconds"] = round(time.time() - start, 2)
    result["open"] = result["lower"] < result["upper"]
    return result


def work_ext(item, skip_dual=False):
    """Like `work`, with the extended precision face solve and the certificates kept."""
    table, size = item
    keep, start = [], time.time()
    result = prove(table, N, keep, extended=EXTENDED, skip_dual=skip_dual)
    result["orbit"] = size
    result["seconds"] = round(time.time() - start, 2)
    result["open"] = result["lower"] < result["upper"]
    result["certs"] = keep
    return result


def subset(seed, count):
    """The K open classes of a seeded shuffle of the open rows of the sample, as work items."""
    sample = [json.loads(line) for line in Path(SAMPLE).read_text().splitlines()]
    pool_rows = [r for r in sample if r["open"]]
    random.Random(seed).shuffle(pool_rows)
    return [(int(r["table"], 16), r["orbit"]) for r in pool_rows[:count]]


def certify(items, output, fn, workers=2):
    """Prove `items` with `fn`, appending rows to OUTPUT and certificates to OUTPUT-certificates/."""
    certs = output.parent / f"{output.stem}-certificates"
    certs.mkdir(parents=True, exist_ok=True)
    with output.open("a") as handle, Pool(workers) as pool:
        for result in pool.imap_unordered(fn, items):
            for kind, t, cert in result.pop("certs", []):
                (certs / f"n{N}-{result['table']}-{kind}-t{t}.json").write_text(
                    json.dumps({"table": result["table"], "n": N, "t": t, "kind": kind, **cert}))
            handle.write(json.dumps(result) + "\n")
            handle.flush()


def pending(items, output):
    """The items whose table has no row in OUTPUT yet, so a run can resume."""
    done = set()
    if output.exists():
        done = {json.loads(line)["table"] for line in output.read_text().splitlines()}
    return [(t, s) for t, s in items if f"{t:08x}" not in done]


def dualskip(seed, count, output, workers=2, reverse=False):
    """Run the skip path on the `compare` subset with the BSS dual stage skipped, resuming."""
    output = Path(output)
    items = pending(subset(seed, count), output)
    items = items[::-1] if reverse else items  # a second process can start from the other end
    certify(items, output, partial(work_ext, skip_dual=True), workers)


def closed(output, workers=2):
    """Re-prove the rows of the sample that were never open, keeping their certificates."""
    sample = [json.loads(line) for line in Path(SAMPLE).read_text().splitlines()]
    items = [(int(r["table"], 16), r["orbit"]) for r in sample if not r["open"]]
    output = Path(output)
    certify(pending(items, output), output, work_ext, workers)


def compare(seed, count, output, workers=2):
    """Run K open classes of a seeded shuffle with and without the skip.

    Writes OUTPUT (skip path) and OUTPUT-old.jsonl (double precision path), and the exact
    certificates of the skip path to OUTPUT-certificates/ for both checkers.
    """
    output = Path(output)
    items = subset(seed, count)
    certs = output.parent / f"{output.stem}-certificates"
    certs.mkdir(parents=True, exist_ok=True)
    old = output.with_name(f"{output.stem}-old.jsonl")
    with Pool(workers) as pool:
        for path, fn in ((output, work_ext), (old, work)):
            with path.open("a") as handle:
                for result in pool.imap_unordered(fn, items):
                    for kind, t, cert in result.pop("certs", []):
                        (certs / f"n{N}-{result['table']}-{kind}-t{t}.json").write_text(
                            json.dumps({"table": result["table"], "n": N, "t": t, "kind": kind, **cert}))
                    handle.write(json.dumps(result) + "\n")
                    handle.flush()


def run(seed, count, output, workers=2):
    output = Path(output)
    done = set()
    if output.exists():
        done = {json.loads(line)["table"] for line in output.read_text().splitlines()}
    todo = [(t, s) for t, s in draw(seed, count) if f"{t:08x}" not in done]
    with output.open("a") as handle, Pool(workers) as pool:
        for result in pool.imap_unordered(work, todo):
            handle.write(json.dumps(result) + "\n")
            handle.flush()


def wilson(k, n):
    """Wilson score interval for k successes in n trials (k may be fractional)."""
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def summarize(output):
    rows = [json.loads(line) for line in Path(output).read_text().splitlines()]
    n = len(rows)
    k = sum(r["open"] for r in rows)
    w = [1 / r["orbit"] for r in rows]
    pw = sum(x for x, r in zip(w, rows) if r["open"]) / sum(w)
    neff = sum(w) ** 2 / sum(x * x for x in w)  # Kish effective sample size
    lo, hi = wilson(k, n)
    wlo, whi = wilson(pw * neff, neff)
    secs = [r["seconds"] for r in rows]
    print(f"draws {n}, generic (orbit 7680) {sum(r['orbit'] == 7680 for r in rows)}")
    print(f"open raw {k}/{n} = {k / n:.4f}, Wilson 95% [{lo:.4f}, {hi:.4f}]")
    print(f"open class-weighted {pw:.4f}, Kish n_eff {neff:.1f}, Wilson 95% [{wlo:.4f}, {whi:.4f}]")
    print(f"cheap stage seconds: mean {sum(secs) / n:.1f}, max {max(secs):.1f}, total {sum(secs):.0f}")
    bounds = {}
    for r in rows:
        key = (r["lower"], r["upper"])
        bounds[key] = bounds.get(key, 0) + 1
    print("final (lower, upper) counts:", dict(sorted(bounds.items())))


if __name__ == "__main__":
    if sys.argv[1] == "dualskip":
        dualskip(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 2,
                 reverse=len(sys.argv) > 6)
    elif sys.argv[1] == "closed":
        closed(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif sys.argv[1] == "compare":
        compare(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 2)
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 2)
    else:
        summarize(sys.argv[2])

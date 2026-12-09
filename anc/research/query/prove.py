"""Prove Q_E of a Boolean function from certificates alone, with no numerical census.

Start from the proven interval [max(ceil(deg/2), AND bound), min(D, hybrid)], where the hybrid
bound (hybrid.py) is one query plus the proven four-bit table. While the interval is open, try
to raise the lower bound at T = lower (sum-of-squares, then the BSS dual) and, failing that, to
prove an exact T-query algorithm (BSS feasible point by facial reduction). A class where neither
succeeds is reported with its interval, which is where near-exact cases would show up.
"""

import json
import sys
import time

from . import bss_dual, bss_face, hybrid, sos
from .boolean import deterministic
from .rigor import bounds


EXTENDED = {"precision": 100, "eps": "1e-25"}


def prove(table, n, keep=None, extended=None, skip_dual=False):
    """Return the proven interval and the kind of certificate behind each step.

    With keep, a list, the exact certificates are appended to it as (kind, t, certificate).
    With extended, a dict of `bss_sdpa.certify_hp` arguments (see EXTENDED), the face solve of an
    open [3, 4] interval skips the double precision feasible point and goes straight to SDPA-GMP.
    With skip_dual, the BSS dual stage is skipped on an open [3, 4] interval (it has failed on
    every such class seen); the default keeps it.
    """
    d = deterministic(table, n)
    found = bounds(table, n, d)
    lower, upper, steps = found["lower"], d, []
    if n == 5:
        split = hybrid.upper(table, n)
        if split["bound"] < upper:
            if split["bound"] < lower:
                raise AssertionError(f"hybrid bound below a proven lower bound for {table:x}")
            upper = split["bound"]
            steps.append(("upper", upper, "hybrid", 0.0))
            if keep is not None:
                keep.append(("hybrid", upper, split))
    while lower < upper:
        start = time.time()
        found_sos = next(((side, y) for side in ("f", "1-f")
                          if (y := sos.find(table, n, lower, side)) is not None), None)  # fmt: skip
        if found_sos is not None:
            if keep is not None:
                keep.append(("sos", lower, {"side": found_sos[0], "y": [str(v) for v in found_sos[1]]}))
            steps.append(("lower", lower + 1, "sos", round(time.time() - start, 1)))
            lower += 1
            continue
        dual = None if skip_dual and (lower, upper) == (3, 4) else bss_dual.find(table, n, lower)
        if dual is not None:
            if keep is not None:
                keep.append(("bss_dual", lower, {
                    "ys": [[[str(v) for v in r] for r in m] for m in dual[0]],
                    "z": [[str(v) for v in r] for r in dual[1]]}))
            steps.append(("lower", lower + 1, "bss_dual", round(time.time() - start, 1)))
            lower += 1
            continue
        if extended is not None and (lower, upper) == (3, 4):
            from . import bss_sdpa

            point, _ = bss_sdpa.certify_hp(table, n, lower, **extended)
        else:
            point = bss_face.certify(table, n, lower)
        if point is not None:
            if keep is not None:
                keep.append(("bss_feasible_point", lower, {
                    "w": point["w"],
                    "y": [[[[str(v) for v in r] for r in y] for y in layer] for layer in point["y"]]}))
            steps.append(("upper", lower, "bss_feasible_point", round(time.time() - start, 1)))
            upper = lower
            break
        steps.append(("stuck", lower, "none", round(time.time() - start, 1)))
        break
    return {"table": f"{table:0{(1 << n) // 4}x}", "d": d, "degree": found["degree"],
            "lower": lower, "upper": upper, "steps": steps}  # fmt: skip


def sample(n, limit, output):
    """Prove the first `limit` NPN representatives, resuming, one JSON line each."""
    from pathlib import Path

    from .boolean import classes

    output = Path(output)
    done = set()
    if output.exists():
        done = {json.loads(line)["table"] for line in output.read_text().splitlines()}
    certs = output.parent / f"{output.stem}-certificates"
    certs.mkdir(parents=True, exist_ok=True)
    with output.open("a") as handle:
        for table in classes(n, limit):
            name = f"{table:0{(1 << n) // 4}x}"
            if name in done:
                continue
            keep = []
            result = prove(table, n, keep)
            for kind, t, cert in keep:
                (certs / f"n{n}-{name}-{kind}-t{t}.json").write_text(
                    json.dumps({"table": name, "n": n, "t": t, "kind": kind, **cert}))
            handle.write(json.dumps(result) + "\n")
            handle.flush()


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        n = int(sys.argv[1])
        for arg in sys.argv[2:]:
            print(json.dumps(prove(int(arg, 16), n)), flush=True)

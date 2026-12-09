"""Resumable, sharded query-complexity sweep."""

import argparse
import csv
import os
import resource
from pathlib import Path
from time import perf_counter

from .boolean import classes, deterministic
from .sdp import exact

FIELDS = ("class", "table", "d", "q_e", "status", "tolerance", "residual",
          "certificate", "lower_certificate", "seconds")


def run(n, shard=0, shards=1, sample=None, output=None, tolerance=1e-7):
    if not 1 <= n <= 5 or not 0 <= shard < shards:
        raise ValueError("invalid n or shard")
    if output is None:
        output = Path(__file__).parent / "data" / f"n{n}-{shard:03d}-of-{shards:03d}.csv"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if output.exists():
        with output.open(newline="") as source:
            completed = {int(row["class"]) for row in csv.DictReader(source)}
    with output.open("a", newline="") as target:
        writer = csv.DictWriter(target, FIELDS, lineterminator="\n")
        if target.tell() == 0:
            writer.writeheader()
        for index, table in enumerate(classes(n, limit=sample)):
            if index % shards != shard or index in completed:
                continue
            start = perf_counter()
            d = deterministic(table, n)
            result = exact(table, n, output.parent / "certificates", tolerance)
            row = dict(zip(FIELDS, (index, f"{table:0{(1 << n) // 4}x}", d,
                                     result.queries if result.status != "unknown" else "",
                                     result.status, result.tolerance, result.residual,
                                     str(Path(result.certificate).relative_to(output.parent))
                                     if result.certificate else "",
                                     str(Path(result.lower_certificate).relative_to(output.parent))
                                     if result.lower_certificate else "", perf_counter() - start)))
            writer.writerow(row)
            target.flush()
            os.fsync(target.fileno())
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 4 * 1024 * 1024:
                raise MemoryError("runner exceeded 4 GiB resident memory")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--sample", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    args = parser.parse_args()
    run(args.n, args.shard, args.shards, args.sample, args.output, args.tolerance)


if __name__ == "__main__":
    main()

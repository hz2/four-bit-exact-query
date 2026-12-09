"""Raise proven lower bounds in the census with exact sum-of-squares certificates."""

import csv
import json
import time

from .rigor import HERE, status
from .sos import check, find


def run(n=4):
    path = HERE / "data" / f"n{n}-rigor.csv"
    rows = list(csv.DictReader(open(path)))
    out = HERE / "sos"
    out.mkdir(exist_ok=True)
    for row in rows:
        numeric = int(row["numeric_q_e"]) if row["numeric_q_e"] else None
        lower, upper = int(row["lower"]), int(row["upper"])
        table = int(row["table"], 16)
        row["sos_lower"] = lower
        if numeric is None or lower >= numeric:
            continue
        start = time.time()
        t = lower
        while t < numeric:
            found = next(((side, y) for side in ("f", "1-f")
                          if (y := find(table, n, t, side)) is not None), None)
            if found is None:
                break
            side, y = found
            assert check(table, n, t, side, y)
            record = {"class": int(row["class"]), "table": row["table"], "n": n, "t": t,
                      "side": side, "y": [str(v) for v in y],
                      "claim": f"no exact algorithm with {t} queries"}
            (out / f"n{n}-{row['table']}-t{t}.json").write_text(json.dumps(record, indent=1))
            t += 1
        row["sos_lower"] = t
        row["lower"] = max(lower, t)
        row["lower_by"] = "sos" if t > lower else row["lower_by"]
        row["status"] = status(int(row["lower"]), upper, numeric)
        print(row["class"], row["table"], "lower", lower, "->", row["lower"], f"{time.time()-start:.1f}s", flush=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))

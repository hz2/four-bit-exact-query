"""Close open lower bounds in the 4-bit table with exact BSS dual certificates."""

import csv
import json

from .bss_dual import check, find
from .rigor import HERE, status


def run(n=4):
    path = HERE / "data" / f"n{n}-rigor.csv"
    rows = list(csv.DictReader(open(path)))
    out = HERE / "bss"
    out.mkdir(exist_ok=True)
    for row in rows:
        numeric = int(row["numeric_q_e"]) if row["numeric_q_e"] else None
        lower, upper = int(row["lower"]), int(row["upper"])
        if numeric is None or lower >= numeric:
            continue
        table = int(row["table"], 16)
        t = lower
        while t < numeric:
            found = find(table, n, t)
            if found is None:
                break
            ys, z = found
            assert check(table, n, t, ys, z)
            record = {"class": int(row["class"]), "table": row["table"], "n": n, "t": t,
                      "ys": [[[str(v) for v in r] for r in m] for m in ys],
                      "z": [[str(v) for v in r] for r in z],
                      "claim": f"no exact algorithm with {t} queries"}
            (out / f"n{n}-{row['table']}-t{t}.json").write_text(json.dumps(record))
            t += 1
        if t > lower:
            row["lower"], row["lower_by"] = t, "bss_dual"
            row["status"] = status(t, upper, numeric)
        print(row["table"], lower, "->", row["lower"], flush=True)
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

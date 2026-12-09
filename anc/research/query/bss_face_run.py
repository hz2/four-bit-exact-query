"""Prove the open upper bounds in the 4-bit table with exact BSS feasible points."""

import csv
import json
import time

from .bss_face import certify
from .rigor import HERE, status


def run(n=4):
    path = HERE / "data" / f"n{n}-rigor.csv"
    rows = list(csv.DictReader(open(path)))
    out = HERE / "bss_upper"
    out.mkdir(exist_ok=True)
    for row in rows:
        numeric = int(row["numeric_q_e"]) if row["numeric_q_e"] else None
        if numeric is None or int(row["upper"]) <= numeric:
            continue
        start = time.time()
        cert = certify(int(row["table"], 16), n, numeric)
        if cert is not None:
            record = {"class": int(row["class"]), "table": row["table"], "n": n, "t": numeric,
                      "w": cert["w"], "y": [[[[str(v) for v in r] for r in y] for y in layer]
                                            for layer in cert["y"]],
                      "claim": f"an exact algorithm with {numeric} queries exists"}
            (out / f"n{n}-{row['table']}-t{numeric}.json").write_text(json.dumps(record))
            row["upper"], row["upper_by"] = numeric, "bss_feasible_point"
            row["status"] = status(int(row["lower"]), numeric, numeric)
        print(row["table"], "upper", "proven" if cert else "open", f"{time.time()-start:.1f}s",
              flush=True)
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

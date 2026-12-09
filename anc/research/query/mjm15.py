"""Compare the proven four-bit table with the numerical table of Montanaro, Jozsa and Mitchison.

data/mjm15-appendix-a1.csv holds Appendix A.1 of arXiv:1111.0475v2 (Algorithmica 71, 2015):
the 208 nondegenerate four-bit NPN classes by decimal least truth table, the success
probabilities the SDP solver reported for 1, 2 and 3 queries ("1" means above 0.999, a star
marks a nonadaptive exact algorithm), and D(f). `extract` rebuilds the CSV from the paper's text
(pdftotext -layout); `compare` reads off Q_E as the least query count with entry 1 (else 4) and
checks it, and D(f), against data/n4-rigor.csv.

Run: python -m research.query.mjm15 [path to pdftotext output]
"""

import csv
import re
import sys
from pathlib import Path

DATA = Path(__file__).parent / "data"
TABLE = DATA / "mjm15-appendix-a1.csv"
NUM = r"(1\*?|0\.\d+)"
ROW = re.compile(r"^\s*(\d+)\s+(.*?)\s*" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s+(\d)\s*$")


def extract(text_path):
    lines = Path(text_path).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if "A.1" in l and "Functions of 4 bits" in l)
    end = next(i for i in range(start, len(lines)) if re.search(r"A\.2\s", lines[i]))
    rows = [ROW.match(l).groups() for l in lines[start:end] if ROW.match(l)]
    with TABLE.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["id", "name", "p1", "p2", "p3", "d"])
        writer.writerows(rows)
    return len(rows)


def compare():
    """Return (number of classes compared, list of mismatches)."""
    proven = {int(r["table"], 16): r for r in csv.DictReader((DATA / "n4-rigor.csv").open())}
    mismatches, count = [], 0
    for row in csv.DictReader(TABLE.open()):
        count += 1
        probs = [row["p1"], row["p2"], row["p3"]]
        q = next((k + 1 for k, p in enumerate(probs) if p.startswith("1")), 4)
        mine = proven.get(int(row["id"]))
        if mine is None or int(mine["upper"]) != q or int(mine["d"]) != int(row["d"]):
            mismatches.append(row["id"])
    return count, mismatches


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("extracted", extract(sys.argv[1]))
    print("compared %d, mismatches %s" % compare())

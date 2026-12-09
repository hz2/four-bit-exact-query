"""Exact parity decision tree circuits for four bit truth tables."""

import csv
import json
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent
QUERIES = tuple((i,) for i in range(4)) + tuple(combinations(range(4), 2))
SQRT2_INV = (Fraction(0), Fraction(1, 2))
ZERO = (Fraction(0), Fraction(0))
ONE = (Fraction(1), Fraction(0))


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def neg(a):
    return -a[0], -a[1]


def mul(a, b):
    return a[0] * b[0] + 2 * a[1] * b[1], a[0] * b[1] + a[1] * b[0]


@lru_cache(None)
def tree(table, group):
    values = {(table >> x) & 1 for x in range(16) if group >> x & 1}
    if len(values) == 1:
        return {"output": values.pop()}, 0
    options = []
    for query in QUERIES:
        mask = sum(1 << x for x in range(16)
                   if group >> x & 1 and sum(x >> bit & 1 for bit in query) % 2 == 0)
        if not mask or mask == group:
            continue
        left, depth0 = tree(table, mask)
        right, depth1 = tree(table, group ^ mask)
        options.append((1 + max(depth0, depth1), query,
                        {"query": list(query), "zero": left, "one": right}))
    depth, _, result = min(options)
    return result, depth


def stages(node, depth):
    result = []
    current = {0: node}
    for step in range(depth):
        stage = {}
        following = {}
        for prefix, branch in current.items():
            if "query" in branch:
                stage[str(prefix)] = branch["query"]
                following[prefix] = branch["zero"]
                following[prefix | (1 << step)] = branch["one"]
            else:
                following[prefix] = branch
        result.append(stage)
        current = following
    return result, {str(prefix): branch["output"] for prefix, branch in current.items()}


def swap(state, a, b):
    state[a], state[b] = state[b], state[a]


def hadamard(state, a, b):
    left, right = state[a], state[b]
    state[a] = mul(add(left, right), SQRT2_INV)
    state[b] = mul(add(left, neg(right)), SQRT2_INV)


def verify(table, circuit):
    depth = circuit["queries"]
    width = 5
    for x in range(16):
        state = np.empty((1 << depth) * width, dtype=object)
        state[:] = [ZERO] * len(state)
        state[0] = ONE
        for step, stage in enumerate(circuit["stages"]):
            for prefix_text, query in stage.items():
                base = int(prefix_text) * width
                if len(query) == 1:
                    hadamard(state, base, base + query[0] + 1)
                else:
                    i, j = query
                    swap(state, base, base + i + 1)
                    hadamard(state, base + i + 1, base + j + 1)
            for history in range(1 << depth):
                base = history * width
                for bit in range(4):
                    if x >> bit & 1:
                        state[base + bit + 1] = neg(state[base + bit + 1])
            for prefix_text, query in stage.items():
                base = int(prefix_text) * width
                if len(query) == 1:
                    hadamard(state, base, base + query[0] + 1)
                    tag = query[0] + 1
                else:
                    i, j = query
                    hadamard(state, base + i + 1, base + j + 1)
                    swap(state, base, base + i + 1)
                    tag = j + 1
                swap(state, base + tag, (int(prefix_text) | (1 << step)) * width)
        expected = (table >> x) & 1
        for history in range(1 << depth):
            output = circuit["outputs"].get(str(history))
            for tag in range(width):
                amplitude = state[history * width + tag]
                if amplitude != ZERO and (tag != 0 or output != expected):
                    raise AssertionError((table, x, history, tag, amplitude))
        norm = ZERO
        for amplitude in state:
            norm = add(norm, mul(amplitude, amplitude))
        if norm != ONE:
            raise AssertionError((table, x, norm))


def generate(output=None):
    output = Path(output) if output else ROOT / "exact"
    output.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/n4-000-of-001.csv").open(newline="") as source:
        rows = [row for row in csv.DictReader(source) if int(row["q_e"]) < int(row["d"])]
    summary = []
    for row in rows:
        table = int(row["table"], 16)
        target = int(row["q_e"])
        decision, depth = tree(table, (1 << 16) - 1)
        record = {"class": int(row["class"]), "table": row["table"],
                  "d": int(row["d"]), "sdp_q_e": target}
        if depth == target:
            steps, outputs = stages(decision, depth)
            record.update(status="exact_found", field="Q(sqrt(2))", queries=depth,
                          model="phase_oracle_with_idle_index", stages=steps, outputs=outputs)
            verify(table, record)
        else:
            record.update(status="not_found", field=None, queries=None,
                          search="parity decision trees with one or two input bits",
                          best_parity_tree_queries=depth)
        (output / f"n4-{row['table']}.json").write_text(json.dumps(record, indent=2) + "\n")
        summary.append({key: record.get(key, "") for key in
                        ("class", "table", "d", "sdp_q_e", "status", "field", "queries",
                         "best_parity_tree_queries")})
    with (output / "summary.csv").open("w", newline="") as target_file:
        writer = csv.DictWriter(target_file, summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    return summary


if __name__ == "__main__":
    generate()

#!/usr/bin/env python3
"""Makes the table of include/ds41_guess_mix.hpp from sums.json, five numbers for every pair of layers L and L+1.

    python3 tools/guess_mix/fit.py                                # prints the table
    python3 tools/guess_mix/fit.py include/ds41_guess_mix.hpp     # true if the header has the same numbers

sums.json comes from the 1,947 rows that the model computed for its answers to prompts.json (one Spark, 120 tokens each).
A row gives six vectors of 5,120 numbers: the four mHC streams in front of the FFN of layer L, divided by the RMS of all
four together, then input(L) / norm(L) and, as the target, input(L+1) / norm(L+1). `input` is what the router of a layer
reads and `norm` are the weights of the normalization that makes it. A line of `pairs` holds the 21 different dot products
of these six over all rows, lower triangle by rows. The fit is least squares with a very small ridge term.
"""
import json
import re
import sys
from pathlib import Path

FEATURES = 5


def solve(sums, count):
    """Gauss-Jordan. `sums` is the full 6 x 6 matrix, its last row and column belong to the target."""
    ridge = 1e-5 * sum(sums[i][i] for i in range(FEATURES)) + 1e-6 * count
    a = [[sums[i][j] + (ridge if i == j else 0.0) for j in range(FEATURES)] + [sums[i][FEATURES]] for i in range(FEATURES)]
    for i in range(FEATURES):
        a[i] = [v / a[i][i] for v in a[i]]
        for k in range(FEATURES):
            if k != i:
                a[k] = [v - a[k][i] * w for v, w in zip(a[k], a[i])]
    return [row[-1] for row in a]


def table():
    data = json.loads((Path(__file__).parent / "sums.json").read_text())
    for line in data["pairs"]:
        rest = iter(line)
        sums = [[0.0] * (FEATURES + 1) for _ in range(FEATURES + 1)]
        for i in range(FEATURES + 1):
            for j in range(i + 1):
                sums[i][j] = sums[j][i] = next(rest)
        yield ", ".join(f"{v:.5f}f" for v in solve(sums, data["rows"] * data["columns"]))


if __name__ == "__main__":
    rows = list(table())
    if len(sys.argv) == 1:
        print("\n".join("    {" + r + "}," for r in rows))
    else:
        there = re.findall(r"^    \{([-0-9.f, ]+)\},", Path(sys.argv[1]).read_text(), re.M)
        print("same numbers" if there == rows else "DIFFERENT NUMBERS")
        sys.exit(there != rows)

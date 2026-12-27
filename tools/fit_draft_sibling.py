#!/usr/bin/env python3
"""Fit the chance that the drafter's second candidate is right after a wrong first one (DS41_SAMPLED_SIBLING).

    python3 tools/fit_draft_sibling.py chat1.trace chat2.trace ...   # recorded with DS41_SPEC_TRACE, temperature above 0
    python3 tools/fit_draft_sibling.py rows.tsv                      # lines of: group temperature p1 p2 confidence right

Prints the four numbers of sibling_probability() in include/ds41_profiled_budget.hpp, and how well the engine's present
numbers, today's share and a fit on the other half of the prompts predict the candidates. Needs numpy.

The numbers in the engine come from a rows.tsv of 282 prompts: 141 questions of the public set Dolly 15k (CC BY-SA 3.0)
for prose and 141 own templates for thinking, code and agentic text. Prompts close to a public benchmark were dropped
before, and no private chat is in it. The capture holds the scores of drafter and model at every position. The shared
random numbers were drawn again, for temperatures of 0.5 to 1.2 and for the candidate lists of one and of two nodes.

A trace holds the candidates of the drafter. After a rejected draft the engine can still change them with what the rows
behind it predicted (DS41_WRONG_PATH_REUSE), so a few rows of a trace differ from what the planner saw.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "include", "ds41_profiled_budget.hpp")


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def features(t, p1, p2, conf):
    share = np.minimum(1.0, p2 / np.maximum(1e-6, 1 - p1))
    return np.stack([np.ones_like(t), logit(share), logit(conf), 1 / np.clip(t, 0.5, 1.2) - 1], axis=1), share


def rows_of_trace(path):
    """(group, T, p1, p2, conf, right) of the first wrong draft of every step; the text itself tells what was right."""
    requests, order = {}, []
    with open(path, errors="replace") as f:
        for line in f:
            if not line.endswith("}\n"):
                continue
            o = json.loads(re.sub(r"\bnan\b", "NaN", line))
            if "prompt" in o and o["T"] > 0:
                if o["req"] not in requests:  # the head comes again when requests take turns
                    requests[o["req"]] = (o, [])
                    order.append(o["req"])
            elif o.get("r") in requests and "e" in o:
                requests[o["r"]][1].append(o)
    for r in order:
        head, steps = requests[r]
        text = {s["p"] + i: tok for s in steps for i, tok in enumerate(s["e"])}
        group = hashlib.md5(str(head["prompt"]).encode()).hexdigest()[:12]
        for s in steps:
            for j in range(min(s.get("kd", 0), 5) if s.get("src") == "n" and "p1" in s else 0):
                truth = text.get(s["p"] + j)
                if truth is None:
                    break
                if s["prim"][j] == truth:
                    continue
                if s["sib"][j] >= 0 and s["sib"][j] != s["prim"][j] and s["p2"][j] > 0:
                    yield group, head["T"], s["p1"][j], s["p2"][j], s["c"][j], s["sib"][j] == truth
                break


def rows_of_table(path):
    with open(path) as f:
        for line in f:
            group, *v = line.split()
            yield (group, *map(float, v))


def fit(x, y):
    w = np.zeros(x.shape[1])
    for _ in range(25):
        p = sigmoid(x @ w)
        w += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-3 * np.eye(len(w)), x.T @ (y - p) - 1e-3 * w)
    return w


def engine_numbers():
    with open(HEADER) as f:
        m = re.search(r"kSibling\[4\]\{([^}]*)\}", f.read())
    return np.array([float(v) for v in m[1].split(",")])


def main(paths):
    rows = [r for p in paths for r in (rows_of_table(p) if p.endswith(".tsv") else rows_of_trace(p))]
    rows = [r for r in rows if np.isfinite(r[1:]).all() and r[1] > 0 and r[2] >= 0 and r[3] > 0 and r[4] >= 0]  # as in the engine
    if len(rows) < 100:
        sys.exit("only %d wrong first drafts, too few for a fit" % len(rows))
    group = np.array([r[0] for r in rows])
    t, p1, p2, conf, y = (np.array([float(r[i]) for r in rows]) for i in range(1, 6))
    x, share = features(t, p1, p2, conf)
    half = np.array([int(hashlib.md5(g.encode()).hexdigest()[:6], 16) % 2 for g in group])
    if len(set(half)) < 2:
        sys.exit("too few prompts: every fit is checked with the other half of them")
    other = np.zeros(len(y))
    for h in (0, 1):
        other[half == h] = sigmoid(x[half == h] @ fit(x[half != h], y[half != h]))
    now = sigmoid(x @ engine_numbers())
    loss = lambda p, m: -np.mean(np.log(np.clip(np.where(y[m] > 0, p[m], 1 - p[m]), 1e-9, 1)))
    print("%d wrong first drafts, %d prompts" % (len(y), len(set(group))))
    print("temperature      n  right  | says: share  engine  other half | log loss: share  engine  other half")
    for v in sorted(set(np.round(t, 2))):
        m = np.round(t, 2) == v
        print("%11.2f %6d  %.3f  |       %.3f  %.3f   %.3f      |          %.4f  %.4f  %.4f" % (
            v, m.sum(), y[m].mean(), share[m].mean(), now[m].mean(), other[m].mean(),
            loss(share, m), loss(now, m), loss(other, m)))
    print("constexpr double kSibling[4]{%s};" % ", ".join("%.3f" % v for v in fit(x, y)))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    main(sys.argv[1:])

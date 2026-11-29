"""Summarise finished runs into one table (mean ± sd over seeds).

    python scripts/compare.py runs/                  # greedy: the last training-time evaluation
    python scripts/compare.py --sample runs/         # sampled: eval_sampled.json (the headline scores)

Greedy rows come from the last row of metrics.csv. Runs logged before ``pieces_paired``
existed take it from ``eval.json`` (written by scripts/evaluate.py); without either, the
cell shows "–". With --sample, each run is read from ``eval_sampled.json`` (written by
scripts/evaluate.py --sample), and runs without one are left out.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(root="runs", sample=False):
    groups = defaultdict(list)
    for f in sorted(Path(root).glob("**/metrics.csv")):
        world, algo, _seed = f.parent.name.rsplit("-", 2)
        if sample:
            sampled = f.parent / "eval_sampled.json"
            if not sampled.exists():
                continue
            last = json.loads(sampled.read_text())
        else:
            rows = list(csv.DictReader(f.open()))
            if not rows:
                continue
            last = dict(rows[-1])
            extra = f.parent / "eval.json"
            if "pieces_paired" not in last and extra.exists():
                last["pieces_paired"] = json.loads(extra.read_text())["pieces_paired"]
        groups[(str(f.parent.parent.relative_to(root)), world, algo)].append(last)
    if not groups:
        sys.exit(f"no {'eval_sampled.json' if sample else 'metrics.csv'} under {root}")
    cols = ("team_value", "crumbs", "pieces", "pieces_paired", "cut_work", "moving_pulls", "stalled_pulls", "gini")
    gw = max(16, 2 + max(len(g) for g, _, _ in groups))     # group column fits the longest name
    print(f"{'group':<{gw}}{'world':<6}{'algo':<10}{'n':>3}  " + "".join(f"{c:>17}" for c in cols) + "   steps")
    for (group, world, algo), rows in sorted(groups.items()):
        cells = []
        for c in cols:
            if any(c not in r for r in rows):
                cells.append(f"{'–':>17}")
                continue
            v = np.array([float(r[c]) for r in rows])
            cells.append(f"{v.mean():>10.2f} ± {v.std():<4.2f}")
        print(f"{group:<{gw}}{world:<6}{algo:<10}{len(rows):>3}  " + "".join(cells) + f"   {rows[0]['step']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*[a for a in args if a != "--sample"], sample="--sample" in args)

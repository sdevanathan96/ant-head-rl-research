"""Why do value-based holders split more often than PPO's? Probe saved runs on 50 held-out episodes.

    python scripts/holder_probe.py runs/fix-compare/tuned/grid-vdn-s0 runs/fix-compare/honest/grid-ippo-s0
    python scripts/holder_probe.py --greedy runs/fix-compare/tuned/grid-vdn-s0     # every ant acts greedily

Each ant acts as in training by default (PPO samples from π, value-based learners act ε-greedily at
the final ε), as in the headline scores. Writes holder_probe.json (or holder_probe_greedy.json) into
each run folder. The metrics (flip, top, margin, id_shift, moves, nestward for co-holding and
crumb-carrying steps, the holders' split, the breakdown of preferred actions by where the load
stands, and the copy test) are defined in antrl/probe.py.
"""
import json
import sys
from pathlib import Path

import torch

from antrl.probe import copy_test, probe_policy
from antrl.train import build


def load(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    _, _, env_kw, learner = build(cfg["world"], cfg["algo"], cfg["seed"], cfg["env"], cfg["learner"], "cpu")
    learner.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    return cfg["world"], env_kw, learner


def probe(run: Path, episodes: int = 50, sample: bool = True) -> dict:
    world, env_kw, learner = load(run)
    out = probe_policy(world, env_kw, learner, episodes, sample=sample)
    out["copy_test"] = copy_test(world, env_kw, learner, episodes, sample=sample)
    return out


def main(args):
    torch.set_num_threads(1)
    sample = "--greedy" not in args
    for p in (Path(a) for a in args if not a.startswith("--")):
        r = probe(p, sample=sample)
        (p / ("holder_probe.json" if sample else "holder_probe_greedy.json")).write_text(json.dumps(r, indent=1))
        b, c = r["copy_test"]["base"], r["copy_test"]["copy"]
        print(f"{p.parent.name}/{p.name:<16} hold/ep {r['hold_steps_per_ep']:5.1f} split {r['hold_split']:.2f} "
              f"flip {r['hold_flip']:.2f} top {r['hold_top']:.2f} margin {r['hold_margin']:.3f} id_shift {r['hold_id_shift']:.3f} "
              f"nestward {r['hold_nestward']:.2f} | crumb/ep {r['crumb_steps_per_ep']:5.1f} flip {r['crumb_flip']:.2f} "
              f"top {r['crumb_top']:.2f} margin {r['crumb_margin']:.3f} id_shift {r['crumb_id_shift']:.3f} nestward {r['crumb_nestward']:.2f} "
              f"| team {b['team_value']:5.2f} -> copy {c['team_value']:5.2f}  pieces {b['pieces']:.2f} -> {c['pieces']:.2f}",
              flush=True)
        for dim, rows in r["hold_by"].items():         # holders' preferred actions by where the piece stands
            print(f"    hold by {dim:<10} " + " | ".join(
                f"{lab} {x['steps_per_ep']:.1f}/ep nest {x['nestward']:.2f} side {x['sideways']:.2f} "
                f"away {x['away']:.2f} none {x['no_move']:.2f} split {x['split']:.2f}" for lab, x in rows.items()),
                flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

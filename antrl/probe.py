"""Why do the holders of a piece split? A probe of a trained policy's preferences.

Used by ``scripts/holder_probe.py``. The two holders of a piece see identical observations, so a
shared network can tell them apart only by the one-hot ant id it appends: when they prefer
different actions, the id decided it. ``probe_policy`` rolls a trained learner out on held-out
episodes and, at each step, asks the network what every ant would choose given the same
observation (``preferences``: once per ant id; for unshared networks, once per ant's own network).
It compares two situations:

    hold    a piece with two holders: where it goes depends on both of them
    crumb   an ant carrying a crumb: where the crumb goes depends on that ant alone

and reports, over the steps where each situation occurs:

    flip      share of ant-id pairs whose preferred actions differ (0: the id never matters)
    top       median score of an ant's preferred action: its Q-value (value-based), or its
              log-probability (PPO, at most 0)
    margin    median gap between an ant's preferred action and its runner-up, in the same units
    id_shift  median of the largest change in any action's score when only the ant id changes
    moves     share of the ants' preferred actions that are moves
    nestward  share of those preferred moves that point toward the nest

plus, for hold steps, ``split`` (the two holders' own preferred actions differ, which with identical
observations is the id's doing) and ``same_obs`` (should be 1).

``{ctx}_by`` breaks the preferred actions down by where the load stands (``situation``: the nest
straight ahead or diagonal, the steps the load needs to get home, the steps left to spare) into
nestward, sideways and away moves and no move, with the holders' split share for hold steps.

``copy_test`` rolls the policy out twice on the same held-out episodes, acting as in training or
greedily: once as it is, and once with the higher-id holder of every co-held piece copying the
lower-id holder's action. If copying raises the score, holders that split cost food; if it doesn't,
splitting is not what holds the learner back. Copying is a diagnostic, not a change to any learner.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .algos.ppo import PPOLearner
from .coordination import preserved_rng
from .envs import FreeForage, make_env
from .envs.core import MOVES

PROBE_KEYS = ("flip", "top", "margin", "id_shift", "moves", "nestward")
MEDIAN_KEYS = ("top", "margin", "id_shift")
EPISODE_KEYS = ("team_value", "crumbs", "pieces", "pieces_paired", "stalled_pulls", "moving_pulls")

# Where a load stands (see ``situation``), and what an ant's preferred action does with it (``_kind``).
SITUATIONS = {
    "nest_dir": ("straight", "diagonal"),
    "steps_home": ("0-2", "3-4", "5-8", "9+"),
    "spare": ("late", "0-9", "10-29", "30+"),
}
KINDS = ("nestward", "sideways", "away", "no_move")


def _bin(x: int, edges: tuple, labels: tuple) -> str:
    """The label of the first edge ``x`` doesn't exceed, else the last label."""
    return next((lab for e, lab in zip(edges, labels) if x <= e), labels[-1])


def situation(env, pos: np.ndarray) -> dict:
    """Where a load at ``pos`` stands, now (``env.t``).

    nest_dir    straight: one move leads home. diagonal: on the grid both coordinates differ from the
                nest's, so two moves tie; in the free world the nest is more than 22.5° off every axis.
    steps_home  steps a load needs to reach the nest moving at full speed: the grid's L1 distance,
                or in the free world (distance - nest_radius) / speed.
    spare       steps left in the episode beyond steps_home; "late" when it can no longer get home.
    """
    home = env.nest - pos
    if isinstance(env, FreeForage):
        dx, dy = np.abs(home)
        diagonal = bool(min(dx, dy) > np.tan(np.pi / 8) * max(dx, dy))
        need = int(np.ceil(max(0.0, np.linalg.norm(home) - env.fcfg.nest_radius) / env.fcfg.speed))
    else:
        diagonal = bool(np.all(home != 0))
        need = int(np.abs(home).sum())
    spare = env.cfg.max_steps - env.t - need
    return {"nest_dir": "diagonal" if diagonal else "straight",
            "steps_home": _bin(need, (2, 4, 8), SITUATIONS["steps_home"]),
            "spare": "late" if spare < 0 else _bin(spare, (9, 29), SITUATIONS["spare"][1:])}


def _kind(action: int, home: np.ndarray) -> str:
    """nestward / sideways / away: the move's component toward the nest is >0 / 0 / <0 (as in
    ``nestward``); no_move: STAY, WORK or DROP."""
    if action not in MOVES:
        return "no_move"
    d = float(np.dot(MOVES[action], home))
    return "nestward" if d > 0 else "sideways" if d == 0 else "away"


def _tally(b: dict, ctx: str, sit: dict, kinds: list[str], split: float | None = None):
    """Count one step of context ``ctx`` under each of its situations; ``kinds``: one per ant involved."""
    for dim, label in sit.items():
        t = b[ctx, dim, label]
        t["steps"] += 1
        t["ants"] += len(kinds)
        for k in kinds:
            t[k] += 1
        if split is not None:
            t["split"] += split


def _breakdown(b: dict, ctx: str, episodes: int) -> dict:
    """{dim: {label: {steps_per_ep, nestward, sideways, away, no_move[, split]}}}, non-empty labels only.
    The kind shares are over the ants' preferred actions and add up to 1; split is over hold steps."""
    out = {}
    for dim, labels in SITUATIONS.items():
        out[dim] = {}
        for label in labels:
            t = b.get((ctx, dim, label))
            if not t:
                continue
            row = {"steps_per_ep": t["steps"] / episodes}
            row.update({k: t[k] / t["ants"] for k in KINDS})
            if ctx == "hold":
                row["split"] = t["split"] / t["steps"]
            out[dim][label] = row
    return out


def preferences(learner, o: np.ndarray) -> np.ndarray:
    """One observation ``o`` → [n_agents, n_actions]: row j scores the actions as ant j would.

    Value-based: Q-values. PPO: log-probabilities of its actor's policy.
    """
    x = torch.as_tensor(np.repeat(o[None, None], learner.n, axis=1))       # [1, n, d]: every ant sees o
    with torch.no_grad():
        if isinstance(learner, PPOLearner):
            out = torch.log_softmax(learner.actor(x), dim=-1)
        else:
            out = learner.q(x)
    return out[0].cpu().numpy()


def _policy(learner, sample: bool):
    """The acting rule of the training-time evaluations (see antrl.train.evaluate)."""
    if isinstance(learner, PPOLearner):
        return lambda obs, state: learner.act(obs[None], state[None], greedy=not sample)[0][0]
    eps = learner.cfg.eps_end if sample else 0.0
    return lambda obs, state: learner.act(obs, eps=eps)


def _margin(row: np.ndarray) -> float:
    top = np.sort(row)[-2:]
    return float(top[1] - top[0])


def _record(c: dict, ctx: str, S: np.ndarray, own: list[int], home: np.ndarray):
    """Add one step's preferences S (all ids) to context ``ctx``; ``own`` are the ids of the ants involved."""
    pref = S.argmax(-1)
    n = len(pref)
    pairs = [(j, k) for j in range(n) for k in range(j + 1, n)]
    c[ctx, "steps"].append(1.0)
    c[ctx, "flip"].append(float(np.mean([pref[j] != pref[k] for j, k in pairs])))
    c[ctx, "id_shift"].append(float((S.max(0) - S.min(0)).max()))
    for i in own:
        c[ctx, "top"].append(float(S[i].max()))
        c[ctx, "margin"].append(_margin(S[i]))
        x = int(pref[i])
        c[ctx, "moves"].append(float(x in MOVES))
        if x in MOVES:
            c[ctx, "nestward"].append(float(np.dot(MOVES[x], home) > 0))


def probe_policy(world: str, env_kw: dict, learner, episodes: int = 50, seed: int = 10_000,
                 sample: bool = True) -> dict:
    """Roll out ``learner`` (acting as in training, or greedily) and summarise its preferences.

    The random state is restored afterwards, as in antrl.coordination.analyse_policy.
    """
    act = _policy(learner, sample)
    env = make_env(world, seed=seed, **env_kw)
    c = defaultdict(list)
    b = defaultdict(lambda: defaultdict(float))                # (ctx, dim, label) → counts
    with preserved_rng(learner):
        for k in range(episodes):
            obs, state, _ = env.reset(seed=seed + k)
            done = False
            while not done:
                for p in np.flatnonzero(env.piece_state == 1):
                    holders = sorted(env.piece_holders[p])
                    if len(holders) != 2:
                        continue
                    same = np.array_equal(obs[holders[0]], obs[holders[1]])
                    c["hold", "same_obs"].append(float(same))
                    S = preferences(learner, obs[holders[0]])
                    if not same:                                   # rows for each holder's own view
                        S[holders[1]] = preferences(learner, obs[holders[1]])[holders[1]]
                    pref = S.argmax(-1)
                    split = float(pref[holders[0]] != pref[holders[1]])
                    home = env.nest - env.piece_pos[p]
                    c["hold", "split"].append(split)
                    _record(c, "hold", S, holders, home)
                    _tally(b, "hold", situation(env, env.piece_pos[p]),
                           [_kind(int(pref[h]), home) for h in holders], split)
                for i in np.flatnonzero(env.carrying & (env.holding < 0)):
                    S, home = preferences(learner, obs[i]), env.nest - env.ant_pos[i]
                    _record(c, "crumb", S, [int(i)], home)
                    _tally(b, "crumb", situation(env, env.ant_pos[i]), [_kind(int(S[i].argmax()), home)])
                a = act(obs, state)
                obs, state, _, _, done, _ = env.step(a)
    out = {}
    for ctx in ("hold", "crumb"):
        out[f"{ctx}_steps_per_ep"] = len(c[ctx, "steps"]) / episodes
        for key in PROBE_KEYS:
            vals = c[ctx, key]
            agg = np.median if key in MEDIAN_KEYS else np.mean
            out[f"{ctx}_{key}"] = float(agg(vals)) if vals else float("nan")
    for key in ("split", "same_obs"):
        out[f"hold_{key}"] = float(np.mean(c["hold", key])) if c["hold", key] else float("nan")
    for ctx in ("hold", "crumb"):
        out[f"{ctx}_by"] = _breakdown(b, ctx, episodes)
    return out


def copy_holders(env, actions: np.ndarray) -> np.ndarray:
    """The higher-id holders of every co-held piece take the lowest-id holder's action."""
    a = np.array(actions).copy()
    for p in np.flatnonzero(env.piece_state == 1):
        holders = sorted(env.piece_holders[p])
        if len(holders) >= 2:
            a[holders[1:]] = a[holders[0]]
    return a


def copy_test(world: str, env_kw: dict, learner, episodes: int = 50, seed: int = 10_000,
              sample: bool = True) -> dict:
    """Mean episode metrics as is (``base``) and with holders copying each other (``copy``)."""
    out = {}
    for mode in ("base", "copy"):
        act = _policy(learner, sample)
        env = make_env(world, seed=seed, **env_kw)
        eps = []
        with preserved_rng(learner):
            for k in range(episodes):
                obs, state, _ = env.reset(seed=seed + k)
                done = False
                while not done:
                    a = act(obs, state)
                    if mode == "copy":
                        a = copy_holders(env, a)
                    obs, state, _, _, done, info = env.step(a)
                eps.append(info["episode"])
        out[mode] = {key: float(np.mean([e[key] for e in eps])) for key in EPISODE_KEYS}
    return out

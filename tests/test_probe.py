"""antrl/probe.py: per-id preferences, the holder copy, and the copy test's baseline."""
import numpy as np
import torch

from collections import defaultdict

from antrl.envs import FreeConfig, FreeForage, make_env
from antrl.envs.core import EAST, NORTH, SOUTH, STAY, WORK
from antrl.probe import (KINDS, PROBE_KEYS, SITUATIONS, _breakdown, _kind, _tally, copy_holders, copy_test,
                         preferences, probe_policy, situation)
from antrl.train import build, evaluate


def _learner(algo, world="grid", **over):
    _, env, env_kw, learner = build(world, algo, 0, {}, over, "cpu")
    return env, env_kw, learner


def test_preferences_row_j_is_what_ant_j_would_do_with_that_observation():
    for algo in ("vdn", "iql", "ippo"):
        env, _, learner = _learner(algo)
        obs, state, _ = env.reset(seed=3)
        o = obs[1]
        S = preferences(learner, o)
        assert S.shape == (env.n_agents, env.n_actions)
        all_see_o = np.repeat(o[None], env.n_agents, axis=0)
        if algo == "ippo":
            greedy = learner.act(all_see_o[None], state[None], greedy=True)[0][0]
            assert np.allclose(np.exp(S).sum(-1), 1.0, atol=1e-5)            # log-probabilities
        else:
            greedy = learner.act(all_see_o)
        assert np.array_equal(S.argmax(-1), greedy)


def test_without_agent_id_every_ant_scores_an_observation_alike():
    env, _, learner = _learner("vdn", agent_id=False)
    obs, _, _ = env.reset(seed=3)
    S = preferences(learner, obs[0])
    assert np.allclose(S, S[0])
    _, _, with_id = _learner("vdn")
    assert not np.allclose(preferences(with_id, obs[0]), preferences(with_id, obs[0])[0])


def test_copy_holders_only_changes_the_other_holders_of_a_co_held_piece():
    env = FreeForage(FreeConfig(n_ants=3, heading_noise=0.0, speed=0.5), seed=0)
    env.reset(seed=0)
    env.piece_state[0] = 1
    env.piece_pos[0] = np.array([3.0, 3.0])
    env.ant_pos[0] = env.ant_pos[1] = np.array([3.0, 3.0])
    env.step([WORK, WORK, STAY])
    assert sorted(env.piece_holders[0]) == [0, 1]
    assert list(copy_holders(env, [EAST, NORTH, NORTH])) == [EAST, EAST, NORTH]
    env.step([STAY, WORK, STAY])                         # ant 0 lets go: a lone holder is left alone
    assert list(copy_holders(env, [EAST, NORTH, STAY])) == [EAST, NORTH, STAY]


def test_copy_test_baseline_is_the_evaluation_and_leaves_the_learner_unchanged():
    for algo in ("vdn", "ippo"):
        _, env_kw, learner = _learner(algo)
        for sample in (False, True):
            ct = copy_test("grid", env_kw, learner, episodes=2, sample=sample)
            ev = evaluate("grid", env_kw, learner, episodes=2, sample=sample)
            for key in ("team_value", "crumbs", "pieces", "stalled_pulls"):
                assert ct["base"][key] == ev[key]
            assert set(ct["copy"]) == set(ct["base"])


def test_probe_reports_every_key_in_range_and_restores_the_random_state():
    _, env_kw, learner = _learner("vdn")
    before = evaluate("grid", env_kw, learner, episodes=2, sample=True)
    torch_state = torch.random.get_rng_state()
    r = probe_policy("grid", env_kw, learner, episodes=2)
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert evaluate("grid", env_kw, learner, episodes=2, sample=True) == before
    for ctx in ("hold", "crumb"):
        assert r[f"{ctx}_steps_per_ep"] >= 0
        for key in PROBE_KEYS:
            v = r[f"{ctx}_{key}"]
            if key == "top":
                continue                                    # a Q-value: any sign
            assert np.isnan(v) or (v >= 0 and (key in ("margin", "id_shift") or v <= 1))


def test_situation_reads_the_nest_direction_the_steps_home_and_the_time_to_spare():
    grid = make_env("grid", seed=0)
    grid.reset(seed=0)
    n = grid.nest
    assert situation(grid, n + [0, 3]) == {"nest_dir": "straight", "steps_home": "3-4", "spare": "30+"}
    grid.t = 95                                              # 5 steps left, 5 needed
    assert situation(grid, n + [2, -3]) == {"nest_dir": "diagonal", "steps_home": "5-8", "spare": "0-9"}
    grid.t = 96
    assert situation(grid, n + [2, -3])["spare"] == "late"

    free = make_env("free", seed=0)
    free.reset(seed=0)
    r, v = free.fcfg.nest_radius, free.fcfg.speed
    near_axis, diag = np.array([3.0, 0.5]), np.array([2.0, 2.0])  # 9.5° and 45° off the x axis
    s = situation(free, free.nest + near_axis)
    assert s["nest_dir"] == "straight"
    assert s["steps_home"] == {3: "3-4", 4: "3-4", 5: "5-8", 6: "5-8"}[int(np.ceil((np.linalg.norm(near_axis) - r) / v))]
    assert situation(free, free.nest + diag)["nest_dir"] == "diagonal"


def test_kind_sorts_a_preferred_action_by_where_it_takes_the_load():
    home = np.array([0.0, 3.0])                              # the nest lies north
    assert [_kind(a, home) for a in (NORTH, EAST, SOUTH, STAY, WORK)] == \
        ["nestward", "sideways", "away", "no_move", "no_move"]


def test_breakdown_shares_add_up_and_each_situation_splits_every_step():
    b = defaultdict(lambda: defaultdict(float))
    sit = {"nest_dir": "diagonal", "steps_home": "3-4", "spare": "late"}
    _tally(b, "hold", sit, ["nestward", "away"], split=1.0)
    _tally(b, "hold", dict(sit, nest_dir="straight"), ["nestward", "nestward"], split=0.0)
    out = _breakdown(b, "hold", episodes=2)
    assert out["nest_dir"]["diagonal"] == {"steps_per_ep": 0.5, "nestward": 0.5, "sideways": 0.0, "away": 0.5,
                                           "no_move": 0.0, "split": 1.0}
    assert out["steps_home"]["3-4"]["steps_per_ep"] == 1.0 and out["steps_home"]["3-4"]["split"] == 0.5
    assert set(out) == set(SITUATIONS)

    _, env_kw, learner = _learner("vdn")
    r = probe_policy("grid", env_kw, learner, episodes=3)
    for ctx in ("hold", "crumb"):
        for dim, rows in r[f"{ctx}_by"].items():
            assert set(rows) <= set(SITUATIONS[dim])
            assert np.isclose(sum(x["steps_per_ep"] for x in rows.values()), r[f"{ctx}_steps_per_ep"])
            for x in rows.values():
                assert np.isclose(sum(x[k] for k in KINDS), 1.0)

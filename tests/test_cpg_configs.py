"""Config-level checks for the CPG ablation tasks (E0-E5s), plus the staged
speed curriculum. Loads the registered configs only (no simulator).

Run: pytest tests/test_cpg_configs.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_tracking

TAGS = ("E0", "E1", "E2", "E3", "E4", "E5", "E5s")
CPG_TAGS = ("E2", "E3", "E4", "E5", "E5s")
NEW_REWARDS = {
    "E3": {"cpg_swing_clearance"},
    "E4": {"cpg_swing_clearance", "cpg_swing_contact_force"},
    "E5": {"cpg_swing_clearance", "cpg_swing_contact_force", "cpg_stance_patch_slip"},
}
NEW_REWARDS["E5s"] = NEW_REWARDS["E5"]


def _task(tag: str) -> str:
    return f"xTerra-Mjlab-Velocity-HighSpeedCpg{tag}-Dhav1w-Phase1"


@pytest.fixture(scope="module")
def cfgs():
    return {t: load_env_cfg(_task(t)) for t in TAGS}


def _obs_sig(group):
    return [
        (name, getattr(t.func, "__name__", str(t.func)), repr(t.params), repr(t.scale),
         repr(t.clip), t.history_length)
        for name, t in group.terms.items()
    ], group.history_length


def test_actor_obs_identical_to_e0(cfgs):
    ref = _obs_sig(cfgs["E0"].observations["actor"])
    for t in TAGS:
        assert _obs_sig(cfgs[t].observations["actor"]) == ref, t
        assert "cpg_contact" not in cfgs[t].observations["actor"].terms


def test_critic_cpg_term_only_in_cpg_tasks_and_last(cfgs):
    e0_terms = list(cfgs["E0"].observations["critic"].terms)
    for t in TAGS:
        terms = list(cfgs[t].observations["critic"].terms)
        if t in CPG_TAGS:
            assert terms == e0_terms + ["cpg_contact"], t
            assert cfgs[t].observations["critic"].terms["cpg_contact"].clip == (-100.0, 100.0)
        else:
            assert terms == e0_terms, t


def test_actions_and_robot_unchanged(cfgs):
    ref_actions = repr(cfgs["E0"].actions)
    ref_robot = repr(cfgs["E0"].scene.entities["robot"])
    for t in TAGS:
        assert repr(cfgs[t].actions) == ref_actions, t
        assert repr(cfgs[t].scene.entities["robot"]) == ref_robot, t
        assert cfgs[t].decimation == cfgs["E0"].decimation
        assert cfgs[t].sim.mujoco.timestep == cfgs["E0"].sim.mujoco.timestep


def test_rl_cfg_same_networks_and_clip(cfgs):
    ref = load_rl_cfg(_task("E0"))
    for t in TAGS:
        rl = load_rl_cfg(_task(t))
        assert rl.clip_actions == 100.0
        assert repr(rl.actor) == repr(ref.actor) and repr(rl.critic) == repr(ref.critic)
        assert rl.experiment_name == "mjlab/dhav1w_cpg_hybrid"
    for t in TAGS:  # every E task gets the NaN obs guard
        assert load_runner_cls(_task(t)).__name__ == "Dhav1wCpgRunner"


def test_existing_reward_weights_untouched(cfgs):
    e1 = cfgs["E1"].rewards
    for t in CPG_TAGS:
        r = cfgs[t].rewards
        added = set(r) - set(e1)
        assert added == NEW_REWARDS.get(t, set()), t
        for name in e1:
            assert r[name].weight == e1[name].weight, (t, name)
            assert repr(r[name].params) == repr(e1[name].params), (t, name)
        for name in added:
            assert r[name].weight < 0, (t, name)


def test_e1_only_changes_speed_scaled_terms(cfgs):
    e0, e1 = cfgs["E0"].rewards, cfgs["E1"].rewards
    assert set(e0) == set(e1)
    changed = {n for n in e0 if repr(e0[n].params) != repr(e1[n].params) or e0[n].weight != e1[n].weight}
    assert changed == {"track_lin_vel_x", "track_avg_lin_vel_xy", "directional_progress"}
    assert e1["directional_progress"].params["max_progress_rate"] == 6.0
    assert e1["track_lin_vel_x"].params["std_max"] == pytest.approx(2.4)


def test_speed_curriculum_to_six_with_stages(cfgs):
    p0 = cfgs["E0"].curriculum["speed_levels"].params
    assert p0["x_max"] == 4.0 and "stages" not in p0
    for t in TAGS[1:]:
        p = cfgs[t].curriculum["speed_levels"].params
        assert p["x_max"] == 6.0
        assert [s["upto"] for s in p["stages"]] == [3.4, 4.0, 5.0, 6.0]
    assert cfgs["E0"].terminations["bad_root_state"].params["max_lin_vel"] > 6.0


def test_cpg_command_settings(cfgs):
    for t in CPG_TAGS:
        c = cfgs[t].commands["cpg"]
        assert c.gait_mode == ("speed_scheduled" if t == "E5s" else "paper_random")
        assert c.resampling_time_range == (1.0e9, 1.0e9)
        assert not hasattr(c, "ranges")
    for t in ("E0", "E1"):
        assert "cpg" not in cfgs[t].commands


def test_play_cfgs_build():
    for t in TAGS:
        cfg = load_env_cfg(_task(t), play=True)
        hi = cfg.commands["twist"].ranges.lin_vel_x[1]
        assert hi == (4.0 if t == "E0" else 6.0), t


# ------------------------------------------------ staged speed curriculum
class _Term:
    def __init__(self, n, err_per_step, cmd):
        self.cfg = SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-0.5, 0.5)))
        self.metrics = {
            "band_x_cnt": torch.full((n,), 100.0),
            "band_x_err": torch.full((n,), 100.0 * err_per_step),
            "band_x_mag": torch.full((n,), 100.0 * cmd),
        }


def _fake_env(n, err_per_step, cmd):
    term = _Term(n, err_per_step, cmd)
    return SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: term),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
        scene=SimpleNamespace(terrain=None),
        common_step_counter=10_000,
    ), term


def _call(env, cap, stages, **kw):
    env._xt_speed_cap_x = cap
    env._xt_speed_last_change = 0
    for k in ("win_err", "win_mag", "win_cnt", "win_eps", "win_falls"):
        setattr(env, f"_xt_speed_{k}", 0.0)
    for k in ("rel_err", "abs_err", "fall_frac"):
        setattr(env, f"_xt_speed_{k}", float("nan"))
    args = dict(command_name="twist", x_min=0.5, x_max=6.0, step=0.1, promote_err=0.2,
                demote_err=0.4, min_count=1, min_episodes=1, promote_abs_err=0.15,
                max_abs_err_up=0.35, max_abs_err_down=0.5, cooldown_steps=0)
    args.update(kw)
    return speed_from_tracking(env, torch.arange(8), stages=stages, **args)


def test_stage_index_and_override():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e1_hs6_env_cfg import SPEED_STAGES

    # 0.45 m/s mean error at cap 5.5 (8 %): blocked by E0's 0.35 m/s bar,
    # allowed by stage D's 0.60 bar.
    env, term = _fake_env(8, 0.45, 5.5)
    out = _call(env, 5.5, None)
    assert env._xt_speed_cap_x == pytest.approx(5.5)  # held: neither raised nor lowered
    env, term = _fake_env(8, 0.45, 5.5)
    out = _call(env, 5.5, SPEED_STAGES)
    assert out["speed_stage"].item() == 3
    assert env._xt_speed_cap_x == pytest.approx(5.6)
    assert term.cfg.ranges.lin_vel_x[1] == pytest.approx(5.6)
    for cap, idx in ((0.5, 0), (3.39, 0), (3.4, 1), (4.5, 2), (6.0, 3)):
        env, _ = _fake_env(8, 0.0, cap)
        assert _call(env, cap, SPEED_STAGES)["speed_stage"].item() == idx, cap


def test_cap_never_exceeds_x_max():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e1_hs6_env_cfg import SPEED_STAGES

    env, _ = _fake_env(8, 0.0, 6.0)
    _call(env, 6.0, SPEED_STAGES)
    assert env._xt_speed_cap_x == pytest.approx(6.0)


def test_unknown_stage_key_raises():
    env, _ = _fake_env(8, 0.0, 1.0)
    with pytest.raises(ValueError):
        _call(env, 1.0, ({"upto": 6.0, "bogus": 1},))

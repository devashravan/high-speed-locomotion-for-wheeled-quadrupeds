"""Stages 2-5 of the report's plan (Clear, Success, Robust, All): config deltas against the AbsCapsSettle task,
the per-axis standstill reward, the collision-aware cap exams and the fleet-cap freeze.

    pytest tests/test_report_stages.py -q
"""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

B = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef"
     "Lat15SpeedUnlockTile40PrivLat12AbsCaps")
SUFFIX = "H12BlendXml-Dhav1w-Phase1"
SETTLE, WHEEL, CEIL = B + "SettleScratch" + SUFFIX, B + "WheelMean" + SUFFIX, B + "Ceil" + SUFFIX
CLEAR, SUCCESS, ROBUST, ALL = (B + n + SUFFIX for n in ("Clear", "Success", "Robust", "All"))


def _sig(cfg) -> dict:
    """Everything the stages may change, comparable."""
    return {
        "rewards": {k: (t.weight, t.func.__name__, repr(dict(t.params))) for k, t in cfg.rewards.items()},
        "terminations": {k: (t.func.__name__, repr(dict(t.params or {})), t.time_out) for k, t in cfg.terminations.items()},
        "events": {k: (e.mode, repr(dict(e.params or {}))) for k, e in cfg.events.items()},
        "curriculum": {k: repr(dict(c.params)) for k, c in cfg.curriculum.items()},
        "obs": {g: list(cfg.observations[g].terms) for g in cfg.observations},
        "twist": repr(asdict(cfg.commands["twist"])),
        "actuators": repr(cfg.scene.entities["robot"].articulation.actuators),
    }


def _changed(a: dict, b: dict) -> dict[str, set]:
    out = {}
    for sec in a:
        keys = set(a[sec]) | set(b[sec]) if isinstance(a[sec], dict) else None
        if keys is None:
            if a[sec] != b[sec]:
                out[sec] = {sec}
            continue
        diff = {k for k in keys if a[sec].get(k) != b[sec].get(k)}
        if diff:
            out[sec] = diff
    return out


@pytest.fixture(scope="module")
def sigs():
    return {n: _sig(load_env_cfg(t)) for n, t in
            (("settle", SETTLE), ("wheel", WHEEL), ("ceil", CEIL), ("clear", CLEAR), ("success", SUCCESS), ("robust", ROBUST), ("all", ALL))}


# ------------------------------------------------------------------ deltas
def test_wheel_mean_stage_changes_no_env_term(sigs):
    assert _changed(sigs["settle"], sigs["wheel"]) == {}


def test_ceil_raises_every_per_terrain_ceiling_by_half_a_metre_per_second(sigs):
    assert _changed(sigs["settle"], sigs["ceil"]) == {"curriculum": {"terrain_speed_caps"}}
    old = load_env_cfg(SETTLE).curriculum["terrain_speed_caps"].params
    new = load_env_cfg(CEIL).curriculum["terrain_speed_caps"].params
    assert {k: v for k, v in new.items() if k != "caps"} == {k: v for k, v in old.items() if k != "caps"}  # bars unchanged
    assert set(new["caps"]) == set(old["caps"])
    for name, (start, ceil) in old["caps"].items():
        assert new["caps"][name] == (start, ceil + 0.5), name
    assert {n: c[1] for n, c in new["caps"].items()} == {
        "random_rough": 6.0, "obstacles": 6.0, "uneven": 6.0, "blocks": 5.5, "drop": 5.5}


def test_clear_adds_only_the_self_collision_termination(sigs):
    assert _changed(sigs["ceil"], sigs["clear"]) == {"terminations": {"self_collision"}}
    t = load_env_cfg(CLEAR).terminations["self_collision"]
    assert t.params == {"sensor_name": "self_contact", "force_threshold": 1.0} and not t.time_out
    assert t.func.__name__ == "illegal_contact"


def test_success_changes_only_the_two_cap_exams(sigs):
    assert _changed(sigs["ceil"], sigs["success"]) == {"curriculum": {"terrain_speed_caps", "speed_levels"}}
    cur = load_env_cfg(SUCCESS).curriculum
    assert cur["terrain_speed_caps"].params["fail_on_self_collision"] is True
    sp = cur["speed_levels"].params
    assert sp["fail_on_self_collision"] is True and sp["raise_ceiling"] == 6.1
    base = load_env_cfg(CEIL).curriculum
    for k in ("terrain_speed_caps", "speed_levels"):  # nothing else in them moved
        old = dict(base[k].params)
        assert {a: b for a, b in cur[k].params.items() if a in old} == old


def test_robust_changes_the_events_and_the_standstill_term(sigs):
    assert _changed(sigs["ceil"], sigs["robust"]) == {
        "rewards": {"zero_command_speed", "axis_zero_command"},
        "events": {"payload", "push_force"},
    }
    ev, base = load_env_cfg(ROBUST).events, load_env_cfg(CEIL).events
    assert ev["payload"].params["zero_frac"] == 0.10 and ev["push_force"].params["cooldown_s"] == (3.0, 6.0)
    for k in ("mass_range", "com_shift_x", "com_shift_y", "com_shift_z"):  # ranges are the parent's
        assert ev["payload"].params[k] == base["payload"].params[k]
    assert ev["push_force"].params["force_magnitude"] == base["push_force"].params["force_magnitude"]
    r = load_env_cfg(ROBUST).rewards["axis_zero_command"]
    assert r.weight == load_env_cfg(SETTLE).rewards["zero_command_speed"].weight == -2.0


def test_all_is_the_union_of_the_three_env_changes(sigs):
    ch = _changed(sigs["ceil"], sigs["all"])
    assert ch == {
        "terminations": {"self_collision"},
        "curriculum": {"terrain_speed_caps", "speed_levels"},
        "rewards": {"zero_command_speed", "axis_zero_command"},
        "events": {"payload", "push_force"},
    }
    for sec, keys in ch.items():  # each key equals the single stage's value
        single = {"terminations": "clear", "curriculum": "success", "rewards": "robust", "events": "robust"}[sec]
        for k in keys:
            assert sigs["all"][sec].get(k) == sigs[single][sec].get(k), (sec, k)


def test_rl_cfgs_only_stage_one_and_five_use_the_wheel_mean_algorithm():
    settle = asdict(load_rl_cfg(SETTLE))
    for t in (CEIL, CLEAR, SUCCESS, ROBUST):
        assert asdict(load_rl_cfg(t)) == settle
    assert load_rl_cfg(CLEAR).algorithm.class_name.endswith("moe_std_schedule_ppo:MoeStdSchedulePPO")
    assert asdict(load_rl_cfg(ALL)) == asdict(load_rl_cfg(WHEEL))
    assert load_rl_cfg(ALL).algorithm.class_name.endswith("moe_wheel_mean_ppo:MoeWheelMeanPPO")


def test_all_stages_keep_the_deploy_contract_and_the_network():
    base = load_rl_cfg(SETTLE)
    for t in (WHEEL, CEIL, CLEAR, SUCCESS, ROBUST, ALL):
        rl = load_rl_cfg(t)
        assert rl.actor == base.actor and rl.critic == base.critic and rl.obs_groups == base.obs_groups
        assert rl.clip_actions == 100.0
        assert load_runner_cls(t) is load_runner_cls(SETTLE)
        assert load_env_cfg(t, play=True) is not None


# ------------------------------------------------------------------ the standstill reward
def _fake(cmd, v, wz, wheel_w):
    n = cmd.shape[0]
    jv = torch.zeros(n, 16)
    jv[:, [3, 7, 11, 15]] = wheel_w
    asset = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=v, root_link_ang_vel_b=torch.stack((torch.zeros(n), torch.zeros(n), wz), dim=1), joint_vel=jv))
    env = SimpleNamespace(scene={"robot": asset},
                          command_manager=SimpleNamespace(get_command=lambda name: cmd))
    return env


def _pen(cmd, v, wz, wheel_w=0.0):
    env = _fake(torch.tensor(cmd, dtype=torch.float32), torch.tensor(v, dtype=torch.float32),
                torch.tensor(wz, dtype=torch.float32), wheel_w)
    wc = SimpleNamespace(joint_ids=[3, 7, 11, 15])
    return xr.axis_gated_zero_command(env, wheel_cfg=wc)


def test_axis_gated_zero_command_is_zero_inside_the_dead_zone():
    p = _pen([[0, 0, 0]], [[0.02, -0.03, 0.0]], [0.03], wheel_w=0.2)  # all at the measured noise floor
    assert p.item() == pytest.approx(0.0, abs=1e-6)


def test_each_axis_is_charged_only_while_its_own_command_is_zero():
    # vx drift 0.13 m/s above the 0.03 dead zone: charged 0.10 only while the commanded vx is zero
    assert _pen([[0, 1.0, 0.5]], [[0.13, 0, 0]], [0.0]).item() == pytest.approx(0.10, abs=1e-6)
    assert _pen([[3.0, 0, 0.5]], [[0.13, 0, 0]], [0.0]).item() == pytest.approx(0.0, abs=1e-6)
    # vy sway is charged while the lateral command is zero, not while it is commanded
    assert _pen([[3.0, 0, 0]], [[3.0, 0.23, 0]], [0.0]).item() == pytest.approx(0.20, abs=1e-6)
    assert _pen([[3.0, 0.5, 0]], [[3.0, 0.23, 0]], [0.0]).item() == pytest.approx(0.0, abs=1e-6)
    # yaw rate likewise, in rad/s
    assert _pen([[2.0, 0, 0]], [[2.0, 0, 0]], [0.13]).item() == pytest.approx(0.10, abs=1e-6)
    assert _pen([[2.0, 0, 0.5]], [[2.0, 0, 0]], [0.13]).item() == pytest.approx(0.0, abs=1e-6)


def test_wheel_spin_is_charged_only_when_the_whole_twist_is_zero():
    # all four wheels at 5 rad/s: rim 0.43 m/s; 0.40 above the dead zone
    assert _pen([[0, 0, 0]], [[0, 0, 0]], [0.0], wheel_w=5.0).item() == pytest.approx(0.43 - 0.03, abs=1e-4)
    assert _pen([[0, 0, 0.5]], [[0, 0, 0]], [0.0], wheel_w=5.0).item() == pytest.approx(0.0, abs=1e-6)  # spin command
    assert _pen([[0, 0.5, 0]], [[0, 0, 0]], [0.0], wheel_w=5.0).item() == pytest.approx(0.0, abs=1e-6)  # sidestep command


def test_the_penalty_is_clamped():
    assert _pen([[0, 0, 0]], [[9.0, 0, 0]], [0.0]).item() == pytest.approx(1.0)  # max_speed


# ------------------------------------------------------------------ the collision-aware exams
def test_self_collided_reads_the_episode_sum():
    env = SimpleNamespace(reward_manager=SimpleNamespace(_episode_sums={"self_collision": torch.tensor([0.0, -2.8, 0.0, -0.02])}))
    got = curriculums._self_collided(env, torch.tensor([0, 1, 3]), "self_collision")
    assert got.tolist() == [False, True, True]
    with pytest.raises(ValueError):
        curriculums._self_collided(env, torch.tensor([0]), "nope")


@pytest.fixture(scope="module")
def success_env():
    cfg = load_env_cfg(SUCCESS)
    cfg.scene.num_envs = 4
    agent = load_rl_cfg(SUCCESS)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    yield env.unwrapped
    env.close()


def _caps_window(env, flag: bool, collided: bool):
    """One finished episode on the 'blocks' column, with or without a self-contact and no termination."""
    term = env.command_manager.get_term("twist")
    names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
    env.scene.terrain.terrain_types[0] = names.index("blocks")
    for k, v in (("tcap_cnt", 100.0), ("tcap_err", 5.0), ("tcap_mag", 300.0)):
        term.metrics[k][0] = v
    env.termination_manager.terminated[0] = False
    env.reward_manager._episode_sums["self_collision"][0] = -1.0 if collided else 0.0
    env._xt_speed_tcap = {}
    env.common_step_counter = 1
    p = dict(env.curriculum_manager.get_term_cfg("terrain_speed_caps").params)
    if getattr(term, "is_sprint_env", None) is not None:
        term.is_sprint_env[:] = False  # a sprint-lane fall is left out of the exam
    p.update(fail_on_self_collision=flag, min_count=10**9, fall_at_location=False)  # accumulate only, no judgement
    curriculums.terrain_speed_caps_from_tracking(env, torch.tensor([0]), **p)
    return env._xt_speed_tcap["blocks"]["falls"], env._xt_speed_tcap["blocks"]["eps"]


def test_a_self_collision_counts_as_a_fall_in_the_terrain_window_only_when_asked(success_env):
    assert _caps_window(success_env, flag=True, collided=True) == (1.0, 1.0)
    assert _caps_window(success_env, flag=False, collided=True) == (0.0, 1.0)
    assert _caps_window(success_env, flag=True, collided=False) == (0.0, 1.0)


def _fleet_exam(env, abs_err, **kw):
    p = dict(env.curriculum_manager.get_term_cfg("speed_levels").params)
    p.update(kw)
    n = float(p["min_count"])
    env._xt_speed_win_err, env._xt_speed_win_mag, env._xt_speed_win_cnt = abs_err * n, 5.0 * n, n
    env._xt_speed_win_eps, env._xt_speed_win_falls = float(p["min_episodes"]), 0.0
    env.common_step_counter = int(env._xt_speed_last_change) + 10 * int(p.get("cooldown_steps", 480))
    curriculums.speed_from_tracking(env, torch.arange(0), **p)
    return env._xt_speed_cap_x


def test_the_fleet_cap_can_not_be_raised_past_the_ceiling_but_a_higher_resumed_cap_is_kept(success_env):
    env = success_env
    # a window passing every bar raises the cap by 0.1 unless the ceiling stops it
    for cap, ceiling, expect in ((5.95, 6.1, 6.05), (6.05, 6.1, 6.1), (6.1, 6.1, 6.1), (6.5, 6.1, 6.5)):
        env._xt_speed_cap_x = env._xt_speed_best_cap_x = env._xt_best_cap_written = cap
        env._xt_speed_accel = float("nan")
        got = _fleet_exam(env, 0.05, raise_ceiling=ceiling, min_accel_frac=None)
        assert got == pytest.approx(expect, abs=1e-6), (cap, ceiling)
    env._xt_speed_cap_x = env._xt_speed_best_cap_x = env._xt_best_cap_written = 6.1
    assert _fleet_exam(env, 0.05, raise_ceiling=None, min_accel_frac=None) == pytest.approx(6.2, abs=1e-6)  # off: it rises


# ------------------------------------------------------------------ resume of model_4400
from pathlib import Path  # noqa: E402

CKPT = Path(__file__).resolve().parents[1] / "runs" / "lowcaps_cands" / "model_4400.pt"


@pytest.mark.skipif(not CKPT.exists(), reason="model_4400.pt is not in runs/lowcaps_cands")
@pytest.mark.parametrize("task", [CLEAR, SUCCESS, ROBUST, ALL], ids=["clear", "success", "robust", "all"])
def test_model_4400_resumes_onto_each_stage(task, tmp_path, monkeypatch):
    monkeypatch.delenv("XTERRA_LR_OVERRIDE", raising=False)
    env_cfg = load_env_cfg(task)
    env_cfg.scene.num_envs = 4
    agent = load_rl_cfg(task)
    agent.num_steps_per_env = 4
    agent.logger = "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"), clip_actions=agent.clip_actions)
    r = load_runner_cls(task)(env, asdict(agent), str(tmp_path), "cpu")
    try:
        r.load(str(CKPT))  # strict: the network and the critic input are unchanged
        assert r.alg.std_schedule.stage >= 0 and r.alg._route_iter > 3200
        assert r.alg.schedule == "adaptive"  # the std schedule must not shadow the adaptive learning rate
        u = r.env.unwrapped
        assert u._xt_speed_cap_x == pytest.approx(6.1)  # the fleet cap carries over from model_4400
    finally:
        env.close()

"""Stage M.31: ClearStackWheelSpeedSprint (csw_sprint) against ClearStackWheelSpeed, its parent, plus the knee
threshold of ``rank_sweeps.py`` on measured-curve sweeps.

    pytest tests/test_m31_sprint.py -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

B = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlock"
     "Tile40PrivLat12AbsCaps")
S = "H12BlendXml-Dhav1w-Phase1"
SPEED, SPRINT = B + "ClearStackWheelSpeed" + S, B + "ClearStackWheelSpeedSprint" + S
EFFORT = {"swing_negative_work", "joint_torque_rate", "soft_landing", "ground_reaction_force_moving",
          "leg_torque_soft_limit"}


def _key(t):
    return (t.func, t.weight, repr(t.params))


def test_sprint_changes_only_its_terms():
    speed, cfg = load_env_cfg(SPEED), load_env_cfg(SPRINT)
    a, b = speed.rewards, cfg.rewards
    assert set(b) - set(a) == {"sprint_top_speed", "front_thigh_back_stop"} and not set(a) - set(b)
    assert {k for k in set(a) & set(b) if _key(a[k]) != _key(b[k])} == EFFORT
    for k in EFFORT:  # same weight and params, wrapped in the 4.5 -> 5.5 m/s halving
        t = b[k]
        assert t.func is xr.speed_relaxed and t.weight == a[k].weight < 0
        assert t.params["_inner"] == f"{a[k].func.__module__}.{a[k].func.__name__}"
        assert (t.params["_v0"], t.params["_v1"], t.params["_relax"]) == (4.5, 5.5, 0.5)
        assert {k2: v for k2, v in t.params.items() if not k2.startswith("_")} == a[k].params
    top = b["sprint_top_speed"]
    assert top.func is xr.sprint_speed and top.weight == 2.0
    assert {k: top.params[k] for k in ("cmd_min", "v_floor", "v_ceiling", "cap_at_command")} == {
        "cmd_min": 5.0, "v_floor": 5.0, "v_ceiling": 7.0, "cap_at_command": True}
    # guards and the judge's knee rule stay whole
    for k in ("calf_over_no_load", "calf_limit_overrun", "self_collision", "wheel_pair_clearance", "sprint_speed"):
        assert _key(a[k]) == _key(b[k]), k
    assert a["calf_over_no_load"].weight == -15.0
    for part in ("curriculum", "terminations", "events", "commands"):
        assert repr(getattr(speed, part)) == repr(getattr(cfg, part)), part
    for g in ("actor", "critic"):
        assert list(speed.observations[g].terms) == list(cfg.observations[g].terms)
    assert asdict(load_rl_cfg(SPRINT)) == asdict(load_rl_cfg(SPEED))
    load_env_cfg(SPRINT, play=True)


def _fake_env(cmd_x, v_x, q=None, q0=None):
    data = SimpleNamespace(root_link_lin_vel_b=torch.stack((v_x, torch.zeros_like(v_x), torch.zeros_like(v_x)), 1))
    if q is not None:
        data.joint_pos, data.default_joint_pos = q, q0
    cmd = torch.stack((cmd_x, torch.zeros_like(cmd_x), torch.zeros_like(cmd_x)), 1)
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)},
                           command_manager=SimpleNamespace(get_command=lambda name: cmd))


def test_sprint_top_speed_is_a10s_term():
    """min(vx, cmd) - 5, clamped to [0, 2], only on commands >= 5 m/s."""
    p = load_env_cfg(SPRINT).rewards["sprint_top_speed"].params
    p = {k: v for k, v in p.items() if k != "asset_cfg"}
    cmd = torch.tensor([6.0, 6.0, 4.9, 7.5, 6.0])
    v = torch.tensor([5.6, 6.5, 6.0, 7.5, 4.0])
    out = xr.sprint_speed(_fake_env(cmd, v), **p)
    assert torch.allclose(out, torch.tensor([0.6, 1.0, 0.0, 2.0, 0.0]), atol=1e-6)


def test_effort_halving_gate():
    env = _fake_env(torch.tensor([4.0, 4.5, 5.0, 5.5, 6.5]), torch.zeros(5))
    scale = 1.0 - 0.5 * xr.speed_gate(env, "twist", 4.5, 5.5)
    assert torch.allclose(scale, torch.tensor([1.0, 1.0, 0.75, 0.5, 0.5]))


def test_front_thigh_stop():
    q0 = torch.tensor([[0.65, 0.65]])
    q = torch.tensor([[0.65 + 0.4363 - 0.01, 0.65 + 0.4363 + 0.05]])
    sel = SimpleNamespace(name="robot", joint_ids=[0, 1])
    out = xr.joint_past_default(_fake_env(torch.zeros(1), torch.zeros(1), q, q0), offset=0.4363, asset_cfg=sel)
    assert torch.allclose(out, torch.tensor([0.05]), atol=1e-6)
    t = load_env_cfg(SPRINT).rewards["front_thigh_back_stop"]
    assert t.weight == -10.0 and t.params["asset_cfg"].joint_names == ("FL_thigh_joint", "FR_thigh_joint")
    # 3 deg past the stop costs what +0.25 m/s of top speed earns
    assert abs(-t.weight * 0.05 - 2.0 * 0.25) < 1e-9


def test_queue_resumes_csw_speed_8800():
    out = subprocess.run(["bash", "scripts/mjlab/queue_stages.sh", "csw_sprint"], capture_output=True, text=True,
                         check=True, env={"DRY_RUN": "1", "PATH": "/usr/bin:/bin"}).stdout
    assert "ClearStackWheelSpeedSprintH12BlendXml" in out
    assert "--load_run 2026-11-26_14-47-15_csw_speed --checkpoint model_8800.pt" in out
    assert "--run_name csw_sprint" in out


def test_live_env_builds_and_steps():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(SPRINT)
    cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
        for name in EFFORT | {"sprint_top_speed", "front_thigh_back_stop"}:
            t = env.reward_manager.get_term_cfg(name)
            out = t.func(env, **t.params)
            assert out.shape == (env.num_envs,) and torch.isfinite(out).all(), name
    finally:
        env.close()


@pytest.mark.parametrize("model,counted", [("measured", 1), ("auto", 0), (None, 0)])
def test_rank_sweeps_knee_threshold_follows_actuator_model(tmp_path, model, counted):
    d = tmp_path / "s" / "E" / "bars_s0"
    d.mkdir(parents=True)
    m = {"fell": False, "end_reason": "distance", "self_collision": False, "leg_speed_peak_frac": 1.05,
         "wheel_speed_peak": 40.0}
    meta = {"args": {"actuator_model": model}} if model else {}
    (d / "metrics.json").write_text(json.dumps({"meta": meta, "metrics": m}))
    sys.path.insert(0, "scripts")
    try:
        import rank_sweeps
    finally:
        sys.path.pop(0)
    assert rank_sweeps.score(rank_sweeps.load(str(tmp_path / "s")))["knee_over"] == counted


def test_rank_sweeps_warns_on_mixed_models(tmp_path):
    for name, model in (("a", "measured"), ("b", "auto")):
        d = tmp_path / name / "A" / "dash_flat_s0"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"meta": {"args": {"actuator_model": model}}, "metrics": {
            "fell": False, "end_reason": "distance", "self_collision": False, "leg_speed_peak_frac": 0.5,
            "wheel_speed_peak": 40.0, "dash_time_s": 19.0}}))
    out = subprocess.run([sys.executable, "scripts/rank_sweeps.py", str(tmp_path / "a"), str(tmp_path / "b")],
                         capture_output=True, text=True, check=True).stdout
    assert "mix actuator models" in out

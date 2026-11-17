"""SprintTrotStrideLegClearRobust: task diff, condition headroom on the flat
column and the flat-sprint push exemption (CPU).

    pytest tests/test_leg_clear_robust.py -q
"""

from __future__ import annotations

import copy
from types import MethodType, SimpleNamespace

import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommand, XTerraVelocityCommandCfg

FLOOR = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFloorH12BlendXml-Dhav1w-Phase1"
SPEED = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearSpeedH12BlendXml-Dhav1w-Phase1"
ROBUST = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearRobustH12BlendXml-Dhav1w-Phase1"
HEADROOM = ("headroom_payload_mps", "headroom_row_mps", "headroom_terrains", "sprint_turn_min_frac")


def test_robust_task_changes_only_what_it_says():
    env, ref, spd = load_env_cfg(ROBUST), load_env_cfg(FLOOR), load_env_cfg(SPEED)
    for k in ("observations", "actions", "terminations"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert [s.name for s in env.scene.sensors] == [s.name for s in ref.scene.sensors]
    assert _norm(load_rl_cfg(ROBUST)) == _norm(load_rl_cfg(FLOOR))
    assert load_runner_cls(ROBUST) is load_runner_cls(FLOOR)
    assert env.decimation == ref.decimation and env.sim.mujoco.timestep == ref.sim.mujoco.timestep

    # commands: only the headroom fields
    tw, tr = env.commands["twist"], ref.commands["twist"]
    assert (tw.headroom_payload_mps, tw.headroom_row_mps, tw.headroom_terrains) == (0.3, 0.1, ("flat",))
    assert (tr.headroom_payload_mps, tr.headroom_row_mps) == (0.0, 0.0)
    assert (tw.sprint_turn_min_frac, tr.sprint_turn_min_frac) == (0.4, 0.0)
    tw2 = copy.deepcopy(tw)
    for f in HEADROOM:
        setattr(tw2, f, getattr(tr, f))
    assert _norm(tw2) == _norm(tr)
    for name in set(env.commands) - {"twist"}:
        assert _norm(env.commands[name]) == _norm(ref.commands[name]), name

    # rewards: Floor's, with LegClearSpeed's torque relax and the yaw-at-speed term
    assert set(env.rewards) - set(ref.rewards) == {"track_yaw_at_speed"}
    assert set(ref.rewards) <= set(env.rewards)
    y = env.rewards["track_yaw_at_speed"]
    assert y.weight == 1.0 and (y.params["max_lat_acc"], y.params["std"], y.params["v0"], y.params["v1"]) == (3.0, 0.3, 3.0, 4.0)
    for name in set(ref.rewards) - {"leg_torque_soft_limit"}:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
    assert _norm(env.rewards["leg_torque_soft_limit"]) == _norm(spd.rewards["leg_torque_soft_limit"])

    # curriculum: LegClearSpeed's terrain-cap bars, and no speed-cap floor
    assert env.curriculum["speed_levels"].params["max_drop_below_best"] is None
    assert ref.curriculum["speed_levels"].params["max_drop_below_best"] == 0.4
    ec, sc = copy.deepcopy(env.curriculum), copy.deepcopy(spd.curriculum)
    ec["speed_levels"].params = {k: v for k, v in ec["speed_levels"].params.items() if k != "max_drop_below_best"}
    sc["speed_levels"].params = {k: v for k, v in sc["speed_levels"].params.items() if k != "max_drop_below_best"}
    assert _norm(ec) == _norm(sc)

    # events: LegClearSpeed's, plus the flat-sprint push exemption
    E, Es = env.events, spd.events
    p = dict(E["push_force"].params)
    assert p.pop("exempt_sprint_terrains") == ("flat",)
    assert p == Es["push_force"].params
    for name in set(E) - {"push_force"}:
        assert _norm(E[name]) == _norm(Es[name]), name


def test_robust_play_has_no_headroom():
    play = load_env_cfg(ROBUST, play=True)
    assert play.commands["twist"].headroom_payload_mps == 0.0
    assert play.commands["twist"].headroom_row_mps == 0.0


def _fake_env(kg, rows, cols, exam, sprint_flags=None):
    n = len(kg)
    gen = SimpleNamespace(curriculum=True, sub_terrains={"flat": None, "random_rough": None})
    terrain = SimpleNamespace(terrain_types=torch.tensor(cols), terrain_levels=torch.tensor(rows),
                              max_terrain_level=11)  # rows / 10 = difficulty
    payload = SimpleNamespace(payload_kg=torch.tensor(kg, dtype=torch.float))
    em = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=payload))
    env = SimpleNamespace(
        num_envs=n, device="cpu", scene=SimpleNamespace(terrain=terrain),
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))),
        event_manager=em, _xt_speed_exam_env=torch.tensor(exam),
    )
    if sprint_flags is not None:
        tw = SimpleNamespace(is_sprint_env=torch.tensor(sprint_flags))
        env.command_manager = SimpleNamespace(get_term=lambda name: tw)
    return env


def _fake_twist(env, cmd, sprint, cap=6.0, payload_mps=0.3, row_mps=0.1):
    cfg = XTerraVelocityCommandCfg.__new__(XTerraVelocityCommandCfg)
    cfg.headroom_payload_mps, cfg.headroom_row_mps = payload_mps, row_mps
    cfg.headroom_payload_ref_kg, cfg.headroom_terrains, cfg.headroom_payload_event = 15.0, ("flat",), "payload"
    n = env.num_envs
    t = SimpleNamespace(
        cfg=cfg, _env=env, num_envs=n, device="cpu",
        vel_command_b=torch.tensor(cmd, dtype=torch.float), vel_command_w=torch.tensor(cmd, dtype=torch.float),
        is_sprint_env=torch.tensor(sprint), is_probe_env=torch.zeros(n, dtype=torch.bool),
    )
    t._axis_caps = lambda: (torch.full((n,), cap), torch.ones(n), torch.ones(n))
    for m in ("_headroom_on", "_headroom", "_apply_headroom"):
        setattr(t, m, MethodType(getattr(XTerraVelocityCommand, m), t))
    return t


def test_headroom_lowers_only_flat_loaded_or_hard_row_commands():
    #        0: flat 15 kg last row  1: flat nominal  2: flat exam  3: rough 15 kg
    #        4: flat sprint 15 kg    5: flat 7.5 kg mid row, under its ceiling  6: flat 15 kg reverse
    kg = [15.0, 0.0, 15.0, 15.0, 15.0, 7.5, 15.0]
    rows = [10, 0, 10, 10, 10, 5, 10]
    cols = [0, 0, 0, 1, 0, 0, 0]
    exam = [False, False, True, False, False, False, False]
    sprint = [False, False, False, False, True, False, False]
    cmd = [[6.0, 0.3, 0.2], [6.0, 0, 0], [6.0, 0, 0], [6.0, 0, 0], [6.5, 0, 0], [5.0, 0, 0], [-1.0, 0, 0]]
    t = _fake_twist(_fake_env(kg, rows, cols, exam), cmd, sprint)
    ceil, on, _, _ = t._headroom(torch.arange(7))
    assert torch.allclose(ceil[[0, 5]], torch.tensor([5.6, 5.8]))
    assert on.tolist() == [True, True, False, False, False, True, True]
    t._apply_headroom(torch.arange(7), world_too=False)
    out = t.vel_command_b
    assert torch.allclose(out[0], torch.tensor([5.6, 0.3 * 5.6 / 6.0, 0.2]))  # xy scaled, yaw kept
    assert torch.allclose(out[1:], torch.tensor(cmd[1:]))
    assert torch.allclose(t.vel_command_w, torch.tensor(cmd))  # per-step clip leaves the world frame
    t = _fake_twist(_fake_env(kg, rows, cols, exam), cmd, sprint)  # a resample scales both frames
    t._apply_headroom(torch.arange(7), world_too=True)
    assert torch.allclose(t.vel_command_w, out) and torch.allclose(t.vel_command_b, out)
    # off by default
    t0 = _fake_twist(_fake_env(kg, rows, cols, exam), cmd, sprint, payload_mps=0.0, row_mps=0.0)
    t0._apply_headroom(torch.arange(7), world_too=True)
    assert torch.equal(t0.vel_command_b, torch.tensor(cmd))


def test_sprint_push_exemption_mask():
    env = _fake_env([0.0] * 4, [10] * 4, [0, 1, 0, 0], [False] * 4, sprint_flags=[True, True, False, True])
    m = xdr.sprint_env_mask(env, torch.arange(4), "twist", ("flat",))
    assert m.tolist() == [True, False, False, True]
    env.command_manager = SimpleNamespace(get_term=lambda name: SimpleNamespace())
    assert not xdr.sprint_env_mask(env, torch.arange(4), "twist", ("flat",)).any()


def test_yaw_at_speed_pays_the_safe_turn():
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    def env_for(cmd, vx, wz):
        data = SimpleNamespace(root_link_lin_vel_b=torch.tensor([[vx, 0.0, 0.0]]),
                               root_link_ang_vel_b=torch.tensor([[0.0, 0.0, wz]]))
        cm = SimpleNamespace(get_command=lambda name: torch.tensor([cmd]))
        return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, command_manager=cm)

    kw = dict(command_name="twist", max_lat_acc=3.0, std=0.3, v0=3.0, v1=4.0)
    # 1.1 rad/s asked at 5 m/s: the safe target is 3 / 5 = 0.6 rad/s
    assert torch.allclose(xr.track_yaw_at_speed(env_for([5.0, 0, 1.1], 5.0, 0.6), **kw), torch.tensor([1.0]))
    assert torch.allclose(xr.track_yaw_at_speed(env_for([5.0, 0, -1.1], 5.0, -0.6), **kw), torch.tensor([1.0]))
    over = xr.track_yaw_at_speed(env_for([5.0, 0, 1.1], 5.0, 1.1), **kw)  # turning harder pays less
    assert over.item() < 0.1
    # a small command is tracked as asked
    assert torch.allclose(xr.track_yaw_at_speed(env_for([5.0, 0, 0.4], 5.0, 0.4), **kw), torch.tensor([1.0]))
    # gated: slow commands and straight runs pay nothing
    assert xr.track_yaw_at_speed(env_for([2.0, 0, 0.6], 2.0, 0.6), **kw).item() == 0.0
    assert xr.track_yaw_at_speed(env_for([5.0, 0, 0.0], 5.0, 0.0), **kw).item() == 0.0
    # 3.5 m/s command: half gated
    assert torch.allclose(xr.track_yaw_at_speed(env_for([3.5, 0, 0.5], 3.5, 0.5), **kw), torch.tensor([0.5]))

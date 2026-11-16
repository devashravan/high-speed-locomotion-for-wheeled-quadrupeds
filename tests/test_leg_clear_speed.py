"""SprintTrotStrideLegClearSpeed: task diff, rolling-gated stance sweep,
flat-sprint torque relax and the speed-exam exemption (CPU).

    pytest tests/test_leg_clear_speed.py -q
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

FLOOR = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFloorH12BlendXml-Dhav1w-Phase1"
SPEED = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearSpeedH12BlendXml-Dhav1w-Phase1"


def test_speed_task_changes_only_what_it_says():
    env, ref = load_env_cfg(SPEED), load_env_cfg(FLOOR)
    # deploy contract and network inputs untouched
    for k in ("observations", "actions", "terminations", "commands"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert [s.name for s in env.scene.sensors] == [s.name for s in ref.scene.sensors]
    assert _norm(load_rl_cfg(SPEED)) == _norm(load_rl_cfg(FLOOR))
    assert load_runner_cls(SPEED) is load_runner_cls(FLOOR)
    assert env.decimation == ref.decimation and env.sim.mujoco.timestep == ref.sim.mujoco.timestep

    # rewards
    assert set(ref.rewards) - set(env.rewards) == {"stride_stroke_length"}
    assert set(env.rewards) <= set(ref.rewards)
    f = env.rewards["stride_frequency"].params
    assert (f["ref_period"], f["min_period"], f["min_stroke"]) == (0.28, 0.15, 0.15)
    r = env.rewards["stance_retraction"].params
    assert r["max_rate"] == 3.5 and r["slip_scale"] == 1.0
    assert tuple(r["body_cfg"].body_names) == ("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")
    t = env.rewards["leg_torque_soft_limit"].params
    assert t["soft_limit"] == 0.9 and t["relax_soft_limit"] == 0.97 and t["relax_terrains"] == ("flat",)
    changed = {"stride_frequency", "stance_retraction", "leg_torque_soft_limit"}
    for name in set(env.rewards) - changed:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
    for name in changed:
        assert env.rewards[name].weight == ref.rewards[name].weight, name

    # curriculum: only the per-terrain error bars
    c, cr = env.curriculum["terrain_speed_caps"].params, ref.curriculum["terrain_speed_caps"].params
    assert (c["promote_err"], c["demote_err"]) == (0.12, 0.20)
    assert {k: v for k, v in c.items() if k not in ("promote_err", "demote_err")} == \
        {k: v for k, v in cr.items() if k not in ("promote_err", "demote_err")}
    ec, rc = copy.copy(env.curriculum), copy.copy(ref.curriculum)
    ec.pop("terrain_speed_caps"); rc.pop("terrain_speed_caps")
    assert _norm(ec) == _norm(rc)

    # events: payload range and the exam exemption only
    E, Er = env.events, ref.events
    assert E["payload"].params["mass_range"] == (10.0, 15.0)
    assert E["payload"].params["exempt_speed_exam"] is True
    for name in ("push_force", "foot_friction", "friction_change"):
        assert E[name].params["exempt_speed_exam"] is True
        assert {k: v for k, v in E[name].params.items() if k != "exempt_speed_exam"} == Er[name].params, name
    p, pr = dict(E["payload"].params), dict(Er["payload"].params)
    p.pop("mass_range"); pr.pop("mass_range")
    assert p == pr
    for name in set(E) - {"payload", "push_force", "foot_friction", "friction_change"}:
        assert _norm(E[name]) == _norm(Er[name]), name


def _retract_env(v_axle_x, w_wheel_y, v_base=6.0, cmd=6.0):
    """One env, four grounded wheels with the same axle speed and spin."""
    B, W = 1, 4
    v_w = torch.zeros(B, W, 3); v_w[..., 0] = v_axle_x
    w = torch.zeros(B, W, 3); w[..., 1] = w_wheel_y
    data = SimpleNamespace(
        site_lin_vel_w=v_w, body_link_ang_vel_w=w,
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        root_link_lin_vel_b=torch.tensor([[v_base, 0.0, 0.0]]),
    )
    sensor = SimpleNamespace(data=SimpleNamespace(force_history=torch.full((B, W, 4, 3), 50.0)))
    cm = SimpleNamespace(get_command=lambda name: torch.tensor([[cmd, 0.0, 0.0]]))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data), "contact": sensor}, command_manager=cm)
    sites = SimpleNamespace(name="robot", site_ids=slice(None))
    bodies = SimpleNamespace(name="robot", body_ids=slice(None))
    return env, sites, bodies


def test_stance_retraction_pays_a_rolling_sweep_not_a_dragged_wheel():
    r = 0.086
    # body 6 m/s, axle swept back to 3 m/s; rolling wheel: w = v / r -> patch at rest
    env, sites, bodies = _retract_env(3.0, 3.0 / r)
    kw = dict(sensor_name="contact", site_cfg=sites, command_name="twist", max_rate=3.5)
    plain = xr.stance_retraction(env, **kw)
    rolling = xr.stance_retraction(env, **kw, body_cfg=bodies, slip_scale=1.0)
    assert torch.allclose(plain, torch.tensor([3.0])) and torch.allclose(rolling, plain)
    # same sweep with the wheel locked: the patch slides at 3 m/s
    env, sites, bodies = _retract_env(3.0, 0.0)
    locked = xr.stance_retraction(env, **kw, body_cfg=bodies, slip_scale=1.0)
    assert locked.item() < 1e-3 * 3.0
    # the cap: a 3.2 m/s sweep pays 3.2 under 3.5 (3.0 under the old cap)
    env, sites, bodies = _retract_env(2.8, 2.8 / r)
    assert torch.allclose(xr.stance_retraction(env, **kw), torch.tensor([3.2]))
    with pytest.raises(ValueError):
        xr.stance_retraction(env, **kw, slip_scale=1.0)


def test_torque_soft_limit_relaxes_only_on_flat_at_sprint_commands(monkeypatch):
    use = torch.full((4, 2), 0.95)
    monkeypatch.setattr(xr, "dc_torque_use", lambda env, asset, ids: use)
    cmds = torch.tensor([[5.5, 0, 0], [5.5, 0, 0], [4.0, 0, 0], [5.25, 0, 0]])
    gen = SimpleNamespace(curriculum=True, sub_terrains={"flat": None, "random_rough": None})
    terrain = SimpleNamespace(terrain_types=torch.tensor([0, 1, 0, 0]))
    env = SimpleNamespace(
        num_envs=4, device="cpu",
        scene=SimpleNamespace(terrain=terrain, __getitem__=None),
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))),
        command_manager=SimpleNamespace(get_command=lambda name: cmds),
    )
    env.scene = type("S", (), {"terrain": terrain, "__getitem__": lambda self, k: SimpleNamespace()})()
    asset_cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
    base = xr.leg_torque_soft_limit(env, soft_limit=0.9, asset_cfg=asset_cfg)
    assert torch.allclose(base, torch.full((4,), 0.25))  # ((0.95 - 0.9) / 0.1)^2
    out = xr.leg_torque_soft_limit(env, soft_limit=0.9, asset_cfg=asset_cfg, command_name="twist",
                                   relax_soft_limit=0.97, relax_v0=5.0, relax_v1=5.5, relax_terrains=("flat",))
    # flat at 5.5: limit 0.97 -> free; rough: unchanged; flat at 4.0: unchanged;
    # flat at 5.25: limit 0.935 -> ((0.95 - 0.935) / 0.065)^2
    expect = torch.tensor([0.0, 0.25, 0.25, ((0.95 - 0.935) / 0.065) ** 2])
    assert torch.allclose(out, expect, atol=1e-6), out
    with pytest.raises(ValueError):
        xr.leg_torque_soft_limit(env, asset_cfg=asset_cfg, command_name="twist",
                                 relax_soft_limit=0.97, relax_terrains=("stairs",))


def test_exam_envs_get_row_zero_friction(monkeypatch):
    n, g = 4, 2
    field = torch.zeros(n, g, 3)
    exam = torch.tensor([True, False, True, False])
    env = SimpleNamespace(
        num_envs=n, device="cpu", _xt_speed_exam_env=exam,
        scene={"robot": SimpleNamespace(indexing=None)},
        sim=SimpleNamespace(model=SimpleNamespace(geom_friction=field)),
    )
    monkeypatch.setattr(xdr, "terrain_difficulty", lambda env, ids: torch.ones(len(ids)))  # all on the last row
    monkeypatch.setattr(xdr, "_get_entity_indices", lambda *a: torch.arange(g))
    fn = getattr(xdr.wheel_friction_by_level, "__wrapped__", xdr.wheel_friction_by_level)
    torch.manual_seed(0)
    for _ in range(50):
        fn(env, None, easy_range=(0.6, 1.0), hard_range=(0.25, 0.3), hard_split_frac=0.0,
           asset_cfg=SimpleNamespace(name="robot"), exempt_speed_exam=True)
        f = field[..., 0]
        assert ((f[exam] >= 0.6) & (f[exam] <= 1.0)).all()
        assert ((f[~exam] >= 0.25) & (f[~exam] <= 0.3)).all()
    assert xdr.speed_exam_env_mask(SimpleNamespace(num_envs=n, device="cpu"), torch.arange(n)).sum() == 0

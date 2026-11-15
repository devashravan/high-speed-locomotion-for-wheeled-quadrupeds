"""Stride, height and torque-limit reward terms (mdp/rewards.py) and the
SprintTrotStride task (sprint_trot_stride_h12_env_cfg.py)."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

H12 = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecNoSlopeH12BlendXml-Dhav1w-Phase1"
STRIDE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideH12BlendXml-Dhav1w-Phase1"
DT = 0.02


class FakeEnv:
    """Minimal env: one robot (4 axle sites), a 4-wheel contact sensor, a
    height sensor and a twist command; ``step(contact, axle_x)`` advances it."""

    def __init__(self, B=2, vx=5.0):
        self.num_envs, self.device, self.step_dt = B, "cpu", DT
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(B, dtype=torch.long)
        data = SimpleNamespace(
            site_pos_w=torch.zeros(B, 4, 3), root_link_pos_w=torch.zeros(B, 3),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(B, 1),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(B, 1),
        )
        self.robot = SimpleNamespace(data=data)
        self.sensor = SimpleNamespace(data=SimpleNamespace(force_history=torch.zeros(B, 4, 3, 3)))
        self.height = SimpleNamespace(data=SimpleNamespace(heights=torch.zeros(B, 8)))
        self.scene = {"robot": self.robot, "wheels_ground_contact": self.sensor, "base_clearance": self.height}
        self.cmd = torch.tensor([[vx, 0.0, 0.0]]).repeat(B, 1)
        self.command_manager = SimpleNamespace(get_command=lambda name: self.cmd)

    def step(self, contact, axle_x):
        self.common_step_counter += 1
        self.episode_length_buf += 1
        f = torch.zeros_like(self.sensor.data.force_history)
        f[..., 2] = torch.as_tensor(contact, dtype=torch.float)[..., None] * 100.0
        self.sensor.data.force_history = f
        self.robot.data.site_pos_w[..., 0] = torch.as_tensor(axle_x, dtype=torch.float)


SITES = SimpleNamespace(name="robot", site_ids=[0, 1, 2, 3])
KW = {"sensor_name": "wheels_ground_contact", "site_cfg": SITES, "command_name": "twist"}


def _run_leg_cycle(env, stance_steps, swing_steps, sweep, cycles=3):
    """Leg 0 cycles stance (axle moving back by ``sweep`` over the stance) and
    swing (axle returning); the other legs stay on the ground at x=0. Returns
    the per-step stroke and frequency rewards."""
    stroke_r, freq_r = [], []
    for _ in range(cycles):
        for k in range(stance_steps):
            x = 0.15 - sweep * k / max(stance_steps - 1, 1)
            env.step([[1, 1, 1, 1]] * env.num_envs, [[x, 0, 0, 0]] * env.num_envs)
            stroke_r.append(xr.stride_stroke_length(env, **KW, min_stroke=0.1, max_stroke=0.3))
            freq_r.append(xr.stride_frequency(env, **KW, ref_period=0.4, min_period=0.25, min_stroke=0.1))
        for k in range(swing_steps):
            env.step([[0, 1, 1, 1]] * env.num_envs, [[0.15, 0, 0, 0]] * env.num_envs)
            stroke_r.append(xr.stride_stroke_length(env, **KW, min_stroke=0.1, max_stroke=0.3))
            freq_r.append(xr.stride_frequency(env, **KW, ref_period=0.4, min_period=0.25, min_stroke=0.1))
    return torch.stack(stroke_r), torch.stack(freq_r)


def test_stroke_pays_the_excess_sweep_once_per_stride():
    env = FakeEnv()
    s, _ = _run_leg_cycle(env, stance_steps=8, swing_steps=6, sweep=0.22)
    paid = s.sum(dim=0) * DT  # reward manager multiplies by dt
    # the first stance has no recorded touchdown (episode starts in contact): 2 paid strides
    assert torch.allclose(paid, torch.full((2,), 2 * (0.22 - 0.1)), atol=1e-5)
    assert int((s[:, 0] > 0).sum()) == 2


@pytest.mark.parametrize("sweep,expect", [(0.08, 0.0), (0.45, 0.2)])
def test_stroke_below_min_pays_nothing_and_is_capped(sweep, expect):
    env = FakeEnv()
    s, _ = _run_leg_cycle(env, stance_steps=8, swing_steps=6, sweep=sweep)
    assert torch.allclose(s.sum(dim=0) * DT, torch.full((2,), 2 * expect), atol=1e-5)


def test_frequency_pays_short_periods_with_a_real_stroke_only():
    # period = (8 + 4) steps = 0.24 s <= min_period: full pay per stride
    env = FakeEnv()
    _, f = _run_leg_cycle(env, stance_steps=8, swing_steps=4, sweep=0.2, cycles=4)
    assert torch.allclose(f.sum(dim=0) * DT, torch.full((2,), 2.0), atol=1e-5)  # 2 complete strides
    # same timing, stroke below min: nothing
    env = FakeEnv()
    _, f = _run_leg_cycle(env, stance_steps=8, swing_steps=4, sweep=0.05, cycles=4)
    assert float(f.abs().sum()) == 0.0
    # period 0.32 s: (0.4 - 0.32) / 0.15 per stride
    env = FakeEnv()
    _, f = _run_leg_cycle(env, stance_steps=10, swing_steps=6, sweep=0.2, cycles=4)
    assert torch.allclose(f.sum(dim=0) * DT, torch.full((2,), 2 * (0.4 - 0.32) / 0.15), atol=1e-4)


def test_a_one_step_bounce_does_not_split_the_stance():
    env = FakeEnv(B=1)
    pays = []
    seq = [(0, 0.15)] * 3 + [(1, 0.15), (1, 0.10), (0, 0.08), (1, 0.05), (1, 0.0), (1, -0.05)] + [(0, 0.15)] * 3
    seq = seq * 2
    for c, xx in seq:
        env.step([[c, 1, 1, 1]], [[xx, 0, 0, 0]])
        pays.append(xr.stride_stroke_length(env, **KW, min_stroke=0.1, max_stroke=0.3))
    # each cycle starts in swing, so both stances count, each as ONE 0.20 m stroke (not two halves)
    assert abs(float(torch.stack(pays).sum()) * DT - 2 * (0.20 - 0.1)) < 1e-5
    assert int((torch.stack(pays) > 0).sum()) == 2


def test_stride_terms_are_zero_below_the_speed_gate_and_restart_with_the_episode():
    env = FakeEnv(vx=2.0)
    s, f = _run_leg_cycle(env, stance_steps=8, swing_steps=4, sweep=0.25)
    assert float(s.abs().sum() + f.abs().sum()) == 0.0
    env = FakeEnv()
    _run_leg_cycle(env, stance_steps=8, swing_steps=4, sweep=0.25, cycles=1)
    env.episode_length_buf[:] = 0  # reset mid-swing: the open stance must not pay
    env.step([[1, 1, 1, 1]] * 2, [[0.15, 0, 0, 0]] * 2)
    env.step([[0, 1, 1, 1]] * 2, [[0.0, 0, 0, 0]] * 2)
    assert float(xr.stride_stroke_length(env, **KW, min_stroke=0.1, max_stroke=0.3).abs().sum()) == 0.0


def test_stroke_is_measured_in_the_base_frame():
    env = FakeEnv(B=1)
    yaw = math.pi / 2  # base turned 90 deg: base x is world y
    env.robot.data.root_link_quat_w[:] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    pays = []
    for x_b, c in [(0.15, 0), (0.15, 0), (0.15, 1), (-0.05, 1), (0.1, 0), (0.15, 0)]:
        env.common_step_counter += 1
        env.episode_length_buf += 1
        f = torch.zeros(1, 4, 3, 3)
        f[0, :, :, 2] = torch.tensor([c, 1, 1, 1], dtype=torch.float)[:, None] * 100
        env.sensor.data.force_history = f
        env.robot.data.site_pos_w[0, 0] = torch.tensor([0.0, x_b, 0.0])  # world y = base x
        pays.append(xr.stride_stroke_length(env, **KW, min_stroke=0.1, max_stroke=0.3))
    assert abs(float(torch.stack(pays).sum()) * DT - 0.1) < 1e-5


def test_height_reward_peaks_at_the_target_and_only_when_moving():
    env = FakeEnv(B=3)
    env.height.data.heights[:] = torch.tensor([[0.48], [0.44], [0.48]])
    env.cmd[2] = 0.0
    r = xr.base_height_moving(env, "base_clearance", "twist", target=0.48, std=0.03)
    assert torch.allclose(r, torch.tensor([1.0, math.exp(-(0.04 / 0.03) ** 2), 0.0]), atol=1e-6)


class FakeActuator:
    def __init__(self, ids, effort, sat, vnl):
        self.target_ids = ids
        self.cfg = SimpleNamespace(effort_limit=effort, saturation_effort=sat, velocity_limit=vnl)


def _torque_env(tau, dq):
    env = FakeEnv(B=len(tau))
    env.robot.data.qfrc_actuator = torch.tensor(tau, dtype=torch.float)
    env.robot.data.joint_vel = torch.tensor(dq, dtype=torch.float)
    env.robot.actuators = [FakeActuator([0], 40.0, 40.0, 19.03), FakeActuator([1], 80.0, 80.0, 9.52)]
    return env


def test_dc_torque_use_follows_the_motor_curve():
    # thigh: 30 N m at 0 rad/s -> 0.75; along the motion at 9.515 rad/s only 20 N m left -> 1.0 (clamped)
    # against the motion more is available (capped at 40): 30 / 40
    env = _torque_env([[30.0, 40.0], [30.0, -40.0], [-30.0, 40.0]], [[0.0, 0.0], [9.515, 0.0], [9.515, 0.0]])
    u = xr.dc_torque_use(env, env.robot, [0, 1])
    assert torch.allclose(u[:, 0], torch.tensor([0.75, 1.0, 0.75]), atol=1e-4)
    assert torch.allclose(u[:, 1], torch.tensor([0.5, 0.5, 0.5]), atol=1e-4)


def test_soft_limit_is_zero_up_to_90_percent():
    env = _torque_env([[36.0, 72.0], [38.0, 80.0]], [[0.0, 0.0], [0.0, 0.0]])
    asset = SimpleNamespace(name="robot", joint_ids=[0, 1])
    r = xr.leg_torque_soft_limit(env, soft_limit=0.9, asset_cfg=asset)
    assert torch.allclose(r, torch.tensor([0.0, ((0.95 - 0.9) / 0.1) ** 2 / 2 + 0.5]), atol=1e-4)


# ------------------------------------------------------------------ task config
def test_stride_task_changes_only_what_it_says():
    env, ref = load_env_cfg(STRIDE), load_env_cfg(H12)
    gen = env.scene.terrain.terrain_generator
    shares = {n: round(s.proportion, 6) for n, s in gen.sub_terrains.items()}
    assert shares == {"flat": 0.3, "random_rough": 0.15, "obstacles": 0.15, "blocks": 0.15, "drop": 0.1, "uneven": 0.15}
    assert type(gen.sub_terrains["uneven"]).__name__ == "HfPerlinNoiseTerrainCfg"
    assert gen.sub_terrains["uneven"].resolution >= 0.2
    new = {"stride_stroke_length", "stride_frequency", "base_height_moving", "leg_torque_soft_limit"}
    removed = {"track_lin_vel_y_lin", "track_lin_vel_y_barrier", "track_ang_vel_z_lin", "track_lin_vel_x_lin",
               "riser_lift", "terrain_rise", "joint_torques"}
    assert set(env.rewards) - set(ref.rewards) == new and set(ref.rewards) - set(env.rewards) == removed
    assert env.rewards["track_lin_vel_y"].weight == 2.0 and ref.rewards["track_lin_vel_y"].weight == 1.0
    tw = env.curriculum["tracking_weights"].params["terms"]
    assert tw == tuple(t for t in ref.curriculum["tracking_weights"].params["terms"] if t not in removed)
    assert env.rewards["heading_hold"].func is xr.heading_hold
    assert env.rewards["heading_hold"].params == {"command_name": "twist"}
    assert env.rewards["heading_hold"].weight == ref.rewards["heading_hold"].weight
    assert env.curriculum["terrain_speed_caps"].params["caps"]["uneven"] == (4.5, 5.5)
    assert env.commands["twist"].terrain_speed_caps["uneven"] == 4.5
    assert set(env.rewards["track_ang_vel_z_barrier"].params["_gains"]) == set(gen.sub_terrains) - {"flat"}
    for n in ("blocks", "drop", "obstacles"):  # step heights 10 -> 15 cm
        t = gen.sub_terrains[n]
        lo_hi = getattr(t, "height_range", None) or getattr(t, "obstacle_height_range", None) or (t.min_drop, t.drop_height)
        assert tuple(lo_hi) == (0.10, 0.15), n
    assert gen.sub_terrains["obstacles"].obstacle_height_mode == "fixed"
    E, ER = env.events, ref.events
    assert E["payload"].params["mass_range"] == (10.0, 25.0)
    assert E["push_force"].params["level_scale"] is True
    assert E["push_force"].params["force_magnitude"] == (200.0, 300.0) and E["push_force"].params["duration_s"] == (0.1, 0.2)
    for n in ("foot_friction", "friction_change"):
        assert E[n].func is xdr.wheel_friction_by_level and E[n].mode == ER[n].mode
        assert E[n].params["easy_range"] == (0.6, 1.0) and E[n].params["hard_range"] == (0.25, 1.5)
    # nothing else: actor obs, actions, other events, terminations
    for k in ("observations", "actions", "terminations"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    e = {k: v for k, v in E.items() if k not in ("payload", "push_force", "foot_friction", "friction_change")}
    r = {k: v for k, v in ER.items() if k not in ("payload", "push_force", "foot_friction", "friction_change")}
    assert _norm(e) == _norm(r)
    e = copy.copy(env.rewards); r = copy.copy(ref.rewards)
    for k in new | removed | {"heading_hold", "track_ang_vel_z_barrier", "track_lin_vel_y"}:
        e.pop(k, None); r.pop(k, None)
    assert _norm(e) == _norm(r)
    assert _norm(load_rl_cfg(STRIDE)) == _norm(load_rl_cfg(H12))
    runner = load_runner_cls(STRIDE)
    assert runner.widen_from == 6 and runner.require_terrain_names is True
    assert load_runner_cls(H12).require_terrain_names is False


def _level_env(levels, rows=20, n_geoms=6):
    n = len(levels)
    terrain = SimpleNamespace(terrain_levels=torch.tensor(levels), max_terrain_level=rows)
    asset = SimpleNamespace(indexing=SimpleNamespace(geom_ids=torch.arange(n_geoms)))
    model = SimpleNamespace(geom_friction=torch.ones(n, n_geoms, 3))
    scene = {"robot": asset}
    env = SimpleNamespace(num_envs=n, device="cpu", sim=SimpleNamespace(model=model))
    env.scene = type("S", (), {"terrain": terrain, "__getitem__": lambda self, k: scene[k]})()
    return env


def test_terrain_difficulty_maps_rows_to_unit_range():
    env = _level_env([0, 19, 10])
    d = xdr.terrain_difficulty(env, torch.arange(3))
    assert torch.allclose(d, torch.tensor([0.0, 1.0, 10 / 19]))


def test_friction_range_moves_from_easy_to_hard_with_the_row():
    torch.manual_seed(0)
    n = 4000
    env = _level_env([0] * n + [19] * n)
    wheels = SimpleNamespace(name="robot", geom_ids=torch.tensor([1, 3, 4, 5]))
    xdr.wheel_friction_by_level(env, None, (0.6, 1.0), (0.25, 1.5), 0.0, 0.25, wheels)
    f = env.sim.model.geom_friction[:, :, 0]
    easy, hard = f[:n][:, [1, 3, 4, 5]], f[n:][:, [1, 3, 4, 5]]
    assert easy.min() >= 0.6 and easy.max() <= 1.0
    assert (easy == easy[:, :1]).all()  # row 0: all wheels equal
    assert hard.min() >= 0.25 and hard.max() <= 1.5 and hard.min() < 0.3 and hard.max() > 1.45
    split = (hard != hard[:, :1]).any(1).float().mean()
    assert 0.2 < split < 0.3  # 25 % split wheels on the last row
    assert (f[:, [0, 2]] == 1.0).all()  # other geoms untouched

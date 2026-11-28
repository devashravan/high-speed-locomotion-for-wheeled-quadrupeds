"""Wrapper-teacher stage (DISTIL_PROGRESS.md §8): the wrapper's edits, ``restart_on_load``, the efficiency rewards
and the task config."""

from __future__ import annotations

import importlib.util
import math
import os
from types import SimpleNamespace as NS

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from test_kickstart_ppo import _build, _rollout, teacher_path  # noqa: F401  (fixture)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("mwt", os.path.join(ROOT, "scripts", "distil", "make_wrapped_teacher.py"))
mwt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mwt)

WRAP_TASK = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15"
             "SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedSprintDistilA10V2WrapH12BlendXml-Dhav1w-Phase1")


# ------------------------------------------------------------------ wrapper
class _Const(torch.nn.Module):
    def __init__(self, a: torch.Tensor):
        super().__init__()
        self.register_buffer("a", a)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.a.expand(obs.shape[0], -1).clone()


def _wrap(**p) -> torch.nn.Module:
    q = dict(mwt.PARAMS)
    q.update(p)
    return mwt.WrappedTeacher(_Const(torch.zeros(16)), q).eval()


def _obs(vx=0.0, vy=0.0, wz_cmd=0.0, g=(0.0, 0.0, -1.0), wz=0.0, qpos=None, qvel=None) -> torch.Tensor:
    """One observation with every history frame equal."""
    o = torch.zeros(1, mwt.OBS_DIM)
    H = mwt.H

    def put(off, vals):
        o[0, off: off + H * len(vals)] = torch.tensor(vals, dtype=torch.float32).repeat(H)

    put(mwt.CMD, [vx, vy, wz_cmd])
    put(mwt.ANGV, [0.0, 0.0, wz * 0.25])
    put(mwt.GRAV, list(g))
    put(mwt.QPOS, [0.0] * 16 if qpos is None else qpos)
    put(mwt.QVEL, [0.0] * 16 if qvel is None else [v * 0.05 for v in qvel])
    return o


def test_wrapper_identity_with_default_params():
    torch.manual_seed(0)
    pol = torch.nn.Sequential(torch.nn.Linear(mwt.OBS_DIM, 16))
    w = mwt.WrappedTeacher(pol, dict(mwt.PARAMS)).eval()
    x = torch.randn(64, mwt.OBS_DIM)
    x[:, mwt.CMD: mwt.CMD + 36] = torch.rand(64, 36) * 6.0  # commands 0-6 m/s, all edit gates possibly open
    assert torch.allclose(w(x), pol(x), atol=1e-5)
    torch.jit.script(w)  # the training loader needs a TorchScript module


def test_pitch_edit_bends_front_calves_and_folds_rear_thighs_when_nose_down():
    w = _wrap(pitch_ff=0.0, pitch_gain=1.0, pitch_target_deg=1.5, pitch_rear_ratio=0.5, pitch_rear_thigh_ratio=1.0)
    s = math.sin(math.radians(5.0))  # pitch = asin(g_x) = +5 deg, nose-down
    a = w(_obs(vx=5.5, g=(s, 0.0, -math.cos(math.radians(5.0)))))[0]
    dp = math.radians(3.5)
    assert a[2] == pytest.approx(dp / 0.25, rel=1e-4) and a[6] == pytest.approx(dp / 0.25, rel=1e-4)
    assert a[10] == pytest.approx(-0.5 * dp / 0.25, rel=1e-4)
    assert a[9] == pytest.approx(dp / 0.25, rel=1e-4) and a[13] == pytest.approx(dp / 0.25, rel=1e-4)
    assert torch.all(w(_obs(vx=4.0, g=(s, 0.0, -0.99)))[0] == 0)  # gated below pitch_v_lo
    assert torch.all(w(_obs(vx=5.5, g=(-s, 0.0, -0.99)))[0] == 0)  # nose-up: never negative


def test_crouch_edit_clamps_the_start_posture_only_at_low_speed():
    w = _wrap(crouch_rear_thigh_max=0.5, crouch_front_thigh_min=0.8)  # default rear thigh 0.87 above, front 0.65 below
    a = w(_obs(vx=2.0))[0]
    assert a[9] == pytest.approx((0.5 - 0.87) / 0.25, rel=1e-4)
    assert a[1] == pytest.approx((0.8 - 0.65) / 0.25, rel=1e-4)
    assert torch.all(w(_obs(vx=5.0))[0] == 0) and torch.all(w(_obs(vx=0.0))[0] == 0)


def test_yaw_edit_speeds_up_the_outer_wheels():
    w = _wrap(yaw_gain=2.0)
    a = w(_obs(vx=5.0, wz_cmd=1.0, wz=0.5))[0]  # turning left too slowly: right wheels faster
    assert a[7] > 0 and a[15] > 0 and a[3] < 0 and a[11] < 0
    assert a[7] == pytest.approx(min(2.0 * 0.5 * 0.18 / 0.086, 4.0) / 5.0, rel=1e-4)


def test_hip_edit_limits_front_hip_splay_in_fast_turns():
    pol = _Const(torch.tensor([4.0, 0, 0, 0, -4.0, 0, 0, 0] + [0.0] * 8))  # FL +0.5 rad, FR -0.5 rad: both outward
    q = dict(mwt.PARAMS, hip_out_max=0.2)
    w = mwt.WrappedTeacher(pol, q).eval()
    a = w(_obs(vx=5.0, wz_cmd=1.0))[0]
    assert a[0] == pytest.approx(0.2 / 0.125, rel=1e-4) and a[4] == pytest.approx(-0.2 / 0.125, rel=1e-4)
    a = w(_obs(vx=5.0, wz_cmd=0.0))[0]
    assert a[0] == pytest.approx(4.0) and a[4] == pytest.approx(-4.0)


# --------------------------------------------------------- restart_on_load
def test_restart_on_load_resets_the_schedule_and_anchors_on_the_loaded_student(teacher_path):  # noqa: F811
    a = _build(teacher_path, schedule="fixed")
    a.load(a.save(), None, True)
    old_anchor = {k: v.clone() for k, v in a.retention.state_dict().items()}
    for it in range(3):
        _rollout(a, seed=70 + it)
        a.update()
    saved = a.save()
    b = _build(teacher_path, seed=9, schedule="fixed", restart_on_load=True)
    b.load(saved, None, True)
    assert b._kick_iter == 0
    for k, v in b.retention.state_dict().items():
        assert torch.equal(v, b._raw_actor.state_dict()[k])  # the loaded (trained) student
    assert any(not torch.equal(b.retention.state_dict()[k], v) for k, v in old_anchor.items())


# ----------------------------------------------------------------- rewards
def _fake_env(q=None, dq=None, tau=None, cmd=None, vx=None, n=None):
    n = n or cmd.shape[0]
    data = NS(joint_pos=q, joint_vel=dq, qfrc_actuator=tau,
              root_link_lin_vel_b=torch.stack([vx, torch.zeros(n), torch.zeros(n)], 1) if vx is not None else None)
    cfg = NS(scene=NS(terrain=None))
    return NS(scene={"robot": NS(data=data)}, cfg=cfg, num_envs=n, device="cpu",
              command_manager=NS(get_command=lambda _: cmd))


def test_joint_negative_power_charges_braking_only_while_moving():
    dq = torch.tensor([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
    tau = torch.tensor([[-25.0, 0.0], [25.0, 25.0], [-25.0, -25.0]])
    cmd = torch.tensor([[3.0, 0, 0], [3.0, 0, 0], [0.0, 0, 0]])
    env = _fake_env(dq=dq, tau=tau, cmd=cmd)
    r = xr.joint_negative_power(env, power_scale=50.0, asset_cfg=SceneEntityCfg("robot", joint_ids=[0, 1]))
    assert torch.allclose(r, torch.tensor([0.5, 0.0, 0.0]))  # 50 W braking on one of two joints, motoring, standing


def test_cruise_leg_motion_gates():
    n = 6
    dq = torch.full((n, 2), 2.0)  # (dq / 2)^2 = 1
    cmd = torch.tensor([[2.5, 0, 0], [2.5, 0, 0], [2.5, 0, 0.8], [5.0, 0, 0], [3.15, 0, 0], [0.2, 0, 0]])
    vx = torch.tensor([2.5, 1.5, 2.5, 5.0, 3.15, 0.2])  # row 1 still accelerating
    env = _fake_env(dq=dq, cmd=cmd, vx=vx)
    r = xr.cruise_leg_motion(env, asset_cfg=SceneEntityCfg("robot", joint_ids=[0, 1]))
    assert torch.allclose(r, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.5, 0.0]), atol=1e-5)


def test_wrapper_default_pose_is_deploy_yamls():
    import yaml

    d = yaml.safe_load(open(os.path.join(ROOT, "runs", "distil_a10_v2_11800", "params", "deploy_vx6p0.yaml")))
    assert mwt.DEFAULT == pytest.approx(d["default_joint_pos"], abs=1e-6)


def test_base_height_band_is_two_sided():
    h = torch.tensor([0.445, 0.465, 0.495, 0.395, 0.395])
    g = torch.tensor([[0, 0, -1.0]] * 4 + [[1.0, 0, 0]])  # last one lying on its side
    env = NS(scene={"base_clearance": NS(data=NS(heights=h[:, None].repeat(1, 3))),
                    "robot": NS(data=NS(projected_gravity_b=g))})
    r = xr.base_height_band(env, "base_clearance", target=0.445, band=0.02, scale=0.05)
    assert torch.allclose(r, torch.tensor([0.0, 0.0, 0.36, 0.36, 0.0]), atol=1e-5)
    rays = h[:, None].repeat(1, 3)
    rays[2] += torch.tensor([0.0, 0.035, -0.035])  # 7 cm spread over blocks: gated out (same mean)
    rays[3] += torch.tensor([0.0, 0.0175, -0.0175])  # 3.5 cm spread: half weight
    env.scene["base_clearance"].data.heights = rays
    r = xr.base_height_band(env, "base_clearance", target=0.445, band=0.02, scale=0.05, spread_full=0.02,
                            spread_zero=0.05)
    assert torch.allclose(r, torch.tensor([0.0, 0.0, 0.0, 0.18, 0.0]), atol=1e-5)


# ------------------------------------------------------------------ config
def test_wrap_task_config():
    e, r = load_env_cfg(WRAP_TASK), load_rl_cfg(WRAP_TASK)
    route = e.observations["distill_route"].terms["route"].params
    assert set(route["terrains"]) == set(e.scene.terrain.terrain_generator.sub_terrains) and not route["physical"]
    assert "teacher_a10" not in e.observations and "label_bounds" in e.observations
    assert e.rewards["thigh_negative_power"].weight < 0 and e.rewards["cruise_leg_motion"].weight < 0
    assert e.rewards["base_height_band"].weight < 0 and e.rewards["base_height_band"].params["target"] == 0.445
    assert e.rewards["base_height_moving"].params["target"] == 0.445
    assert e.rewards["wheel_pair_clearance"].weight == -10.0 and e.rewards["wheel_pair_clearance"].params["safe_gap"] == 0.07
    assert e.terminations["self_collision"].params["force_threshold"] == 1.0
    a = r.algorithm
    assert a.teacher_obs_group == "actor" and a.restart_on_load and a.bc_reduction == "batch"
    assert a.a_min_vx < -10 and a.a_max_payload_kg > 50 and a.a_max_lag_steps > 50
    assert a.a_coef_start == a.a_coef_end == 1.0 and a.teacher_action_weights == ()
    # deploy contract untouched: same actor group as the v2 task
    v2 = load_env_cfg(WRAP_TASK.replace("V2Wrap", "V2"))
    assert list(e.observations["actor"].terms) == list(v2.observations["actor"].terms)
    assert e.observations["actor"].history_length == v2.observations["actor"].history_length
    assert e.decimation == v2.decimation and e.sim.mujoco.timestep == v2.sim.mujoco.timestep

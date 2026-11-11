"""Checks for the highspeed_stride3_gait_sprint5 pieces (CPU only).

    python -m pytest tests/test_sprint5.py -q

* new reward terms: ``wheel_clearance``, ``touchdown_bounce``,
  ``stride_regularity`` (+ its reset event), ``stand_pose``,
  ``turn_outward_lean``, ``leg_torque_balance``;
* the sprint5 env / rl cfgs against sprint4: exactly the planned terms added or
  changed, the training-only calf stop, the command lanes, the schedule, and
  observations / actions untouched (deploy contract).
"""

from __future__ import annotations

import types

import pytest
import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


class _Cmd:
    def __init__(self, cmd, yaw_target=None):
        self._cmd = cmd
        self.yaw_target = yaw_target

    def get_command(self, name):
        return self._cmd

    def get_term(self, name):
        return self


class _Contact:
    def __init__(self, first, last_air, last_con):
        self._first = torch.as_tensor(first, dtype=torch.bool)
        self.data = types.SimpleNamespace(last_air_time=torch.as_tensor(last_air, dtype=torch.float32),
                                          last_contact_time=torch.as_tensor(last_con, dtype=torch.float32))

    def compute_first_contact(self, dt):
        return self._first


def _env(cmd=(6.0, 0.0, 0.0), n=1, yaw_target=None, **scene):
    env = types.SimpleNamespace(step_dt=0.02, device="cpu", common_step_counter=0, num_envs=n)
    c = torch.tensor([list(cmd)] * n, dtype=torch.float32)
    env.command_manager = _Cmd(c, yaw_target)
    env.scene = scene
    return env


def _cfg(**ids):
    c = SceneEntityCfg("robot")
    for k, v in ids.items():
        setattr(c, k, v)
    return c


# --------------------------------------------------------------------------- #
# reward terms
# --------------------------------------------------------------------------- #
def test_wheel_clearance_charges_the_approach_only():
    # FL, FR, RL, RR wheel centres; left wheels 0.20 m apart fore-aft (2r + margin = 0.232)
    p = torch.tensor([[[0.10, 0.2, 0.08], [0.25, -0.2, 0.08], [-0.10, 0.2, 0.08], [-0.25, -0.2, 0.08]]])
    robot = types.SimpleNamespace(data=types.SimpleNamespace(body_link_pos_w=p))
    env = _env(robot=robot)
    v = xr.wheel_clearance(env, 0.086, 0.06, _cfg(body_ids=[0, 1, 2, 3]))
    assert torch.allclose(v, torch.tensor([0.232 - 0.20]), atol=1e-5)          # only FL-RL, linear
    p[0, 2, 0] = -0.40                                                          # far apart: free
    assert float(xr.wheel_clearance(env, 0.086, 0.06, _cfg(body_ids=[0, 1, 2, 3]))) == 0.0


def test_touchdown_bounce_counts_short_air_only_at_speed():
    sensor = _Contact([[True, True, True, False]], [[0.02, 0.18, 0.005, 0.02]], [[0.03] * 4])
    env = _env(c=sensor)
    r = xr.touchdown_bounce(env, "c", "twist")
    assert float(r) == pytest.approx(1.0 / 0.02)       # wheel 0 bounced; stride, chatter, no-touchdown ignored
    slow = _env(cmd=(3.0, 0.0, 0.0), c=sensor)
    assert float(xr.touchdown_bounce(slow, "c", "twist")) == 0.0


def test_stride_regularity_and_reset():
    env = _env(c=_Contact([[True, False, False, False]], [[0.18] * 4], [[0.04] * 4]))
    assert float(xr.stride_regularity(env, "c", "twist")) == 0.0       # first stride: sets the mean
    assert env._xt_stride_ema[0, 0] == pytest.approx(0.22)
    env.scene["c"] = _Contact([[True, False, False, False]], [[0.29] * 4], [[0.04] * 4])
    r = xr.stride_regularity(env, "c", "twist")                           # 0.33 vs 0.22: 50 % off
    assert float(r) == pytest.approx(0.5 / 0.02, rel=1e-4)
    assert env._xt_stride_ema[0, 0] == pytest.approx(0.8 * 0.22 + 0.2 * 0.33)
    env.scene["c"] = _Contact([[True, False, False, False]], [[0.02] * 4], [[0.04] * 4])
    assert float(xr.stride_regularity(env, "c", "twist")) == 0.0       # a bounce is not a stride
    xr.stride_regularity_reset(env, torch.tensor([0]))
    assert float(env._xt_stride_ema.abs().sum()) == 0.0


def test_stand_pose():
    q0 = torch.zeros(1, 3)
    data = types.SimpleNamespace(joint_pos=torch.tensor([[0.1, -0.2, 0.0]]), default_joint_pos=q0,
                                 projected_gravity_b=torch.tensor([[0.1, 0.0, -0.99]]))
    env = _env(cmd=(0.0, 0.0, 0.0), robot=types.SimpleNamespace(data=data))
    v = xr.stand_pose(env, "twist", 0.1, 4.0, _cfg(joint_ids=[0, 1, 2]))
    assert float(v) == pytest.approx(0.01 + 0.04 + 4.0 * 0.01)
    moving = _env(cmd=(0.5, 0.0, 0.0), robot=types.SimpleNamespace(data=data))
    assert float(xr.stand_pose(moving, "twist", 0.1, 4.0, _cfg(joint_ids=[0, 1, 2]))) == 0.0


def test_turn_outward_lean_sign():
    # left turn (wz > 0) leaning right (right side down: g_y < 0) -> cost; leaning in -> free
    out = types.SimpleNamespace(data=types.SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, -0.1, -0.99]])))
    env = _env(cmd=(6.0, 0.0, 0.5), yaw_target=torch.tensor([0.5]), robot=out)
    assert float(xr.turn_outward_lean(env, "twist")) == pytest.approx(0.1)
    inn = types.SimpleNamespace(data=types.SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 0.1, -0.99]])))
    env = _env(cmd=(6.0, 0.0, 0.5), yaw_target=torch.tensor([0.5]), robot=inn)
    assert float(xr.turn_outward_lean(env, "twist")) == 0.0
    env = _env(cmd=(6.0, 0.0, 0.05), yaw_target=torch.tensor([0.05]), robot=out)
    assert float(xr.turn_outward_lean(env, "twist")) == 0.0                 # not turning


def test_leg_torque_balance():
    act = types.SimpleNamespace(force_limit=torch.full((8,), 40.0), target_ids=torch.arange(8))
    tau = torch.tensor([[20.0, 20.0] * 4])                                   # thigh, calf per leg, even
    robot = types.SimpleNamespace(actuators=[act], data=types.SimpleNamespace(qfrc_actuator=tau))
    env = _env(robot=robot)
    cfg = _cfg(joint_ids=list(range(8)))
    assert float(xr.leg_torque_balance(env, "twist", asset_cfg=cfg)) == pytest.approx(0.0, abs=1e-6)
    robot.data.qfrc_actuator = torch.tensor([[40.0, 40.0, 0.0, 0.0, 20.0, 20.0, 20.0, 20.0]])
    assert float(xr.leg_torque_balance(env, "twist", asset_cfg=cfg)) > 0.3


# --------------------------------------------------------------------------- #
# configs
# --------------------------------------------------------------------------- #
def test_sprint5_cfgs():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint4_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint4_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint5_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint5_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint5_rl_cfg import (
        dhav1w_highspeed_stride3_gait_sprint5_ppo_runner_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraSprint5VelocityCommandCfg

    old, new = dhav1w_highspeed_stride3_gait_sprint4_env_cfg(), dhav1w_highspeed_stride3_gait_sprint5_env_cfg()
    R0, R1 = old.rewards, new.rewards
    added = set(R1) - set(R0)
    assert added == {"wheel_clearance", "touchdown_bounce", "body_vz_run", "body_rollpitch_run",
                     "leg_torque_balance", "stride_regularity", "stand_pose", "track_yaw_run",
                     "turn_outward_lean"}, added
    assert set(R0) <= set(R1)
    changed = {k for k in R0 if R1[k].weight != R0[k].weight or R1[k].params != R0[k].params}
    assert changed == {"trot_gait", "touchdown_cycle", "leg_saturation", "leg_action_rate_run",
                       "leg_smoothness_run", "calf_end_stop"}, changed
    assert R1["trot_gait"].weight == 2.5 and R1["touchdown_cycle"].params["min_air"] == 0.04
    assert R1["leg_saturation"].weight == -0.3 and R1["calf_end_stop"].params["margin"] == 0.02
    assert R1["wheel_clearance"].weight == -30.0 and R1["wheel_clearance"].func is xr.wheel_clearance
    # deploy contract: observations and actions untouched
    assert repr(new.observations) == repr(old.observations)
    assert repr(new.actions) == repr(old.actions)
    # training-only calf stop
    spec = new.scene.entities["robot"].spec_fn()
    for leg in ("FL", "FR", "RL", "RR"):
        assert list(spec.joint(f"{leg}_calf_joint").range)[1] == pytest.approx(-0.94)
    real = old.scene.entities["robot"].spec_fn()
    assert list(real.joint("RL_calf_joint").range)[1] == pytest.approx(-0.86)
    # commands
    tw = new.commands["twist"]
    assert isinstance(tw, XTerraSprint5VelocityCommandCfg)
    assert tw.rel_stop_dash == 0.15 and tw.lat_acc_max == 3.5 and tw.rel_standing_envs == 0.2
    assert tw.dash_straight_frac == 0.15 and tw.dash_range == old.commands["twist"].dash_range
    # schedule: everything from iteration 0 over 300, no dual ascent
    pb = new.curriculum["phase_b"].params
    assert pb["start_step"] == 0 and pb["ramp_steps"] == 300 * 24
    assert all(not v.get("adaptive", True) for v in pb["terms"].values())
    assert {"stand_pose", "touchdown_bounce", "track_yaw_run"} <= set(pb["terms"])
    assert new.events["motor_strength"].params["scale_range_end"] == (0.88, 1.1)
    assert "stride_regularity_reset" in new.events

    play = dhav1w_highspeed_stride3_gait_sprint5_env_cfg(play=True)
    assert play.commands["twist"].lat_acc_max == 3.5

    rl = dhav1w_highspeed_stride3_gait_sprint5_ppo_runner_cfg()
    assert rl.max_iterations == 2000
    assert rl.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint5"

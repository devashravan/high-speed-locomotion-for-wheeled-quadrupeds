"""Checks for the highspeed_stride3_gait_sprint6 pieces (CPU only).

    python -m pytest tests/test_sprint6.py -q

* new reward terms: ``diag_pair_state``, ``diag_contact_mismatch``,
  ``stance_duration`` (+ ``stance_time_target``), ``base_motion_run``,
  ``touchdown_vz`` (+ its reset event), ``calf_target_excess``;
* the CaT wheel-gap constraint (``cat_constraint_delta(use_wheel_gap=True)``);
* the sprint6 env / rl cfgs against sprint5: exactly the planned terms added,
  removed or changed, the real calf stop, the CaT group and PPO, the cruise
  lane, the schedule, and observations / actions untouched (deploy contract).
"""

from __future__ import annotations

import math
import types

import pytest
import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


class _Cmd:
    def __init__(self, cmd):
        self._cmd = cmd

    def get_command(self, name):
        return self._cmd

    def get_term(self, name):
        return self


class _Contact:
    def __init__(self, con=None, first=None, last_air=None, last_con=None):
        z = [[0.0] * 4]
        self._first = torch.as_tensor(first if first is not None else [[False] * 4], dtype=torch.bool)
        self.data = types.SimpleNamespace(
            current_contact_time=torch.as_tensor(con if con is not None else z, dtype=torch.float32),
            last_air_time=torch.as_tensor(last_air if last_air is not None else z, dtype=torch.float32),
            last_contact_time=torch.as_tensor(last_con if last_con is not None else z, dtype=torch.float32))

    def compute_first_contact(self, dt):
        return self._first


def _env(cmd=(6.0, 0.0, 0.0), **scene):
    env = types.SimpleNamespace(step_dt=0.02, device="cpu", num_envs=1)
    env.command_manager = _Cmd(torch.tensor([list(cmd)], dtype=torch.float32))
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
@pytest.mark.parametrize("con,state,mismatch", [
    ([0.03, 0.0, 0.0, 0.03], 1.0, 0.0),     # FL + RR down: trot stance
    ([0.0, 0.02, 0.02, 0.0], 1.0, 0.0),     # FR + RL down: trot stance
    ([0.0, 0.0, 0.0, 0.0], 0.0, 0.0),       # flight: no pay, no mismatch
    ([0.03, 0.0, 0.0, 0.0], 0.0, 1.0),      # one wheel (gallop)
    ([0.03, 0.03, 0.0, 0.0], 0.0, 2.0),     # front pair (bound)
    ([0.03, 0.0, 0.03, 0.0], 0.0, 2.0),     # same side (pace)
    ([0.5, 0.5, 0.5, 0.5], 0.0, 0.0),       # rolling, all down
])
def test_diag_pair_state_and_mismatch(con, state, mismatch):
    env = _env(c=_Contact(con=[con]))
    assert float(xr.diag_pair_state(env, "c", "twist")) == state
    assert float(xr.diag_contact_mismatch(env, "c", "twist")) == mismatch
    slow = _env(cmd=(3.0, 0.0, 0.0), c=_Contact(con=[con]))
    assert float(xr.diag_pair_state(slow, "c", "twist")) == 0.0          # below the speed gate


def test_stance_time_target_schedule():
    for v, t in ((4.0, 0.12), (5.0, 0.09), (6.0, 0.06), (7.0, 0.045), (3.6, 0.12), (8.0, 0.045)):
        assert float(xr.stance_time_target(_env(cmd=(v, 0.0, 0.0)), "twist")) == pytest.approx(t)


def test_stance_duration_cost_per_stride():
    # at 6 m/s the target is 60 ms: a 30 ms stance costs ln 2, a 60 ms one nothing
    sensor = _Contact(first=[[True, True, True, False]], last_air=[[0.19, 0.19, 0.02, 0.19]],
                      last_con=[[0.03, 0.06, 0.03, 0.03]])
    r = xr.stance_duration(_env(c=sensor), "c", "twist")
    assert float(r) == pytest.approx(math.log(2.0) / 0.02, rel=1e-4)   # wheel 2 bounced, wheel 3 no touchdown
    # clipped at max_cost
    sensor = _Contact(first=[[True, False, False, False]], last_air=[[0.19] * 4], last_con=[[0.005] * 4])
    assert float(xr.stance_duration(_env(c=sensor), "c", "twist")) == pytest.approx(1.0 / 0.02)
    assert float(xr.stance_duration(_env(cmd=(3.0, 0.0, 0.0), c=sensor), "c", "twist")) == 0.0


def test_base_motion_run():
    data = types.SimpleNamespace(root_link_lin_vel_b=torch.tensor([[6.0, 0.0, 0.5]]),
                                 root_link_ang_vel_b=torch.tensor([[-1.0, 0.5, 3.0]]))
    env = _env(robot=types.SimpleNamespace(data=data))
    assert float(xr.base_motion_run(env, "twist")) == pytest.approx(0.8 * 0.25 + 0.2 * 1.5)


def test_touchdown_vz_uses_the_step_before_contact():
    vz = torch.tensor([[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.5], [0.0, 0.0, -3.0]]])
    data = types.SimpleNamespace(body_link_lin_vel_w=vz)
    robot = types.SimpleNamespace(data=data)
    cfg = _cfg(body_ids=[0, 1, 2, 3])
    env = _env(robot=robot, c=_Contact(first=[[False] * 4]))
    assert float(xr.touchdown_vz(env, "c", "twist", asset_cfg=cfg)) == 0.0     # stores the speeds
    data.body_link_lin_vel_w = torch.zeros_like(vz)                              # contact stops the wheel
    env.scene["c"] = _Contact(first=[[True, False, True, True]])
    r = xr.touchdown_vz(env, "c", "twist", asset_cfg=cfg)
    assert float(r) == pytest.approx((1.0 + 0.0 + 4.0) / 0.02)                  # up-going ignored, capped at 2
    xr.touchdown_vz_reset(env, torch.tensor([0]))
    assert float(env._xt_wheel_vz_prev.abs().sum()) == 0.0


def test_calf_target_excess():
    data = types.SimpleNamespace(joint_pos_target=torch.tensor([[-1.2, -0.85, -0.70, -0.90]]))
    env = _env(robot=types.SimpleNamespace(data=data))
    v = xr.calf_target_excess(env, -0.90, 0.25, _cfg(joint_ids=[0, 1, 2, 3]))
    assert float(v) == pytest.approx(0.05 + 0.20)
    v = xr.calf_target_excess(env, -0.90, 0.1, _cfg(joint_ids=[0, 1, 2, 3]))
    assert float(v) == pytest.approx(0.05 + 0.10)                            # capped per joint


# --------------------------------------------------------------------------- #
# CaT wheel gap
# --------------------------------------------------------------------------- #
def _cat_robot(p, v):
    legs = ("FL", "FR", "RL", "RR")
    joints = [f"{l}_{j}_joint" for l in legs for j in ("hip", "thigh", "calf", "wheel")]
    n = len(joints)
    q = torch.zeros(1, n)
    for i, name in enumerate(joints):
        if name.endswith("calf_joint"):
            q[0, i] = -1.4
    lim = torch.zeros(1, n, 2)
    lim[..., 0], lim[..., 1] = -3.0, 3.0
    for i, name in enumerate(joints):
        if name.endswith("calf_joint"):
            lim[0, i, 1] = -0.86
    data = types.SimpleNamespace(joint_pos=q, joint_vel=torch.zeros(1, n), joint_pos_limits=lim,
                                 projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
                                 body_link_pos_w=p, body_link_lin_vel_w=v)
    return types.SimpleNamespace(joint_names=joints, body_names=["base"] + [f"{l}_wheel" for l in legs],
                                 actuators=[], data=data)


def test_cat_wheel_gap_predicts_latency():
    # bodies: base, FL, FR, RL, RR; FL-RL 0.21 m apart fore-aft (2r + 3 cm = 0.202)
    p = torch.tensor([[[0.0, 0.0, 0.4], [0.105, 0.2, 0.08], [0.25, -0.2, 0.08],
                       [-0.105, 0.2, 0.08], [-0.25, -0.2, 0.08]]])
    v = torch.zeros_like(p)
    env = types.SimpleNamespace(num_envs=1, device="cpu", scene={"robot": _cat_robot(p, v)})
    kw = dict(p_max=0.02, use_mor=False, use_calf_speed=False, use_wheel_gap=True)
    assert float(xo.cat_constraint_delta(env, **kw)) == 0.0                     # outside the margin
    v[0, 1, 0], v[0, 3, 0] = -0.5, 0.5                                           # closing at 1 m/s
    d = float(xo.cat_constraint_delta(env, **kw))                                # 3 cm closer in 30 ms
    assert d == pytest.approx(0.02 * (0.202 - 0.18) / 0.03, rel=1e-3)
    assert float(xo.cat_constraint_delta(env, p_max=0.02, use_mor=False, use_calf_speed=False)) == 0.0


# --------------------------------------------------------------------------- #
# configs
# --------------------------------------------------------------------------- #
def test_sprint6_cfgs():
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_spec
    from xterra_loco.mjlab.rl.config import CaTVelocityEstimatorPpoCfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint5_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint5_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint6_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint6_env_cfg,
        dhav1w_highspeed_stride3_gait_sprint6_nostance_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint6_rl_cfg import (
        dhav1w_highspeed_stride3_gait_sprint6_nostance_ppo_runner_cfg,
        dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraSprint6VelocityCommandCfg

    old, new = dhav1w_highspeed_stride3_gait_sprint5_env_cfg(), dhav1w_highspeed_stride3_gait_sprint6_env_cfg()
    R0, R1 = old.rewards, new.rewards
    assert set(R1) - set(R0) == {"calf_target_excess", "diag_pair_state", "diag_contact_mismatch",
                                 "stance_duration", "base_motion_run", "touchdown_vz"}
    assert set(R0) - set(R1) == {"body_vz_run", "body_rollpitch_run"}
    changed = {k for k in set(R0) & set(R1) if R1[k].weight != R0[k].weight or R1[k].params != R0[k].params}
    assert changed == {"calf_end_stop", "wheel_clearance", "trot_gait", "overspeed", "track_yaw_run"}, changed
    assert R1["calf_end_stop"].params["margin"] == 0.05 and R1["wheel_clearance"].weight == -60.0
    assert R1["trot_gait"].weight == 1.0 and R1["overspeed"].weight == -8.0 and R1["track_yaw_run"].weight == 2.0
    assert R1["diag_pair_state"].weight == 1.2 and R1["stance_duration"].weight == -0.05
    # real calf stop
    assert new.scene.entities["robot"].spec_fn is get_spec
    spec = new.scene.entities["robot"].spec_fn()
    assert list(spec.joint("RL_calf_joint").range)[1] == pytest.approx(-0.86)
    # deploy contract: actor / critic untouched, CaT group added, actions untouched
    obs0, obs1 = dict(old.observations), dict(new.observations)
    cat = obs1.pop("cat")
    assert repr(obs1) == repr(obs0)
    assert repr(new.actions) == repr(old.actions)
    p = cat.terms["cat_delta"].params
    assert p["use_wheel_gap"] and not p["use_mor"] and not p["use_calf_speed"] and p["p_max"] == 0.02
    # commands
    tw = new.commands["twist"]
    assert isinstance(tw, XTerraSprint6VelocityCommandCfg)
    assert tw.rel_cruise_dash == 0.25 and tw.cruise_range == (4.0, 7.0) and tw.cruise_step == 1.0
    assert tw.rel_stop_dash == old.commands["twist"].rel_stop_dash
    # schedule: new terms ramp over 0-300, sprint5's always on
    terms = new.curriculum["phase_b"].params["terms"]
    assert new.curriculum["phase_b"].params["ramp_steps"] == 300 * 24
    for k in ("diag_pair_state", "stance_duration", "touchdown_vz", "calf_target_excess"):
        assert not terms[k].get("always_on", False)
    for k in ("stand_pose", "touchdown_bounce", "track_yaw_run", "calf_end_stop"):
        assert terms[k]["always_on"]
    assert "body_vz_run" not in terms and "touchdown_vz_reset" in new.events
    # variant B
    b = dhav1w_highspeed_stride3_gait_sprint6_nostance_env_cfg()
    assert set(R1) - set(b.rewards) == {"stance_duration"}
    play = dhav1w_highspeed_stride3_gait_sprint6_env_cfg(play=True)
    assert "cat" in play.observations and "stance_duration" in play.rewards
    # rl cfgs
    rl = dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg()
    assert isinstance(rl.algorithm, CaTVelocityEstimatorPpoCfg) and rl.algorithm.cat_group == "cat"
    assert rl.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint6" and rl.max_iterations == 2000
    rb = dhav1w_highspeed_stride3_gait_sprint6_nostance_ppo_runner_cfg()
    assert rb.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint6_nostance"

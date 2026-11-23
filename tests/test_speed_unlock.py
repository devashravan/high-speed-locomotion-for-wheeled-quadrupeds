"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15 and its SpeedUnlock
stage: the measured leg-motor curve (values, braking mix, scatter written
through the fused group), the terms read from it, the relaxed terms, an
unchanged deploy.yaml, and a resume of model_36899."""

import dataclasses
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor
from xterra_loco.mjlab.actuator import MeasuredDcMotorActuator, measured_torque_limit
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as k
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg as lat15,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg as su,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

P = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrot"
NOREF = P + "RsiStableFastNoRefH12BlendXml-Dhav1w-Phase1"
LAT15 = P + "RsiStableFastNoRefLat15H12BlendXml-Dhav1w-Phase1"
SU = P + "RsiStableFastNoRefLat15SpeedUnlockH12BlendXml-Dhav1w-Phase1"
CKPT = Path(__file__).resolve().parents[1] / "runs" / "hwsafe_cands" / "model_36899.pt"
CURVE = (k.MEASURED_LEG_PLATEAU, k.MEASURED_LEG_C0, k.MEASURED_LEG_C1, k.MEASURED_LEG_C2)


def _acts(cfg):
    return cfg.scene.entities["robot"].articulation.actuators


# --- configs ---------------------------------------------------------------


def test_lat15_holds_latency_at_5_to_15_ms():
    base, new = load_env_cfg(NOREF), load_env_cfg(LAT15)
    p = new.events["actuator_latency"].params
    assert (p["min_lag"], p["default_max_lag"]) == (1, 3) == (lat15.LAG_MIN, lat15.LAG_MAX)
    assert "latency_levels" in base.curriculum and "latency_levels" not in new.curriculum
    assert _acts(new) == _acts(base)
    assert new.rewards.keys() == base.rewards.keys()


def test_speed_unlock_changes_only_what_it_says():
    base, new = load_env_cfg(LAT15), load_env_cfg(SU)
    # actor contract
    assert list(new.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert new.observations["actor"].history_length == base.observations["actor"].history_length
    assert list(new.observations["critic"].terms) == list(base.observations["critic"].terms)
    assert new.decimation == base.decimation and new.sim.mujoco.timestep == base.sim.mujoco.timestep
    # actuators: same DcMotor fields (gains, limits, delay), legs on the curve
    for a, b in zip(_acts(base), _acts(new), strict=True):
        da = asdict(a)
        db = {f: v for f, v in asdict(b).items() if f in da}
        assert da == db
    hip, knee, wheel = _acts(new)
    assert (hip.curve_ratio, hip.no_load_speed) == (1.0, 24.3)
    assert (knee.curve_ratio, knee.no_load_speed) == (2.0, 12.15)
    assert type(wheel) is type(_acts(base)[2])
    assert _acts(load_env_cfg(LAT15)) == _acts(base)  # the parent is not mutated
    # rewards
    assert set(new.rewards) - set(base.rewards) == {"touchdown_rim_match"}
    assert set(base.rewards) <= set(new.rewards)
    changed = {n for n in base.rewards
               if (new.rewards[n].weight, new.rewards[n].params) != (base.rewards[n].weight, base.rewards[n].params)}
    assert changed == {"accel_pitch", "flight_penalty", "stance_width"}
    assert new.rewards["accel_pitch"].params["max_time_s"] == su.ACCEL_PITCH_MAX_TIME_S
    assert (new.rewards["flight_penalty"].params["_v0"], new.rewards["flight_penalty"].params["_v1"]) == (3.5, 4.0)
    assert new.rewards["stance_width"].weight == -0.4
    assert new.rewards["stance_width"].params["min_half_width"] == 0.17
    for n in ("calf_over_no_load", "wheel_over_no_load", "calf_limit_overrun", "joint_pos_limits",
              "leg_torque_soft_limit", "roll_attitude", "fall_penalty"):
        assert new.rewards[n].weight == base.rewards[n].weight, n
    # events, curriculum
    assert list(new.events) == [*base.events, "motor_scatter"]
    sp, bp = new.curriculum["speed_levels"].params, base.curriculum["speed_levels"].params
    assert {n for n in sp if sp[n] != bp[n]} == {
        "max_abs_err_up", "max_abs_err_up_frac", "max_abs_err_down", "max_abs_err_down_frac", "max_drop_below_best"
    }
    assert (sp["max_abs_err_up"], sp["max_abs_err_down"], sp["max_drop_below_best"]) == (0.7, 1.0, 0.5)
    assert sp["max_abs_err_up_frac"] is None and sp["max_abs_err_down_frac"] is None


def test_same_network_and_rl_cfg():
    assert asdict(load_rl_cfg(SU)) == asdict(load_rl_cfg(LAT15)) == asdict(load_rl_cfg(NOREF))
    assert load_runner_cls(SU) is load_runner_cls(LAT15) is load_runner_cls(NOREF)


# --- the measured curve -------------------------------------------------------


def test_curve_values():
    w = torch.tensor([0.0, 7.9, 12.15, 13.0])
    hip = measured_torque_limit(w * 2, *CURVE, 1.0)
    knee = measured_torque_limit(w, *CURVE, 2.0)
    assert torch.allclose(knee, 2 * hip)  # knee: x2 torque at half the speed
    assert abs(float(knee[0]) - 77.42) < 1e-4  # plateau
    assert abs(float(knee[1]) - 50.9) < 0.1  # vs 13.6 N.m on the linear DC model
    assert abs(float(knee[2])) < 0.3 and float(knee[3]) == 0.0  # ~zero at 12.15 rad/s (fit root 12.17)
    hip_w = measured_torque_limit(torch.tensor([24.3, -10.0, 10.0]), *CURVE, 1.0)
    assert abs(float(hip_w[0])) < 0.15 and float(hip_w[1]) == float(hip_w[2])  # symmetric in speed
    # torque / speed scatter
    s = measured_torque_limit(torch.tensor([10.0]), *CURVE, 1.0, torque_scale=1.08, speed_scale=0.95)
    assert torch.allclose(s, 1.08 * measured_torque_limit(torch.tensor([10.0 / 0.95]), *CURVE, 1.0))


def _law(vel, pd_sign, brake_mix, ratio=2.0, limit=80.0):
    n = vel.numel()
    one = torch.ones(1, n)
    params = {
        "stiffness": torch.full((1, n), 1e4), "damping": torch.zeros(1, n), "force_limit": limit * one,
        "saturation_effort": limit * one, "velocity_limit": 9.51575 * one,
        "curve_ratio": ratio * one, "torque_scale": one, "speed_scale": one, "brake_mix": brake_mix * one,
    }
    cmd = ActuatorCmd(position_target=pd_sign * one, velocity_target=torch.zeros(1, n),
                      effort_target=torch.zeros(1, n), pos=torch.zeros(1, n), vel=vel[None])
    return MeasuredDcMotorActuator.control_law(params, cmd)[0]


def test_control_law_motoring_and_braking():
    MeasuredDcMotorActuator._curve = CURVE
    vel = torch.tensor([0.0, 7.9, -7.9, 11.0])
    curve = measured_torque_limit(vel, *CURVE, 2.0)
    # motoring (torque along the motion): the curve, either direction
    up = _law(vel, +1.0, 1.0)
    assert torch.allclose(up[[0, 1, 3]], curve[[0, 1, 3]]) and float(up[0]) <= 80.0
    assert torch.allclose(_law(vel, -1.0, 1.0)[2], -curve[2])
    # braking (torque against the motion): mirrored curve at mix 1, full limit at mix 0
    assert torch.allclose(_law(vel, +1.0, 1.0)[2], curve[2])
    assert torch.allclose(_law(vel, +1.0, 0.0)[2], torch.tensor(80.0))
    assert torch.allclose(_law(vel, -1.0, 0.5)[1], -(0.5 * curve[1] + 40.0))


# --- the env ----------------------------------------------------------------


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(SU)
    cfg.scene.num_envs = 64
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def _measured(env):
    return [a for a in env.scene["robot"].actuators if isinstance(a, MeasuredDcMotorActuator)]


def test_scatter_writes_through_the_fused_group(env):
    acts = _measured(env)
    assert len(acts) == 2
    ids = torch.arange(env.num_envs)
    env.event_manager.apply(mode="reset", env_ids=ids, global_env_step_count=env.common_step_counter)
    hip, knee = acts
    for a in acts:
        assert float(a.torque_scale.min()) >= 0.92 and float(a.torque_scale.max()) <= 1.08
        assert float(a.speed_scale.min()) >= 0.95 and float(a.speed_scale.max()) <= 1.03
        assert torch.all(a.torque_scale.std(dim=0) > 0)  # per env
    assert torch.equal(hip.speed_scale[:, 0], knee.speed_scale[:, 0])  # one battery per env
    assert torch.equal(hip.brake_mix[:, 0], knee.brake_mix[:, 0])
    # the fused group computes with the same storage
    group = next(g for g in env.scene["robot"]._fused_actuator_group._groups
                 if g.actuator_type is MeasuredDcMotorActuator)
    assert torch.equal(group.params["torque_scale"], torch.cat([hip.torque_scale, knee.torque_scale], dim=1))
    hip.torque_scale[0, 0] = 0.5
    assert float(group.params["torque_scale"][0, 0]) == 0.5
    assert knee.curve_ratio.eq(2.0).all() and hip.curve_ratio.eq(1.0).all()


def test_speed_exam_envs_get_the_nominal_motor(env):
    exam = torch.zeros(env.num_envs, dtype=torch.bool)
    exam[:8] = True
    env._xt_speed_exam_env = exam
    try:
        p = env.event_manager.get_term_cfg("motor_scatter").params
        env.event_manager.get_term_cfg("motor_scatter").func(env, torch.arange(env.num_envs), **p)
        for a in _measured(env):
            assert a.torque_scale[:8].eq(1).all() and a.speed_scale[:8].eq(1).all() and a.brake_mix[:8].eq(1).all()
            assert not a.torque_scale[8:].eq(1).all()
    finally:
        del env._xt_speed_exam_env


def _fake_data(monkeypatch, a, **fields):
    """Replace entity data properties (mjlab returns indexed copies, so writes
    into them never reach the reward)."""
    for name, value in fields.items():
        monkeypatch.setattr(type(a.data), name, property(lambda self, v=value: v))


def test_no_load_penalty_uses_the_measured_zero_speed(env, monkeypatch):
    a = env.scene["robot"]
    cfg = env.reward_manager.get_term_cfg("calf_over_no_load")
    calf = cfg.params["asset_cfg"].joint_ids
    env.__dict__.pop("_xt_vnl", None)
    jv = torch.zeros_like(a.data.joint_vel)
    _fake_data(monkeypatch, a, joint_vel=jv)
    jv[:, calf] = 12.0  # past the linear model's 9.52, under 12.15
    assert torch.all(xr.joint_speed_over_no_load(env, **cfg.params) == 0.0)
    jv[:, calf] = 12.15 * 1.1  # 10 % over on 4 calves: 4 x (0.1 / 0.1)^2
    assert torch.allclose(xr.joint_speed_over_no_load(env, **cfg.params), torch.full((env.num_envs,), 4.0))


def test_torque_use_reads_the_measured_curve(env, monkeypatch):
    a = env.scene["robot"]
    calf = a.find_joints(".*_calf_joint")[0]
    for m in _measured(env):
        m.torque_scale.fill_(1.0), m.speed_scale.fill_(1.0), m.brake_mix.fill_(1.0)
    jv = torch.zeros_like(a.data.joint_vel)
    tau = torch.zeros_like(a.data.qfrc_actuator)
    _fake_data(monkeypatch, a, joint_vel=jv, qfrc_actuator=tau)
    jv[:, calf] = 7.9
    tau[:, calf] = 25.45  # half of the curve's 50.9 N.m; past the linear model's 13.6
    use = xr.dc_torque_use(env, a, calf)
    assert torch.allclose(use, torch.full_like(use, 0.5), atol=2e-3)
    tau[:, calf] = -25.45  # braking at mirrored-curve mix: the same limit
    use = xr.dc_torque_use(env, a, calf)
    assert torch.allclose(use, torch.full_like(use, 0.5), atol=2e-3)
    for m in _measured(env):
        m.brake_mix.fill_(0.0)  # braking at the full 80 N.m
    use = xr.dc_torque_use(env, a, calf)
    assert torch.allclose(use, torch.full_like(use, 25.45 / 80.0), atol=2e-3)


def test_accel_pitch_time_gate(env):
    a = env.scene["robot"]
    cmd = env.command_manager.get_command("twist")
    term = env.command_manager.get_term("twist")
    saved_c, saved_t = cmd.clone(), term.time_since_resample.clone()
    try:
        cmd[:, 0] = a.data.root_link_lin_vel_b[:, 0] + 5.0
        term.time_since_resample[:] = 0.5
        early = xr.accel_pitch(env, "twist", band_rad=0.0, max_time_s=2.0)
        assert torch.allclose(early, xr.accel_pitch(env, "twist", band_rad=0.0))
        term.time_since_resample[:] = 2.5
        assert torch.all(xr.accel_pitch(env, "twist", band_rad=0.0, max_time_s=2.0) == 0.0)
    finally:
        cmd.copy_(saved_c), term.time_since_resample.copy_(saved_t)


def test_deploy_yaml_unchanged(tmp_path):
    out = {}
    for task in (LAT15, SU):
        cfg = load_env_cfg(task)
        cfg.scene.num_envs = 2
        e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        agent = load_rl_cfg(task)
        d = tmp_path / task
        dump_deploy_descriptor(e, str(d), raw_action_clip=agent.clip_actions)
        out[task] = (d / "params" / "deploy.yaml").read_bytes()
        e.close()
    assert out[LAT15] == out[SU]


# --- touchdown rim match -------------------------------------------------------


def _rim_env(v_axle, omega, first, yaw=0.0):
    data = SimpleNamespace(
        site_lin_vel_w=torch.tensor(v_axle, dtype=torch.float32)[None],
        body_link_ang_vel_w=torch.tensor(omega, dtype=torch.float32)[None],
        heading_w=torch.tensor([yaw]),
    )
    sensor = SimpleNamespace(compute_first_contact=lambda dt: torch.tensor([first]))
    scene = {"robot": SimpleNamespace(data=data), "contact": sensor}
    return SimpleNamespace(scene=scene, step_dt=0.02)


def _rim(env):
    cfg = SimpleNamespace(name="robot", site_ids=slice(None), body_ids=slice(None))
    return float(xr.touchdown_rim_match(env, "contact", cfg, cfg, wheel_radius=0.086)[0])


def test_touchdown_rim_match_sign():
    r = 0.086
    v = [[6.0, 0.0, 0.0]] * 4
    first = [True, False, False, False]
    # rolling without slip: omega_y = v / R (forward spin about +y) -> rim at rest
    roll = [[0.0, 6.0 / r, 0.0]] * 4
    assert _rim(_rim_env(v, roll, first)) == pytest.approx(0.0, abs=1e-5)
    # wheel at its 45 rad/s limit: rim lands 6 - 3.87 m/s forward -> braking, charged
    lim = [[0.0, 45.0, 0.0]] * 4
    assert _rim(_rim_env(v, lim, first)) == pytest.approx((6.0 - 45.0 * r) ** 2, rel=1e-4)
    # not a touchdown step -> free
    assert _rim(_rim_env(v, lim, [False] * 4)) == 0.0
    # rim faster than the ground (push) -> free (one-sided)
    assert _rim(_rim_env(v, [[0.0, 90.0, 0.0]] * 4, first)) == 0.0
    # heading 90 deg: forward is world +y; same braking rim
    vy = [[0.0, 6.0, 0.0]] * 4
    ly = [[-45.0, 0.0, 0.0]] * 4
    assert _rim(_rim_env(vy, ly, first, yaw=torch.pi / 2)) == pytest.approx((6.0 - 45.0 * r) ** 2, rel=1e-4)


# --- resume -----------------------------------------------------------------


@pytest.mark.skipif(not CKPT.exists(), reason="model_36899 not in runs/")
def test_36899_resumes_onto_speed_unlock(tmp_path):
    cfg = load_env_cfg(SU)
    cfg.scene.num_envs = 4
    agent = load_rl_cfg(SU)
    agent.num_steps_per_env, agent.logger = 4, "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    runner = load_runner_cls(SU)(env, asdict(agent), str(tmp_path), "cpu")
    runner.load(str(CKPT))
    assert runner.current_learning_iteration == 36899
    runner.learn(num_learning_iterations=1)
    log = env.unwrapped.extras.get("log", {})
    assert all(torch.isfinite(torch.as_tensor(v)).all() for n, v in log.items() if "touchdown_rim_match" in n)
    env.close()

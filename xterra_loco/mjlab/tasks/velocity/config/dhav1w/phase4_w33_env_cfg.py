"""Plan 39 W1 (3 Dec 2026): m22 @5342 on the organisers' 33-35 rad/s wheel.

m22's own task (phase4_m22_env_cfg.arm21d2_env_cfg, its env vars set by scripts/rl_ownfast/w33.env) plus the
``wheel_plant`` reset event: each robot draws a wheel free-spin speed W and a split between extra damping and a weaker
motor (mdp/domain_randomization.py). The W band ramps from 40 to [33, 35] over XT_W33_RAMP iterations, then holds;
XT_W33_HEDGE of the robots keep W in (35, 40]. The copy loss is m22's (rl/joint_bc_m22.py) with the W33 options.
Network, actor obs, actions and deploy contract unchanged.
"""

from __future__ import annotations

import os

import dataclasses

import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import leg_motor_dr, wheel_plant, wheel_rolling_dr

from .phase4_m22_env_cfg import _e_flat_mask_term, arm21d2_env_cfg, arm21d2_runner_cfg

SLOW_ONLY = os.environ.get("XT_W33_FLAT_SLOW", "0") == "1"
SLOW_W = float(os.environ.get("XT_W33_SLOW_W", "35.0"))
# Plan 40 pilot A: teacher rows only for robots whose actuator delay (physics steps of 5 ms, env._xt_b1_lag) is in this
# set, e.g. "3,4" = 15 / 20 ms. Empty = no delay gate.
LAG_SET = tuple(int(v) for v in os.environ.get("XT_W33_LAG_SET", "").split(",") if v.strip())
# Plan 47 (6 Dec): teacher rows also on loaded robots on the flat tile (the wheel-offset teacher's main gain is the
# loaded launch); rough and obstacle tiles stay held to the parent.
FLAT_LOADED = os.environ.get("XT_W33_FLAT_LOADED", "0") == "1"
# Plan 49 (6 Dec): wheel rolling resistance for turf, XT_W33_ROLL=frac,lo,hi (U(lo, hi) on a share frac of the robots at
# every reset, the MJCF's 0.01 on the rest). The W33 model has condim-6 wheels, so rolling friction acts.
ROLL = tuple(float(v) for v in os.environ.get("XT_W33_ROLL", "0,0.01,0.01").split(","))
# Plan 41 (5 Dec, Claude + Codex): leg PD gain / supply sag / leg torque randomisation (leg_motor_dr) and a rear-knee
# overspeed hinge. XT_W41_DR=1 switches the event on; XT_W41_KNEE_W > 0 adds the hinge.
W41_DR = os.environ.get("XT_W41_DR", "0") == "1"
W41_KNEE_W = float(os.environ.get("XT_W41_KNEE_W", "0"))
W41_KNEE_FRAC = float(os.environ.get("XT_W41_KNEE_FRAC", "0.95"))   # threshold = this x the knee's zero-torque speed
W41_KNEE_RAMP = int(os.environ.get("XT_W41_KNEE_RAMP", "40"))       # updates to ramp the hinge in
KNEE_NO_LOAD = 12.165                                                 # rad/s at the joint (24.33 motor units / gear 2)


def _w41_dr_mask_term(env):
    """Training-only flag for the copy loss: robots with randomised leg motors (env._xt_dr_flag)."""
    m = env.__dict__.get("_xt_dr_flag")
    env.extras["dr_mask"] = m.clone() if m is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _w41_rear_knee(env):
    """Squared hinge on |rear knee speed| above W41_KNEE_FRAC x the robot's zero-torque speed (shrinks with its supply
    sag), on rows commanded above 5 m/s, ramped in over W41_KNEE_RAMP updates from this run's first step."""
    from .phase4_m22_env_cfg import _D2State, _m2_cmd
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    qd = env.scene["robot"].data.joint_vel[:, st.calf[2:]].abs()        # RL, RR
    sag = env.__dict__.get("_xt_dr_sag")
    thr = W41_KNEE_FRAC * KNEE_NO_LOAD * (sag if sag is not None else torch.ones(env.num_envs, device=env.device))
    cost = ((qd - thr[:, None]) / 2.0).clamp(0.0, 2.0).square().sum(dim=1)
    on = (_m2_cmd(env)[:, 0] > 5.0) & (env.episode_length_buf > 1)
    clk = env.__dict__.setdefault("_xt_w41_clock", int(env.common_step_counter))
    a = min(1.0, max(0.0, (int(env.common_step_counter) - clk) / max(1, 48 * W41_KNEE_RAMP)))
    log = env.extras.setdefault("log", {})
    log["W41/rear_knee_over_share"] = float(((qd > thr[:, None]).any(dim=1) & on).float().sum() / on.float().sum().clamp_min(1))
    log["W41/knee_ramp"] = a
    return torch.where(on, a * cost, torch.zeros_like(cost))


def _e_flat_slow_mask_term(env):
    """Teacher-row mask = m22's flat-row mask, narrowed by the W33 options:
    arm c (Codex round 2): only the slow plant (free spin <= XT_W33_SLOW_W, no hedge robots, none early in the ramp);
    plan 40 pilot A: only robots whose actuator delay is in XT_W33_LAG_SET;
    plan 47: XT_W33_FLAT_LOADED=1 adds loaded robots on the flat tile."""
    out = _e_flat_mask_term(env)
    if "e_flat_mask" not in env.extras:
        return out
    m = env.extras["e_flat_mask"]
    if FLAT_LOADED:
        from .phase4_arm20g_env_cfg import _flat_tile, _loaded
        from .phase4_m22_env_cfg import M2_ON, _m2_rec_mask
        extra = _flat_tile(env) & _loaded(env)
        if M2_ON:
            extra = extra & ~_m2_rec_mask(env)
        m = m | extra
    ww = env.__dict__.get("_xt_wheel_w")
    if SLOW_ONLY and ww is not None:
        m = m & (ww <= SLOW_W + 1e-6)
    if LAG_SET:
        lag = env.__dict__.get("_xt_b1_lag")
        if lag is None:
            m = torch.zeros_like(m)
        else:
            m = m & torch.isin(lag, torch.tensor(LAG_SET, dtype=lag.dtype, device=lag.device))
    env.extras["e_flat_mask"] = m
    return out


def _floats(name: str, default: str) -> tuple[float, ...]:
    return tuple(float(v) for v in os.environ.get(name, default).split(","))


def w33_env_cfg(play: bool = False):
    cfg = arm21d2_env_cfg(play)
    if play:
        return cfg
    cfg.events["wheel_plant"] = EventTermCfg(
        func=wheel_plant,
        mode="reset",
        params={
            "w_start": _floats("XT_W33_W_START", "40,40"),
            "w_end": _floats("XT_W33_W_END", "33,35"),
            "ramp_iters": int(os.environ.get("XT_W33_RAMP", "450")),
            "steps_per_iter": int(os.environ.get("XT_W33_STEPS", "48")),
            "hedge_frac": float(os.environ.get("XT_W33_HEDGE", "0.15")),
            "hedge_range": _floats("XT_W33_HEDGE_RANGE", "35,40"),
            "d_frac": float(os.environ.get("XT_W33_D_FRAC", "0.3")),
            "n_frac": float(os.environ.get("XT_W33_N_FRAC", "0.3")),
            "mixed_q": _floats("XT_W33_MIXED_Q", "0.2,0.8"),
            "friction_range": _floats("XT_W33_FRICTION", "0.2,0.2"),
        },
    )
    if ROLL[0] > 0.0:
        cfg.events["wheel_rolling_dr"] = EventTermCfg(
            func=wheel_rolling_dr, mode="reset", params={"frac": ROLL[0], "rolling_range": (ROLL[1], ROLL[2])},
        )
    if W41_DR:
        cfg.events["leg_motor_dr"] = EventTermCfg(
            func=leg_motor_dr,
            mode="reset",
            params={
                "frac": float(os.environ.get("XT_W41_FRAC", "0.7")),
                "kp_range": _floats("XT_W41_KP", "0.75,1.2"),
                "kd_range": _floats("XT_W41_KD", "0.7,1.3"),
                "joint_spread": float(os.environ.get("XT_W41_SPREAD", "0.05")),
                "sag_frac": float(os.environ.get("XT_W41_SAG_FRAC", "0.5")),
                "sag_range": _floats("XT_W41_SAG", "0.85,0.95"),
                "tq_frac": float(os.environ.get("XT_W41_TQ_FRAC", "0.25")),
                "tq_range": _floats("XT_W41_TQ", "0.8,1.0"),
                "sag_tq_couple": float(os.environ.get("XT_W41_SAG_TQ", "0")),
            },
        )
        assert list(cfg.events)[-1] == "leg_motor_dr" and list(cfg.events).index("leg_motor_law") < list(cfg.events).index("wheel_plant")
        cfg.terminations["w41_dr_mask"] = TerminationTermCfg(func=_w41_dr_mask_term)
    if W41_KNEE_W > 0.0:
        cfg.rewards["w41_rear_knee"] = RewardTermCfg(func=_w41_rear_knee, weight=-W41_KNEE_W)
    if (SLOW_ONLY or LAG_SET or FLAT_LOADED) and "e_flat_mask" in cfg.terminations:
        cfg.terminations["e_flat_mask"] = dataclasses.replace(cfg.terminations["e_flat_mask"], func=_e_flat_slow_mask_term)
    return cfg


def w33_runner_cfg():
    cfg = arm21d2_runner_cfg()
    cfg.run_name = os.environ.get("XT_D2_RUN", "w33")
    return cfg

"""Plan 43 (5 Dec 2026): the next stage on the best d1b checkpoint (plans/rl_ownfast/43_*.md).

d1b's task (phase4_r33_env_cfg: r14d's task + the 33-35 rad/s wheel plant) plus, each switched by an env var (off by
default, so XT_R43 unset == Phase4-R33):
  XT_R43_DR=1        leg_motor_dr (plan 41: per-robot leg kp / kd, supply sag on legs and wheels, leg torque), applied
                     after leg_motor_law, _r1_motor and wheel_plant; writes kp from the nominal value, so on this task it
                     replaces _r1_motor's kp scale (randomised robots: XT_R43_KP range; reference robots: nominal).
                     Also writes the training-only flag extras["dr_mask"] for the trainer (rl/r43_bc.py).
  XT_R43_LAUNCH_W=w  launch nose-down hinge: on straight forward commands >= 2 m/s while the robot is still below
                     XT_R43_LAUNCH_FRAC x the command (the acceleration phase), cost clip((pitch_nd - thr) / scale, 0,
                     2)^2 with pitch_nd = asin(projected gravity x) (positive = nose down), thr = the robot's own
                     standing pitch (clamped 0-3.5 deg) + XT_R43_LAUNCH_THR deg (0.75), scale XT_R43_LAUNCH_SCALE deg
                     (2), weight ramped in over XT_R43_LAUNCH_RAMP updates (30).
  XT_R43_ROLL=frac,lo,hi   wheel rolling friction U(lo, hi) on a share frac of the robots (football field).
  With the launch hinge on, extras["launch_mask"] flags the launch window for the trainer (XT_R43_LAUNCH_BCW in
  rl/r43_bc.py): the copy to the anchor otherwise holds d1b's launch dip (round 1, update 100: dip unchanged).
  XT_R43_LAUNCH_COHORT=1 (plan 44)   dash launches: 40 % step from the reset, 60 % stand 1.5 s then step; dash goal
                     U(5.5, 7.2); dash share on flat tiles 0.35.
  Plan 46: XT_R43_LAUNCH_CMIN (window starts at this command), XT_R43_ACC_W (speed-fraction reward in the window),
                     XT_R43_CROUCH_W / _M (crouch no-regress hinge), XT_R43_SLIP_W (wheel-spin guard).
Network, actor observations, actions and the deploy contract are unchanged.
"""

from __future__ import annotations

import math
import os

import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import leg_motor_dr, wheel_rolling_dr

from .phase4_r33_env_cfg import r33_env_cfg
from .phase4_r9_env_cfg import r14_runner_cfg


def _floats(name: str, default: str) -> tuple[float, ...]:
    return tuple(float(v) for v in os.environ.get(name, default).split(","))


R43_DR = os.environ.get("XT_R43_DR", "0") == "1"
LAUNCH_W = float(os.environ.get("XT_R43_LAUNCH_W", "0"))
LAUNCH_THR = math.radians(float(os.environ.get("XT_R43_LAUNCH_THR", "0.75")))
LAUNCH_RAMP = int(os.environ.get("XT_R43_LAUNCH_RAMP", "30"))
LAUNCH_CAP = float(os.environ.get("XT_R43_LAUNCH_CAP", "2.0"))    # max excess in units of LAUNCH_SCALE (round 2: 1.0)
LAUNCH_SCALE = math.radians(float(os.environ.get("XT_R43_LAUNCH_SCALE", "2.0")))
LAUNCH_FRAC = float(os.environ.get("XT_R43_LAUNCH_FRAC", "0.85"))
LAUNCH_CMIN = float(os.environ.get("XT_R43_LAUNCH_CMIN", "2.0"))     # plan 46: 5.0
ACC_W = float(os.environ.get("XT_R43_ACC_W", "0"))                   # plan 46 acceleration (speed-fraction) reward
CROUCH_W = float(os.environ.get("XT_R43_CROUCH_W", "0"))             # plan 46 crouch no-regress hinge
CROUCH_M = float(os.environ.get("XT_R43_CROUCH_M", "0.04"))
SLIP_W = float(os.environ.get("XT_R43_SLIP_W", "0"))                 # plan 46 wheel-spin guard
ROLL = _floats("XT_R43_ROLL", "0,0.01,0.01")


def _r43_dr_mask_term(env):
    """Training-only flag for the copy loss: robots with randomised leg motors."""
    m = env.__dict__.get("_xt_dr_flag")
    env.extras["dr_mask"] = m.clone() if m is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _r43_launch_nose_down(env):
    """Hinge on nose-down pitch above the robot's own standing pitch + LAUNCH_THR during the acceleration phase.
    The standing reference is an EMA (about 0.2 s) of pitch while the command is zero, reset to the current pitch at the
    first step of an episode, clamped to [0, 3.5] deg so a pre-tilted stance cannot buy a free dip (agreed with Codex).
    Weight ramped in over LAUNCH_RAMP updates."""
    cmd = env.command_manager.get_term("twist").command
    data = env.scene["robot"].data
    vx = data.root_link_lin_vel_b[:, 0]
    p = torch.asin(data.projected_gravity_b[:, 0].clamp(-1.0, 1.0))
    ref = env.__dict__.get("_xt_r43_stand_pitch")
    if ref is None:
        ref = env._xt_r43_stand_pitch = p.clone()
    fresh = env.episode_length_buf <= 1
    standing = (cmd.abs().amax(dim=1) < 0.05) & ~fresh
    ref[fresh] = p[fresh]
    ref[standing] = ref[standing] + 0.1 * (p[standing] - ref[standing])
    thr = ref.clamp(0.0, math.radians(3.5)) + LAUNCH_THR
    launch = ((cmd[:, 0] >= LAUNCH_CMIN) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.1)
              & (vx < LAUNCH_FRAC * cmd[:, 0]) & ~fresh)
    cost = ((p - thr) / LAUNCH_SCALE).clamp(0.0, LAUNCH_CAP).square()
    clk = env.__dict__.setdefault("_xt_r43_clock", int(env.common_step_counter))
    a = min(1.0, max(0.0, (int(env.common_step_counter) - clk) / max(1, 48 * LAUNCH_RAMP)))
    cost = a * cost
    log = env.extras.setdefault("log", {})
    n = launch.float().sum().clamp_min(1.0)
    log["R43/launch_share"] = float(launch.float().mean())
    log["R43/launch_pitch_nd_deg"] = float(math.degrees(float((p * launch).sum() / n)))
    log["R43/launch_over_thr_share"] = float(((p > thr) & launch).float().sum() / n)
    log["R43/launch_ramp"] = a
    return torch.where(launch, cost, torch.zeros_like(cost))


def _r43_launch_mask_term(env):
    """Training-only flag for the copy loss: robots in the launch window (the same window as the launch hinge)."""
    cmd = env.command_manager.get_term("twist").command
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    m = ((cmd[:, 0] >= LAUNCH_CMIN) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.1)
         & (vx < LAUNCH_FRAC * cmd[:, 0]) & (env.episode_length_buf > 1))
    # held 0.2 s (10 policy steps) past the end of the hinge window (Codex round 2)
    hold = env.__dict__.get("_xt_r43_lhold")
    if hold is None:
        hold = env._xt_r43_lhold = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    hold[env.episode_length_buf <= 1] = 0
    hold.copy_(torch.where(m, torch.full_like(hold, 10), (hold - 1).clamp(min=0)))
    env.extras["launch_mask"] = m | (hold > 0)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _r46_window(env):
    """Acceleration window: straight forward command >= LAUNCH_CMIN, robot below LAUNCH_FRAC x the command."""
    cmd = env.command_manager.get_term("twist").command
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    w = ((cmd[:, 0] >= LAUNCH_CMIN) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.1)
         & (vx < LAUNCH_FRAC * cmd[:, 0]) & (env.episode_length_buf > 1))
    return w, cmd, vx


def _r46_accel(env):
    """Plan 46 (Codex-reviewed): in the acceleration window, reward clip(vx / command, 0, 1). Linear, so it keeps a
    gradient at large speed error (the exp tracking kernels saturate there); capped at 1, no bonus above."""
    w, cmd, vx = _r46_window(env)
    r = (vx / cmd[:, 0].clamp(min=1e-3)).clamp(0.0, 1.0)
    log = env.extras.setdefault("log", {})
    log["R46/window_share"] = float(w.float().mean())
    log["R46/window_vfrac"] = float((r * w).sum() / w.float().sum().clamp_min(1))
    return torch.where(w, r, torch.zeros_like(r))


def _r46_crouch(env):
    """No-regress hinge on the base sinking more than CROUCH_M below the robot's own standing height in the window
    (standing reference: EMA while the command is zero, reset at the episode start); flat tiles only."""
    from .phase4_arm20g_env_cfg import _flat_tile
    w, cmd, vx = _r46_window(env)
    h = env.scene["robot"].data.root_link_pos_w[:, 2]
    ref = env.__dict__.get("_xt_r46_stand_h")
    if ref is None:
        ref = env._xt_r46_stand_h = h.clone()
    fresh = env.episode_length_buf <= 1
    standing = (cmd.abs().amax(dim=1) < 0.05) & ~fresh
    ref[fresh] = h[fresh]
    ref[standing] = ref[standing] + 0.1 * (h[standing] - ref[standing])
    drop = ref - h
    cost = ((drop - CROUCH_M) / 0.02).clamp(0.0, 1.0).square()
    on = w & _flat_tile(env)
    log = env.extras.setdefault("log", {})
    log["R46/crouch_over_share"] = float(((drop > CROUCH_M) & on).float().sum() / on.float().sum().clamp_min(1))
    return torch.where(on, cost, torch.zeros_like(cost))


def _r46_slip(env):
    """Wheel-spin guard (Codex): in the window, penalise the mean wheel rim speed exceeding the body speed by more than
    25 % (spinning without traction)."""
    w, cmd, vx = _r46_window(env)
    data = env.scene["robot"].data
    wid = env.__dict__.get("_xt_r46_wid")
    if wid is None:
        wid = env._xt_r46_wid = env.scene["robot"].find_joints([f"{l}_wheel_joint" for l in ("FL", "FR", "RL", "RR")],
                                                                 preserve_order=True)[0]
    rim = data.joint_vel[:, wid].mean(dim=1) * 0.086
    sl = (rim - vx) / vx.abs().clamp(min=1.0)
    cost = ((sl - 0.25) / 0.25).clamp(0.0, 2.0).square()
    return torch.where(w, cost, torch.zeros_like(cost))


def r43_env_cfg(play: bool = False):
    cfg = r33_env_cfg(play)
    if play:
        return cfg
    if os.environ.get("XT_R43_LAUNCH_COHORT", "0") == "1":
        # plan 44: the hardware / evaluation launch (settled stand, then a step to the goal) as a dash profile. Profile 2
        # (rolling launch) with roll speed 0 holds a zero command for roll_ramp + roll_hold seconds, then ramps to the
        # goal over dash_ramp_s (one control step = a step); profile 0 is the old step from the reset.
        t = cfg.commands["twist"]
        t.dash_profile_probs = _floats("XT_R43_LAUNCH_PROBS", "0.4,0.0,0.6")
        t.dash_roll_v = 0.0
        t.dash_roll_ramp_s = 0.5
        t.dash_roll_hold_s = float(os.environ.get("XT_R43_LAUNCH_HOLD", "1.0"))
        t.dash_ramp_s = 0.02
        t.dash_range = _floats("XT_R43_DASH_RANGE", "5.5,7.2")
        fr = dict(t.dash_frac_by_terrain)
        fr["flat"] = float(os.environ.get("XT_R43_DASH_FLAT", "0.35"))
        t.dash_frac_by_terrain = fr
    if R43_DR:
        cfg.events["leg_motor_dr"] = EventTermCfg(
            func=leg_motor_dr,
            mode="reset",
            params={
                "frac": float(os.environ.get("XT_R43_FRAC", "0.7")),
                "kp_range": _floats("XT_R43_KP", "0.75,1.2"),
                "kd_range": _floats("XT_R43_KD", "0.7,1.3"),
                "joint_spread": float(os.environ.get("XT_R43_SPREAD", "0.05")),
                "sag_frac": float(os.environ.get("XT_R43_SAG_FRAC", "0.5")),
                "sag_range": _floats("XT_R43_SAG", "0.85,0.95"),
                "tq_frac": float(os.environ.get("XT_R43_TQ_FRAC", "0.25")),
                "tq_range": _floats("XT_R43_TQ", "0.8,1.0"),
                "deep_sag_frac": float(os.environ.get("XT_R43_DEEP_FRAC", "0")),
                "deep_sag_range": _floats("XT_R43_DEEP", "0.7,0.8"),
            },
        )
        ev = list(cfg.events)
        assert ev[-1] == "leg_motor_dr", ev                    # after leg_motor_law, r1_motor and wheel_plant
        assert all(ev.index(k) < ev.index("leg_motor_dr") for k in ("leg_motor_law", "r1_motor", "wheel_plant")), ev
        cfg.terminations["r43_dr_mask"] = TerminationTermCfg(func=_r43_dr_mask_term)
    if ROLL[0] > 0.0:
        cfg.events["wheel_rolling_dr"] = EventTermCfg(
            func=wheel_rolling_dr, mode="reset",
            params={"frac": ROLL[0], "rolling_range": (ROLL[1], ROLL[2])},
        )
    if ACC_W > 0.0:
        cfg.rewards["r46_accel"] = RewardTermCfg(func=_r46_accel, weight=ACC_W)
    if CROUCH_W > 0.0:
        cfg.rewards["r46_crouch"] = RewardTermCfg(func=_r46_crouch, weight=-CROUCH_W)
    if SLIP_W > 0.0:
        cfg.rewards["r46_slip"] = RewardTermCfg(func=_r46_slip, weight=-SLIP_W)
    if LAUNCH_W > 0.0:
        cfg.rewards["r43_launch_nose_down"] = RewardTermCfg(func=_r43_launch_nose_down, weight=-LAUNCH_W)
        cfg.terminations["r43_launch_mask"] = TerminationTermCfg(func=_r43_launch_mask_term)
    return cfg


def r43_runner_cfg():
    cfg = r14_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r43_bc:R43BCPPO"
    cfg.run_name = os.environ.get("XT_R43_RUN", "r43")
    return cfg

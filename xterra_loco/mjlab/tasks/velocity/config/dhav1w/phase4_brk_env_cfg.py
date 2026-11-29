"""Phase4-BRK (29 Nov, Rith + Claude): Stage 2 of docs/speed_plan_s3d_2270_claude.md, "recover braking reserve",
on top of s3d @2270 (Soumil, p2 @2160 lineage). Simulation-only recovery arm; release still needs full qualification.

Why: under the judges' final law (measured leg curve, braking = the motoring curve flipped) s3d drives a leg joint
to its position stop in every stop tested (4.6-6.0 m/s) and, with 20-30 ms delay, at every steady command >= 4.6 m/s;
its rear knee reaches 16.9 rad/s against a 12.17 rad/s zero-torque speed (analysis/s3d_2270_eval/legal_sweep).

What this arm changes (one lever: braking reserve), everything else = s3d's own Stab2 env:
  * leg law = the judges' final law in every env (measured_frac 1, exact 0, braking flipped: brake_range (0, 0)).
  * leg actuator delay 1-6 physics steps (5-30 ms) instead of 1-4, so the policy meets the delays it fails at.
  * stop lane: BRK_STOP_FRAC of flat, unloaded envs get a straight 4.0-6.0 m/s command that drops to 0 after
    3-6 s (held to the episode end), so stopping from speed is practised every episode.
  * three costs on all envs, under the judges' curve (tau_j(w) = min(38.71, 53.34 - 0.9759|w| - 0.04997 w^2),
    knee 2 tau_j(2w), the same bound for braking):
      brk_knee_speed  : ((|w_knee| - 11.0) / 1.17)^2, clamped at 4  (zero torque at 12.17 rad/s)
      brk_stop_margin : ((0.10 - margin) / 0.10)^2, clamped at 4, margin = distance of each leg joint to its stop
      brk_brake_sat   : ((u - 0.90) / 0.10)^2 while braking, u = |tau| / tau_j(w), clamped at 4
  * stability lock: frozen s3d (the warm start) anchors every row OUTSIDE the band; the band (free to change) is
    the stop lane plus flat, unloaded, straight rows commanded >= 4.0 m/s.
"""
from __future__ import annotations

import dataclasses
import os

import torch
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_stab_env_cfg import _stab2_env_cfg, phase4_stab_tasks

STOP_FRAC = float(os.environ.get("BRK_STOP_FRAC", "0.3"))
STOP_V, STOP_T = (4.0, 6.0), (3.0, 6.0)
BAND_LO = 4.0
MAX_LAG = int(os.environ.get("BRK_MAX_LAG", "6"))
W_KNEE, W_MARGIN, W_BRAKE = (float(os.environ.get(k, d)) for k, d in
                             (("BRK_W_KNEE", "1.0"), ("BRK_W_MARGIN", "2.0"), ("BRK_W_BRAKE", "0.5")))
# hard position ranges (dhav1w.xml classes): abduction / hip(thigh) / knee
RANGES = {"hip": (-0.8378, 0.8378), "thigh": (-1.7169, 2.5758), "calf": (-2.80, -0.86)}


def _st(env):
    s = getattr(env, "_xt_brk", None)
    if s is None:
        n, d = env.num_envs, env.device
        s = env._xt_brk = {"stop": torch.zeros(n, dtype=torch.bool, device=d),
                           "t_stop": torch.zeros(n, device=d),
                           "acc": torch.zeros(4, device=d)}
    return s


def _leg_ids(asset):
    """(ids, kind) per leg joint in asset order; kind 0 hip, 1 thigh, 2 calf."""
    ids, kinds, lo, hi = [], [], [], []
    for i, name in enumerate(asset.joint_names):
        for k, key in enumerate(("hip", "thigh", "calf")):
            if name.endswith(f"_{key}_joint"):
                ids.append(i); kinds.append(k); lo.append(RANGES[key][0]); hi.append(RANGES[key][1])
    d = asset.data.joint_pos.device
    return (torch.tensor(ids, device=d), torch.tensor(kinds, device=d),
            torch.tensor(lo, device=d), torch.tensor(hi, device=d))


def _cache(env):
    c = getattr(env, "_xt_brk_ids", None)
    if c is None:
        c = env._xt_brk_ids = _leg_ids(env.scene["robot"])
    return c


def _tau_j(w, knee):
    """judges' curve, joint side; knee: 2 tau(2w). Same bound for braking (flipped)."""
    w = w.abs() * torch.where(knee, 2.0, 1.0)
    t = torch.clamp(torch.minimum(torch.full_like(w, 38.71), 53.34 - 0.9759 * w - 0.04997 * w * w), min=0.0)
    return t * torch.where(knee, 2.0, 1.0)


def _flat_unloaded(cmd, e, ids):
    ok = torch.ones(ids.numel(), dtype=torch.bool, device=cmd.device)
    if hasattr(cmd, "current_tiles") and hasattr(cmd, "flat_col"):
        _, col = cmd.current_tiles()
        ok &= col[ids] == cmd.flat_col
    loaded = getattr(e, "_xt_loaded", None)
    if loaded is not None:
        ok &= ~loaded[ids]
    f = getattr(cmd, "is_standing_env", None)
    if f is not None:
        ok &= ~f[ids]
    return ok


def _cmd_cfg(base_cfg):
    Base = type(base_cfg)

    @dataclasses.dataclass(kw_only=True)
    class BrkCmdCfg(Base):
        def build(self, env):
            cmd = super().build(env)
            orig = cmd._resample_command

            def resample(env_ids):
                orig(env_ids)
                if env_ids.numel() == 0:
                    return
                e = cmd._env
                st = _st(e)
                st["stop"][env_ids] = False
                sel = _flat_unloaded(cmd, e, env_ids) & (torch.rand(env_ids.numel(), device=cmd.device) < STOP_FRAC)
                ids = env_ids[sel]
                if ids.numel() == 0:
                    return
                v = STOP_V[0] + torch.rand(ids.numel(), device=cmd.device) * (STOP_V[1] - STOP_V[0])
                cmd.vel_command_b[ids, 0] = v
                cmd.vel_command_b[ids, 1:] = 0.0
                if hasattr(cmd, "vel_command_w"):
                    cmd.vel_command_w[ids] = cmd.vel_command_b[ids]
                for name in ("is_heading_env", "is_world_env", "is_atcap_env", "is_sprint_env", "is_dash_env"):
                    g = getattr(cmd, name, None)
                    if g is not None:
                        g[ids] = False
                cmd.time_left[ids] = 1e3                      # held to the episode end (the stop is set below)
                now = e.episode_length_buf[ids].float() * e.step_dt
                st["t_stop"][ids] = now + STOP_T[0] + torch.rand(ids.numel(), device=cmd.device) * (STOP_T[1] - STOP_T[0])
                st["stop"][ids] = True

            cmd._resample_command = resample
            return cmd

    return BrkCmdCfg(**vars(base_cfg))


def _band_and_stop(env):
    """Applies the stop (command -> 0 after t_stop) and publishes the stability-lock mask. Terminates nothing."""
    st = _st(env)
    cmdt = env.command_manager.get_term("twist")
    t = env.episode_length_buf.float() * env.step_dt
    go = st["stop"] & (t >= st["t_stop"])
    if go.any():
        cmdt.vel_command_b[go] = 0.0
        if hasattr(cmdt, "vel_command_w"):
            cmdt.vel_command_w[go] = 0.0
    c3 = env.command_manager.get_command("twist")
    straight = (c3[:, 1].abs() < 0.05) & (c3[:, 2].abs() < 0.05)
    band = straight & (c3[:, 0] >= BAND_LO)
    loaded = getattr(env, "_xt_loaded", None)
    if loaded is not None:
        band &= ~loaded
    if hasattr(cmdt, "current_tiles") and hasattr(cmdt, "flat_col"):
        _, col = cmdt.current_tiles()
        band &= col == cmdt.flat_col
    band |= st["stop"]
    env.extras["anchor2_mask"] = ~band
    st["acc"][0] += band.float().sum(); st["acc"][1] += float(env.num_envs)
    return torch.zeros_like(band)


def _knee_speed(env):
    ids, kind, _, _ = _cache(env)
    w = env.scene["robot"].data.joint_vel[:, ids]
    x = ((w.abs() - 11.0) / 1.17).clamp(min=0.0, max=2.0).square()
    return (x * (kind == 2).float()).sum(dim=1)


def _stop_margin(env):
    ids, _, lo, hi = _cache(env)
    q = env.scene["robot"].data.joint_pos[:, ids]
    m = torch.minimum(q - lo, hi - q)
    st = _st(env)
    st["acc"][2] += (m.min(dim=1).values < 0.05).float().sum()
    return ((0.10 - m) / 0.10).clamp(min=0.0, max=2.0).square().sum(dim=1)


def _brake_sat(env):
    ids, kind, _, _ = _cache(env)
    a = env.scene["robot"].data
    w, tau = a.joint_vel[:, ids], a.qfrc_actuator[:, ids]
    bound = _tau_j(w, (kind == 2).unsqueeze(0).expand_as(w)).clamp(min=1e-3)
    u = (tau.abs() / bound).clamp(max=1.0)
    braking = (tau * w) < 0
    st = _st(env)
    st["acc"][3] += ((u >= 0.95) & braking).float().sum()
    return (((u - 0.90) / 0.10).clamp(min=0.0, max=2.0).square() * braking.float()).sum(dim=1)


def _stats(env, env_ids):
    st = _st(env)
    n_band, n_all, n_margin, n_brk = (float(v) for v in st["acc"])
    st["acc"].zero_()
    return {"band_frac": n_band / max(n_all, 1.0), "margin_lt_005_frac": n_margin / max(n_all, 1.0),
            "brake_sat_per_env_step": n_brk / max(n_all, 1.0)}


def _more_delay(cfg):
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = []
    for a in art.actuators:
        if hasattr(a, "delay_max_lag") and any(k in str(getattr(a, "target_names_expr", "")) for k in ("hip", "thigh", "calf")):
            a = dataclasses.replace(a, delay_max_lag=max(a.delay_max_lag, MAX_LAG))
        acts.append(a)
    robot.articulation = dataclasses.replace(art, actuators=tuple(acts))


def brk_env_cfg(play: bool = False):
    cfg = _stab2_env_cfg(play)
    if play:
        return cfg
    law = cfg.events["leg_motor_law"].params          # judges' final law (29 Nov)
    law["measured_frac"], law["exact_frac"], law["brake_range"] = 1.0, 0.0, (0.0, 0.0)
    _more_delay(cfg)
    cfg.commands["twist"] = _cmd_cfg(cfg.commands["twist"])
    cfg.terminations["anchor2_mask"] = TerminationTermCfg(func=_band_and_stop)
    cfg.rewards["brk_knee_speed"] = RewardTermCfg(func=_knee_speed, weight=-W_KNEE)
    cfg.rewards["brk_stop_margin"] = RewardTermCfg(func=_stop_margin, weight=-W_MARGIN)
    cfg.rewards["brk_brake_sat"] = RewardTermCfg(func=_brake_sat, weight=-W_BRAKE)
    cfg.curriculum["brk_stats"] = CurriculumTermCfg(func=_stats)
    return cfg


def brk_runner_cfg():
    rl_fn = dict((s, r) for s, _, r in phase4_stab_tasks())["Stab2"]
    cfg = rl_fn()
    cfg.run_name = "brk_b1"
    cfg.save_interval = 50
    cfg.algorithm.anchor_lambda = 0.5
    cfg.algorithm.anchor_lambda_end = 0.5
    cfg.algorithm.anchor2_mask_key = "anchor2_mask"
    cfg.algorithm.anchor2_learning_rate = 1e-5
    cfg.algorithm.estimator_learning_rate = 0.0
    return cfg

"""Arm21Y (26 Nov, the team lead + ChatGPT Round 92): turn in place by STEPPING, not by skid-steering.

The team lead: for (0, 0, wz) the robot must stay on its spot and rotate by lifting and placing its legs; the current turn
(W3B-587: loaded wheels scrubbed sideways at 0.16 m/s, 0.4 m/s drift in a circle, 10 deg roll at friction 1.5) could
tip it on a high-friction floor. Wheel-lock test (26 Nov): W3B with zero wheel commands turns as fast with the same
scrub, so the turn comes from the legs twisting the trunk over loaded wheels.

PPO fine-tune of W3B-587 with a joint "stay W3B" BC loss on every non-yaw sample (rl/joint_bc.py). Env = W3B's env
(Arm21W2A: Arm20g + the 2.5-5.5 m/s held lane) plus:

Yaw-in-place lane: at a resample, 80 % of the non-dash, non-standing envs on FLAT tiles (payload allowed) and, after
~50 actor updates, 50 % of those on random_rough tiles get (0, 0, wz), |wz| ~ U(0.3, 1.0) either sign, held U(4, 8) s,
no heading control. Friction stays the env's U(0.25, 1.5).

Yaw gate G = clip((0.15 - |v_cmd|) / 0.10, 0, 1) * clip((|wz_cmd| - 0.15) / 0.15, 0, 1)  (twist_target command).

Y1a (all terms x G; the original terms are unchanged where G = 0):
  wheel_air_dwell     (1 - G) * original + G * sum_i clip((t_air_i - 0.30) / 0.15, 0, 1)     (swings to 0.30 s free)
  joint_pos_penalty, wheel_contact_cycles   x (1 - 0.8 G)
  y_scrub   -0.6  sum_i w_i min(|v_lat,i| / 0.20, 3),  w_i = clip(F_z,i / mg, 0, 1), v_lat = axle-site speed along base y
  y_drift   -0.6  min(|v_xy| / 0.30, 3)
  y_support -1.0  max(0, 2 - N_contact)            (debounced contacts)
Y1b = Y1a + productive-step event bonus at each valid touchdown (weight 2.0: the manager multiplies by dt = 0.02, so a
  perfect step is worth 0.04):
  Q = Q_place Q_clear Q_dur Q_prev Q_yaw, per wheel
  Q_place = clip(d_tan / d_ref, 0, 1),  d_tan = (p_TD - p_LO) . t_hat in the trunk frame (xy),
            t_hat = sgn(wz) [-y_nom, x_nom] / |p_nom|,  d_ref = clip(|wz| |p_nom| 0.4 s, 0.02, 0.15)
  Q_clear = clip(max swing height above lift-off / 0.03, 0, 1)
  Q_dur   = clip((T_sw - 0.10) / 0.05, 0, 1) clip((0.50 - T_sw) / 0.10, 0, 1)      (full credit 0.15-0.40 s)
  Q_prev  = clip((T_stance_before - 0.05) / 0.05, 0, 1)
  Q_yaw   = clip(sgn(wz_cmd) wz_f / (0.8 |wz_cmd|), 0, 1),  wz_f = 0.2 s EMA of the trunk yaw rate
Y0 (control) = lane + joint BC, original rewards. Every arm computes and logs the same Y quantities (y_monitor, weight
~0, returns 0), so the three are compared on identical diagnostics.
"""
import dataclasses
import math
import os

import torch
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .phase4_arm20a_env_cfg import _standing
from .phase4_arm21_env_cfg import TC_LANE, _t2_cmd_class, arm21_runner_cfg, arm21w2a_env_cfg

Y_FRAC_FLAT = float(os.environ.get("XT_Y_FLAT", 0.8))
Y_FRAC_ROUGH = float(os.environ.get("XT_Y_ROUGH", 0.5))
Y_WZ, Y_HOLD = (0.3, 1.0), (4.0, 8.0)
Y_ROUGH_AFTER_STEPS = int(os.environ.get("XT_Y_ROUGH_AFTER", 60 * 48))   # rough-tile lane after ~50 actor updates
MG = 224.3                                            # standing wheel-load sum (evaluator, unloaded)
NOM_X = (0.229, 0.229, -0.308, -0.308)                # sensor / site order FL, FR, RL, RR
NOM_Y = (0.1976, -0.1976, 0.1976, -0.1976)
SITES = ("FL_axle", "FR_axle", "RL_axle", "RR_axle")
W_SCRUB, W_DRIFT, W_SUP, W_STEP = 0.6, 0.6, 1.0, 2.0
AIR_FREE, AIR_RAMP, RELAX_JP = 0.30, 0.15, 0.8
T_REF, D_MIN, D_MAX, CLEAR = 0.4, 0.02, 0.15, 0.03
WZ_EMA = 1.0 - math.exp(-0.02 / 0.2)
DEBOUNCE, F_ON = 2, 1.0


def yaw_gate(cmd):
    v = cmd[:, :2].norm(dim=1)
    return ((0.15 - v) / 0.10).clamp(0.0, 1.0) * ((cmd[:, 2].abs() - 0.15) / 0.15).clamp(0.0, 1.0)


def _gate(env):
    return yaw_gate(env.command_manager.get_command("twist_target"))


def _stat(env, key, mask, value):
    s = env.__dict__.setdefault("_xt_y_sum", {})
    a = s.get(key)
    if a is None:
        a = s[key] = torch.zeros(2, device=value.device)
    a += torch.stack((mask.sum().float(), torch.where(mask, value, torch.zeros_like(value)).sum()))


def step_quality(d_tan, d_ref, clear, t_sw, t_prev, q_yaw):
    q_place = (d_tan / d_ref).clamp(0.0, 1.0)
    q_clear = (clear / CLEAR).clamp(0.0, 1.0)
    q_dur = ((t_sw - 0.10) / 0.05).clamp(0.0, 1.0) * ((0.50 - t_sw) / 0.10).clamp(0.0, 1.0)
    q_prev = ((t_prev - 0.05) / 0.05).clamp(0.0, 1.0)
    return q_place * q_clear * q_dur * q_prev * q_yaw, (q_place, q_clear, q_dur, q_prev)


class _YState:
    def __init__(self, env):
        n, d = env.num_envs, env.device
        self.contact = torch.ones(n, 4, dtype=torch.bool, device=d)
        self.flip = torch.zeros(n, 4, dtype=torch.long, device=d)
        self.t_air = torch.zeros(n, 4, device=d)
        self.t_con = torch.zeros(n, 4, device=d)
        self.t_prev = torch.zeros(n, 4, device=d)
        self.p_lo = torch.zeros(n, 4, 2, device=d)
        self.z_lo = torch.zeros(n, 4, device=d)
        self.z_max = torch.zeros(n, 4, device=d)
        self.wz_f = torch.zeros(n, device=d)
        self.step = -1
        self.out = {}
        robot = env.scene["robot"]
        self.site_ids = [robot.site_names.index(s) for s in SITES]
        nx = torch.tensor(NOM_X, device=d)
        ny = torch.tensor(NOM_Y, device=d)
        self.pnorm = torch.sqrt(nx * nx + ny * ny)
        self.nom = torch.stack((nx, ny), dim=1)                                  # [4, 2]
        self.tan = torch.stack((-ny, nx), dim=1) / self.pnorm[:, None]          # CCW tangent, [4, 2]


def _y_update(env):
    """Once per env step: debounced contacts, swing bookkeeping, step events, scrub / drift / support / air costs."""
    st = getattr(env, "_xt_y", None)
    if st is None:
        st = env._xt_y = _YState(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    dt = env.step_dt
    robot = env.scene["robot"]
    data = robot.data
    sensor = env.scene["wheels_ground_contact"]
    n = env.num_envs
    fh = sensor.data.force_history
    raw = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > F_ON                      # [n, 4]
    fz = sensor.data.force.view(n, -1, 3)[:, :, 2].abs()
    cmd = env.command_manager.get_command("twist_target")
    g = yaw_gate(cmd)
    fresh = (env.episode_length_buf <= 1)
    # trunk-frame wheel positions and velocities (axle sites)
    pos_w = data.site_pos_w[:, st.site_ids]
    vel_w = data.site_lin_vel_w[:, st.site_ids]
    q = data.root_link_quat_w[:, None, :].expand(n, 4, 4).reshape(-1, 4)
    p_b = quat_apply_inverse(q, (pos_w - data.root_link_pos_w[:, None, :]).reshape(-1, 3)).view(n, 4, 3)
    v_b = quat_apply_inverse(q, vel_w.reshape(-1, 3)).view(n, 4, 3)
    z = pos_w[..., 2]
    wz = data.root_link_ang_vel_b[:, 2]
    st.wz_f.copy_(torch.where(fresh, wz, st.wz_f + WZ_EMA * (wz - st.wz_f)))
    # debounce: the state flips after DEBOUNCE consecutive disagreeing samples
    dis = raw != st.contact
    st.flip.copy_(torch.where(dis, st.flip + 1, torch.zeros_like(st.flip)))
    flip = st.flip >= DEBOUNCE
    new = torch.where(flip, ~st.contact, st.contact)
    st.flip.masked_fill_(flip, 0)
    lift = st.contact & ~new
    land = ~st.contact & new
    # touchdown quality (uses the swing that just ended)
    wz_c = cmd[:, 2]
    sgn = torch.sign(wz_c)[:, None]
    d_tan = ((p_b[..., :2] - st.p_lo) * st.tan[None]).sum(-1) * sgn
    d_ref = (wz_c.abs()[:, None] * st.pnorm[None] * T_REF).clamp(D_MIN, D_MAX)
    q_yaw = ((sgn[:, 0] * st.wz_f) / (0.8 * wz_c.abs()).clamp_min(1e-3)).clamp(0.0, 1.0)
    qual, parts = step_quality(d_tan, d_ref, st.z_max - st.z_lo, st.t_air, st.t_prev, q_yaw[:, None])
    ok = land & (g[:, None] > 0) & ~fresh[:, None]
    event = torch.where(ok, qual, torch.zeros_like(qual)) * g[:, None]
    # Y2 (ChatGPT Round 93, Route A): additive touchdown terms, no product of skills
    q_air = ((st.t_air - 0.06) / 0.14).clamp(0.0, 1.0) * ((0.45 - st.t_air) / 0.15).clamp(0.0, 1.0)
    air_ev = (torch.where(ok, q_air, torch.zeros_like(q_air)) * g[:, None]).sum(1)
    ang = (wz_c * 0.5 * T_REF)[:, None]
    nx, ny = st.nom[:, 0][None], st.nom[:, 1][None]
    px_t = torch.cos(ang) * nx - torch.sin(ang) * ny
    py_t = torch.sin(ang) * nx + torch.cos(ang) * ny
    q_td = torch.exp(-((p_b[..., 0] - px_t) ** 2 + (p_b[..., 1] - py_t) ** 2) / 0.05 ** 2)
    q_place = (0.7 * parts[0] + 0.3 * q_td)
    place_ev = (torch.where(ok & (st.t_air >= 0.10), q_place, torch.zeros_like(q_place)) * g[:, None]).sum(1)
    # bookkeeping
    st.t_prev.copy_(torch.where(lift, st.t_con, st.t_prev))
    st.p_lo.copy_(torch.where(lift[..., None], p_b[..., :2], st.p_lo))
    st.z_lo.copy_(torch.where(lift, z, st.z_lo))
    st.z_max.copy_(torch.where(lift, z, torch.maximum(st.z_max, z)))
    st.t_air.copy_(torch.where(new, torch.zeros_like(st.t_air), torch.where(lift, torch.full_like(st.t_air, dt),
                                                                             st.t_air + dt)))
    st.t_con.copy_(torch.where(new, torch.where(land, torch.full_like(st.t_con, dt), st.t_con + dt),
                               torch.zeros_like(st.t_con)))
    st.contact.copy_(new)
    # reset on a fresh episode
    f2 = fresh[:, None]
    st.contact.copy_(torch.where(f2, raw, st.contact))
    for t in (st.t_air, st.t_con, st.t_prev):
        t.masked_fill_(f2, 0.0)
    st.flip.masked_fill_(f2, 0)
    # costs
    w = (fz / MG).clamp(0.0, 1.0) * raw.float()
    lat = v_b[..., 1].abs()
    scrub = (w * (lat / 0.20).clamp(max=3.0)).sum(1)
    vxy = data.root_link_lin_vel_b[:, :2].norm(dim=1)
    drift = (vxy / 0.30).clamp(max=3.0)
    n_con = st.contact.float().sum(1)
    support = (2.0 - n_con).clamp(min=0.0)
    air = ((st.t_air - AIR_FREE) / AIR_RAMP).clamp(0.0, 1.0).sum(1)
    up = ~st.contact
    h = (z - st.z_lo).clamp(min=0.0) * up.float()
    clear = g * (0.5 * (h / 0.05).clamp(0.0, 1.0).sum(1)).clamp(max=1.0)
    c_ = st.contact
    sync = g * ((c_[:, 0] == c_[:, 3]) & (c_[:, 1] == c_[:, 2]) & (c_[:, 0] != c_[:, 1])).float()
    st.out = dict(g=g, scrub=g * scrub, drift=g * drift, support=g * support, air=air, step=event.sum(1),
                  clear=clear, air_ev=air_ev, sync=sync, place=place_ev)
    # diagnostics on lane samples (G > 0.5, not fresh)
    m = (g > 0.5) & ~fresh
    allm = torch.ones_like(m)
    _stat(env, "lane_frac", allm, m.float())
    _stat(env, "yaw_track", m, (wz * torch.sign(wz_c)) / wz_c.abs().clamp_min(1e-3))
    _stat(env, "vxy", m, vxy)
    _stat(env, "scrub_ms", m, (raw.float() * lat).sum(1) / raw.float().sum(1).clamp_min(1.0))
    _stat(env, "scrub_cost", m, scrub)
    _stat(env, "support_lt2", m, (n_con < 2).float())
    _stat(env, "n_contact", m, n_con)
    _stat(env, "liftoffs_per_s_wheel", m, lift.float().sum(1) / (4 * dt))
    _stat(env, "touchdowns_valid_per_s", m, (event > 0).float().sum(1) / dt)
    _stat(env, "step_q_mean", m & land.any(1), (qual * land).sum(1) / land.float().sum(1).clamp_min(1.0))
    names = ("place", "clear", "dur", "prev")
    for k, p in zip(names, parts):
        _stat(env, f"step_q_{k}", m & land.any(1), (p * land).sum(1) / land.float().sum(1).clamp_min(1.0))
    _stat(env, "air_share", m, (~st.contact).float().mean(1))
    roll = torch.asin(data.projected_gravity_b[:, 1].clamp(-1.0, 1.0)).abs() * 57.2958
    _stat(env, "roll_deg", m, roll)
    _stat(env, "y2_clear", m, clear)
    _stat(env, "y2_sync", m, sync)
    _stat(env, "y2_air_ev_per_s", m, air_ev / dt)
    _stat(env, "y2_place_ev_per_s", m, place_ev / dt)
    _stat(env, "y2_hmax_mm", m, 1000 * h.max(1)[0])
    return st.out


def _y_monitor(env):
    _y_update(env)
    return torch.zeros(env.num_envs, device=env.device)


def _y_scrub(env):
    return _y_update(env)["scrub"]


def _y_drift(env):
    return _y_update(env)["drift"]


def _y_support(env):
    return _y_update(env)["support"]


def _y_step(env):
    return _y_update(env)["step"]


def _y_clear(env):
    return _y_update(env)["clear"]


def _y_air_ev(env):
    return _y_update(env)["air_ev"]


def _y_sync(env):
    return _y_update(env)["sync"]


def _y_place(env):
    return _y_update(env)["place"]


def _gated_air(orig):
    def f(env, **kw):
        g = _gate(env)
        return (1.0 - g) * orig(env, **kw) + g * _y_update(env)["air"]
    return f


def _relaxed(orig, k=RELAX_JP):
    def f(env, **kw):
        return orig(env, **kw) * (1.0 - k * _gate(env))
    return f


def _y_stats(env, env_ids):
    out = {}
    for key, a in getattr(env, "_xt_y_sum", {}).items():
        n, total = (float(v) for v in a)
        if n > 0:
            out[f"y_{key}"] = total / n
        a.zero_()
    return out


def _lane_cfg():
    """Command cfg: W3B's T2 lane class, then the yaw-in-place lane on top (subclass of the built command)."""
    from dataclasses import dataclass

    T2Cfg = _t2_cmd_class(TC_LANE)

    @dataclass(kw_only=True)
    class Arm21YCommandCfg(T2Cfg):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class Arm21YCommand(cls):
                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    if env_ids.numel() == 0:
                        return
                    e = self._env
                    _, col = self.current_tiles()
                    free = ~self.is_dash_env[env_ids] & ~self.is_standing_env[env_ids]
                    c = col[env_ids]
                    flat = (c == self.flat_col) & free
                    rough = (c == self.cfg.dash_terrains.index("random_rough")) & free
                    p = torch.where(flat, Y_FRAC_FLAT, 0.0)
                    if e.common_step_counter >= Y_ROUGH_AFTER_STEPS:
                        p = torch.where(rough, Y_FRAC_ROUGH, p)
                    sel = torch.rand(env_ids.numel(), device=self.device) < p
                    cnt = e.__dict__.setdefault("_xt_y_lane_n", torch.zeros(5, device=e.device))
                    cnt += torch.stack((sel.sum().float(), flat.sum().float(), torch.tensor(float(env_ids.numel()),
                                                                                            device=e.device),
                                        rough.sum().float(), (sel & rough).sum().float()))
                    ids = env_ids[sel]
                    if ids.numel() == 0:
                        return
                    u = torch.rand(ids.numel(), device=self.device)
                    s = torch.where(torch.rand(ids.numel(), device=self.device) < 0.5, -1.0, 1.0)
                    self.vel_command_b[ids, :2] = 0.0
                    self.vel_command_b[ids, 2] = s * (Y_WZ[0] + u * (Y_WZ[1] - Y_WZ[0]))
                    self.vel_command_w[ids] = self.vel_command_b[ids]
                    self.is_heading_env[ids] = False
                    self.is_world_env[ids] = False
                    for flag in ("is_atcap_env", "is_sprint_env"):
                        f = getattr(self, flag, None)
                        if f is not None:
                            f[ids] = False
                    self.time_left[ids] = Y_HOLD[0] + torch.rand(ids.numel(), device=self.device) * (Y_HOLD[1] - Y_HOLD[0])

            cmd.__class__ = Arm21YCommand
            return cmd

    return Arm21YCommandCfg


def _y_lane_stats(env, env_ids):
    out = _y_stats(env, env_ids)
    c = getattr(env, "_xt_y_lane_n", None)
    if c is not None and float(c[2]) > 0:
        out["y_lane_pick_share_of_resamples"] = float(c[0] / c[2])
        out["y_lane_flat_eligible_share"] = float(c[1] / c[2])
        out["y_lane_rough_eligible_share"] = float(c[3] / c[2])
        out["y_lane_rough_pick_share"] = float(c[4] / c[2])
        c.zero_()
    tw = env.command_manager.get_command("twist")
    out["y_lane_now_frac"] = float((yaw_gate(tw) > 0.5).float().mean())
    return out


def _base(play):
    cfg = arm21w2a_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _lane_cfg()(**vars(cfg.commands["twist"]))
    cfg.rewards["y_monitor"] = RewardTermCfg(func=_y_monitor, weight=1e-6)
    cfg.curriculum["y_stats"] = CurriculumTermCfg(func=_y_lane_stats)
    return cfg


def arm21y0_env_cfg(play=False):
    """Y0 control: W3B env + yaw-in-place lane, original rewards (joint BC in the runner)."""
    return _base(play)


def arm21y1a_env_cfg(play=False):
    cfg = _base(play)
    if play:
        return cfg
    r = cfg.rewards
    r["wheel_air_dwell"] = dataclasses.replace(r["wheel_air_dwell"], func=_gated_air(r["wheel_air_dwell"].func))
    r["joint_pos_penalty"] = dataclasses.replace(r["joint_pos_penalty"], func=_relaxed(r["joint_pos_penalty"].func))
    r["wheel_contact_cycles"] = dataclasses.replace(r["wheel_contact_cycles"],
                                                    func=_relaxed(r["wheel_contact_cycles"].func))
    r["y_scrub"] = RewardTermCfg(func=_y_scrub, weight=-W_SCRUB)
    r["y_drift"] = RewardTermCfg(func=_y_drift, weight=-W_DRIFT)
    r["y_support"] = RewardTermCfg(func=_y_support, weight=-W_SUP)
    return cfg


def arm21y1b_env_cfg(play=False):
    cfg = arm21y1a_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["y_step"] = RewardTermCfg(func=_y_step, weight=W_STEP)
    return cfg


W_CLEAR, W_AIREV, W_SYNC, W_PLACE = 0.4, 1.0, 0.15, 2.0


def arm21y2a_env_cfg(play=False):
    """Y2a (ChatGPT Round 93, Route A): Y1a + dense swing clearance (+0.4 per s at two wheels 50 mm up) + bounded air-time
    event at touchdown (max 0.02). No multiplicative step bonus."""
    cfg = arm21y1a_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["y_clear"] = RewardTermCfg(func=_y_clear, weight=W_CLEAR)
    cfg.rewards["y_air_ev"] = RewardTermCfg(func=_y_air_ev, weight=W_AIREV)
    return cfg


def arm21y2b_env_cfg(play=False):
    """Y2b: Y2a + diagonal-trot sync (+0.15 per s while exactly one diagonal pair is up; 0 when all down / all up)."""
    cfg = arm21y2a_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["y_sync"] = RewardTermCfg(func=_y_sync, weight=W_SYNC)
    return cfg


def arm21y2c_env_cfg(play=False):
    """Y2c: Y2b + additive placement at touchdown, 0.04 G (0.7 Q_disp + 0.3 exp(-|p - p*|^2 / 0.05^2)),
    p* = Rz(wz 0.2 s) p_nom, swing >= 0.10 s."""
    cfg = arm21y2b_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["y_place"] = RewardTermCfg(func=_y_place, weight=W_PLACE)
    return cfg


def arm21ys_runner_cfg():
    """W4-Y (ChatGPT Round 93 Route B): BC + DAgger of the stepping-turn teacher (W3B + scripted trot-in-place layer)
    onto W3B; no PPO step (rl/relabel_bc.py StepTurnBCPPO). Env = Y0 (W3B env + yaw-in-place lane)."""
    cfg = arm21_runner_cfg("arm21ys")
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:StepTurnBCPPO"
    cfg.save_interval = 10
    return cfg


def arm21y_runner_cfg(name):
    """Joint PPO + BC (rl/joint_bc.py): fixed LR 3e-5, critic warm-up 10 updates (actor, std and estimator frozen),
    the old sequential anchor / stand-BC / anchor2 passes off, checkpoints every 25."""
    cfg = arm21_runner_cfg(name)
    a = cfg.algorithm
    a.class_name = "xterra_loco.mjlab.rl.joint_bc:JointBCPPO"
    a.learning_rate = 3e-5
    a.schedule = "fixed"
    a.actor_freeze_updates = 10
    a.estimator_learning_rate = 0.0
    a.anchor_lambda = 0.0
    a.anchor_lambda_end = 0.0
    a.anchor_mask_key = None
    a.stand_bc_mask_key = None
    a.anchor2_mask_key = None
    cfg.save_interval = 25
    cfg.max_iterations = 210
    return cfg

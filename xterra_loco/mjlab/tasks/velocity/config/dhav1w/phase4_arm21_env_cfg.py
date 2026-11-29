"""Arm 21 (25 Nov night; the team lead's priorities speed / launch / leg tuck, ChatGPT Rounds 66-68): single-change fine-tunes
of Arm20g @395. Each task is the Arm20g task with ONE added reward term; the matched control is Arm20g itself.

Arm21L - launch transition (ChatGPT Round 68). Diagnostic (collab/tools/launch_wheelforce_trace.py, evaluator with
  per-wheel forces): from a standing start Arm20g reaches 3.1 m/s in ~0.3 s, then the wheels saturate (36-38 rad/s),
  traction falls to ~0, speed plateaus at 3.1 m/s for ~1 s while the policy leans the trunk 12 deg nose-down onto the
  front wheels (front load 200 N vs rear 30 N, external pitch moment ~0) before its running gait starts. Term, in the
  first LAUNCH_WINDOW_S of an unloaded flat sprint (target >= FAST_CMD) that starts from a stand of >= 0.2 s:
      r = -W_L clip((V_T - vx_f) / V_N, 0, 1),  vx_f = 40 ms EMA of the forward base speed
  so the plateau at 3.1 m/s costs -0.45 per second and nothing above 4 m/s: an earlier switch to leg propulsion pays.

Arm21S - load-weighted stance footprint (ChatGPT Round 66; the team lead's force idea). Only wheels that CARRY load are
  charged for being drawn in under the body; a lifted (swing) wheel is free. Wheel centres in the base frame against
  the nominal stand (x +0.229 / -0.308, |y| 0.1976); inward displacement e (+ = inward); per wheel
      p = clip((e - deadband) / 0.040, 0, 2)^2,  deadband 60 mm fore-aft, 25 mm lateral
      lambda = loaded x clip(F_z,f / (m g), 0, 0.5),  F_z,f = 20 ms EMA of |vertical net contact force|, loaded = F_z,f > 10 N
      r = -G (0.15 sum lambda p_x + 0.05 sum lambda p_y),  G = clip((vx - 3.0) / 0.5, 0, 1)
  on unloaded flat straight running (|wz cmd| < 0.1, |vy cmd| < 0.1), outside the launch window. The existing
  geometric spacing and collision terms of Arm20g stay as they are."""
import torch
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .phase4_arm20a_env_cfg import _fast_flat_unloaded, _wheel_ids
from .phase4_arm20g_env_cfg import arm20g_env_cfg, arm20g_runner_cfg

LAUNCH_WINDOW_S, MIN_STAND_S, V_T, V_N, W_L, VX_EMA = 3.0, 0.2, 4.0, 1.5, 0.75, 0.3935   # k = 1 - exp(-0.02/0.04)
NOM_X = (0.229, -0.308, 0.229, -0.308)            # spacing order of _wheel_ids: FL, RL, FR, RR
NOM_Y = (0.1976, 0.1976, -0.1976, -0.1976)
DB_X, DB_Y, SCALE, W_SX, W_SY = 0.060, 0.025, 0.040, 0.15, 0.05
LOADED_N, F_EMA, MG_CAP = 10.0, 0.6321, 0.5                   # k = 1 - exp(-0.02/0.02)
MG_UNLOADED = 224.3                                 # measured sum of wheel loads standing (evaluator, Arm20g)
SENSOR_ORDER = ("FL", "FR", "RL", "RR")             # wheels_ground_contact primary order
SPACING_FROM_SENSOR = (0, 2, 1, 3)                  # FL, RL, FR, RR  <- sensor FL, FR, RL, RR
ITERS = 100


def launch_transition_cost(vx_f):
    return ((V_T - vx_f) / V_N).clamp(0.0, 1.0)


def stance_cost(e_x, e_y, lam):
    px = ((e_x - DB_X) / SCALE).clamp(0.0, 2.0).square()
    py = ((e_y - DB_Y) / SCALE).clamp(0.0, 2.0).square()
    return W_SX * (lam * px).sum(dim=1) + W_SY * (lam * py).sum(dim=1)


def _stat(env, key, mask, value):
    s = env.__dict__.setdefault("_xt_a21_sum", {})
    a = s.get(key)
    if a is None:
        a = s[key] = torch.zeros(2, device=value.device)
    a += torch.stack((mask.sum().float(), (value * mask).sum()))


def _launch_mask(env):
    t = env.episode_length_buf.float() * env.step_dt
    stand = getattr(env, "_xt_a20a_stand", torch.zeros(env.num_envs, device=env.device))
    return _fast_flat_unloaded(env) & (stand >= MIN_STAND_S) & (t >= stand) & (t < stand + LAUNCH_WINDOW_S)


def _a21_launch(env):
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    f = getattr(env, "_xt_a21_vxf", None)
    if f is None:
        f = env._xt_a21_vxf = vx.clone()
    fresh = env.episode_length_buf <= 1
    f.copy_(torch.where(fresh, vx, f + VX_EMA * (vx - f)))
    m = _launch_mask(env)
    cost = torch.where(m, launch_transition_cost(f), torch.zeros_like(f))
    _stat(env, "launch_cost", m, cost)
    _stat(env, "launch_vx", m, vx)
    # exposure logging only (ChatGPT Round 69): active fraction of all env steps, launch starts per env step, mean cost
    # over all steps, share of active samples at the clip limit
    t = env.episode_length_buf.float() * env.step_dt
    stand = getattr(env, "_xt_a20a_stand", torch.zeros(env.num_envs, device=env.device))
    allm = torch.ones_like(m)
    _stat(env, "launch_active_frac", allm, m.float())
    _stat(env, "launch_start_frac", allm, (m & (t - stand < env.step_dt)).float())
    _stat(env, "launch_cost_all", allm, cost)
    _stat(env, "launch_clip_frac", m, (cost >= 1.0).float())
    return cost


def _a21_stance(env):
    robot = env.scene["robot"]
    data = robot.data
    pos = data.geom_pos_w[:, _wheel_ids(env)]                                     # FL, RL, FR, RR
    rel = pos - data.root_link_pos_w[:, None, :]
    n = rel.shape[0]
    q = data.root_link_quat_w[:, None, :].expand(n, 4, 4).reshape(-1, 4)
    pb = quat_apply_inverse(q, rel.reshape(-1, 3)).view(n, 4, 3)
    nx = torch.tensor(NOM_X, device=pb.device)
    ny = torch.tensor(NOM_Y, device=pb.device)
    e_x = torch.sign(nx) * (nx - pb[..., 0])
    e_y = torch.sign(ny) * (ny - pb[..., 1])
    fz = env.scene["wheels_ground_contact"].data.force.view(n, -1, 3)[:, :, 2].abs()[:, list(SPACING_FROM_SENSOR)]
    ff = getattr(env, "_xt_a21_fz", None)
    if ff is None:
        ff = env._xt_a21_fz = fz.clone()
    fresh = (env.episode_length_buf <= 1)[:, None]
    ff.copy_(torch.where(fresh, fz, ff + F_EMA * (fz - ff)))
    mg = MG_UNLOADED                                          # the term is on unloaded robots only
    lam = (ff > LOADED_N).float() * (ff / mg).clamp(0.0, MG_CAP)
    twist = env.command_manager.get_term("twist")
    cmd = twist.command
    vx = data.root_link_lin_vel_b[:, 0]
    g = ((vx - 3.0) / 0.5).clamp(0.0, 1.0)
    m = _fast_flat_unloaded(env) & (cmd[:, 2].abs() < 0.1) & (cmd[:, 1].abs() < 0.1) & ~_launch_mask(env) & (g > 0)
    cost = torch.where(m, g * stance_cost(e_x, e_y, lam), torch.zeros_like(vx))
    _stat(env, "stance_cost", m, cost)
    loaded = ff > LOADED_N
    _stat(env, "stance_in_x_loaded_mm", m, 1000 * (e_x * loaded).sum(1) / loaded.sum(1).clamp_min(1))
    _stat(env, "stance_in_y_loaded_mm", m, 1000 * (e_y * loaded).sum(1) / loaded.sum(1).clamp_min(1))
    _stat(env, "stance_loaded_wheels", m, loaded.float().sum(1))
    # exposure logging only (ChatGPT Round 69)
    allm = torch.ones_like(m)
    _stat(env, "stance_active_frac", allm, m.float())
    _stat(env, "stance_cost_all", allm, cost)
    px = ((e_x - DB_X) / SCALE).clamp(0.0, 2.0)
    py = ((e_y - DB_Y) / SCALE).clamp(0.0, 2.0)
    _stat(env, "stance_cost_x", m, g * W_SX * (lam * px.square()).sum(1))
    _stat(env, "stance_cost_y", m, g * W_SY * (lam * py.square()).sum(1))
    _stat(env, "stance_clip_frac", m, ((lam > 0) & ((px >= 2.0) | (py >= 2.0))).any(1).float())
    return cost


S0_F, DB_F, SC_F, W_F, FAX_EMA = 0.556, 0.10, 0.15, 0.15, 0.2212   # Branch F (ChatGPT Round 70); k = 1 - exp(-0.02/0.08)


def front_load_cost(s_f, g):
    return g * ((s_f - S0_F - DB_F) / SC_F).clamp(0.0, 2.0).square()


def _a21_front(env):
    """Branch F: excessive front-load share during the launch plateau (the team lead's force idea, ChatGPT Round 70)."""
    n = env.num_envs
    fz = env.scene["wheels_ground_contact"].data.force.view(n, -1, 3)[:, :, 2].abs()        # FL, FR, RL, RR
    ax = torch.stack((fz[:, 0] + fz[:, 1], fz[:, 2] + fz[:, 3]), 1)
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    fresh = env.episode_length_buf <= 1
    fa = getattr(env, "_xt_a21_fax", None)
    if fa is None:
        fa = env._xt_a21_fax = ax.clone()
        env._xt_a21_fvx = vx.clone()
        env._xt_a21_fok = torch.zeros(n, dtype=torch.bool, device=vx.device)
    fv, ok = env._xt_a21_fvx, env._xt_a21_fok
    fa.copy_(torch.where(fresh[:, None], ax, fa + FAX_EMA * (ax - fa)))
    fv.copy_(torch.where(fresh, vx, fv + VX_EMA * (vx - fv)))
    s_f = fa[:, 0] / (fa.sum(1) + 1e-3)
    t = env.episode_length_buf.float() * env.step_dt
    stand = getattr(env, "_xt_a20a_stand", torch.zeros(n, device=env.device))
    start = (t >= stand) & (t - stand < env.step_dt)
    ok.copy_(torch.where(start, vx.abs() < 0.15, ok & ~fresh))                   # initial actual speed < 0.15 m/s
    m = _launch_mask(env) & ok
    g_v = ((4.0 - fv) / 0.6).clamp(0.0, 1.0)
    g_s = ((fz.sum(1) / MG_UNLOADED - 0.4) / 0.2).clamp(0.0, 1.0)              # raw support, off in flight
    g = g_v * g_s
    cost = torch.where(m, front_load_cost(s_f, g), torch.zeros_like(vx))
    allm = torch.ones_like(m)
    act = m & (g > 0)
    _stat(env, "front_active_frac", allm, act.float())
    _stat(env, "front_cost", act, cost)
    _stat(env, "front_cost_all", allm, cost)
    _stat(env, "front_share_active", act, s_f)
    _stat(env, "front_clip_frac", act, ((s_f - S0_F - DB_F) / SC_F >= 2.0).float())
    pre = _fast_flat_unloaded(env) & (stand >= MIN_STAND_S) & (t < stand) & (t >= stand - 0.2)
    _stat(env, "front_share_prelaunch", pre, s_f)
    return cost


W_T, T_EMA, T_HOLD, T_RAMP = 0.5, 0.1813, 1.5, 0.5          # Branch T1 (ChatGPT Round 74); k = 1 - exp(-0.02/0.1)


def overspeed_cost(v_f, c):
    e = v_f - c - torch.clamp(0.05 * c, min=0.10)
    return (e / 0.5).clamp(0.0, 2.0).square()


def overspeed_gate(c):
    return ((c - 2.0) / 0.5).clamp(0.0, 1.0) * ((5.5 - c) / 0.5).clamp(0.0, 1.0)


def _a21_overspeed(env):
    """Branch T1: one-sided steady-state overspeed penalty on flat, unloaded, straight, settled commands 2-5.5 m/s."""
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command("twist")
    c = cmd[:, 0]
    fresh = env.episode_length_buf <= 1
    vf = getattr(env, "_xt_a21_tvf", None)
    if vf is None:
        vf = env._xt_a21_tvf = vx.clone()
        env._xt_a21_tc = c.clone()
        env._xt_a21_tsame = torch.zeros_like(c)
        env._xt_a21_tcalm = torch.zeros_like(c)
    pc, ts, tcalm = env._xt_a21_tc, env._xt_a21_tsame, env._xt_a21_tcalm
    vf.copy_(torch.where(fresh, vx, vf + T_EMA * (vx - vf)))
    ts.copy_(torch.where(fresh | ((c - pc).abs() > 1e-4), torch.zeros_like(ts), ts + env.step_dt))
    pc.copy_(c)
    # disturbance recovery: the lateral push (250 N x 0.1 s) gives ~1 m/s sideways; off until |v_y| < 0.3 for 1 s
    vy = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    tcalm.copy_(torch.where(fresh | (vy.abs() >= 0.3), torch.zeros_like(tcalm), tcalm + env.step_dt))
    calm = tcalm >= 1.0
    straight = (cmd[:, 1].abs() < 0.1) & (cmd[:, 2].abs() < 0.1)
    m = _flat_tile(env) & ~_loaded(env) & straight & ~_launch_mask(env) & calm
    g = overspeed_gate(c) * ((ts - T_HOLD) / T_RAMP).clamp(0.0, 1.0)
    cost = torch.where(m, g * overspeed_cost(vf, c), torch.zeros_like(vx))
    act = m & (g > 0)
    allm = torch.ones_like(m)
    _stat(env, "over_active_frac", allm, act.float())
    _stat(env, "over_cost", act, cost)
    _stat(env, "over_cost_all", allm, cost)
    _stat(env, "over_err", act, vf - c)
    _stat(env, "over_clip_frac", act, (overspeed_cost(vf, c) >= 4.0).float())
    # gate occupancy (ChatGPT Round 75): share of all env steps passing each gate alone and cumulatively
    gc = overspeed_gate(c) > 0
    gf, gu, gs, gh = _flat_tile(env), ~_loaded(env), straight, ts >= T_HOLD
    gl = ~_launch_mask(env)
    for k, v in (("cmd", gc), ("flat", gf), ("unloaded", gu), ("straight", gs), ("settled", gh), ("not_launch", gl),
                 ("calm", calm)):
        _stat(env, f"over_gate_{k}", allm, v.float())
    cum = gc
    for k, v in (("flat", gf), ("unloaded", gu), ("straight", gs), ("settled", gh), ("not_launch", gl), ("calm", calm)):
        cum = cum & v
        _stat(env, f"over_cum_{k}", allm, cum.float())
    return cost


def _a21_stats(env, env_ids):
    out = {}
    for key, a in getattr(env, "_xt_a21_sum", {}).items():
        n, total = (float(v) for v in a)
        if n > 0:
            out[key] = total / n
        a.zero_()
    return out


def arm21l_env_cfg(play=False):
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["a21_launch_transition"] = RewardTermCfg(func=_a21_launch, weight=-W_L)
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


def arm21s_env_cfg(play=False):
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["a21_stance_footprint"] = RewardTermCfg(func=_a21_stance, weight=-1.0)
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


def arm21f_env_cfg(play=False):
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["a21_front_load"] = RewardTermCfg(func=_a21_front, weight=-W_F)
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


def arm21lf_env_cfg(play=False):
    """Branch L + Branch F (for testing F from an accepted L checkpoint against an equally continued L control)."""
    cfg = arm21l_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["a21_front_load"] = RewardTermCfg(func=_a21_front, weight=-W_F)
    return cfg


def arm21t_env_cfg(play=False):
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["a21_overspeed"] = RewardTermCfg(func=_a21_overspeed, weight=-W_T)
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


V0_FRAC, V0_RANGE = 0.5, (6.75, 7.5)                     # Branch V0 (ChatGPT Rounds 72-75: 50 % of eligible draws)


def _v0_cmd_class():
    from dataclasses import dataclass

    from .phase4_arm20a_env_cfg import Arm20aCommand, Arm20aCommandCfg

    class Arm21V0Command(Arm20aCommand):
        """Branch V0: a quarter of the flat, unloaded dash draws (U(5.5, 6.5) in Arm20g) get U(6.75, 7.5) instead.
        Every other command lane, the stand-before-dash sampling and the reward manifest are unchanged."""

        def _fixed_dash_speed(self, ids, u):
            out = super()._fixed_dash_speed(ids, u)
            env = self._env
            _, col = self.current_tiles()
            loaded = getattr(env, "_xt_loaded", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
            pick = (col[ids] == self.flat_col) & ~loaded[ids] & (torch.rand_like(u) < V0_FRAC)
            hi = V0_RANGE[0] + torch.rand_like(u) * (V0_RANGE[1] - V0_RANGE[0])
            out = torch.where(pick, hi, out)
            n = env.__dict__.setdefault("_xt_v0_n", torch.zeros(2, device=env.device))
            n += torch.stack((pick.sum().float(), torch.tensor(float(ids.numel()), device=env.device)))
            return out

    @dataclass(kw_only=True)
    class Arm21V0CommandCfg(Arm20aCommandCfg):
        def build(self, env):
            return Arm21V0Command(self, env)

    return Arm21V0CommandCfg


T2_FRAC, T2_RANGE, T2_HOLD = 1.0, (2.5, 5.0), (6.0, 10.0)   # Branch T2 exposure lane (ChatGPT Round 76)


def _t2_cmd_class(rng=None):
    R = tuple(rng) if rng is not None else None
    from dataclasses import dataclass

    from .phase4_arm20a_env_cfg import Arm20aCommand, Arm20aCommandCfg

    class Arm21T2Command(Arm20aCommand):
        """Branch T2 exposure lane: at a resample, a share of the flat, unloaded, non-dash, non-standing envs get a straight
        U(2.5, 5) m/s command held U(6, 10) s. Every other lane unchanged."""

        def _resample_command(self, env_ids):
            super()._resample_command(env_ids)
            if env_ids.numel() == 0:
                return
            env = self._env
            _, col = self.current_tiles()
            loaded = getattr(env, "_xt_loaded", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
            sel = (col[env_ids] == self.flat_col) & ~loaded[env_ids] & ~self.is_dash_env[env_ids] \
                & ~self.is_standing_env[env_ids] & (torch.rand(env_ids.numel(), device=self.device) < T2_FRAC)
            ids = env_ids[sel]
            if ids.numel() == 0:
                return
            u = torch.rand(ids.numel(), device=self.device)
            lo, hi = R if R is not None else T2_RANGE
            self.vel_command_b[ids, 0] = lo + u * (hi - lo)
            self.vel_command_b[ids, 1:] = 0.0
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_heading_env[ids] = False
            self.is_world_env[ids] = False
            for flag in ("is_atcap_env", "is_sprint_env"):
                f = getattr(self, flag, None)
                if f is not None:
                    f[ids] = False
            self.time_left[ids] = T2_HOLD[0] + torch.rand(ids.numel(), device=self.device) * (T2_HOLD[1] - T2_HOLD[0])

    @dataclass(kw_only=True)
    class Arm21T2CommandCfg(Arm20aCommandCfg):
        def build(self, env):
            return Arm21T2Command(self, env)

    return Arm21T2CommandCfg


def arm21t2_env_cfg(play=False):
    """Branch T2: T1's overspeed term on the T2 exposure lane."""
    cfg = arm21t_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _t2_cmd_class()(**vars(cfg.commands["twist"]))
    return cfg


def arm21t2c_env_cfg(play=False):
    """Matched control for T2: the T2 exposure lane, no overspeed term."""
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _t2_cmd_class()(**vars(cfg.commands["twist"]))
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


def _a21_v0_stats(env, env_ids):
    out = _a21_stats(env, env_ids)
    tw = env.command_manager.get_term("twist")
    c = tw.command[:, 0]
    out["v0_cmd_ge_6p75_frac"] = float((c >= 6.75).float().mean())
    out["v0_cmd_max"] = float(c.max())
    out["v0_target_max"] = float(tw.target_command[:, 0].max())
    n = getattr(env, "_xt_v0_n", None)
    if n is not None and float(n[1]) > 0:
        out["v0_pick_share_of_dash_draws"] = float(n[0] / n[1])
    return out


def arm21v0_env_cfg(play=False):
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    cfg.commands["twist"] = _v0_cmd_class()(**vars(tw))
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_v0_stats)
    return cfg


def _released_anchor_mask(orig):
    """Selective sprint-anchor release (ChatGPT Round 76): keep the flat sprint anchor's mask with probability
    1 - clip((c_x - 6.0) / 0.75, 0, 1) per transition (an unbiased stochastic version of the proposed lambda ramp:
    full anchor at <= 6.0 m/s, none at >= 6.75 m/s). Anchor2, stand BC and every other mask unchanged."""
    def f(env, **kw):
        out = orig(env, **kw)
        m = env.extras.get("anchor_mask")
        if m is not None:
            c = env.command_manager.get_term("twist").command[:, 0]
            keep = torch.rand_like(c) < (1.0 - ((c - 6.0) / 0.75).clamp(0.0, 1.0))
            env.extras["anchor_mask"] = m & keep
            allm = torch.ones_like(m)
            _stat(env, "release_mask_before", allm, m.float())
            _stat(env, "release_mask_after", allm, (m & keep).float())
        return out
    return f


def arm21v0r_env_cfg(play=False):
    """Branch V0 + selective sprint-anchor release at commands >= 6.0 m/s (conditional; matched control = V0)."""
    import dataclasses
    cfg = arm21v0_env_cfg(play)
    if play:
        return cfg
    old = cfg.terminations["anchor_mask"]
    cfg.terminations["anchor_mask"] = dataclasses.replace(old, func=_released_anchor_mask(old.func))
    return cfg


def arm21_runner_cfg(name):
    import os
    cfg = arm20g_runner_cfg()
    cfg.experiment_name = f"mjlab/dhav1w_phase4_{name}"
    cfg.max_iterations = ITERS
    lr = os.environ.get("XT_A21_LR")                      # revised recipe (ChatGPT Round 75): e.g. 3e-5, set at launch
    if lr:
        cfg.algorithm.learning_rate = float(lr)
    return cfg


W_TB, TB_HOLD, TB_RAMP = 2.0, 1.0, 0.5                   # W1b (25 Nov): 4x T1's weight, shorter settle


def overspeed_gate_b(c):
    return ((c - 1.5) / 0.5).clamp(0.0, 1.0) * ((5.5 - c) / 0.5).clamp(0.0, 1.0)


def _a21_overspeed_b(env):
    """W1b: T1's overspeed cost on EVERY moving sample (any terrain, load, turn or push), forward command 1.5-5.5 m/s,
    outside the launch, 1 s after a command change. T1 fired on only 6 % of samples (its flat / unloaded / straight /
    calm gates), too rare to move the gait. Own EMA state, independent of T1."""
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    c = env.command_manager.get_command("twist")[:, 0]
    fresh = env.episode_length_buf <= 1
    vf = getattr(env, "_xt_a21b_vf", None)
    if vf is None:
        vf = env._xt_a21b_vf = vx.clone()
        env._xt_a21b_c = c.clone()
        env._xt_a21b_same = torch.zeros_like(c)
    pc, ts = env._xt_a21b_c, env._xt_a21b_same
    vf.copy_(torch.where(fresh, vx, vf + T_EMA * (vx - vf)))
    ts.copy_(torch.where(fresh | ((c - pc).abs() > 1e-4), torch.zeros_like(ts), ts + env.step_dt))
    pc.copy_(c)
    m = ~_launch_mask(env)
    g = overspeed_gate_b(c) * ((ts - TB_HOLD) / TB_RAMP).clamp(0.0, 1.0)
    cost = torch.where(m, g * overspeed_cost(vf, c), torch.zeros_like(vx))
    act = m & (g > 0)
    allm = torch.ones_like(m)
    _stat(env, "ob_active_frac", allm, act.float())
    _stat(env, "ob_cost", act, cost)
    _stat(env, "ob_cost_all", allm, cost)
    _stat(env, "ob_err", act, vf - c)
    _stat(env, "ob_over_frac", act, (overspeed_cost(vf, c) > 0).float())
    return cost


def arm21t2b_env_cfg(play=False):
    """W1b: the T2 command lane + the all-moving-sample overspeed term (no T1 term)."""
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _t2_cmd_class()(**vars(cfg.commands["twist"]))
    cfg.rewards["a21_overspeed_b"] = RewardTermCfg(func=_a21_overspeed_b, weight=-W_TB)
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


W_TC, TC_LANE = 2.0, (2.5, 5.5)                          # W1c (25 Nov): two-sided, lane to 5.5


def _a21_track_c(env):
    """W1c: W1b's cost made TWO-SIDED. Overspeed against the observed command (as W1b); underspeed against the
    terrain-capped reward target (twist_target), so slowing on stairs / rough tiles is not punished, and not for loaded
    envs (the loaded-speed credit already allows them to run slower). Band +-max(0.10, 0.05 c), same quadratic cost and
    clamp as T1. Every moving sample, forward command 1.5-5.5 m/s, outside the launch, 1 s after a command change.
    W1b (one-sided) let rolling at 4.3 m/s under a 5.5 command go unpunished and the policy stopped launching into its
    stride; this closes that hole."""
    from .phase4_arm20g_env_cfg import _loaded
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    c = env.command_manager.get_command("twist")[:, 0]
    ct = env.command_manager.get_command("twist_target")[:, 0]
    fresh = env.episode_length_buf <= 1
    vf = getattr(env, "_xt_a21c_vf", None)
    if vf is None:
        vf = env._xt_a21c_vf = vx.clone()
        env._xt_a21c_c = c.clone()
        env._xt_a21c_same = torch.zeros_like(c)
    pc, ts = env._xt_a21c_c, env._xt_a21c_same
    vf.copy_(torch.where(fresh, vx, vf + T_EMA * (vx - vf)))
    ts.copy_(torch.where(fresh | ((c - pc).abs() > 1e-4), torch.zeros_like(ts), ts + env.step_dt))
    pc.copy_(c)
    m = ~_launch_mask(env)
    g = overspeed_gate_b(c) * ((ts - TB_HOLD) / TB_RAMP).clamp(0.0, 1.0)
    over = overspeed_cost(vf, c)
    under_e = ct - vf - torch.clamp(0.05 * ct, min=0.10)
    under = torch.where(_loaded(env), torch.zeros_like(vx), (under_e / 0.5).clamp(0.0, 2.0).square())
    cost = torch.where(m, g * (over + under), torch.zeros_like(vx))
    act = m & (g > 0)
    allm = torch.ones_like(m)
    _stat(env, "oc_active_frac", allm, act.float())
    _stat(env, "oc_cost_all", allm, cost)
    _stat(env, "oc_err", act, vf - c)
    _stat(env, "oc_over_frac", act, (over > 0).float())
    _stat(env, "oc_under_frac", act, (under > 0).float())
    return cost


TD_VMAX = 6.0                                             # W1d: underspeed target cap (the gait's ~6.1 ceiling)


def _a21_track_d(env):
    """W1d: W1c with the UNDERSPEED side open above 5.5 m/s. W1c's gate faded to zero at 5.5, so every sprint command
    (5.5-6.5 in training, 5.5 at the eval cap) let the policy roll at ~4.3 m/s unpunished, and it stopped launching into
    its stride (from standing at the cap: 4.49 m/s at W1c 720). Here: overspeed side exactly as W1c (cmd 1.5-5.5);
    underspeed side for every moving command >= 1.5 m/s, target min(twist_target, 6.0), not loaded, outside the launch,
    1 s after a command change. Own EMA state."""
    from .phase4_arm20g_env_cfg import _loaded
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    c = env.command_manager.get_command("twist")[:, 0]
    ct = torch.clamp(env.command_manager.get_command("twist_target")[:, 0], max=TD_VMAX)
    fresh = env.episode_length_buf <= 1
    vf = getattr(env, "_xt_a21d_vf", None)
    if vf is None:
        vf = env._xt_a21d_vf = vx.clone()
        env._xt_a21d_c = c.clone()
        env._xt_a21d_same = torch.zeros_like(c)
    pc, ts = env._xt_a21d_c, env._xt_a21d_same
    vf.copy_(torch.where(fresh, vx, vf + T_EMA * (vx - vf)))
    ts.copy_(torch.where(fresh | ((c - pc).abs() > 1e-4), torch.zeros_like(ts), ts + env.step_dt))
    pc.copy_(c)
    m = ~_launch_mask(env)
    settle = ((ts - TB_HOLD) / TB_RAMP).clamp(0.0, 1.0)
    g_over = overspeed_gate_b(c) * settle
    g_under = ((c - 1.5) / 0.5).clamp(0.0, 1.0) * settle
    over = overspeed_cost(vf, c)
    under_e = ct - vf - torch.clamp(0.05 * ct, min=0.10)
    under = torch.where(_loaded(env), torch.zeros_like(vx), (under_e / 0.5).clamp(0.0, 2.0).square())
    cost = torch.where(m, g_over * over + g_under * under, torch.zeros_like(vx))
    allm = torch.ones_like(m)
    act_u = m & (g_under > 0)
    _stat(env, "od_over_active", allm, (m & (g_over > 0)).float())
    _stat(env, "od_under_active", allm, act_u.float())
    _stat(env, "od_cost_all", allm, cost)
    _stat(env, "od_err", act_u, vf - c)
    _stat(env, "od_over_frac", m & (g_over > 0), (over > 0).float())
    _stat(env, "od_under_frac", act_u, (under > 0).float())
    _stat(env, "od_under_frac_sprint", act_u & (c >= 5.5), (under > 0).float())
    return cost


def arm21t2w1d_env_cfg(play=False):
    """W1d: W1c's lane (2.5-5.5) + the two-sided cost with the underspeed side open above 5.5 m/s."""
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _t2_cmd_class(TC_LANE)(**vars(cfg.commands["twist"]))
    cfg.rewards["a21_track_d"] = RewardTermCfg(func=_a21_track_d, weight=-W_TC)
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


def arm21w2a_env_cfg(play=False):
    """W2A (25 Nov, ChatGPT Round 86): Arm20g env + W1c's 2.5-5.5 m/s held-command lane, NO extra reward. The rewards
    are irrelevant (no PPO step; xterra_loco.mjlab.rl.relabel_bc trains the actor by command-relabelled BC)."""
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _t2_cmd_class(TC_LANE)(**vars(cfg.commands["twist"]))
    return cfg


def arm21w2a_runner_cfg():
    cfg = arm21_runner_cfg("arm21w2a")
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:RelabelBCPPO"
    cfg.save_interval = 15
    return cfg


def arm21w3a_runner_cfg():
    """W3A (25 Nov): posture distillation onto W2A; same env as W2A, algorithm PostureBCPPO (relabel_bc.py)."""
    cfg = arm21_runner_cfg("arm21w3a")
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:PostureBCPPO"
    cfg.save_interval = 10
    return cfg


def arm21t2w1c_env_cfg(play=False):
    """W1c: T2 command lane widened to 2.5-5.5 m/s + the two-sided tracking cost."""
    cfg = arm20g_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _t2_cmd_class(TC_LANE)(**vars(cfg.commands["twist"]))
    cfg.rewards["a21_track_c"] = RewardTermCfg(func=_a21_track_c, weight=-W_TC)
    cfg.curriculum["a21_stats"] = CurriculumTermCfg(func=_a21_stats)
    return cfg


def arm21c_env_cfg(play=False):
    """Matched control for the revised recipe: exactly the Arm20g env (no added term), Arm21 runner (LR from XT_A21_LR)."""
    return arm20g_env_cfg(play)

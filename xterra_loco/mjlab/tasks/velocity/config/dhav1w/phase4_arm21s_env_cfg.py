"""Arm21S1 (26 Nov, design review Rounds 95-97, the team lead's go via "ask design review first"): sprint-only PPO from YS3-620 with the joint BC
holding YS3 everywhere else. Scripted speed teachers (stride +5-15 %, thigh push-off, early rear unloading) topped out at
+0.05 m/s; the slip audit shows loaded wheels skidding at body speed >> 40 rad/s rim speed. RL must coordinate contact
timing, propulsion and wheel motion.

Env = Arm21Y0 (W3B env + yaw-in-place lane, YS3's training env) plus:
  * wheel velocity targets clipped at +-40 rad/s in the action path (training only; deploy.yaml is never changed: the
    policy is also charged for REQUESTING > 40, so it learns to stay under it on its own);
  * a sprint cohort: at a resample, S_FRAC of the flat, non-dash, non-standing envs get (U(6.2, 7.0), 0, 0) held
    U(8, 12) s (flat tiles carry no target cap, so the tracking rewards score against the full command);
  * extras["sprint_mask"] (PPO samples): cohort env, flat tile, >= 1.5 s after the command, not standing;
  * rewards, all x sprint mask:
      progress   +0.5 clip(vx / v_cmd, 0, 1)
      overspeed  -0.5 mean_i max(0, (|w_i| - 39) / 3)^2   (actual wheel joint speed)
      request    -0.3 mean_i max(0, (|a_i| 5 - 40) / 3)^2  (requested wheel target)
      flight     -1.0 max(0, (phi - 0.30) / 0.15)^2, phi = 0.5 s rolling share of all-wheels-unloaded steps (force)
      long_fl    -0.5 max(0, (t_air_all - 0.06) / 0.04)^2  (current continuous all-wheel flight)
      impact     -0.5 mean_i max(0, (F_i - F_REF) / mg)^2  (F_REF from XT_S_FREF, default 450 N, set after the audit)
Everything else (rewards, terrains, other lanes) is YS3's env."""
import os

import torch
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_arm21y_env_cfg import _lane_cfg, arm21y0_env_cfg, arm21y_runner_cfg

S_FRAC = float(os.environ.get("XT_S_FRAC", 1.0))
S_CMD = (float(os.environ.get("XT_S_VLO", 6.2)), float(os.environ.get("XT_S_VHI", 7.0)))
S_HOLD, S_SETTLE = (10.0, 16.0), 1.5
# S-RL1 (the team lead 26 Nov: no 40 rad/s cap; xTerra only said derating MAY start above ~40): XT_S_CLIP 0 = keep the normal
# +-45 clip; XT_S_WREQ 0 = no request cost; XT_S_WTH = actual wheel-speed cost threshold (45 = off in normal dashes)
WHEEL_CLIP = float(os.environ.get("XT_S_CLIP", 40.0))
W_TH = float(os.environ.get("XT_S_WTH", 39.0))
MG, F_ON = 224.3, 3.0
F_REF = float(os.environ.get("XT_S_FREF", 450.0))
W_PROG, W_FLIGHT, W_LONG, W_IMP = 0.5, float(os.environ.get("XT_S_WFL", 1.0)), 0.5, 0.5
# R3D1 flight-ceiling curriculum (training phi = substep-force all-wheel flight, 0.5 s window; the clone reads ~0.47
# here vs ~0.53-0.55 in the evaluator): start FLC_START, step FLC_STEP down while the sprint samples sit within 0.02 of
# the ceiling and hold vx >= FLC_VMIN, floor FLC_FINAL
FLC_START, FLC_STEP = float(os.environ.get("XT_FLC_START", 0.47)), float(os.environ.get("XT_FLC_STEP", 0.03))
FLC_FINAL, FLC_VMIN = float(os.environ.get("XT_FLC_FINAL", 0.37)), float(os.environ.get("XT_FLC_VMIN", 6.4))
W_OVER = float(os.environ.get("XT_S_WOVER", 0.5))
W_REQ = float(os.environ.get("XT_S_WREQ", 0.3))
REQ_TH = float(os.environ.get("XT_S_REQTH", 40.0))   # requested wheel target threshold (rad/s)
WIN = 25                                                   # 0.5 s at 50 Hz
FL_TH = float(os.environ.get("XT_S_FLTH", 0.30))           # SX: 0.40 (flight share above which it costs)
LF_TH = float(os.environ.get("XT_S_LFTH", 0.06))           # SX: 0.08 s (single all-wheel flight)
# SX (speed curriculum): cohort / flat-dash range U(max(SX_LO, hi - SX_SPAN), hi); hi starts at SX_START and rises
# SX_STEP whenever the sprint samples hold SX_RATIO of their command (>= SX_N samples), up to SX_MAX
SX_START, SX_LO, SX_SPAN = float(os.environ.get("XT_SX_START", 6.2)), 5.5, 0.7
SX_STEP, SX_MAX, SX_RATIO = 0.25, float(os.environ.get("XT_SX_MAX", 7.5)), float(os.environ.get("XT_SX_RATIO", 0.95))
SX_N = float(os.environ.get("XT_SX_N", 2.0e5))
AIR_REF = 0.25                                             # airtime reward saturates at 25 % all-wheel flight
ST_MIN, ST_SCALE = 0.07, 0.03                              # minimum stance 70 ms
DUTY_MAX, DUTY_SCALE = 0.60, 0.15                          # rear wheel contact share
HIP_IN, HIP_SCALE = 0.0698, 0.05                           # hips at most 4 deg inward of default
HIP_SIGN = (1.0, -1.0, 1.0, -1.0)                          # +hip moves every wheel +y: outward on the left legs


def _sprint_cfg():
    """Command cfg: YS3's lanes (T2 + yaw-in-place) with the sprint cohort on top."""
    from dataclasses import dataclass

    YCfg = _lane_cfg()

    @dataclass(kw_only=True)
    class Arm21SCommandCfg(YCfg):
        sx_curriculum: bool = False
        fl_curriculum: bool = False
        sprint_vmin: float = 6.0

        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class Arm21SCommand(cls):
                def _sx_range(self):
                    if not self.cfg.sx_curriculum:
                        return S_CMD
                    hi = float(getattr(self._env, "_xt_sx_hi", SX_START))
                    return max(SX_LO, hi - SX_SPAN), hi

                def _fixed_dash_speed(self, ids, u):
                    out = super()._fixed_dash_speed(ids, u)
                    if not self.cfg.sx_curriculum:
                        return out
                    e = self._env
                    _, col = self.current_tiles()
                    loaded = getattr(e, "_xt_loaded", torch.zeros(e.num_envs, dtype=torch.bool, device=e.device))
                    pick = (col[ids] == self.flat_col) & ~loaded[ids]
                    lo, hi = self._sx_range()
                    return torch.where(pick, (lo + torch.rand_like(u) * (hi - lo)).to(out.dtype), out)

                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    e = self._env
                    flag = getattr(self, "is_sprint_cohort", None)
                    if flag is None:
                        flag = self.is_sprint_cohort = torch.zeros(e.num_envs, dtype=torch.bool, device=e.device)
                    if env_ids.numel() == 0:
                        return
                    flag[env_ids] = False
                    _, col = self.current_tiles()
                    free = (col[env_ids] == self.flat_col) & ~self.is_dash_env[env_ids] & ~self.is_standing_env[env_ids]
                    sel = free & (torch.rand(env_ids.numel(), device=self.device) < S_FRAC)
                    ids = env_ids[sel]
                    if ids.numel() == 0:
                        return
                    u = torch.rand(ids.numel(), device=self.device)
                    lo, hi = self._sx_range()
                    self.vel_command_b[ids, 0] = lo + u * (hi - lo)
                    self.vel_command_b[ids, 1:] = 0.0
                    self.vel_command_w[ids] = self.vel_command_b[ids]
                    self.is_heading_env[ids] = False
                    self.is_world_env[ids] = False
                    for f in ("is_atcap_env", "is_sprint_env"):
                        a = getattr(self, f, None)
                        if a is not None:
                            a[ids] = False
                    self.time_left[ids] = S_HOLD[0] + torch.rand(ids.numel(), device=self.device) * (S_HOLD[1] - S_HOLD[0])
                    flag[ids] = True

            cmd.__class__ = Arm21SCommand
            return cmd

    return Arm21SCommandCfg


def _mask(env):
    tw = env.command_manager.get_term("twist")
    flag = getattr(tw, "is_sprint_cohort", None)
    if flag is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    _, col = tw.current_tiles()
    cmd = tw.command
    vmin = float(getattr(tw.cfg, "sprint_vmin", 6.0))
    straight = (cmd[:, 0] >= vmin) & (cmd[:, 1].abs() < 0.1) & (cmd[:, 2].abs() < 0.2)
    # the cohort, plus flat dash envs once settled (both straight, >= 6 m/s commanded)
    return (flag | tw.is_dash_env) & straight & (col == tw.flat_col) & (tw.time_since_resample >= S_SETTLE)\
        & ~tw.is_standing_env & (env.episode_length_buf > 1)


def _stat(env, key, mask, value):
    s = env.__dict__.setdefault("_xt_s_sum", {})
    a = s.get(key)
    if a is None:
        a = s[key] = torch.zeros(2, device=value.device)
    a += torch.stack((mask.sum().float(), torch.where(mask, value, torch.zeros_like(value)).sum()))


class _SState:
    def __init__(self, env):
        n, d = env.num_envs, env.device
        self.buf = torch.zeros(n, WIN, device=d)
        self.ptr = 0
        self.t_air = torch.zeros(n, device=d)
        self.step = -1
        self.out = {}
        robot = env.scene["robot"]
        names = robot.joint_names
        self.wheel_ids = [names.index(f"{l}_wheel_joint") for l in ("FL", "FR", "RL", "RR")]
        self.hip_ids = [names.index(f"{l}_hip_joint") for l in ("FL", "FR", "RL", "RR")]
        self.hip_sign = torch.tensor(HIP_SIGN, device=d)
        self.c_time = torch.zeros(n, 4, device=d)               # continuous contact time per wheel
        self.prev = torch.zeros(n, 4, dtype=torch.bool, device=d)
        self.rbuf = torch.zeros(n, WIN, 2, device=d)            # rear wheel contact window


def _s_update(env):
    st = getattr(env, "_xt_s", None)
    if st is None:
        st = env._xt_s = _SState(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    n = env.num_envs
    m = _mask(env)
    data = env.scene["robot"].data
    sensor = env.scene["wheels_ground_contact"]
    fz = sensor.data.force.view(n, -1, 3)[:, :, 2].abs()                         # [n, 4]
    # flight = no wheel touched the ground in ANY physics substep of this policy step (the instantaneous force at the
    # policy step read 33 % "flight" for YS3, whose FK says 0 %: contacts chatter between substeps)
    fh = sensor.data.force_history
    touched = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > F_ON                 # [n, 4]
    air = ~touched.any(1)
    fresh = env.episode_length_buf <= 1
    st.buf[:, st.ptr % WIN] = air.float()
    st.buf[fresh] = 0.0
    st.ptr += 1
    phi = st.buf.mean(1)
    st.t_air = torch.where(air & ~fresh, st.t_air + env.step_dt, torch.zeros_like(st.t_air))
    tw = env.command_manager.get_term("twist")
    vcmd = tw.command[:, 0].clamp_min(0.1)
    vx = data.root_link_lin_vel_b[:, 0]
    w = data.joint_vel[:, st.wheel_ids].abs()
    raw = torch.stack([env.action_manager.get_term(f"Vel_{l}").raw_action[:, 0] for l in ("FL", "FR", "RL", "RR")], 1)
    req = (raw * 5.0).abs()
    mf = m.float()
    prog = mf * (vx / vcmd).clamp(0.0, 1.0)
    over = mf * ((w - W_TH) / 3.0).clamp(min=0.0).square().mean(1)
    rq = mf * ((req - REQ_TH) / 3.0).clamp(0.0, 2.0).square().mean(1)      # capped: YS3 requests ~55 rad/s at first
    flth = float(getattr(env, "_xt_flth", FL_TH))
    fl = mf * ((phi - flth) / 0.15).clamp(min=0.0).square()
    lf = mf * ((st.t_air - LF_TH) / 0.04).clamp(min=0.0).square()
    # SX terms. Stance length per wheel from substep contact: at a lift-off, the contact time just ended
    lift = st.prev & ~touched & ~fresh.unsqueeze(1)
    short = torch.where(lift, ((ST_MIN - st.c_time) / ST_SCALE).clamp(0.0, 2.0).square(), torch.zeros_like(st.c_time))
    _stat(env, "stance_at_lift", m.unsqueeze(1) & lift, st.c_time)
    _stat(env, "lift_per_s", m, lift.float().sum(1) / env.step_dt)
    st.c_time = torch.where(touched, st.c_time + env.step_dt, torch.zeros_like(st.c_time))
    st.c_time[fresh] = 0.0
    st.prev = touched.clone()
    stc = mf * short.sum(1) / env.step_dt                    # per lift-off event (the manager multiplies by dt)
    st.rbuf[:, (st.ptr - 1) % WIN] = touched[:, 2:].float()
    st.rbuf[fresh] = 1.0
    duty = st.rbuf.mean(1)                                   # [n, 2] RL, RR
    dut = mf * ((duty - DUTY_MAX) / DUTY_SCALE).clamp(min=0.0).square().mean(1)
    hq = (data.joint_pos[:, st.hip_ids] - data.default_joint_pos[:, st.hip_ids]) * st.hip_sign   # + = outward
    hip = mf * ((-HIP_IN - hq) / HIP_SCALE).clamp(min=0.0).square().mean(1)
    air_r = mf * (phi / AIR_REF).clamp(0.0, 1.0)
    _stat(env, "rear_duty", m, duty.mean(1))
    _stat(env, "hip_out_min_deg", m, hq.min(1)[0] * 57.2958)
    if getattr(tw.cfg, "fl_curriculum", False):
        fa = env.__dict__.setdefault("_xt_fl_acc", torch.zeros(3, device=env.device))
        fa += torch.stack((mf.sum(), (mf * phi).sum(), (mf * vx).sum()))
    if getattr(tw.cfg, "sx_curriculum", False):
        acc = env.__dict__.setdefault("_xt_sx_acc", torch.zeros(3, device=env.device))
        acc += torch.stack((mf.sum(), (mf * vx).sum(), (mf * tw.command[:, 0]).sum()))
    # Round 100: impacts from the physics-substep force history (the policy-step force read ~160 N max): per-wheel
    # substep peak above F_REF and the substep peak of the SUMMED normal force above 3.5 mg
    fzh = fh[..., 2].abs()                                                    # [n, 4, H]
    fpk = fzh.max(dim=-1)[0]                                                  # [n, 4]
    ftot = fzh.sum(dim=1).max(dim=-1)[0]                                      # [n]
    imp = mf * ((fpk - F_REF) / MG).clamp(min=0.0).square().mean(1)
    imp_tot = mf * ((ftot / MG - 3.5) / 0.75).clamp(min=0.0).square()
    _stat(env, "ftot_pk_mg", m, ftot / MG)
    _stat(env, "ftot_over35", m, (ftot / MG > 3.5).float())
    _stat(env, "fwheel_pk", m, fpk.max(1)[0])
    st.out = dict(prog=prog, over=over, req=rq, flight=fl, long=lf, imp=imp, stance=stc, duty=dut, hip=hip, air=air_r, imp_tot=imp_tot)
    allm = torch.ones_like(m)
    _stat(env, "sprint_frac", allm, mf)
    coh = getattr(tw, "is_sprint_cohort", None)
    if coh is not None:
        _stat(env, "cohort_frac", allm, coh.float())
        _stat(env, "cohort_vcmd_lt6", coh, (tw.command[:, 0] < 6.15).float())
    _stat(env, "vcmd_lt6", m, (tw.command[:, 0] < 6.15).float())
    _stat(env, "vx", m, vx)
    _stat(env, "vcmd", m, tw.command[:, 0])
    _stat(env, "flight_phi", m, phi)
    _stat(env, "wheel_max", m, w.max(1)[0])
    _stat(env, "wheel_over40", m, (w > 40.0).float().mean(1))
    _stat(env, "req_over40", m, (req > 40.0).float().mean(1))
    _stat(env, "fz_max", m, fz.max(1)[0])
    _stat(env, "fz_over_ref", m, (fz > F_REF).float().mean(1))
    # reward audit (design review item 2): per-term reward rate (value x weight, per second) on sprint samples, from
    # the previous step's manager buffer
    rm = env.reward_manager
    sr = getattr(rm, "_step_reward", None)
    if sr is not None and os.environ.get("XT_S_AUDIT", "0") == "1":
        for k, name in enumerate(rm._term_names):
            _stat(env, f"r_{name}", m, sr[:, k])
    return st.out


def _s_term(key):
    def f(env):
        return _s_update(env)[key]
    f.__name__ = f"_s_{key}"
    return f


def _sprint_mask_term(env):
    env.extras["sprint_mask"] = _mask(env)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _s_stats(env, env_ids):
    out = {}
    for key, a in getattr(env, "_xt_s_sum", {}).items():
        n, total = (float(v) for v in a)
        if n > 0:
            out[f"s_{key}"] = total / n
        a.zero_()
    return out


# S-RL2 (26 Nov, reward audit): in the sprint lane the old smoothness / bounce penalties out-earn the speed rewards, so
# PPO drifted to a calmer, slower gait (5.99 -> 5.78 m/s). Sprint samples only: these terms x RELAX, plus a sharper
# speed term W_SPD exp(-((vx - v_cmd) / 0.6)^2). Wheel-spacing, posture, contact and the S-RL1 limits stay at full weight.
RELAX = float(os.environ.get("XT_S_RELAX", 1.0))
RELAX_TERMS = ("lin_vel_z", "action_rate", "joint_torque_rate", "smoothness", "soft_landing")
W_SPD = float(os.environ.get("XT_S_WSPD", 0.0))


def _sprint_relaxed(orig):
    def f(env, **kw):
        return orig(env, **kw) * (1.0 - (1.0 - RELAX) * _mask(env).float())
    return f


def _s_speed(env):
    m = _mask(env)
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    vc = env.command_manager.get_term("twist").command[:, 0]
    return m.float() * torch.exp(-((vx - vc) / 0.6).square())


def arm21s1_env_cfg(play=False):
    cfg = arm21y0_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = _sprint_cfg()(**vars(cfg.commands["twist"]))
    if WHEEL_CLIP > 0.0:
        for leg in ("FL", "FR", "RL", "RR"):
            cfg.actions[f"Vel_{leg}"].clip = {".*_wheel_joint": (-WHEEL_CLIP, WHEEL_CLIP)}
    r = cfg.rewards
    r["s_progress"] = RewardTermCfg(func=_s_term("prog"), weight=W_PROG)
    r["s_overspeed"] = RewardTermCfg(func=_s_term("over"), weight=-W_OVER)
    if W_REQ > 0.0:
        r["s_request"] = RewardTermCfg(func=_s_term("req"), weight=-W_REQ)
    r["s_flight"] = RewardTermCfg(func=_s_term("flight"), weight=-W_FLIGHT)
    r["s_long_flight"] = RewardTermCfg(func=_s_term("long"), weight=-W_LONG)
    r["s_impact"] = RewardTermCfg(func=_s_term("imp"), weight=-W_IMP)
    if RELAX < 1.0:
        import dataclasses
        for name in RELAX_TERMS:
            if name in r:
                r[name] = dataclasses.replace(r[name], func=_sprint_relaxed(r[name].func))
    if W_SPD > 0.0:
        r["s_speed"] = RewardTermCfg(func=_s_speed, weight=W_SPD)
    cfg.terminations["sprint_mask"] = TerminationTermCfg(func=_sprint_mask_term)
    cfg.curriculum["s_stats"] = CurriculumTermCfg(func=_s_stats)
    return cfg


S2_ZERO = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy", "directional_progress", "stance_retraction",
           "touchdown_rim_match", "wheel_contact_cycles")
S2_SCALE = {"wheel_air_dwell": 0.2, "lin_vel_z": 0.2, "action_rate": 0.3, "joint_torque_rate": 0.3, "smoothness": 0.3,
            "soft_landing": 0.3}


def _s2_velocity(env):
    """3 clip(vx, 0, v_cmd) - 3 max(0, vx - v_cmd): a constant marginal reward per m/s up to the command (Round 98)."""
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    vc = env.command_manager.get_term("twist").command[:, 0].clamp_min(0.0)
    return 3.0 * torch.minimum(vx.clamp_min(0.0), vc) - 3.0 * (vx - vc).clamp_min(0.0)


def _s2_flight_extra(env):
    st = getattr(env, "_xt_s", None)
    if st is None:
        _s_update(env)
        st = env._xt_s
    _s_update(env)
    phi = st.buf.mean(1)
    th = float(getattr(env, "_xt_flth", 0.40)) + 0.05
    return _mask(env).float() * 2.0 * ((phi - th) / 0.10).clamp(min=0.0).square()


def arm21s2_env_cfg(play=False):
    """Arm21S2 dedicated sprint expert (design review): flat terrain only, nearly every env a straight sprint
    U(6.5, 6.8) (XT_S_VLO / VHI), no standing lane, YS3's yaw lane off (XT_Y_FLAT=0 at launch); the legacy tracking /
    progress / contact-pattern rewards replaced by the monotonic velocity reward; smoothness-type penalties relaxed;
    safety terms (wheel gaps, self-contact, limits, attitude, drift) kept; S1 constraints (flight, long flight, impact,
    wheel speed above XT_S_WTH) plus a steep flight penalty above 45 %. No wheel clip change. PPO without BC (runner)."""
    import dataclasses
    from dataclasses import replace
    cfg = arm21s1_env_cfg(play)
    if play:
        return cfg
    # mostly flat: every terrain type keeps one column (type indices, resets and masks unchanged), flat gets the rest
    gen = cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    n_other = len(names) - 1
    gen.num_cols = 20
    gen.sub_terrains = {k: replace(v, proportion=(17.0 / 20.0) if k == "flat" else (3.0 / 20.0) / max(n_other, 1))
                        for k, v in gen.sub_terrains.items()}
    tw = cfg.commands["twist"]
    tw.rel_standing_envs = 0.0
    r = cfg.rewards
    r.pop("forward_high_nose_down", None)
    for name in S2_ZERO:
        if name in r:
            r[name] = dataclasses.replace(r[name], weight=0.0)
    for name, k in S2_SCALE.items():
        if name in r:
            r[name] = dataclasses.replace(r[name], weight=r[name].weight * k)
    for name in ("s_progress", "s_speed", "s_request"):
        r.pop(name, None)
    r["s2_velocity"] = RewardTermCfg(func=_s2_velocity, weight=1.0)
    r["s2_flight_extra"] = RewardTermCfg(func=_s2_flight_extra, weight=-1.0)
    return cfg


def arm21s2_runner_cfg():
    """Plain PPO (JointBCPPO with lambda 0, no sprint mask), action std set to XT_STD and frozen, fixed LR 3e-5."""
    cfg = arm21y_runner_cfg("arm21s2")
    cfg.save_interval = 25
    cfg.max_iterations = 160
    return cfg


def arm21s1_runner_cfg():
    """Sprint-masked joint PPO + BC (rl/joint_bc.py, XT_S_MASK=1): PPO only on extras['sprint_mask'] samples (via the
    EstimatorPPO masked-anchor recorder, no anchor passes), BC lambda 5 to YS3-620 elsewhere, std frozen, fixed LR."""
    cfg = arm21y_runner_cfg("arm21s1")
    cfg.algorithm.anchor_mask_key = "sprint_mask"
    cfg.save_interval = 25
    cfg.max_iterations = 210
    return cfg


def _sx_curriculum(env, env_ids):
    """Raise the sprint top speed by SX_STEP once the sprint samples hold SX_RATIO of their command."""
    if not hasattr(env, "_xt_sx_hi"):
        env._xt_sx_hi = SX_START
        env._xt_sx_last = 0.0
    acc = getattr(env, "_xt_sx_acc", None)
    if acc is not None and float(acc[0]) >= SX_N:
        ratio = float(acc[1]) / max(float(acc[2]), 1e-6)
        env._xt_sx_last = ratio
        if ratio >= SX_RATIO and env._xt_sx_hi < SX_MAX - 1e-6:
            env._xt_sx_hi = min(SX_MAX, env._xt_sx_hi + SX_STEP)
            print(f"[SX] top speed -> {env._xt_sx_hi:.2f} (held {ratio:.3f})", flush=True)
        acc.zero_()
    return {"sx_hi": float(env._xt_sx_hi), "sx_ratio": float(env._xt_sx_last)}


SX_W = {"air": float(os.environ.get("XT_SX_WAIR", 1.5)), "stance": float(os.environ.get("XT_SX_WSTANCE", 0.3)),
        "duty": float(os.environ.get("XT_SX_WDUTY", 0.5)), "hip": float(os.environ.get("XT_SX_WHIP", 0.5))}


def arm21sx_env_cfg(play=False):
    """Arm21SX speed curriculum sprint expert (26 Nov, the team lead "Yes, from YS3 init"): Arm21S2 (mostly flat, monotonic
    velocity reward 3 / (m/s), relaxed smoothness, legacy contact-pattern terms off, wheel gaps / self-contact / attitude
    kept) plus
      * a speed curriculum: the cohort and the flat unloaded dashes (standing starts) draw U(max(5.5, hi - 0.7), hi), hi from
        6.2 up by 0.25 whenever the sprint samples hold 95 % of the command, up to 7.5; sprint mask from 5.4 m/s;
      * airtime reward +W clip(phi / 0.25, 0, 1) (phi = 0.5 s share of all-wheel flight), flight cost above XT_S_FLTH
        (launch 0.40) and steep above 0.45, single flight above XT_S_LFTH (launch 0.08 s);
      * minimum stance: per lift-off max(0, (0.07 - t_contact) / 0.03)^2 (capped at 4);
      * rear duty: max(0, (D - 0.60) / 0.15)^2, D = 0.5 s rear-wheel contact share;
      * hips: max(0, (-4 deg - outward hip) / 0.05)^2, mean over legs.
    All new terms on sprint samples only."""
    cfg = arm21s2_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    tw.sx_curriculum = True
    tw.sprint_vmin = 5.4
    r = cfg.rewards
    r["sx_air"] = RewardTermCfg(func=_s_term("air"), weight=SX_W["air"])
    r["sx_stance"] = RewardTermCfg(func=_s_term("stance"), weight=-SX_W["stance"])
    r["sx_duty"] = RewardTermCfg(func=_s_term("duty"), weight=-SX_W["duty"])
    r["sx_hip"] = RewardTermCfg(func=_s_term("hip"), weight=-SX_W["hip"])
    cfg.curriculum["sx_curriculum"] = CurriculumTermCfg(func=_sx_curriculum)
    return cfg


def arm21sx_runner_cfg():
    """Plain PPO from YS3-620 (JointBCPPO, lambda 0), std XT_STD learnable (XT_STD_FREEZE=0), fixed LR 3e-5."""
    cfg = arm21y_runner_cfg("arm21sx")
    cfg.save_interval = 25
    cfg.max_iterations = 450
    return cfg


def arm21r3d_runner_cfg():
    """R3D (rl/relabel_bc.py R3SprintBCPPO): BC + DAgger, YS3-620 labels everywhere, 0.85 x Robust3 under the sprint gate;
    no PPO step. Env = Arm21S1 (YS3's env + the flat sprint cohort, XT_S_* at launch)."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:R3SprintBCPPO"
    cfg.save_interval = 10
    return cfg


def _fl_curriculum(env, env_ids):
    """Lower the flight ceiling by FLC_STEP once the sprint samples sit within 0.02 of it while holding FLC_VMIN."""
    if not hasattr(env, "_xt_flth"):
        env._xt_flth = FLC_START
        env._xt_fl_last = (0.0, 0.0)
    acc = getattr(env, "_xt_fl_acc", None)
    path = os.environ.get("XT_FLC_FILE")
    if path:                                   # Round 100: advancement decided on evaluator checkpoints (file)
        k = getattr(env, "_xt_flc_k", 0)
        env._xt_flc_k = k + 1
        if k % 200 == 0:
            try:
                v = float(open(path).read().split()[0])
                if abs(v - env._xt_flth) > 1e-6:
                    print(f"[FL] flight ceiling -> {v:.2f} (file)", flush=True)
                env._xt_flth = v
            except (OSError, ValueError, IndexError):
                pass
    if acc is not None and float(acc[0]) >= SX_N:
        phi, vx = float(acc[1] / acc[0]), float(acc[2] / acc[0])
        env._xt_fl_last = (phi, vx)
        if not path and phi <= env._xt_flth + 0.02 and vx >= FLC_VMIN and env._xt_flth > FLC_FINAL + 1e-6:
            env._xt_flth = max(FLC_FINAL, env._xt_flth - FLC_STEP)
            print(f"[FL] flight ceiling -> {env._xt_flth:.2f} (phi {phi:.3f}, vx {vx:.2f})", flush=True)
        acc.zero_()
    return {"fl_ceiling": float(env._xt_flth), "fl_phi": env._xt_fl_last[0], "fl_vx": env._xt_fl_last[1]}


def arm21r3d1_env_cfg(play=False):
    """R3D1 (design review): constrained PPO on the R3D0 Robust3 clone. Arm21SX env (mostly flat, sprint cohort + flat
    dashes, monotonic velocity reward, stance / duty / hip / impact / wheel-speed / posture / gap terms) with the airtime
    reward removed, the sprint range fixed by XT_SX_START = XT_SX_MAX (no speed curriculum) and the flight-ceiling
    curriculum on (cost weight XT_S_WFL above the ceiling, steep extra above ceiling + 0.05)."""
    cfg = arm21sx_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"].fl_curriculum = True
    cfg.rewards.pop("sx_air", None)
    cfg.rewards["s_impact_total"] = RewardTermCfg(func=_s_term("imp_tot"), weight=-W_IMP)
    cfg.curriculum["fl_curriculum"] = CurriculumTermCfg(func=_fl_curriculum)
    return cfg


def arm21r3d1_runner_cfg():
    """PPO from the clone (JointBCPPO: BC lambda XT_Y_BC to the clone as a small anchor), std XT_STD, LR 3e-5 fixed."""
    cfg = arm21y_runner_cfg("arm21r3d1")
    cfg.algorithm.actor_freeze_updates = int(os.environ.get("XT_PPO_FREEZE", 20))
    cfg.algorithm.learning_rate = float(os.environ.get("XT_PPO_LR", 3e-5))
    cfg.save_interval = 25
    cfg.max_iterations = 400
    return cfg


def arm21tq1_runner_cfg():
    """TQ1 (rl/relabel_bc.py TorqueProjBCPPO): BC + DAgger of torque-projected YS3-620 onto itself; no PPO.
    Env = Arm21Y0 (YS3's training env)."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:TorqueProjBCPPO"
    cfg.save_interval = 10
    return cfg


# ---------------------------------------------------------------------------------------------------------------------
# TQS (26 Nov): requested-torque usage per joint at the policy step (the team lead's 95 % rule; design review form).
# tau_req = kp (q* - q) + kd (w* - w) (legs, kp 40 kd 1), kd (w* - w) (wheels, kd 0.5), from the entity's joint targets.
# Signed limits at the current w: legs = judge's measured curve (knee x2 torque / 2 speed, braking at the plateau),
# wheels = DC line (sat 14, v_nl 45). u = tau / hi (tau >= 0) or tau / lo (tau < 0); a drive request where the limit has
# the wrong sign (joint past no-load speed) counts as u = 2. Costs: shoulder s = clip((u - 0.85) / 0.10, 0, 1)^2 and
# violation v = (max(0, tau - 0.95 hi, 0.95 lo - tau) / stall)^2, each as mean over the 16 joints and as the worst joint.
TQ_W = {k: float(os.environ.get(f"XT_TQW_{k.upper()}", d)) for k, d in
        (("ms", 1.0), ("ws", 1.0), ("mv", 10.0), ("wv", 10.0), ("mr", 0.0), ("wr", 0.0))}
RUN_U = float(os.environ.get("XT_TQ_RUNU", 0.98))        # "at or very near the limit"
RUN_FREE = float(os.environ.get("XT_TQ_RUNFREE", 2.0))   # consecutive policy steps allowed there (2 = 40 ms)
_TQ_GROUPS = ("hip", "thigh", "calf", "wheel")


class _TQState:
    def __init__(self, env):
        robot = env.scene["robot"]
        names = robot.joint_names
        d = env.device
        legs = ("FL", "FR", "RL", "RR")
        self.ids = [names.index(f"{l}_{g}_joint") for l in legs for g in _TQ_GROUPS]
        self.grp = torch.tensor([_TQ_GROUPS.index(g) for l in legs for g in _TQ_GROUPS], device=d)
        wheel = self.grp == 3
        self.wheel = wheel
        self.kp = torch.where(wheel, torch.zeros(16, device=d), torch.full((16,), 40.0, device=d))
        self.kd = torch.where(wheel, torch.full((16,), 0.5, device=d), torch.ones(16, device=d))
        self.gear = torch.where(self.grp == 2, torch.full((16,), 2.0, device=d), torch.ones(16, device=d))
        self.stall = torch.where(wheel, torch.full((16,), 14.0, device=d), 38.71 * self.gear)
        self.step = -1
        self.out = None


def _tq_update(env):
    st = getattr(env, "_xt_tq", None)
    if st is None:
        st = env._xt_tq = _TQState(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
    data = env.scene["robot"].data
    q, w = data.joint_pos[:, st.ids], data.joint_vel[:, st.ids]
    qt, wt = data.joint_pos_target[:, st.ids], data.joint_vel_target[:, st.ids]
    tau = st.kp * (qt - q) + st.kd * (wt - w)
    one = torch.ones_like(w)
    lo_l, hi_l = measured_leg_limits(w, st.gear * one, one, one, 0.0 * one, one)
    wc = w.clamp(-90.0, 90.0)
    hi_w = torch.clamp(14.0 * (1.0 - wc / 45.0), max=14.0)
    lo_w = torch.clamp(14.0 * (-1.0 - wc / 45.0), min=-14.0)
    hi = torch.where(st.wheel, hi_w, hi_l)
    lo = torch.where(st.wheel, lo_w, lo_l)
    u_pos = torch.where(hi > 1e-6, tau / hi.clamp(min=1e-6), torch.where(tau > 1e-6, 2.0 * one, 0.0 * one))
    u_neg = torch.where(lo < -1e-6, tau / lo.clamp(max=-1e-6), torch.where(tau < -1e-6, 2.0 * one, 0.0 * one))
    u = torch.where(tau >= 0.0, u_pos, u_neg)
    sh = ((u - 0.85) / 0.10).clamp(0.0, 1.0).square()
    e = torch.maximum(torch.maximum(tau - torch.where(hi > 0, 0.95 * hi, hi), torch.where(lo < 0, 0.95 * lo, lo) - tau),
                      torch.zeros_like(tau))
    vi = (e / st.stall).square()
    # TQS4 (the team lead 26 Nov: "not at exactly the limit or very near to it for too long"): per joint, consecutive policy
    # steps at u >= RUN_U; cost ((run - RUN_FREE) / 3)^2 capped at 4, mean over joints and worst joint
    near = u >= RUN_U
    if getattr(st, "run", None) is None:
        st.run = torch.zeros_like(u)
    st.run = torch.where(near, st.run + 1.0, torch.zeros_like(st.run))
    st.run[env.episode_length_buf <= 1] = 0.0
    rc = ((st.run - RUN_FREE) / 3.0).clamp(0.0, 2.0).square()
    # TQS6 (the team lead: "thighs are barely used"): at 7 m/s the REAR thighs never reach their limit (tau rms 16.6 vs 29 N m
    # front) while the front legs and calves saturate. Reward the rear thighs' positive (driving) mechanical power while
    # their wheel touches the ground (substep contact), clipped at 150 W per leg, in units of 100 W.
    tau_c = torch.maximum(torch.minimum(tau, hi), lo)
    pw = (tau_c * w).clamp(0.0, 150.0) / 100.0                                    # [n, 16]
    fh = env.scene["wheels_ground_contact"].data.force_history
    touched = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > F_ON                 # [n, 4] FL FR RL RR
    rear_thigh = pw[:, [9, 13]]                                                   # RL / RR thigh in FL..RR x 4 order
    rtd = (rear_thigh * touched[:, 2:].float()).mean(1)
    st.out = dict(ms=sh.mean(1), ws=sh.max(1)[0], mv=vi.mean(1), wv=vi.max(1)[0], mr=rc.mean(1), wr=rc.max(1)[0],
                  rtd=rtd)
    m = _mask(env)
    _stat(env, "rear_thigh_drive_w", m, 100.0 * rtd)
    _stat(env, "front_thigh_drive_w", m, 100.0 * (pw[:, [1, 5]] * touched[:, :2].float()).mean(1))
    allm = torch.ones_like(m)
    for g, name in enumerate(_TQ_GROUPS):
        sel = st.grp == g
        _stat(env, f"tq_over95_{name}", m, (u[:, sel] >= 0.95).float().mean(1))
        _stat(env, f"tq_over95_{name}_all", allm, (u[:, sel] >= 0.95).float().mean(1))
        _stat(env, f"tq_longrun_{name}", m, (st.run[:, sel] > RUN_FREE).float().mean(1))
    return st.out


def _tq_term(key):
    def f(env):
        return _tq_update(env)[key]
    f.__name__ = f"_tq_{key}"
    return f


def arm21tqs_env_cfg(play=False):
    """TQS: R3D1 env + measured leg law on every env + requested-torque costs; no wheel-speed cost (the team lead: no omega
    derating)."""
    import dataclasses

    from mjlab.managers.event_manager import EventTermCfg

    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuatorCfg, measured_leg_law

    from .phase4_deploy_env_cfg import _leg_actuator
    cfg = arm21r3d1_env_cfg(play)
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    # the W3B lineage already runs MeasuredLegActuator legs (arm10 _meas_env_cfg); convert only if not
    acts = tuple(a if isinstance(a, MeasuredLegActuatorCfg) else _leg_actuator(a) for a in art.actuators)
    assert sum(isinstance(a, MeasuredLegActuatorCfg) for a in acts) == 2, [type(a) for a in acts]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=acts))
    if play:
        return cfg
    exact = dict(measured_frac=1.0, exact_frac=1.0, offset_nm=0.0, brake_range=(1.0, 1.0), derate_frac=0.0)
    if "leg_motor_law" in cfg.events:              # keep its position after the motor-strength events
        law = cfg.events["leg_motor_law"]
        law.params = {**law.params, **exact}
    else:
        cfg.events["leg_motor_law"] = EventTermCfg(func=measured_leg_law, mode="reset", params=exact)
    r = cfg.rewards
    r.pop("s_overspeed", None)
    for k, w in TQ_W.items():
        if w > 0.0:
            r[f"tq_{k}"] = RewardTermCfg(func=_tq_term(k), weight=-w)
    w_rtd = float(os.environ.get("XT_TQ_WRTD", 0.0))
    if w_rtd > 0.0:
        r["tq_rear_thigh_drive"] = RewardTermCfg(func=_tq_term("rtd"), weight=w_rtd)
    # TQS3: a wheel velocity target near the 45 rad/s no-load speed always requests 0.5 / 0.311 = 1.61 x the DC line
    # as the wheel spins up to it (airborne wheels) -> charge requested wheel targets above XT_S_REQTH (S2 removed it)
    if W_REQ > 0.0:
        r["s_request"] = RewardTermCfg(func=_s_term("req"), weight=-W_REQ)
    return cfg


def arm21tqw_runner_cfg():
    """TQW Stage A (rl/relabel_bc.py WheelProjBCPPO): wheel-only projected BC + DAgger of the fast clone; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:WheelProjBCPPO"
    cfg.save_interval = 10
    return cfg


# ---------------------------------------------------------------------------------------------------------------------
# TQW-H0 (26 Nov, design review Stage B): substep requested-torque tracking, adaptive per-joint occupancy cost,
# substep sustained cost, leg-extension cost, optional rear-thigh swing-braking cost (H1).
TQH = {k: float(os.environ.get(f"XT_TQH_{k.upper()}", d)) for k, d in (
    ("target", 0.30), ("every", 480.0), ("lam_leg", 0.05), ("lam_wheel", 0.10), ("lam_max", 0.6), ("ema", 0.98),
    ("wsm", 0.10), ("wsw", 0.20), ("wext", 0.40), ("wh1", 0.0))}
_L1, _L2 = 0.25, 0.2209


class _TQHState:
    def __init__(self, env):
        base = getattr(env, "_xt_tq", None) or _TQState(env)
        env._xt_tq = base
        n, d = env.num_envs, env.device
        self.base = base
        self.umax = torch.zeros(n, 16, device=d)
        self.trun = torch.zeros(n, 16, device=d)
        self.csum = torch.zeros(n, 16, device=d)
        self.nsub = 0
        self.lam = torch.where(base.wheel, torch.full((16,), TQH["lam_wheel"], device=d),
                               torch.full((16,), TQH["lam_leg"], device=d))
        self.p = torch.full((16,), TQH["target"], device=d)
        self.last_upd = 0
        self.step = -1
        self.out = None
        self.dt = env.physics_dt if hasattr(env, "physics_dt") else env.cfg.sim.mujoco.timestep


def _tq_usage(env, st):
    """Requested-torque usage u [n, 16] at the current (pre-substep) state, same envelope as _tq_update."""
    from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
    data = env.scene["robot"].data
    q, w = data.joint_pos[:, st.ids], data.joint_vel[:, st.ids]
    qt, wt = data.joint_pos_target[:, st.ids], data.joint_vel_target[:, st.ids]
    tau = st.kp * (qt - q) + st.kd * (wt - w)
    one = torch.ones_like(w)
    lo_l, hi_l = measured_leg_limits(w, st.gear * one, one, one, 0.0 * one, one)
    wc = w.clamp(-90.0, 90.0)
    hi = torch.where(st.wheel, torch.clamp(14.0 * (1.0 - wc / 45.0), max=14.0), hi_l)
    lo = torch.where(st.wheel, torch.clamp(14.0 * (-1.0 - wc / 45.0), min=-14.0), lo_l)
    u_pos = torch.where(hi > 1e-6, tau / hi.clamp(min=1e-6), torch.where(tau > 1e-6, 2.0 * one, 0.0 * one))
    u_neg = torch.where(lo < -1e-6, tau / lo.clamp(max=-1e-6), torch.where(tau < -1e-6, 2.0 * one, 0.0 * one))
    return torch.where(tau >= 0.0, u_pos, u_neg), tau, w


def _tqh_install(env):
    st = getattr(env, "_xt_tqh", None)
    if st is not None:
        return st
    st = env._xt_tqh = _TQHState(env)
    orig = env.sim.step

    def step(*a, **k):
        u, _, _ = _tq_usage(env, st.base)
        st.umax = torch.maximum(st.umax, u)
        st.trun = torch.where(u >= 0.98, st.trun + st.dt, torch.zeros_like(st.trun))
        st.csum = st.csum + ((st.trun - 0.04) / 0.04).clamp(0.0, 2.0).square()
        st.nsub += 1
        return orig(*a, **k)
    env.sim.step = step
    return st


def _tqh_update(env):
    st = _tqh_install(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    U = st.umax
    fresh = env.episode_length_buf <= 1
    occ = ((U - 0.90) / 0.05).clamp(0.0, 1.0)
    occ_cost = (occ * st.lam).sum(1)
    sust = st.csum / max(st.nsub, 1)
    m = _mask(env)
    # adaptive lambda: EMA of the per-joint occupancy on settled sprint samples
    if m.any():
        p_now = (U[m] >= 0.95).float().mean(0)
        st.p = TQH["ema"] * st.p + (1.0 - TQH["ema"]) * p_now
    if env.common_step_counter - st.last_upd >= TQH["every"]:
        st.last_upd = env.common_step_counter
        st.lam = (st.lam + 0.5 * (st.p - TQH["target"])).clamp(0.0, TQH["lam_max"])
    # leg extension from the knee angle (calf joint 0 = straight)
    data = env.scene["robot"].data
    qc = data.joint_pos[:, [st.base.ids[i] for i in (2, 6, 10, 14)]]
    rho = torch.sqrt(_L1 ** 2 + _L2 ** 2 + 2 * _L1 * _L2 * torch.cos(qc)) / (_L1 + _L2)
    ext = ((rho - 0.93) / 0.04).clamp(min=0.0).square().mean(1)
    # H1: rear-thigh negative power in swing (rear wheel off the ground), per 100 W
    _, tau, w = _tq_usage(env, st.base)
    fh = env.scene["wheels_ground_contact"].data.force_history
    touched = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > F_ON
    negp = (-(tau * w)).clamp(min=0.0)[:, [9, 13]]
    h1 = (negp * (~touched[:, 2:]).float()).sum(1) / 100.0
    st.out = dict(occ=torch.where(fresh, torch.zeros_like(occ_cost), occ_cost),
                  sm=torch.where(fresh, torch.zeros_like(occ_cost), sust.mean(1)),
                  sw=torch.where(fresh, torch.zeros_like(occ_cost), sust.max(1)[0]),
                  ext=ext, h1=h1)
    for g, name in enumerate(_TQ_GROUPS):
        sel = st.base.grp == g
        _stat(env, f"tqh_occ95_{name}", m, (U[:, sel] >= 0.95).float().max(1)[0])
        _stat(env, f"tqh_lam_{name}", torch.ones_like(m), st.lam[sel].max().expand(env.num_envs))
        _stat(env, f"tqh_run40_{name}", m, (st.trun[:, sel] > 0.04).float().max(1)[0])
    _stat(env, "tqh_rho_max", m, rho.max(1)[0])
    _stat(env, "tqh_rear_thigh_swing_brake_w", m, 100.0 * h1)
    # reset tick accumulators
    st.umax = torch.zeros_like(st.umax)
    st.csum = torch.zeros_like(st.csum)
    st.nsub = 0
    return st.out


def _tqh_term(key):
    def f(env):
        return _tqh_update(env)[key]
    f.__name__ = f"_tqh_{key}"
    return f


def arm21tqh_env_cfg(play=False):
    """TQW-H0 / H1: Arm21TQS env + substep adaptive occupancy, sustained, extension (and optional H1) costs."""
    cfg = arm21tqs_env_cfg(play)
    if play:
        return cfg
    r = cfg.rewards
    r["tqh_occ"] = RewardTermCfg(func=_tqh_term("occ"), weight=-1.0)
    r["tqh_sust_mean"] = RewardTermCfg(func=_tqh_term("sm"), weight=-TQH["wsm"])
    r["tqh_sust_worst"] = RewardTermCfg(func=_tqh_term("sw"), weight=-TQH["wsw"])
    r["tqh_ext"] = RewardTermCfg(func=_tqh_term("ext"), weight=-TQH["wext"])
    if TQH["wh1"] > 0.0:
        r["tqh_h1"] = RewardTermCfg(func=_tqh_term("h1"), weight=-TQH["wh1"])
    # H0b (26 Nov): H0 slowed 6.12 -> 5.93 m/s in 50 updates (calf / thigh lambdas climbed to 0.45 / 0.30): make slowing
    # dearer -> monotonic velocity reward x XT_S2_VW
    vw = float(os.environ.get("XT_S2_VW", 1.0))
    if "s2_velocity" in r and vw != 1.0:
        import dataclasses
        r["s2_velocity"] = dataclasses.replace(r["s2_velocity"], weight=r["s2_velocity"].weight * vw)
    return cfg


def arm21rtpd_runner_cfg():
    """RTPD (rl/relabel_bc.py RearThighPushBCPPO): BC + DAgger of a policy with the rear-thigh push added; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:RearThighPushBCPPO"
    cfg.save_interval = 10
    return cfg


# ---------------------------------------------------------------------------------------------------------------------
# TQFit env side (26 Nov, design review)
TQF_ENV = float(os.environ.get("XT_TQF_ENV", 0.90))


def _envelope_scale(env, env_ids, scale: float = 0.9):
    """Reset event: every actuator's saturation_effort = its nominal x scale (in place: fused groups alias these)."""
    robot = env.scene["robot"]
    for a in robot.actuators:
        sat = getattr(a, "saturation_effort", None)
        if sat is None or not torch.is_tensor(sat):
            continue
        if not hasattr(a, "_xt_sat_nom"):
            a._xt_sat_nom = sat.detach().clone()
        ids = env_ids if env_ids is not None else slice(None)
        sat[ids] = a._xt_sat_nom[ids] * scale


class _TQFState:
    def __init__(self, env):
        robot = env.scene["robot"]
        names = robot.joint_names
        self.wids = [names.index(f"{l}_wheel_joint") for l in ("FL", "FR", "RL", "RR")]
        n, d = env.num_envs, env.device
        self.s1 = torch.zeros(n, 4, device=d)
        self.ub = torch.full((n, 4), 1e9, device=d)
        self.lb = torch.full((n, 4), -1e9, device=d)
        self.k = 0
        self.step = -1


def _tqf_install(env):
    st = getattr(env, "_xt_tqf", None)
    if st is not None:
        return st
    st = env._xt_tqf = _TQFState(env)
    orig = env.sim.step

    def step(*a, **kw):
        data = env.scene["robot"].data
        w = data.joint_vel[:, st.wids]
        wt = data.joint_vel_target[:, st.wids]
        wc = w.clamp(-90.0, 90.0)
        hi = torch.clamp(14.0 * (1.0 - wc / 45.0), max=14.0)
        lo = torch.clamp(14.0 * (-1.0 - wc / 45.0), min=-14.0)
        tau = torch.maximum(torch.minimum(0.5 * (wt - w), TQF_ENV * hi), TQF_ENV * lo)
        st.s1 = st.s1 + w + tau / 0.5
        st.ub = torch.minimum(st.ub, w + torch.where(hi > 0, 0.95 * hi, hi) / 0.5)
        st.lb = torch.maximum(st.lb, w + torch.where(lo < 0, 0.95 * lo, lo) / 0.5)
        st.k += 1
        return orig(*a, **kw)
    env.sim.step = step
    return st


def _tqf_term(env):
    """Publishes the fitted wheel actions of the policy step that just ran (TQFIT_SHARED), returns zeros."""
    from xterra_loco.mjlab.rl.relabel_bc import TQFIT_SHARED
    st = _tqf_install(env)
    if st.step != env.common_step_counter:
        st.step = env.common_step_counter
        if st.k > 0:
            fit = st.s1 / st.k
            ub = torch.maximum(st.ub, st.lb)
            fit = torch.minimum(torch.maximum(fit, st.lb), ub).clamp(-45.0, 45.0)
            TQFIT_SHARED["label"] = (fit / 5.0).detach().clone()
            _stat(env, "tqf_fit_wheel_target", torch.ones(env.num_envs, dtype=torch.bool, device=env.device),
                  fit.abs().mean(1))
        st.s1 = torch.zeros_like(st.s1)
        st.ub = torch.full_like(st.ub, 1e9)
        st.lb = torch.full_like(st.lb, -1e9)
        st.k = 0
    return torch.zeros(env.num_envs, device=env.device)


def arm21tqf_env_cfg(play=False):
    """TQFit: Arm21TQS env with every actuator at XT_TQF_ENV of nominal and the fitted-wheel-label hook."""
    from mjlab.managers.event_manager import EventTermCfg
    cfg = arm21tqs_env_cfg(play)
    if play:
        return cfg
    cfg.events["envelope_scale"] = EventTermCfg(func=_envelope_scale, mode="reset", params={"scale": TQF_ENV})
    cfg.rewards["tqf_hook"] = RewardTermCfg(func=_tqf_term, weight=1e-9)
    return cfg


def arm21tqf_runner_cfg():
    """TQFit (rl/relabel_bc.py TQFitBCPPO): BC of the clone's legs + fitted wheel targets; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:TQFitBCPPO"
    cfg.save_interval = 5
    return cfg


def arm21a1_runner_cfg():
    """Objective A1 (rl/relabel_bc.py KneeGuardBCPPO): BC + DAgger of YS3-620 + the sprint-gated knee wrapper; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:KneeGuardBCPPO"
    cfg.save_interval = 10
    return cfg


# ===================== Objective B1 (27 Nov): fixed whole-episode actuator delay, PPO fine-tune =====================
B1_LAGS = tuple(int(v) for v in os.environ.get("XT_B_LAGS", "0,2,4,6").split(","))
B1_LAGP = tuple(float(v) for v in os.environ.get("XT_B_LAGP", "0.2,0.2,0.3,0.3").split(","))
B1_MAX_LAG = 7
assert len(B1_LAGS) == len(B1_LAGP) and all(0 <= v <= B1_MAX_LAG for v in B1_LAGS), (B1_LAGS, B1_LAGP)


B4_FRAC = float(os.environ.get("XT_B4_JIT_FRAC", "0"))
B4_MAX = int(os.environ.get("XT_B4_JIT_MAX", "4"))
B4_TAU = tuple(float(v) for v in os.environ.get("XT_B4_TAU", "20,500").split(","))


def _b4_reset(env, env_ids):
    """m22: at reset, a share B4_FRAC of the reset envs gets a drifting delay with its own hold time tau."""
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_b4_jit"):
        env._xt_b4_jit = torch.zeros(n, dtype=torch.bool, device=dev)
        env._xt_b4_p = torch.zeros(n, device=dev)
    k = int(len(env_ids))
    env._xt_b4_jit[env_ids] = torch.rand(k, device=dev) < B4_FRAC
    lo, hi = B4_TAU
    tau = torch.exp(torch.empty(k, device=dev).uniform_(float(torch.log(torch.tensor(lo))), float(torch.log(torch.tensor(hi)))))
    env._xt_b4_p[env_ids] = 1.0 - torch.exp(-20.0 / tau)


B5_SPRINT = os.environ.get("XT_B5_SPRINT", "0") == "1"
B5_W = float(os.environ.get("XT_B5_W", "0"))
B5_D = float(os.environ.get("XT_B5_D", "0.22"))
B5_WIN = float(os.environ.get("XT_B5_WIN", "0.2"))
B5_JUMP = tuple(float(v) for v in os.environ.get("XT_B5_JUMP", "").split(",") if v)
B5_VMIN = float(os.environ.get("XT_B5_VMIN", "6.0"))


def _b5_set(env, ids, lag):
    env._xt_b1_lag[ids] = lag
    for a in env.scene["robot"].actuators:
        a.set_lags(lag, ids)


def _b5_jump_step(env, ids):
    """m23b: scripted delay jumps at top speed on drift-capable envs."""
    lo, hi, hold, g0, g1 = B5_JUMP
    lo, hi = int(lo), int(hi)
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_b5_jt"):
        env._xt_b5_jt = torch.zeros(n, device=dev)
        env._xt_b5_inj = torch.zeros(n, dtype=torch.bool, device=dev)
        env._xt_b5_gap = torch.empty(n, device=dev).uniform_(g0, g1)
    fast_all = _b5_sprinting(env) & (env.scene["robot"].data.root_link_lin_vel_b[:, 0] > B5_VMIN)
    env._xt_b5_fast = fast_all
    jit = env._xt_b4_jit[ids]
    fast = ids[jit & fast_all[ids]]
    slow = ids[jit & ~fast_all[ids]]
    if slow.numel():
        b = slow[env._xt_b1_lag[slow] != env._xt_b5_base[slow]]
        if b.numel():
            _b5_set(env, b, env._xt_b5_base[b])
        env._xt_b5_inj[slow] = False
        env._xt_b5_jt[slow] = 0.0
    if fast.numel() == 0:
        return
    env._xt_b5_jt[fast] += env.step_dt
    inj = env._xt_b5_inj[fast]
    jt = env._xt_b5_jt[fast]
    end = fast[inj & (jt >= hold)]
    start = fast[~inj & (jt >= env._xt_b5_gap[fast])]
    keep_low = fast[~inj & (jt < env._xt_b5_gap[fast]) & (env._xt_b1_lag[fast] != lo)]
    low = torch.cat([end, keep_low])
    if low.numel():
        _b5_set(env, low, torch.full((low.numel(),), lo, dtype=torch.long, device=dev))
    if end.numel():
        env._xt_b5_inj[end] = False
        env._xt_b5_jt[end] = 0.0
        env._xt_b5_gap[end] = torch.empty(end.numel(), device=dev).uniform_(g0, g1)
    if start.numel():
        _b5_set(env, start, torch.full((start.numel(),), hi, dtype=torch.long, device=dev))
        env._xt_b5_inj[start] = True
        env._xt_b5_jt[start] = 0.0
        env._xt_b5_t[start] = 0.0
        env._xt_b5_gate[start] = True


def _b5_sprinting(env):
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded
    c = env.command_manager.get_term("twist").command
    return (c[:, 0] > 5.5) & (c[:, 1].abs() < 0.2) & (c[:, 2].abs() < 0.3) & _flat_tile(env) & ~_loaded(env)


def _b5_state(env):
    if not hasattr(env, "_xt_b5_t"):
        n, dev = env.num_envs, env.device
        env._xt_b5_t = torch.full((n,), 1e9, device=dev)          # time since the last qualifying delay rise
        env._xt_b5_gate = torch.zeros(n, dtype=torch.bool, device=dev)
        env._xt_b5_base = env._xt_b1_lag.clone()
    return env


def _b4_step(env, env_ids):
    """m22: every policy step, drifting-delay envs redraw their lag with probability p (uniform 0..B4_MAX).
    m23 (XT_B5_SPRINT): only while sprinting; outside the sprint the env returns to its episode lag; qualifying rises
    start the hinge window."""
    if not hasattr(env, "_xt_b4_jit") or not hasattr(env, "_xt_b1_lag"):
        return
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    if B5_SPRINT or B5_W > 0.0:
        _b5_state(env)
        env._xt_b5_t[ids] += env.step_dt
    if B5_JUMP:
        _b5_jump_step(env, ids)
        return
    if B5_SPRINT:
        sp = _b5_sprinting(env)
        back = ids[env._xt_b4_jit[ids] & ~sp[ids] & (env._xt_b1_lag[ids] != env._xt_b5_base[ids])]
        if back.numel():
            env._xt_b1_lag[back] = env._xt_b5_base[back]
            for a in env.scene["robot"].actuators:
                a.set_lags(env._xt_b5_base[back], back)
        ids = ids[sp[ids]]
    ids = ids[env._xt_b4_jit[ids]]
    if ids.numel() == 0:
        return
    ids = ids[torch.rand(ids.numel(), device=env.device) < env._xt_b4_p[ids]]
    if ids.numel() == 0:
        return
    lag = torch.randint(0, B4_MAX + 1, (ids.numel(),), device=env.device)
    if B5_SPRINT or B5_W > 0.0:
        old = env._xt_b1_lag[ids]
        rise = ids[(lag - old >= 2) & (lag >= 3)]
        if rise.numel():
            env._xt_b5_t[rise] = 0.0
            env._xt_b5_gate[rise] = env.command_manager.get_term("twist").command[rise, 0] > 5.0
    env._xt_b1_lag[ids] = lag
    for a in env.scene["robot"].actuators:
        a.set_lags(lag, ids)


def _b5_hinge(env):
    """m23: hinge on the closest same-side wheel-centre approach within the last policy step, in rise windows."""
    from .phase4_arm20a_env_cfg import _wheel_ids
    if not hasattr(env, "_xt_b5_t"):
        return torch.zeros(env.num_envs, device=env.device)
    rob = env.scene["robot"]
    pos = rob.data.geom_pos_w[:, _wheel_ids(env)]                                 # FL, RL, FR, RR
    if not hasattr(env, "_xt_b5_bodies"):
        bid, names = rob.find_bodies(["FL_wheel", "RL_wheel", "FR_wheel", "RR_wheel"], preserve_order=True)
        env._xt_b5_bodies = bid
    vel = rob.data.body_link_lin_vel_w[:, env._xt_b5_bodies]
    dmin = None
    for a, b in ((0, 1), (2, 3)):
        r = pos[:, a] - pos[:, b]
        v = vel[:, a] - vel[:, b]
        tau = ((r * v).sum(-1) / (v * v).sum(-1).clamp_min(1e-9)).clamp(0.0, env.step_dt)   # look back over the step
        d = (r - v * tau.unsqueeze(-1)).norm(dim=-1)
        d = torch.minimum(d, r.norm(dim=-1))
        dmin = d if dmin is None else torch.minimum(dmin, d)
    on = (env._xt_b5_t < B5_WIN) & env._xt_b5_gate & (env.episode_length_buf > 1)
    cost = ((B5_D - dmin) / 0.03).clamp(0.0, 2.0).square()
    _d2_stat(env, "b5_window_share", torch.ones_like(on), on.float())
    _d2_stat(env, "b5_under_d_share", on, (dmin < B5_D).float())
    return torch.where(on, cost, torch.zeros_like(cost))


def _b4_mask_term(env):
    m = getattr(env, "_xt_b4_jit", None)
    m = m.clone() if m is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if B5_JUMP and hasattr(env, "_xt_b5_fast"):
        m = m & env._xt_b5_fast
        if hasattr(env, "_xt_b5_t"):
            m = m | ((env._xt_b5_t < B5_WIN) & env._xt_b5_gate)
    elif B5_SPRINT and hasattr(env, "_xt_b1_lag"):
        m = m & _b5_sprinting(env)
        if hasattr(env, "_xt_b5_t"):
            m = m | ((env._xt_b5_t < B5_WIN) & env._xt_b5_gate)
    if M37_ON:
        m = m | _m37_pert(env)
    env.extras["b4_jit_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


W5_SCHED = os.environ.get("XT_W5_SCHED", "")
W5_STEPS = int(os.environ.get("XT_W5_STEPS", "48"))
W5_EDGE = float(os.environ.get("XT_W5_EDGE", "0"))
W5_OUT = tuple(float(v) for v in os.environ.get("XT_W5_OUT", "").split(",") if v)   # m26: frac, w_lo, w_hi
W8 = tuple(float(v) for v in os.environ.get("XT_W8", "").split(",") if v)              # m28: pnom, nom_lo, nom_hi, lo, hi
W8_RAMP = tuple(float(v) for v in os.environ.get("XT_W8_RAMP", "").split(",") if v)    # m28: updates, lo0
W8_CHG = tuple(float(v) for v in os.environ.get("XT_W8_CHG", "").split(",") if v)      # m28: p, t_lo, t_hi
_W5_PTS = [tuple(float(v) for v in p.split(":")) for p in W5_SCHED.split(",") if p]


def _w5_damping(w):
    return (14.0 * (1.0 - w / 45.0) - 0.2) / w


def _w5_range(env):
    """m24: (lo, hi, updates since this run started) of the wheel-max schedule."""
    c = int(env.common_step_counter)
    if not hasattr(env, "_xt_w5_t0") or abs(c - env._xt_w5_last) > 5000:      # first call, or the counter was restored
        env._xt_w5_t0 = c
    env._xt_w5_last = c
    u = (c - env._xt_w5_t0) / float(W5_STEPS)
    p = _W5_PTS
    if u <= p[0][0]:
        return p[0][1], p[0][2], u
    for (u0, l0, h0), (u1, l1, h1) in zip(p, p[1:]):
        if u <= u1:
            f = (u - u0) / max(u1 - u0, 1e-9)
            return l0 + f * (l1 - l0), h0 + f * (h1 - h0), u
    return p[-1][1], p[-1][2], u


def _w5_reset(env, env_ids):
    """m24: at reset, draw each env's wheel actual max W from the scheduled range and set its wheel joint damping."""
    n, dev = env.num_envs, env.device
    asset = env.scene["robot"]
    if not hasattr(env, "_xt_w5"):
        env._xt_w5 = torch.full((n,), 40.0, device=dev)
        ids = [i for i, nm in enumerate(asset.joint_names) if nm.endswith("_wheel_joint")]
        assert len(ids) == 4, ("wheel joints", asset.joint_names)
        env._xt_w5_adr = asset.indexing.joint_v_adr[torch.tensor(ids, device=dev)].to(dev).long()
        print(f"[INFO] m24 wheel-max schedule {_W5_PTS}, wheel dof addresses {env._xt_w5_adr.tolist()}, "
              f"XML damping {env.sim.model.dof_damping[0, env._xt_w5_adr].tolist()}")
    if env_ids is None:
        env_ids = torch.arange(n, device=dev)
    env_ids = env_ids.to(dev).long()
    lo, hi, u = _w5_range(env)
    k = int(env_ids.numel())
    w = lo + (hi - lo) * torch.rand(k, device=dev)
    if W5_EDGE > 0.0 and hi > lo:
        r = torch.rand(k, device=dev)
        w = torch.where(r < 0.5 * W5_EDGE, torch.full_like(w, lo), torch.where(r < W5_EDGE, torch.full_like(w, hi), w))
    if W5_OUT:
        o = torch.rand(k, device=dev) < W5_OUT[0]
        pick = torch.where(torch.rand(k, device=dev) < 0.5, torch.full_like(w, W5_OUT[1]), torch.full_like(w, W5_OUT[2]))
        w = torch.where(o, pick, w)
    if W8:                                       # m28: the friend's W distribution (+ ramp of the low end)
        w = _w8_draw(env, k, dev)
        nx = getattr(env, "_xt_w8_next", None)
        if nx is None:
            nx = env._xt_w8_next = torch.full((n,), 1e9, device=dev)
        if W8_CHG:
            now = float(env.common_step_counter) * env.step_dt
            nx[env_ids] = now + W8_CHG[1] + (W8_CHG[2] - W8_CHG[1]) * torch.rand(k, device=dev)
    env._xt_w5[env_ids] = w
    d = _w5_damping(w)
    eg, ag = torch.meshgrid(env_ids.int(), env._xt_w5_adr.int(), indexing="ij")
    field = env.sim.model.dof_damping
    field[eg, ag] = d.unsqueeze(1).expand(k, 4).contiguous().to(field.dtype)
    allm = torch.ones(n, dtype=torch.bool, device=dev)
    _d2_stat(env, "w5_lo", allm[:1], torch.full((1,), lo, device=dev))
    _d2_stat(env, "w5_hi", allm[:1], torch.full((1,), hi, device=dev))
    _d2_stat(env, "w5_W", allm, env._xt_w5)
    _d2_stat(env, "w5_update", allm[:1], torch.full((1,), u, device=dev))


def _b1_set_lag(env, env_ids):
    """Reset event: one lag (physics steps) per env, the same on every actuator group, held for the episode."""
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_b1_lag"):
        env._xt_b1_lag = torch.zeros(n, dtype=torch.long, device=dev)
        env._xt_b1_choices = torch.tensor(B1_LAGS, dtype=torch.long, device=dev)
        env._xt_b1_p = torch.tensor(B1_LAGP, dtype=torch.float, device=dev)
    if env_ids is None:
        env_ids = torch.arange(n, device=dev)
    k = torch.multinomial(env._xt_b1_p, int(len(env_ids)), replacement=True)
    lag = env._xt_b1_choices[k]
    env._xt_b1_lag[env_ids] = lag
    for a in env.scene["robot"].actuators:
        a.set_lags(lag, env_ids)
    if B4_FRAC > 0.0:
        _b4_reset(env, env_ids)
    if hasattr(env, "_xt_b5_t"):
        env._xt_b5_base[env_ids] = lag
        env._xt_b5_t[env_ids] = 1e9
        env._xt_b5_gate[env_ids] = False
    if hasattr(env, "_xt_b5_jt"):
        env._xt_b5_jt[env_ids] = 0.0
        env._xt_b5_inj[env_ids] = False


def _b1_stats(env, env_ids):
    """Logged every reset: share of envs per lag, and the worst mismatch between the intended lag and what each
    actuator's delay buffer holds (must stay 0: a non-zero value means a buffer resampled or was never set)."""
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is None:
        return {}
    out = {f"b1_lag{v}_frac": float((lag == v).float().mean()) for v in B1_LAGS}
    bad, nbuf = 0.0, 0
    for a in env.scene["robot"].actuators:
        buf = getattr(a, "_delay_buffer", None)
        if buf is None:
            continue
        nbuf += 1
        bad = max(bad, float((buf.current_lags - lag).abs().max()))
    out["b1_lag_mismatch"] = bad
    out["b1_delay_buffers"] = float(nbuf)
    return out


def arm21b1_env_cfg(play=False):
    import dataclasses

    from mjlab.managers.event_manager import EventTermCfg
    cfg = arm21s1_env_cfg(play)
    if play:
        return cfg
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = tuple(dataclasses.replace(a, delay_min_lag=0, delay_max_lag=B1_MAX_LAG, delay_hold_prob=1.0,
                                     delay_update_period=100_000_000, delay_per_env_phase=True)
                 for a in art.actuators)
    assert len(acts) == 3, [type(a) for a in acts]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=acts))
    cfg.events["b1_set_lag"] = EventTermCfg(func=_b1_set_lag, mode="reset")
    cfg.curriculum["b1_stats"] = CurriculumTermCfg(func=_b1_stats)
    return cfg


def arm21b1_runner_cfg():
    """Objective B1: joint PPO from a1e_919 (rl/joint_bc.py), fixed LR XT_B_LR, critic warm-up 10, BC weight XT_Y_BC."""
    cfg = arm21y_runner_cfg("arm21b1")
    cfg.algorithm.learning_rate = float(os.environ.get("XT_B_LR", 1e-5))
    cfg.save_interval = 10
    cfg.max_iterations = 40
    return cfg


# ===================== Objective B1b (27 Nov): B1 + the first leg-leg contact ends the episode =====================
B1B_ALL = os.environ.get("XT_B_TERM_ALL", "0") == "1"
B1B_SENSORS = ("leg_contact_rl", "leg_contact_rr", "leg_contact_fr")
# wheel geom order of phase4_arm20a_env_cfg._wheel_ids: FL, RL, FR, RR
B1B_PAIRS = ((0, 1, "fl_rl"), (2, 3, "fr_rr"), (0, 2, "fl_fr"), (1, 3, "rl_rr"), (0, 3, "fl_rr"), (1, 2, "rl_fr"))


def _b1b_contact(env):
    from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensor

    from .phase4_arm20a_env_cfg import _wheel_ids
    from .phase4_arm20g_env_cfg import _flat_tile
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for n in B1B_SENSORS:
        s = env.scene[n]
        assert isinstance(s, EpisodeContactSensor), n
        hit |= s.touched
    hit &= env.episode_length_buf > 1
    if not B1B_ALL:
        hit &= _flat_tile(env)
    if bool(hit.any()):
        st = env.__dict__.setdefault("_xt_b1b", {})
        pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)][hit]
        dist = torch.stack([(pos[:, i] - pos[:, j]).norm(dim=1) for i, j, _ in B1B_PAIRS], dim=1)
        near = dist.argmin(dim=1)
        for k, (_, _, name) in enumerate(B1B_PAIRS):
            st[name] = st.get(name, 0.0) + float((near == k).sum())
        st["gap_sum"] = st.get("gap_sum", 0.0) + float(dist.min(dim=1).values.sum())
        lag = getattr(env, "_xt_b1_lag", None)
        if lag is not None:
            for v in B1_LAGS:
                st[f"lag{v}"] = st.get(f"lag{v}", 0.0) + float((lag[hit] == v).sum())
        early = env.episode_length_buf[hit].float() * float(env.step_dt) < 3.0
        st["early"] = st.get("early", 0.0) + float(early.sum())
        st["n"] = st.get("n", 0.0) + float(hit.sum())
    return hit


def _b1b_stats(env, env_ids):
    st = getattr(env, "_xt_b1b", None)
    names = [p[2] for p in B1B_PAIRS] + [f"lag{v}" for v in B1_LAGS] + ["early"]
    out = {"b1b_contact_terms": 0.0}
    if st:
        n = max(st.get("n", 0.0), 1.0)
        out["b1b_contact_terms"] = st.get("n", 0.0)
        out["b1b_nearest_gap_mm"] = 1000.0 * st.get("gap_sum", 0.0) / n
        for k in names:
            out[f"b1b_{k}_frac"] = st.get(k, 0.0) / n
        st.clear()
    return out


def arm21b1b_env_cfg(play=False):
    cfg = arm21b1_env_cfg(play)
    if play:
        return cfg
    names = {s.name for s in cfg.scene.sensors}
    assert set(B1B_SENSORS) <= names, sorted(names)
    assert "limb_contact" in cfg.rewards
    cfg.terminations["b1_contact"] = TerminationTermCfg(func=_b1b_contact)
    cfg.curriculum["b1b_stats"] = CurriculumTermCfg(func=_b1b_stats)
    return cfg


B1B_FAIL = float(os.environ.get("XT_B_FAIL", 100.0))


def _b1b_fail(env):
    return env.termination_manager.get_term("b1_contact").float()


_arm21b1b_base_cfg = arm21b1b_env_cfg


def arm21b1b_env_cfg(play=False):  # noqa: F811
    cfg = _arm21b1b_base_cfg(play)
    if play or B1B_FAIL <= 0.0:
        return cfg
    cfg.rewards["b1_contact_fail"] = RewardTermCfg(func=_b1b_fail, weight=-B1B_FAIL)
    return cfg


# ===================== Objective B1c (27 Nov): B1b + BC hold on the low-delay episodes =====================
B1C_LAGMAX = int(os.environ.get("XT_B_BC_LAGMAX", 2))


def _b1c_mask_term(env):
    """extras["b1_bc_mask"]: this env's episode lag is <= B1C_LAGMAX physics steps. Terminates nothing."""
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is None:
        m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        m = lag <= B1C_LAGMAX
    env.extras["b1_bc_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def arm21b1c_env_cfg(play=False):
    cfg = arm21b1b_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["b1_bc_mask"] = TerminationTermCfg(func=_b1c_mask_term)
    return cfg


def arm21b1c_runner_cfg():
    cfg = arm21b1_runner_cfg()
    cfg.algorithm.anchor_mask_key = "b1_bc_mask"
    return cfg


# ===================== Objective B2 (27 Nov night): push recovery costs on top of B1c =====================
B2_WIN = float(os.environ.get("XT_B2_WIN", 1.5))
B2_W = {k: float(os.environ.get(f"XT_B2_W{k.upper()}", v)) for k, v in
        (("vy", 0.5), ("roll", 0.5), ("dip", 0.5), ("yaw", 0.3))}
B2_FORCE = tuple(float(v) for v in os.environ.get("XT_B2_FORCE", "150,300").split(","))
B2_COOL = tuple(float(v) for v in os.environ.get("XT_B2_COOL", "2.5,5.0").split(","))


class _B2State:
    def __init__(self, env):
        n, dev = env.num_envs, env.device
        self.t = torch.full((n,), 1e9, device=dev)        # time since the last push onset
        self.prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self.vx0 = torch.zeros(n, device=dev)
        self.step = -1
        self.cost = {k: torch.zeros(n, device=dev) for k in B2_W}
        self.acc = {}


def _b2_update(env):
    st = getattr(env, "_xt_b2", None)
    if st is None:
        st = env._xt_b2 = _B2State(env)
    if st.step == env.common_step_counter:
        return st
    st.step = env.common_step_counter
    push = env.event_manager.get_term_cfg("push_force").func
    active = push._active.clone()
    robot = env.scene["robot"]
    vel = robot.data.root_link_lin_vel_b
    onset = active & ~st.prev
    st.prev = active
    fresh = env.episode_length_buf <= 1
    st.t = torch.where(fresh, torch.full_like(st.t, 1e9), st.t + float(env.step_dt))
    st.t = torch.where(onset, torch.zeros_like(st.t), st.t)
    st.vx0 = torch.where(onset, vel[:, 0], st.vx0)
    win = st.t < B2_WIN
    g = robot.data.projected_gravity_b
    roll = torch.atan2(g[:, 1], -g[:, 2])
    wz = robot.data.root_link_ang_vel_b[:, 2]
    wz_cmd = env.command_manager.get_command("twist")[:, 2]
    raw = {"vy": (vel[:, 1] / 0.25).square(), "roll": (roll / 0.0524).square(),
           "dip": ((st.vx0 - vel[:, 0]).clamp_min(0.0) / 0.35).square(), "yaw": ((wz - wz_cmd) / 0.5).square()}
    for k in B2_W:
        st.cost[k] = torch.where(win, raw[k].clamp(max=4.0), torch.zeros_like(raw[k]))
    a = st.acc
    a["n_on"] = a.get("n_on", 0.0) + float(onset.sum())
    a["n_on_fast"] = a.get("n_on_fast", 0.0) + float((onset & (vel[:, 0] >= 5.0)).sum())
    a["vx0_sum"] = a.get("vx0_sum", 0.0) + float(vel[onset, 0].sum())
    nw = float(win.sum())
    a["n_win"] = a.get("n_win", 0.0) + nw
    if nw > 0:
        a["vy"] = a.get("vy", 0.0) + float(vel[win, 1].abs().sum())
        a["roll"] = a.get("roll", 0.0) + float(roll[win].abs().sum())
        a["dip"] = a.get("dip", 0.0) + float((st.vx0 - vel[:, 0]).clamp_min(0.0)[win].sum())
    return st


def _b2_term(key):
    def f(env):
        return _b2_update(env).cost[key]
    f.__name__ = f"b2_{key}"
    return f


def _b2_stats(env, env_ids):
    st = getattr(env, "_xt_b2", None)
    if st is None:
        return {}
    a = st.acc
    out = {"b2_pushes": a.get("n_on", 0.0)}
    if a.get("n_on", 0.0) > 0:
        out["b2_fast_share"] = a.get("n_on_fast", 0.0) / a["n_on"]
        out["b2_vx_at_push"] = a.get("vx0_sum", 0.0) / a["n_on"]
    if a.get("n_win", 0.0) > 0:
        n = a["n_win"]
        out["b2_win_abs_vy"] = a.get("vy", 0.0) / n
        out["b2_win_abs_roll_deg"] = 57.2958 * a.get("roll", 0.0) / n
        out["b2_win_dip"] = a.get("dip", 0.0) / n
    st.acc = {}
    return out


def _b2_mask_term(env):
    """extras["b1_bc_mask"]: 0 ms (lag <= B1C_LAGMAX) episodes outside the post-push window."""
    lag = getattr(env, "_xt_b1_lag", None)
    st = _b2_update(env)
    if lag is None:
        m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        m = (lag <= B1C_LAGMAX) & (st.t >= B2_WIN + 0.5)
    env.extras["b1_bc_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def arm21b2_env_cfg(play=False):
    cfg = arm21b1c_env_cfg(play)
    if play:
        return cfg
    push = cfg.events["push_force"]
    push.params = {**push.params, "force_magnitude": B2_FORCE, "duration_s": (0.1, 0.1), "cooldown_s": B2_COOL,
                   "lateral_frac": 1.0}
    cfg.terminations["b1_bc_mask"] = TerminationTermCfg(func=_b2_mask_term)
    for k, w in B2_W.items():
        if w > 0.0:
            cfg.rewards[f"b2_{k}"] = RewardTermCfg(func=_b2_term(k), weight=-w)
    cfg.curriculum["b2_stats"] = CurriculumTermCfg(func=_b2_stats)
    return cfg


# B2 (smoke 27 Nov 06:16): only 11-18 % of pushes landed at vx >= 5 (mean vx at the push 2.4-2.9), because the pure
# exam / sprint envs are excluded. XT_B2_PUSH_PURE=1 pushes them too.
_arm21b2_base_cfg = arm21b2_env_cfg


def arm21b2_env_cfg(play=False):  # noqa: F811
    cfg = _arm21b2_base_cfg(play)
    if play or os.environ.get("XT_B2_PUSH_PURE", "1") != "1":
        return cfg
    push = cfg.events["push_force"]
    push.params = {**push.params, "exclude_attr": None}
    return cfg


# ===================== Objective B2b (design review 120): track-frame drift =====================
B2B_WXTRK = float(os.environ.get("XT_B2_WXTRK", 0.5))


def _b2b_update(env):
    st = getattr(env, "_xt_b2", None)
    if st is None:
        st = env._xt_b2 = _B2State(env)
    if st.step == env.common_step_counter:
        return st
    st.step = env.common_step_counter
    n, dev = env.num_envs, env.device
    if not hasattr(st, "psi0"):
        st.psi0 = torch.zeros(n, device=dev)
        st.p0 = torch.zeros(n, 2, device=dev)
        st.vx_prev = torch.zeros(n, device=dev)
        st.cost["xtrk"] = torch.zeros(n, device=dev)
    push = env.event_manager.get_term_cfg("push_force").func
    active = push._active.clone()
    robot = env.scene["robot"]
    vel_b = robot.data.root_link_lin_vel_b
    vel_w = robot.data.root_link_lin_vel_w[:, :2]
    pos_w = robot.data.root_link_pos_w[:, :2]
    psi = robot.data.heading_w
    fresh = env.episode_length_buf <= 1
    prev = torch.where(fresh, torch.zeros_like(st.prev), st.prev)
    onset = active & ~prev & ~fresh
    st.prev = active
    st.t = torch.where(fresh, torch.full_like(st.t, 1e9), st.t + float(env.step_dt))
    st.t = torch.where(onset, torch.zeros_like(st.t), st.t)
    st.vx0 = torch.where(onset, st.vx_prev, st.vx0)
    st.psi0 = torch.where(onset, psi, st.psi0)
    st.p0 = torch.where(onset.unsqueeze(1), pos_w, st.p0)
    st.vx_prev = vel_b[:, 0].clone()
    win = st.t < B2_WIN
    nrm = torch.stack((-torch.sin(st.psi0), torch.cos(st.psi0)), dim=1)
    v_x = (vel_w * nrm).sum(1)
    d_x = ((pos_w - st.p0) * nrm).sum(1)
    g = robot.data.projected_gravity_b
    roll = torch.atan2(g[:, 1], -g[:, 2])
    wz = robot.data.root_link_ang_vel_b[:, 2]
    wz_cmd = env.command_manager.get_command("twist")[:, 2]
    raw = {"vy": (v_x / 0.25).square(), "roll": (roll / 0.0524).square(),
           "dip": ((st.vx0 - vel_b[:, 0]).clamp_min(0.0) / 0.35).square(), "yaw": ((wz - wz_cmd) / 0.5).square(),
           "xtrk": (d_x / 0.15).square()}
    for k in raw:
        st.cost[k] = torch.where(win, raw[k].clamp(max=4.0), torch.zeros_like(raw[k]))
    a = st.acc
    a["n_on"] = a.get("n_on", 0.0) + float(onset.sum())
    a["n_on_fast"] = a.get("n_on_fast", 0.0) + float((onset & (st.vx0 >= 5.0)).sum())
    a["vx0_sum"] = a.get("vx0_sum", 0.0) + float(st.vx0[onset].sum())
    nw = float(win.sum())
    a["n_win"] = a.get("n_win", 0.0) + nw
    if nw > 0:
        a["vy"] = a.get("vy", 0.0) + float(v_x[win].abs().sum())
        a["roll"] = a.get("roll", 0.0) + float(roll[win].abs().sum())
        a["dip"] = a.get("dip", 0.0) + float((st.vx0 - vel_b[:, 0]).clamp_min(0.0)[win].sum())
        a["xtrk"] = a.get("xtrk", 0.0) + float(d_x[win].abs().sum())
    return st


def _b2b_term(key):
    def f(env):
        return _b2b_update(env).cost[key]
    f.__name__ = f"b2b_{key}"
    return f


def _b2b_stats(env, env_ids):
    st = getattr(env, "_xt_b2", None)
    xt = st.acc.get("xtrk", 0.0) / max(st.acc.get("n_win", 0.0), 1.0) if st is not None else 0.0
    out = _b2_stats(env, env_ids)
    out["b2_win_abs_xtrack_m"] = xt
    return out


def _b2b_mask_term(env):
    lag = getattr(env, "_xt_b1_lag", None)
    st = _b2b_update(env)
    m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device) if lag is None else\
        (lag <= B1C_LAGMAX) & (st.t >= B2_WIN + 0.5)
    env.extras["b1_bc_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def arm21b2b_env_cfg(play=False):
    cfg = arm21b2_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["b1_bc_mask"] = TerminationTermCfg(func=_b2b_mask_term)
    for k, w in list(B2_W.items()) + [("xtrk", B2B_WXTRK)]:
        name = f"b2_{k}"
        if w > 0.0:
            cfg.rewards[name] = RewardTermCfg(func=_b2b_term(k), weight=-w)
        else:
            cfg.rewards.pop(name, None)
    cfg.curriculum["b2_stats"] = CurriculumTermCfg(func=_b2b_stats)
    return cfg


# ===================== Objective B3b (27 Nov night): rough-tile speed caps raised =====================
def arm21b3_env_cfg(play=False):
    cfg = arm21b1c_env_cfg(play)
    if play:
        return cfg
    caps = dict(getattr(cfg.commands["twist"], "terrain_speed_caps", {}) or {})
    for item in os.environ.get("XT_B3_CAPS", "obstacles:5.5,random_rough:6.0").split(","):
        k, v = item.split(":")
        caps[k] = float(v)
    cfg.commands["twist"].terrain_speed_caps = caps
    return cfg


# ===================== Objective C1: rough terrain x speed x payload x fixed delay =====================
import math as _c1_math
from dataclasses import dataclass as _c1_dataclass, replace as _c1_replace
from itertools import product as _c1_product

import mujoco as _c1_mujoco
import numpy as _c1_np
from mjlab.envs.mdp.events import reset_root_state_uniform as _c1_reset_root
from mjlab.managers import EventTermCfg as _C1EventTermCfg
from mjlab.managers.event_manager import RecomputeLevel as _C1Recompute, requires_model_fields as _c1_fields
from mjlab.sensor import ContactMatch as _C1ContactMatch
from mjlab.terrains.terrain_generator import TerrainGeometry as _C1Geometry, TerrainOutput as _C1Output

from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensorCfg as _C1ContactCfg
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_levels_tracking as _c1_tracking
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import FULL_EXTENT_CASES as _C1_CASES
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_whole_body_com as _c1_set_payload

from .phase4_arm8_env_cfg import FINISH_M as _C1_ARM8_FINISH, RUNUP_M as _C1_ARM8_RUNUP, _LoadedUnevenCfg
from .phase4_arm15_env_cfg import LOADED as _C1_UNEVEN, _a15_levels, _a15_payload, _reset_arm15, line_hold_wz
from .rl_cfg import Dhav1wVelocityRunner as _C1BaseRunner


def _c1_setting(name, default):
    return type(default)(os.environ.get("XT_C1_" + name, default))


_C1_BARS = "eval_bars"
_C1_ROUGH = ("obstacles", "random_rough", _C1_BARS, _C1_UNEVEN)
_C1_SHARES = {
    "obstacles": _c1_setting("OBSTACLES_SHARE", 0.19),
    "flat": _c1_setting("FLAT_SHARE", 0.36),
    "random_rough": _c1_setting("RANDOM_ROUGH_SHARE", 0.21),
    _C1_UNEVEN: _c1_setting("UNEVEN_SHARE", 0.14),
    _C1_BARS: _c1_setting("BARS_SHARE", 0.10),
}
_C1_DEPTH = _c1_setting("BAR_DEPTH_M", 0.05)
_C1_SPACING = _c1_setting("BAR_SPACING_M", 2.0)
_C1_BAR_RUNUP = _c1_setting("BAR_RUNUP_M", 3.0)
_C1_FIRST_BAR = _c1_setting("FIRST_BAR_M", 1.0)
_C1_END_MARGIN = _c1_setting("COURSE_END_MARGIN_M", 0.5)
_C1_LANE_HALF = _c1_setting("LANE_HALF_WIDTH_M", 2.0)
_C1_Y_JITTER = _c1_setting("SPAWN_Y_JITTER_M", 0.20)
_C1_UNEVEN_FINISH = _c1_setting("UNEVEN_FINISH_M", _C1_ARM8_FINISH)
_C1_BAR_LOW = _c1_setting("BAR_LOW_M", 0.02)
_C1_BAR_HIGH = _c1_setting("BAR_HIGH_M", 0.10)
_C1_BAR_RISE_ROW = _c1_setting("BAR_RISE_ROW", 17)
_C1_BAR_TOP_ROW = _c1_setting("BAR_TOP_ROW", 19)
_C1_BAR_TOP = _c1_setting("BAR_TOP_M", 0.12)
_C1_DASH_LO = _c1_setting("DASH_LO", 1.0)
_C1_DASH_HI = _c1_setting("DASH_HI", 7.0)
_C1_TOP_FRAC = _c1_setting("TOP_FRAC", 0.20)
_C1_GENERIC_DASH = _c1_setting("GENERIC_DASH_FRAC", 0.15)
_C1_HARD_FRAC = _c1_setting("HARD_FRAC", 0.25)
_C1_HARD_ROWS = tuple(map(int, _c1_setting("HARD_ROWS", "17,18,19").split(",")))
_C1_LOAD_FRAC = _c1_setting("LOAD_FRAC", 0.50)
_C1_MASS = _c1_setting("PAYLOAD_KG", 10.0)
_C1_CASE_WEIGHTS = tuple(map(float, _c1_setting("CASE_WEIGHTS", "2,2,1,2,2,2,2,1,1").split(",")))
_C1_BC_LAG = _c1_setting("BC_LAG", 0)
_C1_ROW_EDGES = tuple(map(int, _c1_setting("ROW_BAND_ENDS", "8,16").split(",")))
_C1_SPEED_EDGES = tuple(map(float, _c1_setting("SPEED_BAND_STARTS", "3,5,7").split(",")))
_C1_LEGS = ("FL", "FR", "RL", "RR")
_C1_CONTACTS = tuple(f"c1_own_hip_{leg.lower()}" for leg in _C1_LEGS)
_C1_RECOMPUTE_FIELDS = ("body_mass", "body_ipos", "body_inertia", "body_iquat")
# Corner trials (27 Nov, the team lead "Run both trials"; design review 131 / 132), both load-gated, off unless the weight is > 0:
#   A support: cost ((T - s_min) / T)^2, s_min = the lowest of the four wheels' share of the last 1 s with ground
#     contact (any substep |F| > SUPPORT_FORCE_N), T = SUPPORT_TARGET
#   B margin: sum over legs of ((M - d) / M)^2 for d = distance of the hip to its OUTWARD stop and of the knee to its
#     FOLDED stop (rad), M = MARGIN_RAD, total capped at 2
_C1_W_SUPPORT = _c1_setting("W_SUPPORT", 0.0)
_C1_SUPPORT_TARGET = _c1_setting("SUPPORT_TARGET", 0.30)
_C1_SUPPORT_FORCE = _c1_setting("SUPPORT_FORCE_N", 15.0)
_C1_SUPPORT_WIN = 50
_C1_W_MARGIN = _c1_setting("W_MARGIN", 0.0)
_C1_MARGIN = _c1_setting("MARGIN_RAD", 0.15)
_C1_HIP_STOP = _c1_setting("HIP_STOP", 0.838)
_C1_KNEE_FOLD = _c1_setting("KNEE_FOLD_STOP", -2.800)


@_c1_dataclass(kw_only=True)
class _C1BarsCfg(_LoadedUnevenCfg):
    def function(self, difficulty, spec, rng):
        row = round(difficulty * (self.num_rows - 1))
        h = _C1_BAR_LOW + min(row / _C1_BAR_RISE_ROW, 1.0) * (_C1_BAR_HIGH - _C1_BAR_LOW)
        if row >= _C1_BAR_TOP_ROW:
            h = _C1_BAR_TOP
        sx, sy = self.size
        hw = sy / 2
        body = spec.body("terrain")
        box = _c1_mujoco.mjtGeom.mjGEOM_BOX
        ground = body.add_geom(type=box, size=(sx / 2, hw, 0.5), pos=(sx / 2, hw, -0.5))
        geoms = [_C1Geometry(geom=ground)]
        # Same square-edged boxes and longitudinal offsets as the evaluator.
        for xb in _c1_np.arange(_C1_BAR_RUNUP + _C1_FIRST_BAR, sx - _C1_END_MARGIN, _C1_SPACING):
            bar = body.add_geom(type=box, size=(_C1_DEPTH / 2, hw, h / 2), pos=(xb, hw, h / 2))
            geoms.append(_C1Geometry(geom=bar))
        return _C1Output(origin=_c1_np.array([0.0, hw, 0.0]), geometries=geoms)


class _C1Exposure:
    def __init__(self, env):
        gen = env.cfg.scene.terrain.terrain_generator
        self.names = tuple(gen.sub_terrains)
        self.num_rows = gen.num_rows
        self.bars_col = self.names.index(_C1_BARS)
        self.uneven_col = self.names.index(_C1_UNEVEN)
        self.rough_col = torch.tensor([name in _C1_ROUGH for name in self.names], device=env.device)
        self.hard_rows = torch.tensor(_C1_HARD_ROWS, device=env.device)
        self.row_edges = torch.tensor(_C1_ROW_EDGES, device=env.device)
        self.speed_edges = torch.tensor(_C1_SPEED_EDGES, device=env.device)
        self.lags = tuple(sorted(set(B1_LAGS)))
        self.lag_slot = torch.full((B1_MAX_LAG + 1,), -1, dtype=torch.long, device=env.device)
        self.lag_slot[list(self.lags)] = torch.arange(len(self.lags), device=env.device)
        self.weights = torch.tensor(_C1_CASE_WEIGHTS, device=env.device)
        self.row = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.pinned = torch.zeros_like(self.row, dtype=torch.bool)
        self.course_finish = torch.zeros(env.num_envs, device=env.device)
        self.ones = torch.ones_like(self.row)
        self.bar_heights = ("below_high", "high", "top")
        self.step_slots = torch.zeros_like(self.row)
        self.steps = self.row.new_zeros(len(self.names) * 3 * 5 * 2 * len(self.lags))
        self.episodes = torch.zeros_like(self.steps)
        self.bar_ends = self.row.new_zeros(len(self.bar_heights))
        self.bar_success = torch.zeros_like(self.bar_ends)
        self.calf_hip = self.row.new_zeros(())
        # Probe P1 (27 Nov): bars episodes by payload case (index 9 = unloaded): episodes, clean finishes, ends by
        # fall / leg-leg / calf-hip, summed end distance along the course (m)
        self.case_stats = torch.zeros(len(_C1_CASES) + 1, 6, device=env.device)
        # corner trials: loaded samples, per-wheel contact share sums (FL FR RL RR), support cost sum, margin cost sum
        self.trial = torch.zeros(7, device=env.device)

    def slots(self, env):
        tw = env.command_manager.get_term("twist")
        col = env.scene.terrain.terrain_types
        row_band = torch.bucketize(self.row, self.row_edges)
        speed = tw.command[:, :2].norm(dim=1)
        speed_band = torch.bucketize(speed, self.speed_edges, right=True)
        speed_band = torch.where(speed > self.speed_edges[-1], 4, speed_band)
        loaded = env._xt_loaded.long()
        lag = self.lag_slot[env._xt_b1_lag]
        return (((col * 3 + row_band) * 5 + speed_band) * 2 + loaded) * len(self.lags) + lag

    def write(self, writer, iteration, twist):
        steps, episodes = torch.stack((self.steps, self.episodes)).cpu().tolist()
        row_labels = (f"0-{_C1_ROW_EDGES[0]}", f"{_C1_ROW_EDGES[0] + 1}-{_C1_ROW_EDGES[1]}",
                      f"{_C1_ROW_EDGES[1] + 1}-{self.num_rows - 1}")
        lo, mid, hi = _C1_SPEED_EDGES
        speed_labels = (f"lt{lo:g}", f"{lo:g}-lt{mid:g}", f"{mid:g}-lt{hi:g}", f"eq{hi:g}", f"gt{hi:g}")
        total_steps = max(sum(steps), 1)
        groups = _c1_product(self.names, row_labels, speed_labels, ("unloaded", "loaded"), self.lags)
        for slot, (name, row, speed, load, lag) in enumerate(groups):
            group = f"{name}/row_{row}/cmd_{speed}/{load}/lag_{lag}"
            writer.add_scalar(f"Curriculum/c1_episodes/{group}", episodes[slot], iteration)
            writer.add_scalar(f"Curriculum/c1_time_share/{group}", steps[slot] / total_steps, iteration)
        ends, successes = torch.stack((self.bar_ends, self.bar_success)).cpu().tolist()
        for band, n, ok in zip(self.bar_heights, ends, successes):
            writer.add_scalar(f"Curriculum/c1_bars/{band}/episodes", n, iteration)
            writer.add_scalar(f"Curriculum/c1_bars/{band}/successes", ok, iteration)
            writer.add_scalar(f"Curriculum/c1_bars/{band}/success_rate", ok / max(n, 1), iteration)
        writer.add_scalar("Curriculum/c1_calf_hip_terminations", self.calf_hip.item(), iteration)
        names = ("c0", "x+7", "x-7", "y+7", "y-7", "cFL", "cFR", "cRL", "cRR", "none")
        for k, row in enumerate(self.case_stats.cpu().tolist()):
            n = row[0]
            if n <= 0:
                continue
            tag = f"Curriculum/c1_bars_case/{names[k]}"
            writer.add_scalar(f"{tag}/episodes", n, iteration)
            writer.add_scalar(f"{tag}/success_rate", row[1] / n, iteration)
            writer.add_scalar(f"{tag}/fell_frac", row[2] / n, iteration)
            writer.add_scalar(f"{tag}/legleg_frac", row[3] / n, iteration)
            writer.add_scalar(f"{tag}/calfhip_frac", row[4] / n, iteration)
            writer.add_scalar(f"{tag}/end_x_m", row[5] / n, iteration)
        self.case_stats.zero_()
        tr = self.trial.cpu().tolist()
        if tr[0] > 0:
            for k, w in enumerate(("FL", "FR", "RL", "RR")):
                writer.add_scalar(f"Curriculum/c1_trial/cFL_contact_share_{w}", tr[1 + k] / tr[0], iteration)
            writer.add_scalar("Curriculum/c1_trial/support_cost", tr[5] / tr[0], iteration)
            writer.add_scalar("Curriculum/c1_trial/margin_cost", tr[6] / tr[0], iteration)
        self.trial.zero_()
        for attr in ("terrain_speed_caps", "terrain_target_caps"):
            caps = getattr(twist.cfg, attr) or {}
            writer.add_scalar(f"Curriculum/c1_{attr}/entries", len(caps), iteration)
            assert not caps, f"C1_CAPS_CHANGED: {attr}={caps}"
        for window in (self.steps, self.episodes, self.bar_ends, self.bar_success, self.calf_hip):
            window.zero_()


def _c1_reset_base(env, env_ids, pose_range, velocity_range, flat_extension_frac=0.0):
    st = getattr(env, "_xt_c1_exposure", None)
    if st is None:
        st = env._xt_c1_exposure = _C1Exposure(env)
    terrain = env.scene.terrain
    cols = terrain.terrain_types[env_ids]
    pinned = st.rough_col[cols] & (torch.rand(cols.shape, device=env.device) < _C1_HARD_FRAC)
    forced = st.hard_rows[torch.randint(len(_C1_HARD_ROWS), cols.shape, device=env.device)]
    rows = torch.where(pinned, forced, terrain.terrain_levels[env_ids])
    st.row[env_ids] = rows
    st.pinned[env_ids] = pinned
    uneven = cols == st.uneven_col
    course = uneven | (cols == st.bars_col)
    # Keep the adaptive terrain level intact. The physical spawn goes at the run-up
    # of the assigned uneven course, including when the assigned row is its ramp/deck.
    start_rows = torch.where(uneven, rows - rows.remainder(3), rows)
    terrain.env_origins[env_ids] = terrain.terrain_origins[start_rows, cols]
    sx = env.cfg.scene.terrain.terrain_generator.size[0]
    remaining = (terrain.max_terrain_level - start_rows - 1) * sx + _C1_ARM8_RUNUP
    st.course_finish[env_ids] = torch.where(
        uneven, (remaining - _C1_END_MARGIN).clamp_max(_C1_UNEVEN_FINISH), sx - _C1_END_MARGIN,
    )

    _reset_arm15(env, env_ids[~course], pose_range, velocity_range, flat_extension_frac=flat_extension_frac)
    ids = env_ids[course]
    env._xt_a15_launch[ids] = False
    env._xt_a15_uneven[ids] = uneven[course]
    env._xt_pure[ids] = True
    env._xt_force_dash[ids] = True
    env._xt_arm10_exam[ids] = False
    if hasattr(env, "_xt_flat_extension"):
        env._xt_flat_extension[ids] = False
    if ids.numel():
        _c1_reset_root(env, ids, pose_range={"y": (-_C1_Y_JITTER, _C1_Y_JITTER)}, velocity_range={})


def _c1_tracking_levels(env, env_ids, **params):
    st = getattr(env, "_xt_c1_exposure", None)
    env_ids = env_ids[env.episode_length_buf[env_ids] > 0]          # design review 127: only finished episodes
    # A forced challenge is a one-episode draw and leaves the adaptive rung alone.
    ids = env_ids if st is None else env_ids[~st.pinned[env_ids]]
    return _c1_tracking(env, ids, **params) if ids.numel() else {}


def _c1_launch_levels(env, env_ids):
    if not hasattr(env, "_xt_a15_launch"):
        return {}
    env_ids = env_ids[env.episode_length_buf[env_ids] > 0]          # design review 127: only finished episodes
    sel = env_ids[env._xt_a15_launch[env_ids]]
    if not sel.numel():
        return {}
    out = _a15_levels(env, sel)
    return {name: value for name, value in out.items() if name.startswith("launch_")}


@_c1_fields(*_C1_RECOMPUTE_FIELDS, recompute=_C1Recompute.set_const)
def _c1_launch_payload(env, env_ids, asset_cfg):
    _a15_payload(env, env_ids[env._xt_a15_launch[env_ids]], asset_cfg)


@_c1_fields(*_C1_RECOMPUTE_FIELDS, recompute=_C1Recompute.set_const)
def _c1_course_payload(env, env_ids, asset_cfg):
    st = env._xt_c1_exposure
    cols = env.scene.terrain.terrain_types[env_ids]
    ids = env_ids[(cols == st.bars_col) | (cols == st.uneven_col)]
    load = torch.rand(ids.shape, device=env.device) < _C1_LOAD_FRAC
    env._xt_loaded[ids] = load
    env._xt_full_case[ids] = -1
    nominal = ids[~load]
    if nominal.numel():
        _c1_set_payload(env, nominal, asset_cfg=asset_cfg, mass_range=(0.0, 0.0),
                        zero_frac=1.0, corner_frac=0.0)
    loaded = ids[load]
    if loaded.numel():
        cases = torch.multinomial(st.weights, loaded.numel(), replacement=True)
        env._xt_full_case[loaded] = cases
        for case, (x, y, z) in enumerate(_C1_CASES):
            chosen = loaded[cases == case]
            if chosen.numel():
                # The helper reconstructs from nominal inertia and overwrites the trunk.
                _c1_set_payload(env, chosen, asset_cfg=asset_cfg, mass_range=(_C1_MASS, _C1_MASS),
                                shift_x=(x, x), shift_y=(y, y), shift_z=(z, z),
                                zero_frac=0.0, corner_frac=0.0)


def _c1_command_cfg(base):
    @_c1_dataclass(kw_only=True)
    class C1CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)

            class C1Command(type(cmd)):
                def _fixed_dash_speed(self, ids, u):
                    out = super()._fixed_dash_speed(ids, u)
                    st = env._xt_c1_exposure
                    rough = st.rough_col[env.scene.terrain.terrain_types[ids]]
                    v = _C1_DASH_LO + u * (_C1_DASH_HI - _C1_DASH_LO)
                    v = torch.where(torch.rand_like(u) < _C1_TOP_FRAC, _C1_DASH_HI, v)
                    return torch.where(rough, v, out)

                def _update_command(self):
                    super()._update_command()
                    st = env._xt_c1_exposure
                    bars = (env.scene.terrain.terrain_types == st.bars_col) & self.is_dash_env
                    dy = self.robot.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
                    wz = line_hold_wz(self.robot.data.heading_w, dy)
                    self.vel_command_b[:, 2] = torch.where(bars, wz, self.vel_command_b[:, 2])

            cmd.__class__ = C1Command
            return cmd

    return C1CommandCfg(**vars(base))


def _c1_lane_exit(env, loaded_col):
    dy = env.scene["robot"].data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    return (env.scene.terrain.terrain_types == loaded_col) & (dy.abs() > _C1_LANE_HALF)


def _c1_course_finish(env, loaded_col):
    st = env._xt_c1_exposure
    dx, dy = (env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]).unbind(1)
    return ((env.scene.terrain.terrain_types == loaded_col)
            & (dy.abs() <= _C1_LANE_HALF) & (dx >= st.course_finish))


def _c1_clear_spawn_latches(env):
    """design review 127: a contact latched on the spawn step would otherwise carry into step 2 (B1b only masked step 1)."""
    fresh = env.episode_length_buf <= 1
    if bool(fresh.any()):
        for name in (*B1B_SENSORS, *_C1_CONTACTS):
            env.scene[name].touched[fresh] = False


def _c1_b1_contact(env):
    # Runs first of the contact terminations (b1_contact precedes c1_calf_hip in the termination dict).
    _c1_clear_spawn_latches(env)
    return _b1b_contact(env)


def _c1_calf_hip(env):
    _c1_clear_spawn_latches(env)
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in _C1_CONTACTS:
        hit |= env.scene[name].touched
    return hit & (env.episode_length_buf > 1)    # as B1b: ignore the spawn step


def _c1_contact_fail(env):
    tm = env.termination_manager
    return (tm.get_term("b1_contact") | tm.get_term("c1_calf_hip")).float()


def _c1_trial_update(env):
    """Corner-trial signals, computed every policy step from the termination pass (which runs before the rewards):
    env._xt_c1_support_cost, env._xt_c1_margin_cost (load-gated), plus logged loaded-sample sums."""
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_c1_cbuf"):
        env._xt_c1_cbuf = torch.zeros(n, _C1_SUPPORT_WIN, 4, device=dev)
        env._xt_c1_ccount = torch.zeros(n, device=dev)
        env._xt_c1_cptr = 0
        names = env.scene["robot"].joint_names
        env._xt_c1_fl_hip = names.index("FL_hip_joint")
        env._xt_c1_fl_calf = names.index("FL_calf_joint")
        assert HIP_SIGN[0] == 1.0, "C1_HIP_SIGN"                                # + FL hip = outward (stop +0.838)
    fh = env.scene["wheels_ground_contact"].data.force_history                  # [n, 4, H, 3], FL FR RL RR
    # design review 133: the diagnostic's test, any substep |Fz| > 15 N
    touched = fh[..., 2].abs().max(dim=-1)[0] > _C1_SUPPORT_FORCE               # [n, 4]
    fresh = env.episode_length_buf <= 1
    # design review 133: count only this episode's ticks (no padding that hides early unloading)
    env._xt_c1_cbuf[fresh] = 0.0
    env._xt_c1_ccount[fresh] = 0.0
    env._xt_c1_cbuf[:, env._xt_c1_cptr % _C1_SUPPORT_WIN] = touched.float()
    env._xt_c1_cptr += 1
    env._xt_c1_ccount = (env._xt_c1_ccount + 1.0).clamp_max(float(_C1_SUPPORT_WIN))
    share = env._xt_c1_cbuf.sum(1) / env._xt_c1_ccount.unsqueeze(1)             # [n, 4]
    loaded = env._xt_loaded & ~fresh
    lf = loaded.float()
    # design review 133: both costs only on front-left corner loads (FULL_EXTENT_CASES index 5 = (+7, +7, +14) cm)
    corner = (loaded & (env._xt_full_case == 5) & (env._xt_c1_ccount >= 10)).float()
    sup = corner * ((_C1_SUPPORT_TARGET - share[:, 3]) / _C1_SUPPORT_TARGET).clamp(0.0, 1.0).square()   # RR wheel
    q = env.scene["robot"].data.joint_pos
    d_hip = _C1_HIP_STOP - q[:, env._xt_c1_fl_hip]                              # FL hip to its OUTWARD stop
    d_knee = q[:, env._xt_c1_fl_calf] - _C1_KNEE_FOLD                          # FL knee to its FOLDED stop
    mar = (((_C1_MARGIN - d_hip) / _C1_MARGIN).clamp(0.0, 1.0).square()
           + ((_C1_MARGIN - d_knee) / _C1_MARGIN).clamp(0.0, 1.0).square())
    mar = corner * mar
    env._xt_c1_support_cost, env._xt_c1_margin_cost = sup, mar
    st = env._xt_c1_exposure
    st.trial += torch.cat((corner.sum().view(1), (share * corner.unsqueeze(1)).sum(0), sup.sum().view(1), mar.sum().view(1)))
    del lf


def _c1_support_cost(env):
    return env._xt_c1_support_cost


def _c1_margin_cost(env):
    return env._xt_c1_margin_cost


def _c1_mask_term(env):
    _c1_trial_update(env)
    st = env._xt_c1_exposure
    tw = env.command_manager.get_term("twist")
    _, col = tw.current_tiles()
    rough_dash = st.rough_col[env.scene.terrain.terrain_types] & tw.is_dash_env
    env.extras["b1_bc_mask"] = ((env._xt_b1_lag == _C1_BC_LAG) & ~env._xt_loaded
                               & (col == tw.flat_col) & ~rough_dash)
    # The termination pass sees the command just executed, including the last
    # step of an episode, before the command manager samples the next one.
    st.step_slots.copy_(st.slots(env))
    st.steps.scatter_add_(0, st.step_slots, st.ones)
    return torch.zeros_like(rough_dash)


def _c1_stats(env, env_ids):
    st = getattr(env, "_xt_c1_exposure", None)
    if st is None:
        return {}
    ids = env_ids[env.episode_length_buf[env_ids] > 0]
    if not ids.numel():
        return {}
    st.episodes.scatter_add_(0, st.step_slots[ids], st.ones[ids])
    tm = env.termination_manager
    st.calf_hip.add_(tm.get_term("c1_calf_hip")[ids].sum())
    bars = ids[env.scene.terrain.terrain_types[ids] == st.bars_col]
    row = st.row[bars]
    band = (row >= _C1_BAR_RISE_ROW).long() + (row >= _C1_BAR_TOP_ROW).long()
    success = tm.get_term("c1_bars_finish")[bars] & ~tm.terminated[bars]
    st.bar_ends.scatter_add_(0, band, st.ones[bars])
    st.bar_success.scatter_add_(0, band, success.long())
    if bars.numel():
        case = env._xt_full_case[bars].long()
        case = torch.where(case < 0, len(_C1_CASES), case)
        fell = tm.get_term("fell_over")[bars] | tm.get_term("base_contact")[bars]
        end_x = env.scene["robot"].data.root_link_pos_w[bars, 0] - env.scene.env_origins[bars, 0]
        vals = torch.stack((torch.ones_like(end_x), success.float(), fell.float(), tm.get_term("b1_contact")[bars].float(),
                            tm.get_term("c1_calf_hip")[bars].float(), end_x), dim=1)
        st.case_stats.index_add_(0, case, vals)
    return {}


def arm21c1_env_cfg(play=False):
    cfg = arm21b1c_env_cfg(play)
    if play:
        return cfg
    gen = cfg.scene.terrain.terrain_generator
    assert gen.curriculum and set(gen.sub_terrains) == set(_C1_SHARES) - {_C1_BARS}, "C1_TERRAIN_ANCHOR"
    assert all(p > 0 for p in _C1_SHARES.values()) and _c1_math.isclose(sum(_C1_SHARES.values()), 1), "C1_SHARES"
    assert _C1_HARD_ROWS and min(_C1_HARD_ROWS) >= 0 and max(_C1_HARD_ROWS) < gen.num_rows, "C1_HARD_ROWS"
    assert len(set(_C1_HARD_ROWS)) == len(_C1_HARD_ROWS), "C1_HARD_ROWS_DUPLICATE"
    assert 0 < _C1_BAR_RISE_ROW < _C1_BAR_TOP_ROW < gen.num_rows, "C1_BAR_ROWS"
    assert 0 < _C1_BAR_LOW <= _C1_BAR_HIGH <= _C1_BAR_TOP, "C1_BAR_HEIGHTS"
    assert 0 < _C1_DEPTH < _C1_SPACING and _C1_DEPTH / 2 < min(_C1_FIRST_BAR, _C1_END_MARGIN), "C1_BAR_BOX"
    assert 0 < _C1_BAR_RUNUP and _C1_BAR_RUNUP + _C1_FIRST_BAR < gen.size[0] - _C1_END_MARGIN, "C1_BAR_RUNUP"
    assert 0 <= _C1_Y_JITTER < _C1_LANE_HALF <= gen.size[1] / 2, "C1_LANE_WIDTH"
    assert 0 < _C1_END_MARGIN < _C1_ARM8_RUNUP < _C1_UNEVEN_FINISH, "C1_FINISH"
    assert 0 < _C1_DASH_LO < _C1_DASH_HI, "C1_DASH_RANGE"
    assert all(0 <= p <= 1 for p in (_C1_HARD_FRAC, _C1_TOP_FRAC, _C1_LOAD_FRAC, _C1_GENERIC_DASH)), "C1_FRACS"
    assert _C1_MASS > 0 and len(_C1_CASE_WEIGHTS) == len(_C1_CASES), "C1_PAYLOAD"
    assert min(_C1_CASE_WEIGHTS) >= 0 and sum(_C1_CASE_WEIGHTS) > 0, "C1_PAYLOAD_WEIGHTS"
    assert len(_C1_ROW_EDGES) == 2 and 0 <= _C1_ROW_EDGES[0] < _C1_ROW_EDGES[1] < gen.num_rows - 1, "C1_ROW_BANDS"
    assert len(_C1_SPEED_EDGES) == 3 and 0 < _C1_SPEED_EDGES[0] < _C1_SPEED_EDGES[1] < _C1_SPEED_EDGES[2], "C1_SPEED_BANDS"
    gen.sub_terrains = {name: _c1_replace(sub, proportion=_C1_SHARES[name]) for name, sub in gen.sub_terrains.items()}
    gen.sub_terrains[_C1_BARS] = _C1BarsCfg(num_rows=gen.num_rows, proportion=_C1_SHARES[_C1_BARS])
    gen.num_cols = len(gen.sub_terrains)

    tw = cfg.commands["twist"]
    assert tw.dash_cap_band == 0 and not tw.dash_cruise_frac and not tw.dash_profile_probs, "C1_FIXED_DASH_ANCHOR"
    tw.dash_terrains = tuple(gen.sub_terrains)
    tw.dash_frac_by_terrain = {**tw.dash_frac_by_terrain, "obstacles": _C1_GENERIC_DASH,
                              "random_rough": _C1_GENERIC_DASH, _C1_BARS: 1.0, _C1_UNEVEN: 1.0}
    tw.terrain_speed_caps = {}
    tw.terrain_target_caps = {}
    cfg.commands["twist"] = _c1_command_cfg(tw)

    events = cfg.events
    assert {"reset_base", "a15_payload", "base_inertia", "payload_full_cases", "payload_ps_uniform", "b1_set_lag"} <= events.keys(), "C1_RESET_ANCHORS"
    reset = events["reset_base"]
    assert reset.func is _reset_arm15 and {"loaded_col", "course_count"} <= reset.params.keys(), "C1_ARM15_RESET_ANCHOR"
    params = dict(reset.params)
    del params["loaded_col"], params["course_count"]
    events["reset_base"] = _c1_replace(reset, func=_c1_reset_base, params=params)
    payload = events["a15_payload"]
    assert payload.func is _a15_payload, "C1_ARM15_PAYLOAD_ANCHOR"
    events["a15_payload"] = _c1_replace(payload, func=_c1_launch_payload)
    events["c1_course_payload"] = _C1EventTermCfg(func=_c1_course_payload, mode="reset", params=dict(payload.params))

    terms = cfg.terminations
    assert {"fell_over", "base_contact", "a15_finish", "a15_lane_exit", "b1_contact", "b1_bc_mask"} <= terms.keys(), "C1_TERM_ANCHORS"
    assert all(c.contype == 1 and c.conaffinity == 1 for c in cfg.scene.entities["robot"].collisions), "C1_SELF_COLLISION_MASKS"
    # Hip is the calf's grandparent. The immediate parent (thigh) is filtered
    # by MuJoCo. Match the actual calf geoms and their own hip, excluding wheels.
    cfg.scene.sensors = (*cfg.scene.sensors, *(
        _C1ContactCfg(name=name,
                      primary=_C1ContactMatch(mode="geom", entity="robot", pattern=rf"{leg}_calf_collision[123]"),
                      secondary=_C1ContactMatch(mode="geom", entity="robot", pattern=f"{leg}_hip_collision"),
                      fields=("found", "force"), reduce="netforce", num_slots=1)
        for leg, name in zip(_C1_LEGS, _C1_CONTACTS)
    ))
    assert terms["b1_contact"].func is _b1b_contact, "C1_B1B_CONTACT_ANCHOR"
    terms["b1_contact"] = _c1_replace(terms["b1_contact"], func=_c1_b1_contact)
    terms["c1_calf_hip"] = TerminationTermCfg(func=_c1_calf_hip)
    if B1B_FAIL > 0.0:
        old = cfg.rewards["b1_contact_fail"]
        assert old.func is _b1b_fail, "C1_B1B_COST_ANCHOR"
        cfg.rewards["b1_contact_fail"] = _c1_replace(old, func=_c1_contact_fail)
    for name, col in (("c1_bars", gen.num_cols - 1), ("a15", tw.dash_terrains.index(_C1_UNEVEN))):
        params = {"loaded_col": col}
        terms[f"{name}_lane_exit"] = TerminationTermCfg(func=_c1_lane_exit, params=params)
        terms[f"{name}_finish"] = TerminationTermCfg(func=_c1_course_finish, time_out=True, params=params)
    terms["b1_bc_mask"] = TerminationTermCfg(func=_c1_mask_term)
    assert "wheels_ground_contact" in {s.name for s in cfg.scene.sensors}, "C1_WHEEL_SENSOR"
    if _C1_W_SUPPORT > 0.0:
        cfg.rewards["c1_support"] = RewardTermCfg(func=_c1_support_cost, weight=-_C1_W_SUPPORT)
    if _C1_W_MARGIN > 0.0:
        cfg.rewards["c1_margin"] = RewardTermCfg(func=_c1_margin_cost, weight=-_C1_W_MARGIN)

    curriculum = cfg.curriculum
    assert curriculum["terrain_levels"].func is _c1_tracking, "C1_TRACKING_ANCHOR"
    assert curriculum["a15_levels"].func is _a15_levels, "C1_ARM15_LEVELS_ANCHOR"
    curriculum["terrain_levels"] = _c1_replace(curriculum["terrain_levels"], func=_c1_tracking_levels)
    curriculum["a15_levels"] = _c1_replace(curriculum["a15_levels"], func=_c1_launch_levels)
    # Count ending episodes before any other curriculum term can move their origins.
    cfg.curriculum = {"c1_stats": CurriculumTermCfg(func=_c1_stats), **curriculum}
    return cfg


def arm21c1_runner_cfg():
    cfg = arm21b1c_runner_cfg()
    cfg.algorithm.learning_rate = _c1_setting("LR", 1e-5)
    cfg.algorithm.actor_freeze_updates = _c1_setting("CRITIC_UPDATES", 10)
    cfg.save_interval = _c1_setting("SAVE_INTERVAL", 10)
    cfg.max_iterations = _c1_setting("UPDATES", 50)
    return cfg


class ObjC1Runner(_C1BaseRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger = self.logger
        log = logger.log

        def log_c1(it, *args, **kwargs):
            env = self.env.unwrapped
            if logger.writer is not None:
                twist = env.command_manager.get_term("twist")
                env._xt_c1_exposure.write(logger.writer, it, twist)
            return log(it, *args, **kwargs)

        logger.log = log_c1

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        result = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        if load_cfg is None or load_cfg.get("iteration", True):
            # Parent load remaps columns and restores levels. Reset once on that
            # grid so the first rollout's pose, command, payload and lags agree.
            self.env.reset()
        return result


# ===================== Objective C2 (27 Nov): distil the front-shift wrapper, no PPO =====================
C2_KG = float(os.environ.get("XT_C2_KG", 8.0))
C2_XMIN = float(os.environ.get("XT_C2_XMIN", 0.05))
C2_YMAX = float(os.environ.get("XT_C2_YMAX", 0.03))


def _c2_front_term(env):
    """extras["c2_front"]: this env carries a front load (>= C2_KG kg, whole-robot COM shift x >= C2_XMIN m and
    |y| <= C2_YMAX m, any terrain). Terminates nothing. Also accumulates exposure counts for _c2_stats."""
    n, dev = env.num_envs, env.device
    kg, sh = getattr(env, "_xt_payload_kg", None), getattr(env, "_xt_payload_shift", None)
    loaded = getattr(env, "_xt_loaded", None)
    if kg is None or sh is None or loaded is None:
        m = torch.zeros(n, dtype=torch.bool, device=dev)
        loaded = m
    else:
        m = loaded & (kg >= C2_KG) & (sh[:, 0] >= C2_XMIN) & (sh[:, 1].abs() <= C2_YMAX)
    env.extras["c2_front"] = m
    st = getattr(env, "_xt_c1_exposure", None)
    acc = env.__dict__.setdefault("_xt_c2_acc", torch.zeros(5, device=dev))
    if st is not None:
        bars = env.scene.terrain.terrain_types == st.bars_col
        flat = env.scene.terrain.terrain_types == st.names.index("flat")
        acc += torch.stack((torch.tensor(float(n), device=dev), m.float().sum(), (m & bars).float().sum(),
                            (m & flat).float().sum(), loaded.float().sum()))
    return torch.zeros(n, dtype=torch.bool, device=dev)


def _c2_stats(env, env_ids):
    acc = getattr(env, "_xt_c2_acc", None)
    if acc is None or float(acc[0]) <= 0:
        return {}
    a = acc.tolist()
    out = {"c2_front_frac": a[1] / a[0], "c2_front_bars_frac": a[2] / a[0], "c2_front_flat_frac": a[3] / a[0],
           "c2_loaded_frac": a[4] / a[0]}
    acc.zero_()
    return out


def arm21c2_env_cfg(play=False):
    cfg = arm21c1_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["c2_front"] = TerminationTermCfg(func=_c2_front_term)
    cfg.curriculum["c2_stats"] = CurriculumTermCfg(func=_c2_stats)
    return cfg


def arm21c2_runner_cfg():
    cfg = arm21b1c_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:FrontShiftBCPPO"
    cfg.save_interval = int(os.environ.get("XT_C2_SAVE", 10))
    cfg.max_iterations = int(os.environ.get("XT_C2_UPDATES", 80))
    return cfg


class ObjC2Runner(ObjC1Runner):
    """design review 136: a full-size resume restores the parent's terrain assignment (the probe sat ~99.6 % on bars), which
    would override this run's shares. Keep the fresh assignment drawn from the launch shares."""

    def _restore_terrain(self, state) -> None:
        print("[INFO] ObjC2: parent terrain assignment NOT restored; using the launch shares")

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        result = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        env = self.env.unwrapped
        names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
        counts = torch.bincount(env.scene.terrain.terrain_types, minlength=len(names)).tolist()
        print("[INFO] ObjC2 terrain envs: " + ", ".join(f"{n} {c}" for n, c in zip(names, counts)))
        return result
# ===================== end Objective C2 =====================


# ===================== Plan M (27 Nov): load-gated merge of 1076 and a teammate-at-3, no PPO =====================
M_KG = float(os.environ.get("XT_M_KG", 5.0))


def _m_loaded_term(env):
    """extras["m_loaded"]: this env carries a payload of at least M_KG kg (any position, any terrain). Terminates nothing."""
    n, dev = env.num_envs, env.device
    kg, loaded = getattr(env, "_xt_payload_kg", None), getattr(env, "_xt_loaded", None)
    m = torch.zeros(n, dtype=torch.bool, device=dev) if kg is None or loaded is None else (loaded & (kg >= M_KG))
    env.extras["m_loaded"] = m
    acc = env.__dict__.setdefault("_xt_m_acc", torch.zeros(2, device=dev))
    acc += torch.stack((torch.tensor(float(n), device=dev), m.float().sum()))
    return torch.zeros(n, dtype=torch.bool, device=dev)


def _m_stats(env, env_ids):
    acc = getattr(env, "_xt_m_acc", None)
    if acc is None or float(acc[0]) <= 0:
        return {}
    out = {"m_loaded_env_frac": float(acc[1] / acc[0])}
    acc.zero_()
    return out


def arm21m1_env_cfg(play=False):
    cfg = arm21c1_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["m_loaded"] = TerminationTermCfg(func=_m_loaded_term)
    cfg.curriculum["m_stats"] = CurriculumTermCfg(func=_m_stats)
    return cfg


def arm21m1_runner_cfg():
    cfg = arm21b1c_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:MergeBCPPO"
    cfg.save_interval = int(os.environ.get("XT_M_SAVE", 5))
    cfg.max_iterations = int(os.environ.get("XT_M_UPDATES", 15))
    return cfg
# ===================== end Plan M =====================


# ===================== Objective D1 (27 Nov): command-gated copy of a1e_919's turning onto b1d_1076, no PPO =====================
def arm21d1_env_cfg(play=False):
    return arm21b1c_env_cfg(play)


def arm21d1_runner_cfg():
    cfg = arm21b1c_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:TurnBCPPO"
    cfg.save_interval = int(os.environ.get("XT_D_SAVE", 5))
    cfg.max_iterations = int(os.environ.get("XT_D_UPDATES", 15))
    return cfg
# ===================== end Objective D1 =====================


# ===================== Objective D2 (27 Nov): tracking / turning reward training with command-gated holds =====================
D2_FRAC = float(os.environ.get("XT_D2_FRAC", 0.6))
D2_FRAC_ROUGH = float(os.environ.get("XT_D2_FRAC_ROUGH", 0.0))     # d2b (design review 146): quota on random_rough free rows
D2_HOLD = (6.0, 10.0)
D2_LAT = float(os.environ.get("XT_D2_LAT", 0.0))                   # m13: share of the flat cohort rows that are pure sideways
D2_LAT_V = tuple(float(v) for v in os.environ.get("XT_D2_LAT_V", "0.15,1.0").split(","))
assert 0.0 <= D2_LAT <= 1.0 and len(D2_LAT_V) == 2 and 0.0 < D2_LAT_V[0] < D2_LAT_V[1] <= 1.5, (D2_LAT, D2_LAT_V)
D2_VEC = float(os.environ.get("XT_D2_VEC", 0.0))                   # m14: share of the flat cohort rows that are COMBINED commands
D2_VEC_VX = tuple(float(v) for v in os.environ.get("XT_D2_VEC_VX", "0.5,6.5").split(","))
assert 0.0 <= D2_VEC <= 1.0 and len(D2_VEC_VX) == 2 and 0.0 < D2_VEC_VX[0] < D2_VEC_VX[1] <= 7.0, (D2_VEC, D2_VEC_VX)
assert D2_LAT + D2_VEC <= 1.0, (D2_LAT, D2_VEC)
D2_TOP = float(os.environ.get("XT_D2_TOP", 0.0))                   # m14: share of the remaining straight flat rows sent to the top band
D2_TOP_VX = tuple(float(v) for v in os.environ.get("XT_D2_TOP_VX", "5.6,7.0").split(","))
assert 0.0 <= D2_TOP <= 1.0 and len(D2_TOP_VX) == 2 and 0.0 < D2_TOP_VX[0] < D2_TOP_VX[1] <= 9.0, (D2_TOP, D2_TOP_VX)
# m17 (3 Dec): the obstacle battery's situation, a straight TOP command on a hard tile, which no training row showed
# (the tile speed caps hold cohort commands at 3.5 / 4.0 m/s there). XT_D2_OBS_TOP = share of the unloaded cohort
# candidates on the columns XT_D2_OBS_COLS that get (U(XT_D2_OBS_VX), 0, 0), uncapped. Default 0 = off.
D2_OBS_TOP = float(os.environ.get("XT_D2_OBS_TOP", 0.0))
D2_OBS_VX = tuple(float(v) for v in os.environ.get("XT_D2_OBS_VX", "5.6,7.0").split(","))
D2_OBS_COLS = tuple(s for s in os.environ.get("XT_D2_OBS_COLS", "obstacles,random_rough").split(",") if s)
D2_OBS_LINE = os.environ.get("XT_D2_OBS_LINE", "1") == "1"         # those rows get the evaluator's line hold as yaw command
assert 0.0 <= D2_OBS_TOP <= 1.0 and len(D2_OBS_VX) == 2 and 0.0 < D2_OBS_VX[0] <= D2_OBS_VX[1] <= 9.0, (D2_OBS_TOP, D2_OBS_VX)
# m18s (3 Dec): slope climbing. XT_D2_SLOPE = proportion of a new inverted-pyramid column "d2_slope" (appended last);
# XT_D2_SLOPE_TOP = share of its unloaded cohort rows given (U(XT_D2_SLOPE_VX), 0, 0). Default 0 = off.
D2_SLOPE = float(os.environ.get("XT_D2_SLOPE", 0.0))
D2_SLOPE_RANGE = tuple(float(v) for v in os.environ.get("XT_D2_SLOPE_RANGE", "0.05,0.47").split(","))
D2_SLOPE_TOP = float(os.environ.get("XT_D2_SLOPE_TOP", 1.0))
D2_SLOPE_VX = tuple(float(v) for v in os.environ.get("XT_D2_SLOPE_VX", "3.0,7.0").split(","))
D2_SLOPE_NAME = "d2_slope"
D2_SLOPE_WHEAD = float(os.environ.get("XT_D2_SLOPE_WHEAD", 0.0))
D2_SLOPE_LINE = os.environ.get("XT_D2_SLOPE_LINE", "0") == "1"
D2_SLOPE_PIN = tuple(int(v) for v in os.environ.get("XT_D2_SLOPE_PIN", "").split(",") if v)
assert 0.0 <= D2_SLOPE < 1.0 and 0.0 <= D2_SLOPE_TOP <= 1.0 and len(D2_SLOPE_VX) == 2 and len(D2_SLOPE_RANGE) == 2, \
    (D2_SLOPE, D2_SLOPE_TOP, D2_SLOPE_VX, D2_SLOPE_RANGE)
D2_MIX = tuple(float(v) for v in os.environ.get("XT_D2_MIX", "0.15,0.15,0.10,0.20,0.25,0.15").split(","))
D2_W = {k: float(os.environ.get(f"XT_D2_W_{k.upper()}", v)) for k, v in
        (("track", 1.0), ("over", 2.0), ("yaw", 1.0), ("calf", 1.0), ("tuckx", 0.5), ("trackw", 0.35), ("lin", 0.0),
         ("brake", 0.0), ("pitch", 0.0))}
# d2g (28 Nov; tools/d13_fall.txt: a command step from a 6 m/s sprint straight into reverse makes every policy brake at
# 9-12 m/s2 and pitch 9-24 deg nose-down; d2f @1350 / @1399 go over):
#   D2_RAMP_DEC   the speed-tracking terms follow a reference that comes DOWN at this rate (m/s2) instead of the raw
#                 command step, so braking harder than this earns nothing; d_brake charges being ahead of that ramp
#   d_pitch       nose-down pitch beyond 8 deg while the robot is more than 1 m/s faster than its command
#   D2_STOP_FRAC  at a resample, rows already moving faster than 3.5 m/s get reverse / creep / ZERO (kind 7) with this
#                 probability; D2_SPRINT_SHORT = share of sprint-cohort rows whose hold is cut to 3.5-5.5 s so that
#                 a second command arrives while they are at speed (non-dash episodes end at 12 s)
D2_RAMP_DEC = float(os.environ.get("XT_D2_RAMP_DEC", 0.0))
D2_STOP_FRAC = float(os.environ.get("XT_D2_STOP_FRAC", 0.0))
D2_STOP_VX = 3.5
D2_SPRINT_SHORT = float(os.environ.get("XT_D2_SPRINT_SHORT", 0.0))
D2_SIG, D2_FREE = 0.25, 0.05
# d2c (design review 147): d_over also on every unloaded, non-dash, non-exam straight row commanded 1.5-4.5 m/s that runs with
# an action delay, weight x 1 / 1.5 / 2 at 10 / 20 / 30 ms; cost z^2 up to z = 1, then 2 z - 1 (no flat cap)
D2_OVER_WIDE = os.environ.get("XT_D2_OVER_WIDE", "0") == "1"
D2_OVER_BAND = (1.5, 4.5)
D2_CALF_M, D2_CALF_STRAIGHT, D2_CALF_FOLD = float(os.environ.get("XT_D2_CALF_M", 0.10)), -0.860, -2.800
D2_X_NOM, D2_X_BACK, D2_X_SCALE = 0.229, float(os.environ.get("XT_D2_X_BACK", 0.10)), 0.05
D2_BAND = tuple(float(v) for v in os.environ.get("XT_D2_BAND", "2.0,4.5").split(","))
# d2e (the team lead 27 Nov 23:20: fix only the knee stop in turns at 4-6 m/s and the tuck at 4 m/s):
D2_BAND_TURNS = os.environ.get("XT_D2_BAND_TURNS", "0") == "1"      # tuck / track terms also while turning
D2_TURN_VX = tuple(float(v) for v in os.environ.get("XT_D2_TURN_VX", "0.3,4.5").split(","))   # kind-5 forward range
# d2f (d10_knee.txt: the rear knees ride the straight stop in plain STRAIGHT running at 4-5 m/s, wheel on the ground,
# 25-48 % of the time - not a turning problem): d_calf on every moving row except the held straight sprint, and
# (design review 148) on the predicted angle q + D2_CALF_PRED * max(qdot, 0) so the approach is charged before the crossing
D2_CALF_ALL = os.environ.get("XT_D2_CALF_ALL", "0") == "1"
D2_CALF_PRED = float(os.environ.get("XT_D2_CALF_PRED", 0.0))
# d6a (28 Nov, Objective D.6, the team lead "Yes, go"; design review 150 / 151; tools/d17_gait.txt: in turns commanded at 5-7 m/s the
# trot is kept but the loaded wheels slide sideways at 0.2-0.5 m/s (straight dash 0.06-0.11), and at wz 1 the inner
# rear wheel never lifts). On the D-cohort turn rows commanded >= D6_VX with |wz| >= 0.3, unloaded robot:
#   d_scrub  -W sum_wheels w_i min(max(|v_lat,i| - 0.08, 0) / 0.20, 3), w_i = clip(F_z,i / mg, 0, 1) on touching wheels,
#            v_lat = axle-site velocity along the base y axis (the dash's own 0.08 m/s is free)
#   d_dwell  -W mean_wheels clip((t_loaded,i - 0.40) / 0.20, 0, 1), t_loaded = time since the wheel was last unloaded
#            for >= 60 ms (3 policy steps)
#   d_guard  +W 0.5 [clip(sgn(c_wz) wz / |c_wz|, 0, 1) + clip(vx / c_vx, 0, 1)]  so turning less or slowing never pays
# all three weights default 0 (= d2g). Kind-6 commands come from XT_D2_HARD_VX / XT_D2_HARD_WZ (defaults = d2g).
D6_VX = float(os.environ.get("XT_D2_D6_VX", 5.0))
D6_W = {k: float(os.environ.get(f"XT_D2_W_{k.upper()}", 0.0)) for k in ("scrub", "dwell", "guard")}
D2_HARD_VX = tuple(float(v) for v in os.environ.get("XT_D2_HARD_VX", "5.5,7.0").split(","))
D2_HARD_WZ = tuple(float(v) for v in os.environ.get("XT_D2_HARD_WZ", "0.5,1.0").split(","))
# d6b (design review 153): a second command mix for the rows that can earn the D.6 terms (flat tile, unloaded robot)
D2_MIX_FLAT = tuple(float(v) for v in os.environ.get("XT_D2_MIX_FLAT", "").split(",")) if os.environ.get("XT_D2_MIX_FLAT") else None
assert D2_MIX_FLAT is None or (len(D2_MIX_FLAT) == 6 and abs(sum(D2_MIX_FLAT) - 1.0) < 1e-6), D2_MIX_FLAT
D6_LAT_FREE, D6_LAT_SCALE, D6_DWELL_T, D6_DWELL_RAMP, D6_OFF_STEPS, D6_F_ON, D6_MG = 0.08, 0.20, 0.40, 0.20, 3, 1.0, 224.3
assert len(D2_MIX) == 6 and abs(sum(D2_MIX) - 1.0) < 1e-6, D2_MIX
# m2a (30 Nov; the team lead: "the braking curve should be included in this m2a only ... do it ... a good high speed which
# is ultra stable"; design with design review 190 / 191). Every item is off at its default, so earlier runs are unchanged.
#   XT_M2_MIRROR  share of envs whose leg BRAKING limit is the motoring curve (brake_frac 0 = the organiser's "for the
#                 braking you can just flip the motoring curve"); drawn at every reset, the rest keep the plateau
#   XT_M2_LINE    share of envs whose DASH rows commanded above 5 m/s get the team eval's line hold as yaw command
#                 (gain 2, look-ahead 2 m, cap 1 rad/s, line = heading and position at the reset). Until now every fast
#                 row had yaw command exactly 0 in training while every dash of the evaluator runs with this hold.
#   XT_M2_PUSH    share of the envs the push event skips (env._xt_pure: rehearsal / exam / launch rows) that are pushed
#                 anyway (fixed random subset); on those the first push comes 3-7 s into the episode
#   XT_M2_W_GAP   -W clip((0.205 - d) / 0.033, 0, 1)^2 on rows commanded above 5, d = smaller same-side wheel-centre
#                 distance (the wheels touch at 0.172)
#   XT_M2_W_KNEE  -W sum over the four knees of clip((extension speed - 11) / 2, 0, 2)^2 on rows commanded above 5
#                 (flipped braking has no torque left against an extending knee from 12.2 rad/s)
#   XT_M2_W_REC   -W min(planar velocity error, 3 m/s) for XT_M2_REC_S seconds after a push on rows commanded above 5;
#                 the same rows leave the flat mask, so the trainer holds none of their outputs
M2 = {k: float(os.environ.get(f"XT_M2_{k.upper()}", v)) for k, v in
      (("mirror", 0.0), ("line", 0.0), ("push", 0.0), ("w_gap", 0.0), ("w_knee", 0.0), ("w_rec", 0.0), ("rec_s", 4.0))}
M2_ON = any(M2[k] > 0.0 for k in ("mirror", "line", "push", "w_gap", "w_knee", "w_rec"))


def _d2_cmd_cfg(base):
    """Command cfg: the parent's command (lanes + sprint cohort) with the D cohort on top."""
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class Arm21D2CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class Arm21D2Command(cls):
                def _update_command(self):
                    super()._update_command()
                    sh = self._env.__dict__.get("_xt_d2_slope_hd")      # m18u: climbing rows get a heading hold
                    if sh is not None and D2_SLOPE_LINE:
                        isl = sh["on"].nonzero(as_tuple=False).flatten()
                        if isl.numel():
                            hd = self.robot.data.heading_w[isl].to(sh["yaw"].dtype)
                            err = torch.remainder(sh["yaw"][isl] - hd + torch.pi, 2 * torch.pi) - torch.pi
                            self.vel_command_b[isl, 2] = (2.0 * err).clamp(-1.0, 1.0).to(self.vel_command_b.dtype)
                    ob = self._env.__dict__.get("_xt_d2_obs")           # m17: the hard-tile top cohort holds its line
                    if ob is not None and D2_OBS_LINE:
                        io = (ob["on"] & (self.vel_command_b[:, 0] > 5.0)).nonzero(as_tuple=False).flatten()
                        if io.numel():
                            from .phase4_arm15_env_cfg import line_hold_wz as _lh
                            dt = self.robot.data
                            dxy = dt.root_link_pos_w[io, :2].to(ob["xy"].dtype) - ob["xy"][io]
                            ry = ob["yaw"][io]
                            dy = -torch.sin(ry) * dxy[:, 0] + torch.cos(ry) * dxy[:, 1]
                            self.vel_command_b[io, 2] = _lh(dt.heading_w[io].to(ry.dtype), dy, ry).to(self.vel_command_b.dtype)
                    if M2["line"] <= 0.0:
                        return
                    from .phase4_arm15_env_cfg import line_hold_wz
                    e = self._env
                    st = e.__dict__.get("_xt_m2_line")
                    if st is None:                      # fixed random share of envs + the line of each env's episode
                        g = torch.Generator().manual_seed(4321)
                        st = e._xt_m2_line = {
                            "sel": (torch.rand(e.num_envs, generator=g) < M2["line"]).to(e.device),
                            "yaw": torch.zeros(e.num_envs, device=e.device),
                            "xy": torch.zeros(e.num_envs, 2, device=e.device),
                            "on": torch.zeros(e.num_envs, dtype=torch.bool, device=e.device),
                        }
                    data = self.robot.data
                    fresh = e.episode_length_buf <= 1
                    if bool(fresh.any()):
                        st["yaw"][fresh] = data.heading_w[fresh].to(st["yaw"].dtype)
                        st["xy"][fresh] = data.root_link_pos_w[fresh, :2].to(st["xy"].dtype)
                    c = self.vel_command_b
                    on = st["sel"] & self.is_dash_env & (c[:, 0] > 5.0) & (c[:, 1].abs() < 1e-3) & ~fresh
                    st["on"] = on
                    ids = on.nonzero(as_tuple=False).flatten()
                    if ids.numel():
                        dxy = data.root_link_pos_w[ids, :2].to(st["xy"].dtype) - st["xy"][ids]
                        ry = st["yaw"][ids]
                        dy = -torch.sin(ry) * dxy[:, 0] + torch.cos(ry) * dxy[:, 1]       # offset to the left of the line
                        wz = line_hold_wz(data.heading_w[ids].to(ry.dtype), dy, ry)
                        self.vel_command_b[ids, 2] = wz.to(c.dtype)

                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    e = self._env
                    kind = getattr(self, "d2_kind", None)
                    if kind is None:
                        kind = self.d2_kind = torch.zeros(e.num_envs, dtype=torch.long, device=e.device)
                        self._d2_p = torch.tensor(D2_MIX, device=e.device)
                        self._d2_set = torch.zeros(e.num_envs, 3, device=e.device)     # what the cohort asked for
                    if env_ids.numel() == 0:
                        return
                    kind[env_ids] = 0
                    _, col = self.current_tiles()
                    base = ~self.is_dash_env[env_ids] & ~self.is_standing_env[env_ids]
                    sprint = getattr(self, "is_sprint_cohort", None)
                    if sprint is not None:
                        base &= ~sprint[env_ids]
                        if D2_SPRINT_SHORT > 0.0:                       # d2g: some sprints get a second command at speed
                            sp = env_ids[sprint[env_ids]]
                            sp = sp[torch.rand(sp.numel(), device=self.device) < D2_SPRINT_SHORT]
                            if sp.numel():
                                self.time_left[sp] = 3.5 + 2.0 * torch.rand(sp.numel(), device=self.device)
                    exam = getattr(e, "_xt_arm10_exam", None)           # design review 146: speed-exam rows keep their goal
                    if exam is not None:
                        base &= ~exam[env_ids]
                    if D2_OBS_TOP > 0.0:                                # m17: top command on hard tiles (see D2_OBS_TOP)
                        hard = torch.zeros_like(base)
                        for nm in D2_OBS_COLS:
                            if nm in self.cfg.dash_terrains:
                                hard |= col[env_ids] == self.cfg.dash_terrains.index(nm)
                        pick = base & hard & (torch.rand(env_ids.numel(), device=self.device) < D2_OBS_TOP)
                        ld0 = getattr(e, "_xt_loaded", None)
                        if ld0 is not None:
                            pick &= ~ld0[env_ids]
                        io = env_ids[pick]
                        no = io.numel()
                        ob = e.__dict__.get("_xt_d2_obs")               # cohort flag + the line each row holds (evaluator: line hold)
                        if ob is None:
                            ob = e._xt_d2_obs = {"on": torch.zeros(e.num_envs, dtype=torch.bool, device=e.device),
                                                 "yaw": torch.zeros(e.num_envs, device=e.device),
                                                 "xy": torch.zeros(e.num_envs, 2, device=e.device)}
                        ob["on"][env_ids] = False
                        if no:
                            ob["on"][io] = True
                            ob["yaw"][io] = self.robot.data.heading_w[io].to(ob["yaw"].dtype)
                            ob["xy"][io] = self.robot.data.root_link_pos_w[io, :2].to(ob["xy"].dtype)
                            vo = D2_OBS_VX[0] + (D2_OBS_VX[1] - D2_OBS_VX[0]) * torch.rand(no, device=self.device)
                            self.vel_command_b[io, 0] = vo.to(self.vel_command_b.dtype)
                            self.vel_command_b[io, 1] = 0.0
                            self.vel_command_b[io, 2] = 0.0
                            self.vel_command_w[io] = self.vel_command_b[io]
                            self.is_heading_env[io] = False
                            self.is_world_env[io] = False
                            for flag in ("is_atcap_env", "is_sprint_env"):
                                f = getattr(self, flag, None)
                                if f is not None:
                                    f[io] = False
                            st0 = getattr(e, "_xt_a20a_stand", None)
                            if st0 is not None:
                                st0[io] = 0.0
                            self.time_left[io] = D2_HOLD[0] + torch.rand(no, device=self.device) * (D2_HOLD[1] - D2_HOLD[0])
                            kind[io] = 4
                            self._d2_set[io] = self.vel_command_b[io, :3].float()
                        co = e.__dict__.setdefault("_xt_d2_obs_n", torch.zeros(3, device=e.device))
                        co += torch.tensor([float(env_ids.numel()), float((base & hard).sum()), float(no)], device=e.device)
                        base = base & ~pick
                    if D2_SLOPE > 0.0 and D2_SLOPE_NAME in self.cfg.dash_terrains:   # m18s: climbing command on slopes
                        sc = self.cfg.dash_terrains.index(D2_SLOPE_NAME)
                        pk = base & (col[env_ids] == sc) & (torch.rand(env_ids.numel(), device=self.device) < D2_SLOPE_TOP)
                        ld1 = getattr(e, "_xt_loaded", None)
                        if ld1 is not None:
                            pk &= ~ld1[env_ids]
                        isl = env_ids[pk]
                        nsl = isl.numel()
                        sh = e.__dict__.get("_xt_d2_slope_hd")          # m18t: climbing rows and their start heading
                        if sh is None:
                            sh = e._xt_d2_slope_hd = {"on": torch.zeros(e.num_envs, dtype=torch.bool, device=e.device),
                                                      "yaw": torch.zeros(e.num_envs, device=e.device)}
                        sh["on"][env_ids] = False
                        if nsl:
                            sh["on"][isl] = True
                            sh["yaw"][isl] = self.robot.data.heading_w[isl].to(sh["yaw"].dtype)
                        if nsl:
                            vs = D2_SLOPE_VX[0] + (D2_SLOPE_VX[1] - D2_SLOPE_VX[0]) * torch.rand(nsl, device=self.device)
                            self.vel_command_b[isl, 0] = vs.to(self.vel_command_b.dtype)
                            self.vel_command_b[isl, 1] = 0.0
                            self.vel_command_b[isl, 2] = 0.0
                            self.vel_command_w[isl] = self.vel_command_b[isl]
                            self.is_heading_env[isl] = False
                            self.is_world_env[isl] = False
                            for flag in ("is_atcap_env", "is_sprint_env"):
                                f = getattr(self, flag, None)
                                if f is not None:
                                    f[isl] = False
                            st1 = getattr(e, "_xt_a20a_stand", None)
                            if st1 is not None:
                                st1[isl] = 0.0
                            self.time_left[isl] = D2_HOLD[0] + torch.rand(nsl, device=self.device) * (D2_HOLD[1] - D2_HOLD[0])
                            kind[isl] = 4
                            self._d2_set[isl] = self.vel_command_b[isl, :3].float()
                        cs = e.__dict__.setdefault("_xt_d2_slope_n", torch.zeros(3, device=e.device))
                        cs += torch.tensor([float(env_ids.numel()), float((base & (col[env_ids] == sc)).sum()), float(nsl)], device=e.device)
                        base = base & ~pk
                    free = base & (col[env_ids] == self.flat_col)
                    p = torch.where(free, D2_FRAC, 0.0)
                    rough = torch.zeros_like(free)
                    if D2_FRAC_ROUGH > 0.0:
                        loaded = getattr(e, "_xt_loaded", None)
                        rough = base & (col[env_ids] == self.cfg.dash_terrains.index("random_rough"))
                        if loaded is not None:
                            rough &= ~loaded[env_ids]
                        p = torch.where(rough, D2_FRAC_ROUGH, p)
                    sel = torch.rand(env_ids.numel(), device=self.device) < p
                    ids = env_ids[sel]
                    n = ids.numel()
                    if n == 0:
                        return
                    dev = self.device
                    k = torch.multinomial(self._d2_p, n, replacement=True) + 1
                    if D2_MIX_FLAT is not None:                          # d6b: own mix on flat, unloaded rows
                        ld = getattr(e, "_xt_loaded", None)
                        clean = free[sel] if ld is None else (free[sel] & ~ld[ids])
                        kf = torch.multinomial(torch.tensor(D2_MIX_FLAT, device=dev), n, replacement=True) + 1
                        k = torch.where(clean, kf, k)
                    on_rough = rough[sel]                                # rough rows: no mid / hard-turn kinds, vx <= 4
                    k = torch.where(on_rough & (k == 4), torch.full_like(k, 3), k)
                    k = torch.where(on_rough & (k == 6), torch.full_like(k, 5), k)
                    if D2_STOP_FRAC > 0.0:                               # d2g: hard-stop practice from speed
                        v_now = e.scene["robot"].data.root_link_lin_vel_b[ids, 0]
                        stop = (v_now > D2_STOP_VX) & ~on_rough & (torch.rand(n, device=dev) < D2_STOP_FRAC)
                        r3 = torch.rand(n, device=dev)
                        ks = torch.where(r3 < 0.4, torch.full_like(k, 1),
                                         torch.where(r3 < 0.6, torch.full_like(k, 2), torch.full_like(k, 7)))
                        k = torch.where(stop, ks, k)
                        c2 = e.__dict__.setdefault("_xt_d2_stop_n", torch.zeros(2, device=e.device))
                        c2 += torch.stack((torch.tensor(float(n), device=e.device), stop.float().sum()))
                    u, u2 = torch.rand(n, device=dev), torch.rand(n, device=dev)
                    sg = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
                    vx = torch.zeros(n, device=dev)
                    wz = torch.zeros(n, device=dev)
                    vx = torch.where(k == 1, -(0.2 + 0.8 * u), vx)
                    vx = torch.where(k == 2, 0.2 + 1.0 * u, vx)
                    vx = torch.where(k == 3, 1.2 + 2.8 * u, vx)
                    vx = torch.where(k == 4, 4.0 + 1.4 * u, vx)
                    t_lo, t_hi = D2_TURN_VX
                    vx = torch.where(k == 5, t_lo + torch.where(on_rough, max(min(t_hi, 4.0) - t_lo, 0.0), t_hi - t_lo) * u, vx)
                    wz = torch.where(k == 5, sg * (0.4 + 0.6 * u2), wz)
                    vx = torch.where(k == 6, D2_HARD_VX[0] + (D2_HARD_VX[1] - D2_HARD_VX[0]) * u, vx)
                    wz = torch.where(k == 6, sg * (D2_HARD_WZ[0] + (D2_HARD_WZ[1] - D2_HARD_WZ[0]) * u2), wz)
                    vy = torch.zeros(n, device=dev)
                    if D2_LAT > 0.0:
                        # m13 (1 Dec): pure SIDEWAYS rows. Nothing in this task ever commanded vy on a flat tile (the
                        # line above wrote 0), so a lateral teacher had no rows to label. A share D2_LAT of the cohort
                        # rows on flat tiles gets (0, +-U(D2_LAT_V), 0); they count as kind 2 (low speed), so d_track
                        # holds the forward speed at its command, 0.
                        lat = ~on_rough & (torch.rand(n, device=dev) < D2_LAT)
                        vy = torch.where(lat, sg * (D2_LAT_V[0] + (D2_LAT_V[1] - D2_LAT_V[0]) * u2), vy)
                        vx = torch.where(lat, torch.zeros_like(vx), vx)
                        wz = torch.where(lat, torch.zeros_like(wz), wz)
                        k = torch.where(lat, torch.full_like(k, 2), k)
                    if D2_VEC > 0.0:
                        # m14 (1 Dec): COMBINED rows for the vector teacher: a forward speed U(D2_VEC_VX) together with
                        # yaw (40 %: |wz| 0.2-1.0), with sideways (35 %: |vy| 0.15-1.0) or with both (25 %: |vy| 0.15-0.5,
                        # |wz| 0.2-0.65), signs independent. Flat, unloaded cohort rows only, never a pure-sideways row.
                        # Kinds: with yaw 5 (vx <= 4.5) or 6; without yaw the straight kind of that speed (2 / 3 / 4).
                        vec = ~on_rough & (torch.rand(n, device=dev) < D2_VEC / max(1.0 - D2_LAT, 1e-6))
                        if D2_LAT > 0.0:
                            vec &= ~lat
                        ldv = getattr(e, "_xt_loaded", None)
                        if ldv is not None:
                            vec &= ~ldv[ids]
                        u3, u4, u5, r5 = (torch.rand(n, device=dev) for _ in range(4))
                        sg2 = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
                        vxv = D2_VEC_VX[0] + (D2_VEC_VX[1] - D2_VEC_VX[0]) * u3
                        both = r5 >= 0.75
                        wzv = torch.where((r5 < 0.40) | both, sg * (0.2 + torch.where(both, 0.45, 0.8) * u4), torch.zeros_like(u4))
                        vyv = torch.where(r5 >= 0.40, sg2 * (0.15 + torch.where(both, 0.35, 0.85) * u5), torch.zeros_like(u5))
                        kv = torch.where(wzv.abs() > 0.0, torch.where(vxv <= 4.5, torch.full_like(k, 5), torch.full_like(k, 6)),
                                         torch.where(vxv < 1.2, torch.full_like(k, 2), torch.where(vxv < 4.0, torch.full_like(k, 3), torch.full_like(k, 4))))
                        vx = torch.where(vec, vxv, vx)
                        vy = torch.where(vec, vyv, vy)
                        wz = torch.where(vec, wzv, wz)
                        k = torch.where(vec, kv, k)
                        cv = e.__dict__.setdefault("_xt_d2_vec_n", torch.zeros(2, device=e.device))
                        cv += torch.stack((torch.tensor(float(n), device=e.device), vec.float().sum()))
                    if D2_TOP > 0.0:
                        # m14 (1 Dec): straight TOP-BAND rows U(D2_TOP_VX) for the top-command map (asked 6.0-6.5 is
                        # relabelled as 6.0-7.0): the cohort's own straight kinds stop at 5.4. Flat rows, kind 4.
                        top = ~on_rough & (vy.abs() < 1e-6) & (wz.abs() < 1e-6) & (torch.rand(n, device=dev) < D2_TOP)
                        vx = torch.where(top, D2_TOP_VX[0] + (D2_TOP_VX[1] - D2_TOP_VX[0]) * torch.rand(n, device=dev), vx)
                        k = torch.where(top, torch.full_like(k, 4), k)
                    self.vel_command_b[ids, 0] = vx.to(self.vel_command_b.dtype)
                    self.vel_command_b[ids, 1] = vy.to(self.vel_command_b.dtype)
                    self.vel_command_b[ids, 2] = wz.to(self.vel_command_b.dtype)
                    self.vel_command_w[ids] = self.vel_command_b[ids]
                    self.is_heading_env[ids] = False
                    self.is_world_env[ids] = False
                    for flag in ("is_atcap_env", "is_sprint_env"):
                        f = getattr(self, flag, None)
                        if f is not None:
                            f[ids] = False
                    stand = getattr(e, "_xt_a20a_stand", None)          # design review 145: no stale dash-stand timer on D rows
                    if stand is not None:
                        stand[ids] = 0.0
                    self.time_left[ids] = D2_HOLD[0] + torch.rand(n, device=dev) * (D2_HOLD[1] - D2_HOLD[0])
                    kind[ids] = k
                    self._d2_set[ids] = self.vel_command_b[ids, :3].float()
                    cnt = e.__dict__.setdefault("_xt_d2_n", torch.zeros(8, device=e.device))
                    cnt[0] += float(env_ids.numel())
                    cnt[1] += float(free.sum())
                    cnt[2:8] += torch.bincount((k - 1).clamp(max=5), minlength=6)[:6].float()   # kind 7 counted with 6

            cmd.__class__ = Arm21D2Command
            return cmd

    return Arm21D2CommandCfg


class _D2State:
    def __init__(self, env):
        robot = env.scene["robot"]
        self.step = -1
        self.out = {}
        self.calf = robot.find_joints([f"{l}_calf_joint" for l in ("FL", "FR", "RL", "RR")], preserve_order=True)[0]
        self.sites = [robot.site_names.index(s) for s in ("FL_axle", "FR_axle")]
        self.sites4 = [robot.site_names.index(s) for s in ("FL_axle", "FR_axle", "RL_axle", "RR_axle")]   # sensor order
        self.t_load = torch.zeros(env.num_envs, 4, device=env.device)
        self.off = torch.zeros(env.num_envs, 4, dtype=torch.long, device=env.device)


def _d2_stat(env, key, mask, value):
    s = env.__dict__.setdefault("_xt_d2_sum", {})
    a = s.get(key)
    if a is None:
        a = s[key] = torch.zeros(2, device=value.device)
    a += torch.stack((mask.sum().float(), torch.where(mask, value, torch.zeros_like(value)).sum()))


def _d2_update(env):
    """Once per env step: every D2 cost / reward, the masks and the logged statistics."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    from .phase4_arm20g_env_cfg import _flat_tile, _loaded, _locomoting, _spacing, track_cost
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    n, dev = env.num_envs, env.device
    tw = env.command_manager.get_term("twist")
    cmd = tw.command
    data = env.scene["robot"].data
    vx, wz = data.root_link_lin_vel_b[:, 0], data.root_link_ang_vel_b[:, 2]
    kind = getattr(tw, "d2_kind", None)
    if kind is None:
        kind = torch.zeros(n, dtype=torch.long, device=dev)
    live = env.episode_length_buf > 1
    zero = torch.zeros(n, device=dev)
    c, cw = cmd[:, 0], cmd[:, 2]
    straight = live & (((kind >= 1) & (kind <= 4)) | (kind == 7))
    turn = live & (kind >= 5) & (kind <= 6)
    cref = c                                                  # d2g: speed reference that comes down at D2_RAMP_DEC
    ramping = torch.zeros(n, dtype=torch.bool, device=dev)
    if D2_RAMP_DEC > 0.0:
        ref = getattr(st, "ref", None)
        if ref is None:
            ref = vx.clone()
        new_cmd = ~live | (tw.time_since_resample <= 1.5 * env.step_dt)
        ref = torch.where(new_cmd, vx, ref)                   # a new command starts the ramp from the speed it finds
        slowing = (ref.abs() > c.abs() + 1e-6) | (ref * c < 0.0)
        lim = D2_RAMP_DEC * env.step_dt
        ref = torch.where(slowing, ref + (c - ref).clamp(-lim, lim), c)
        st.ref = ref
        cref = ref
        ramping = straight & ((cref - c).abs() > 0.05)
    brake = torch.where(ramping, ((cref.abs() - vx.abs() - 0.15) / 0.25).clamp(0.0, 3.0).square(), zero)
    pitch_deg = torch.rad2deg(torch.asin(data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)))     # + = nose down
    slowing_row = live & ((vx.abs() - c.abs()) > 1.0)
    pitchc = torch.where(slowing_row, ((pitch_deg - 8.0) / 8.0).clamp(0.0, 3.0).square(), zero)
    _d2_stat(env, "ramp_share", torch.ones(n, dtype=torch.bool, device=dev), ramping.float())
    _d2_stat(env, "ramp_ahead_mps", ramping, (cref.abs() - vx.abs()).clamp(min=0.0))
    _d2_stat(env, "slowing_share", torch.ones(n, dtype=torch.bool, device=dev), slowing_row.float())
    _d2_stat(env, "slowing_pitch_deg", slowing_row, pitch_deg)
    _d2_stat(env, "slowing_pitch_over15_share", slowing_row, (pitch_deg > 15.0).float())
    track = torch.exp(-((vx - cref) / D2_SIG).square())
    zo = ((torch.sign(c) * (vx - cref) - D2_FREE) / D2_SIG).clamp(min=0.0)
    over_mult = straight.float()
    if D2_OVER_WIDE:
        over = torch.where(zo > 1.0, 2.0 * zo - 1.0, zo.square()).clamp(max=8.0)
        lag = getattr(env, "_xt_b1_lag", None)
        exam = getattr(env, "_xt_arm10_exam", None)
        if lag is not None:
            wide = (live & ~tw.is_dash_env & ~tw.is_standing_env & ~_loaded(env) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1)
                    & (c >= D2_OVER_BAND[0]) & (c <= D2_OVER_BAND[1]) & (lag > 0) & (tw.time_since_resample >= 1.0))
            if exam is not None:
                wide &= ~exam
            lm = torch.where(lag >= 6, 2.0, torch.where(lag >= 4, 1.5, 1.0))
            over_mult = torch.maximum(over_mult, torch.where(wide, lm, torch.zeros_like(lm)))
            _d2_stat(env, "over_wide_share", torch.ones(n, dtype=torch.bool, device=dev), wide.float())
            _d2_stat(env, "over_wide_excess_mps", wide, (torch.sign(c) * (vx - c)).clamp(min=0.0))
            for v in (2, 4, 6):
                _d2_stat(env, f"over_wide_cost_lag{v}", wide & (lag == v), over)
    else:
        over = zo.square().clamp(max=1.0)
    yaw = torch.exp(-((wz - cw) / D2_SIG).square()) * torch.where(kind == 6, 2.0, 1.0)
    q = data.joint_pos[:, st.calf]
    qe = q + D2_CALF_PRED * data.joint_vel[:, st.calf].clamp(min=0.0) if D2_CALF_PRED > 0.0 else q
    calf = (((D2_CALF_M - (D2_CALF_STRAIGHT - qe)) / D2_CALF_M).clamp(0.0, 2.0).square()
            + ((D2_CALF_M - (q - D2_CALF_FOLD)) / D2_CALF_M).clamp(0.0, 2.0).square()).sum(dim=1)
    turning = _locomoting(env) & (cw.abs() > 0.2)
    calf_on = turning
    if D2_CALF_ALL:
        held_sprint = (c >= 5.5) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1)
        calf_on = _locomoting(env) & ~held_sprint
    mid = _locomoting(env) & _flat_tile(env) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1) & (c >= 3.5) & (c <= 5.0)
    mmid = (D2_CALF_STRAIGHT - q).min(dim=1).values
    _d2_stat(env, "midstraight_calf_past_stop_share", mid, (mmid < 0.0).float())
    _d2_stat(env, "midstraight_calf_margin_min_deg", mid, torch.rad2deg(mmid))
    _d2_stat(env, "calf_on_share", torch.ones(n, dtype=torch.bool, device=dev), calf_on.float())
    pos = data.site_pos_w[:, st.sites]
    qq = data.root_link_quat_w[:, None, :].expand(n, 2, 4).reshape(-1, 4)
    xb = quat_apply_inverse(qq, (pos - data.root_link_pos_w[:, None, :]).reshape(-1, 3)).view(n, 2, 3)[..., 0]
    tuck = (((D2_X_NOM - D2_X_BACK) - xb) / D2_X_SCALE).clamp(0.0, 2.0).square().sum(dim=1)
    _, (_, tr) = _spacing(env)
    band = (_locomoting(env) & _flat_tile(env) & ~_loaded(env) & (cmd[:, 1].abs() < 0.1)
            & (c >= D2_BAND[0]) & (c <= D2_BAND[1]))
    if not D2_BAND_TURNS:
        band &= cw.abs() < 0.2
    four = band & (c >= 3.5) & (c <= 4.5) & (cw.abs() < 0.2)              # the two things d2e is judged on
    fast_turn = turning & (c >= 3.5)
    margin = (D2_CALF_STRAIGHT - q).min(dim=1).values
    _d2_stat(env, "tuck4_front_axle_behind_nominal_mm", four, 1000.0 * (D2_X_NOM - xb.mean(dim=1)))
    _d2_stat(env, "fastturn_calf_margin_min_deg", fast_turn, torch.rad2deg(margin))
    _d2_stat(env, "fastturn_calf_past_stop_share", fast_turn, (margin < 0.0).float())
    _d2_stat(env, "fastturn_share", torch.ones(n, dtype=torch.bool, device=dev), fast_turn.float())
    lin = (1.0 - (vx - cref).abs() / c.abs().clamp_min(0.5)).clamp(0.0, 1.0)   # d2b: gradient far from the command too
    # ---- D.6 (d6a): stride turns at speed - sideways sliding of loaded wheels, wheels that never unload, guard ----
    sensor = env.scene["wheels_ground_contact"]                                    # FL, FR, RL, RR
    fz4 = sensor.data.force.view(n, -1, 3)[:, :, 2].abs()
    touched = torch.max(torch.norm(sensor.data.force_history, dim=-1), dim=-1)[0] > D6_F_ON
    st.off.copy_(torch.where(touched, torch.zeros_like(st.off), st.off + 1))
    lifted = st.off == D6_OFF_STEPS                                               # the step a real lift is confirmed
    st.t_load.copy_(torch.where(st.off >= D6_OFF_STEPS, torch.zeros_like(st.t_load), st.t_load + env.step_dt))
    st.t_load.masked_fill_(~live[:, None], 0.0)
    st.off.masked_fill_(~live[:, None], 0)
    dwell = ((st.t_load - D6_DWELL_T) / D6_DWELL_RAMP).clamp(0.0, 1.0).mean(dim=1)
    q4 = data.root_link_quat_w[:, None, :].expand(n, 4, 4).reshape(-1, 4)
    lat = quat_apply_inverse(q4, data.site_lin_vel_w[:, st.sites4].reshape(-1, 3)).view(n, 4, 3)[..., 1].abs()
    wl = (fz4 / D6_MG).clamp(0.0, 1.0) * touched.float()
    scrub = (wl * ((lat - D6_LAT_FREE).clamp(min=0.0) / D6_LAT_SCALE).clamp(max=3.0)).sum(dim=1)
    guard = 0.5 * ((torch.sign(cw) * wz / cw.abs().clamp_min(0.1)).clamp(0.0, 1.0) + (vx / c.clamp_min(0.5)).clamp(0.0, 1.0))
    d6 = live & (kind >= 5) & (kind <= 6) & (c >= D6_VX) & (cw.abs() >= 0.3) & ~_loaded(env)
    sprint_row = _locomoting(env) & _flat_tile(env) & (c >= 5.5) & (cmd[:, 1].abs() < 0.05) & (cw.abs() < 0.1)
    scrub_mps = (touched.float() * lat).sum(dim=1) / touched.float().sum(dim=1).clamp_min(1.0)
    for name, m6 in (("d6", d6), ("sprint", sprint_row)):                         # the sprint rows are the reference
        _d2_stat(env, f"{name}_scrub_mps", m6, scrub_mps)
        _d2_stat(env, f"{name}_scrub_cost", m6, scrub)
        _d2_stat(env, f"{name}_dwell_cost", m6, dwell)
        _d2_stat(env, f"{name}_lifts_per_s_wheel", m6, lifted.float().sum(dim=1) / (4.0 * env.step_dt))
        _d2_stat(env, f"{name}_wheel_over_0p4s_share", m6, (st.t_load > D6_DWELL_T).float().mean(dim=1))
    _d2_stat(env, "d6_share", torch.ones(n, dtype=torch.bool, device=dev), d6.float())
    _d2_stat(env, "d6_wz_over_cmd", d6, wz / torch.where(cw.abs() > 0.1, cw, torch.ones_like(cw)))
    _d2_stat(env, "d6_vx_over_cmd", d6, vx / c.clamp_min(0.1))
    _d2_stat(env, "d6_vx_mps", d6, vx)
    _d2_stat(env, "d6_guard", d6, guard)
    st.out = {"track": torch.where(straight, track, zero), "over": over_mult * over, "brake": brake, "pitch": pitchc,
              "scrub": torch.where(d6, scrub, zero), "dwell": torch.where(d6, dwell, zero),
              "guard": torch.where(d6, guard, zero),
              "lin": torch.where(straight, lin, zero),
              "yaw": torch.where(turn, yaw, zero), "calf": torch.where(calf_on, calf, zero),
              "tuckx": torch.where(band, tuck, zero), "trackw": torch.where(band, track_cost(tr), zero)}
    for k in range(1, 7):
        m = live & (kind == k)
        if k <= 4:
            _d2_stat(env, f"k{k}_vx_over_cmd", m & (c.abs() > 0.1), vx / torch.where(c.abs() > 0.1, c, torch.ones_like(c)))
            _d2_stat(env, f"k{k}_abs_err", m, (vx - c).abs())
        else:
            _d2_stat(env, f"k{k}_wz_over_cmd", m, wz / torch.where(cw.abs() > 0.1, cw, torch.ones_like(cw)))
            _d2_stat(env, f"k{k}_vx_over_cmd", m, vx / c.clamp_min(0.1))
    _d2_stat(env, "cohort_share", torch.ones(n, dtype=torch.bool, device=dev), (kind > 0).float())
    _d2_stat(env, "over_cost", straight, over)
    _d2_stat(env, "calf_cost_turning", turning, calf)
    _d2_stat(env, "calf_margin_straight_min_rad", turning, (D2_CALF_STRAIGHT - q).min(dim=1).values)
    _d2_stat(env, "band_front_axle_x_mm", band, 1000.0 * xb.mean(dim=1))
    _d2_stat(env, "band_track_front_mm", band, 1000.0 * tr[:, 0])
    _d2_stat(env, "band_track_rear_mm", band, 1000.0 * tr[:, 1])
    _d2_stat(env, "band_tuck_cost", band, tuck)
    _d2_stat(env, "band_share", torch.ones(n, dtype=torch.bool, device=dev), band.float())
    want = getattr(tw, "_d2_set", None)                 # design review 145: sampled and emitted commands must agree
    if want is not None:
        _d2_stat(env, "cmd_mismatch_twist", kind > 0, (cmd[:, :3] - want).abs().sum(dim=1))
        try:
            tgt = env.command_manager.get_command("twist_target")
            _d2_stat(env, "cmd_mismatch_twist_target", kind > 0, (tgt[:, :3] - want).abs().sum(dim=1))
        except Exception:                                # noqa: BLE001  (no such term in this env)
            pass
    return st.out


def _d2_term(key):
    def f(env):
        return _d2_update(env)[key]
    f.__name__ = f"d2_{key}"
    return f


# ---- Objective E1 (28 Nov, the team lead's overnight brief; design review 155 / 156): motor-limit BUDGET + sprint speed ----
# the team lead's rule: requested torque >= 95 % of the torque-speed limit for at most 35 % of the time per motor, >= 98.5 %
# essentially never, wheels <= 40 rad/s. Per PHYSICS substep (hook on env.sim.step, same envelope as _tq_usage: legs =
# the judge's dyno law, wheels = the DC line) each motor's requested / available torque u is compared with 0.95 and
# 0.985; per policy step c95, c985 [n, 16] = share of that step's substeps above the threshold.
#   e_lim   -sum_motors (lam95_j c95_j + lam985_j c985_j) on flat, unloaded, straight rows commanded >= XT_D2_E_VMIN
#   duals   once per rollout (48 env steps): lam <- clip(lam + eta (share_j - budget), 0, max), share_j = the motor's
#           mean share over the rollout, taken as the larger of two strata (commands VMIN-5.5 and >= 5.5)
#   e_over  -W max over the step's substeps of clip((|w_wheel| - 40) / 2, 0, 1), mean over wheels (same rows)
#   e_speed +W min(vx, c) / c on the straight sprint rows (c >= 5.5)
#   e_fa    -W clip((FA_MIN - min same-side fore-aft spacing) / 0.03, 0, 2)^2,  e_trk -W clip((TRK_MIN - min track) / 0.02, 0, 2)^2
#           on the sprint rows (floors = the base's dash values, so the stance cannot close while the sprint is open)
E_ON = os.environ.get("XT_D2_E_ON", "0") == "1"
E = {k: float(os.environ.get(f"XT_D2_E_{k.upper()}", v)) for k, v in (
    ("b95", 0.30), ("b985", 0.005), ("eta95", 0.05), ("eta985", 0.1), ("max95", 1.5), ("max985", 3.0),
    ("leg0", 0.05), ("wheel0", 0.1), ("l985", 0.05), ("w_over", 2.0), ("wcap", 40.0), ("vmin", 3.0), ("start", 480.0),
    ("w_speed", 0.0), ("w_fa", 0.0), ("fa_min", 0.282), ("w_trk", 0.0), ("trk_min", 0.333), ("every", 48.0))}


class _EState:
    def __init__(self, env):
        base = getattr(env, "_xt_tq", None) or _TQState(env)
        env._xt_tq = base
        n, d = env.num_envs, env.device
        self.base = base
        self.n95 = torch.zeros(n, 16, device=d)
        self.n985 = torch.zeros(n, 16, device=d)
        self.wov = torch.zeros(n, 4, device=d)
        self.nsub = 0
        self.lam95 = torch.where(base.wheel, torch.full((16,), E["wheel0"], device=d), torch.full((16,), E["leg0"], device=d))
        self.lam985 = torch.full((16,), E["l985"], device=d)
        self.acc = torch.zeros(2, 2, 16, device=d)             # stratum x threshold x motor
        self.cnt = torch.zeros(2, device=d)
        self.share = torch.zeros(2, 16, device=d)              # threshold x motor, last rollout
        self.last = 0
        self.step = -1
        self.out = None
        self.ring_q = torch.zeros(8, n, 16, device=d)
        self.ring_w = torch.zeros(8, n, 16, device=d)
        self.ptr = 0
        self.tau_req = torch.zeros(n, 16, device=d)
        self.nsub_seen = 0


def _e_usage(base, q, w, qt, wt):
    """Requested / available torque u [n, 16] for given targets (same envelope as _tq_usage), tau, w."""
    from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
    tau = base.kp * (qt - q) + base.kd * (wt - w)
    one = torch.ones_like(w)
    lo_l, hi_l = measured_leg_limits(w, base.gear * one, one, one, 0.0 * one, one)
    wc = w.clamp(-90.0, 90.0)
    hi = torch.where(base.wheel, torch.clamp(14.0 * (1.0 - wc / 45.0), max=14.0), hi_l)
    lo = torch.where(base.wheel, torch.clamp(14.0 * (-1.0 - wc / 45.0), min=-14.0), lo_l)
    u_pos = torch.where(hi > 1e-6, tau / hi.clamp(min=1e-6), torch.where(tau > 1e-6, 2.0 * one, 0.0 * one))
    u_neg = torch.where(lo < -1e-6, tau / lo.clamp(max=-1e-6), torch.where(tau < -1e-6, 2.0 * one, 0.0 * one))
    return torch.where(tau >= 0.0, u_pos, u_neg), tau, w


def _e_install(env):
    st = getattr(env, "_xt_e", None)
    if st is not None:
        return st
    st = env._xt_e = _EState(env)
    orig = env.sim.step

    def step(*a, **k):
        # design review 157: the actuators apply the B1 action delay (lag in physics steps) INSIDE their delay buffers, so
        # the request that reaches the motor uses the target written `lag` substeps ago. Keep the last 8 substeps of
        # the target buffers and evaluate the request with each env's own lagged target.
        data = env.scene["robot"].data
        ids = st.base.ids
        st.ring_q[st.ptr] = data.joint_pos_target[:, ids]
        st.ring_w[st.ptr] = data.joint_vel_target[:, ids]
        lag = getattr(env, "_xt_b1_lag", None)
        if lag is None:
            qt, wt = st.ring_q[st.ptr], st.ring_w[st.ptr]
        else:
            sel = (st.ptr - lag.clamp(0, 7)) % 8
            ar = torch.arange(env.num_envs, device=env.device)
            qt, wt = st.ring_q[sel, ar], st.ring_w[sel, ar]
        st.ptr = (st.ptr + 1) % 8
        u, tau, w = _e_usage(st.base, data.joint_pos[:, ids], data.joint_vel[:, ids], qt, wt)
        st.tau_req = tau
        st.n95 += (u >= 0.95).float()
        st.n985 += (u >= 0.985).float()
        st.wov = torch.maximum(st.wov, ((w[:, st.base.wheel].abs() - E["wcap"]) / 2.0).clamp(0.0, 1.0))
        st.nsub += 1
        return orig(*a, **k)
    env.sim.step = step
    return st


def _e_update(env):
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded, _locomoting, _spacing
    st = _e_install(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    n, dev = env.num_envs, env.device
    k = float(max(st.nsub, 1))
    c95, c985 = st.n95 / k, st.n985 / k
    cmd = env.command_manager.get_term("twist").command
    c = cmd[:, 0]
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    clean = (_locomoting(env) & (env.episode_length_buf > 1) & _flat_tile(env) & ~_loaded(env)
             & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.1))
    mid = clean & (c >= E["vmin"]) & (c < 5.5)
    sprint = clean & (c >= 5.5)
    rows = mid | sprint
    lim = (c95 * st.lam95).sum(dim=1) + (c985 * st.lam985).sum(dim=1)
    over = st.wov.mean(dim=1)
    for i, m in enumerate((mid, sprint)):
        if bool(m.any()):
            st.acc[i, 0] += c95[m].sum(dim=0)
            st.acc[i, 1] += c985[m].sum(dim=0)
            st.cnt[i] += m.sum()
    st.nsub_seen = st.nsub
    if env.common_step_counter - st.last >= int(E["every"]):
        st.last = env.common_step_counter
        sh = (st.acc / st.cnt.clamp_min(1.0)[:, None, None]).max(dim=0).values       # threshold x motor
        if getattr(st, "t0", None) is None:
            st.t0 = env.common_step_counter                      # the counter is restored on resume: count from here
        if env.common_step_counter - st.t0 >= int(E["start"]):   # design review 157: no dual wind-up while the actor is frozen
            st.lam95 = (st.lam95 + E["eta95"] * (sh[0] - E["b95"])).clamp(0.0, E["max95"])
            st.lam985 = (st.lam985 + E["eta985"] * (sh[1] - E["b985"])).clamp(0.0, E["max985"])
        st.share = sh.clone()
        st.acc.zero_()
        st.cnt.zero_()
    fa, tr = _spacing(env)[1]
    fa_c = ((E["fa_min"] - fa.min(dim=1).values) / 0.03).clamp(0.0, 2.0).square()
    trk_c = ((E["trk_min"] - tr.min(dim=1).values) / 0.02).clamp(0.0, 2.0).square()
    speed = (vx.clamp(min=0.0) / c.clamp_min(1.0)).clamp(max=1.0)
    zero = torch.zeros(n, device=dev)
    st.out = {"lim": torch.where(rows, lim, zero), "over": torch.where(rows, over, zero),
              "speed": torch.where(sprint, speed, zero), "fa": torch.where(sprint, fa_c, zero),
              "trk": torch.where(sprint, trk_c, zero)}
    allm = torch.ones(n, dtype=torch.bool, device=dev)
    for g, name in enumerate(_TQ_GROUPS):
        sel = st.base.grp == g
        _d2_stat(env, f"e_share95_{name}", allm, st.share[0][sel].max().expand(n))
        _d2_stat(env, f"e_share985_{name}", allm, st.share[1][sel].max().expand(n))
        _d2_stat(env, f"e_lam95_{name}", allm, st.lam95[sel].max().expand(n))
        _d2_stat(env, f"e_lam985_{name}", allm, st.lam985[sel].max().expand(n))
        _d2_stat(env, f"e_sprint_c95_{name}", sprint, c95[:, sel].mean(dim=1))
    # parity (design review 157): the motor torque the simulator applied vs my reconstructed request, on rows where every
    # motor asked for less than 80 % of its limit in the whole step (so nothing was clipped): mean |difference| N m,
    # per action delay. -1 = the applied torque is not exposed by this robot data object.
    applied = None
    robot = env.scene["robot"]
    for nm in ("actuator_force", "applied_torque", "joint_torque", "joint_effort"):
        v = getattr(robot.data, nm, None)
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] >= 16:
            if getattr(st, "amap", None) is None:                # column order of the applied-torque array
                names = list(getattr(robot, "actuator_names", None) or robot.joint_names)
                want = [robot.joint_names[i] for i in st.base.ids]
                key = lambda s: s.replace("_actuator", "").replace("_joint", "")  # noqa: E731
                idx = {key(x): k for k, x in enumerate(names)}
                st.amap = [idx.get(key(x), -1) for x in want]
                print(f"[E1] applied torque = data.{nm} {tuple(v.shape)}; columns {names[:16]}; map {st.amap}", flush=True)
            if min(st.amap) >= 0 and max(st.amap) < v.shape[1]:
                applied = v[:, st.amap]
            break
    quiet = rows & (c95.sum(dim=1) == 0.0)
    lagv = getattr(env, "_xt_b1_lag", None)
    if applied is None:
        _d2_stat(env, "e_parity_nm", allm, -torch.ones(n, device=dev))
    else:
        err = (applied - st.tau_req).abs().mean(dim=1)
        for lv in (0, 6):
            _d2_stat(env, f"e_parity_nm_lag{lv}", quiet if lagv is None else quiet & (lagv == lv), err)
    _d2_stat(env, "e_substeps_per_step", allm, torch.full((n,), float(st.nsub_seen), device=dev))
    _d2_stat(env, "e_sprint_vx", sprint, vx)
    _d2_stat(env, "e_sprint_share", allm, sprint.float())
    _d2_stat(env, "e_mid_share", allm, mid.float())
    _d2_stat(env, "e_sprint_wheel_over", sprint, over)
    _d2_stat(env, "e_sprint_fa_min_mm", sprint, 1000.0 * fa.min(dim=1).values)
    _d2_stat(env, "e_sprint_track_min_mm", sprint, 1000.0 * tr.min(dim=1).values)
    st.n95.zero_()
    st.n985.zero_()
    st.wov.zero_()
    st.nsub = 0
    return st.out


def _e_term(key):
    def f(env):
        return _e_update(env)[key]
    f.__name__ = f"e_{key}"
    return f


# e5 (28 Nov): the leg trims of the wrapper teacher are applied by COMMAND, so the wrapped policy and its student also
# carry them over obstacles and with payloads, where the battery got worse (tools/d12_w_f3c3r8c10.txt: obstacles
# 14-15 / 18 vs 16-18, self-collisions). XT_D2_E_FLAT=1 publishes extras["e_flat_mask"] = flat tile and unloaded robot;
# TrackBCPPO records it per transition (EstimatorPPO's masked-anchor recorder) and applies the trims only there, so on
# rough / loaded sprint rows the hold target stays the unshifted parent.
E_FLAT = os.environ.get("XT_D2_E_FLAT", "0") == "1"


# ---------------------------------------------------- m2a ----------------------------------------------------
def _m2_leg_law(env, env_ids, **kw):
    """measured_leg_law, then brake_frac 0 (braking limit = motoring curve) on a share XT_M2_MIRROR of the reset envs."""
    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator, measured_leg_law
    measured_leg_law(env, env_ids, **kw)
    if M2["mirror"] <= 0.0:
        return
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    flag = env.__dict__.get("_xt_m2_flip")
    if flag is None:
        flag = env._xt_m2_flip = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    flip = torch.rand(ids.numel(), device=env.device) < M2["mirror"]
    flag[ids] = flip
    sel = ids[flip]
    if sel.numel():
        n_act = 0
        for a in env.scene["robot"].actuators:
            if isinstance(a, MeasuredLegActuator):
                a.brake_frac[sel] = 0.0
                n_act += 1
        assert n_act > 0, "m2a: no measured leg actuator found for the flipped braking law"
    if not env.__dict__.get("_xt_m2_law_said"):
        env._xt_m2_law_said = True
        from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
        one = torch.ones(1, device=env.device)
        out = []
        for name, gear, v in (("thigh", 1.0, 20.0), ("thigh", 1.0, 25.0), ("knee", 2.0, 8.0), ("knee", 2.0, 13.0)):
            lo_p, _ = measured_leg_limits(v * one, gear * one, one, one, 0.0 * one, 1.0 * one)
            lo_f, _ = measured_leg_limits(v * one, gear * one, one, one, 0.0 * one, 0.0 * one)
            out.append(f"{name} at {v:g} rad/s: plateau {float(-lo_p):.2f} / flipped {float(-lo_f):.2f} N m")
        print(f"[INFO] m2a braking limit against the motion (joint side): {'; '.join(out)}; flipped on "
              f"{int(flip.sum())} of {ids.numel()} envs of this reset (share asked {M2['mirror']:.2f})", flush=True)


from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import horizontal_push_impulse as _M2HPI  # noqa: E402


class _M2Push(_M2HPI):
    """The push event, plus: a fixed random share XT_M2_PUSH of the excluded (pure) envs is pushed too, first push 3-7 s
    into their episode; env._xt_m2_tpush = seconds since the last push started on each env (large after a reset)."""

    def __call__(self, env, env_ids, **kw):
        n, dev = env.num_envs, self._active.device
        t = env.__dict__.get("_xt_m2_tpush")
        if t is None:
            t = env._xt_m2_tpush = torch.full((n,), 1.0e6, device=env.device)
            g = torch.Generator().manual_seed(1234)
            self._m2_keep = (torch.rand(n, generator=g) < M2["push"]).to(dev)
        fresh = (env.episode_length_buf <= 1).to(dev)
        attr = kw.get("exclude_attr")
        pure = getattr(env, attr, None) if attr else None
        if pure is not None and M2["push"] > 0.0:
            pure = pure.to(dev)
            late = fresh & pure & self._m2_keep
            if bool(late.any()):
                self._interval_time_left[late] = 3.0 + 4.0 * torch.rand(int(late.sum()), device=dev)
            env._xt_m2_excl = pure & ~self._m2_keep
            kw = {**kw, "exclude_attr": "_xt_m2_excl"}
        before = self._active.clone()
        super().__call__(env, env_ids, **kw)
        started = (self._active & ~before).to(env.device)
        t += float(env.step_dt)
        t[fresh.to(env.device)] = 1.0e6
        t[started] = 0.0


def _m2_cmd(env):
    return env.command_manager.get_term("twist").command


def _m2_rec_mask(env):
    t = env.__dict__.get("_xt_m2_tpush")
    if t is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (t < M2["rec_s"]) & (_m2_cmd(env)[:, 0] > 5.0)


# m16 (2 Dec, design review 207): XT_M16=1 adds a same-side wheel-distance floor on fast, flat, unloaded rows (per action
# delay: 310 / 282 / 260 mm at 0 / 10 / 20 ms) to the m2 gap cost, and restricts the teacher rows to an actual forward
# speed >= 5.5 m/s and delays <= 20 ms. Off by default: every earlier stage is unchanged.
M16 = os.environ.get("XT_M16", "0") == "1"
M16_GAP_GAIN = float(os.environ.get("XT_M16_GAP_GAIN", "1")) if M16 else 0.0


def _m2_gap(env):
    from .phase4_arm20a_env_cfg import _wheel_ids
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]                # wheel centres, order FL, RL, FR, RR
    d = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    on = (_m2_cmd(env)[:, 0] > 5.0) & (env.episode_length_buf > 1)
    cost = ((0.205 - d) / 0.033).clamp(0.0, 1.0).square()
    if M16:
        from .phase4_arm20g_env_cfg import _flat_tile, _loaded
        flat_run = on & _flat_tile(env) & ~_loaded(env)
        lag = env._xt_b1_lag
        for steps, floor_m in ((0, 0.310), (2, 0.282), (4, 0.260)):
            rows = flat_run & (lag == steps)
            shortfall = ((floor_m - d) / 0.020).clamp(0.0, 3.0)
            cost = cost + M16_GAP_GAIN * rows * shortfall.square()
            _d2_stat(env, f"m16_gap_active_lag{steps}", rows, (d < floor_m).float())
    flip = env.__dict__.get("_xt_m2_flip")
    if flip is not None:
        _d2_stat(env, "m2_flip_share", torch.ones_like(on), flip.float())
        _d2_stat(env, "m2_gap_under205_share_flip", on & flip, (d < 0.205).float())
        _d2_stat(env, "m2_gap_under205_share_plateau", on & ~flip, (d < 0.205).float())
        tw = env.command_manager.get_term("twist")
        fast = on & tw.is_dash_env & (_m2_cmd(env)[:, 0] >= 6.5) & (env.episode_length_buf.float() * env.step_dt > 5.0)
        vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
        _d2_stat(env, "m2_dash_vx_flip", fast & flip, vx)
        _d2_stat(env, "m2_dash_vx_plateau", fast & ~flip, vx)
    line = env.__dict__.get("_xt_m2_line")
    if line is not None:
        _d2_stat(env, "m2_line_share", torch.ones_like(on), line["on"].float())
        _d2_stat(env, "m2_line_abs_wz", line["on"], _m2_cmd(env)[:, 2].abs())
    return torch.where(on, cost, torch.zeros_like(cost))


def _m2_knee(env):
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    ext = env.scene["robot"].data.joint_vel[:, st.calf]             # + = the knee extends (calf angle toward the straight stop)
    on = (_m2_cmd(env)[:, 0] > 5.0) & (env.episode_length_buf > 1)
    cost = ((ext - 11.0) / 2.0).clamp(0.0, 2.0).square().sum(dim=1)
    _d2_stat(env, "m2_knee_over11_share", on, (ext.max(dim=1).values > 11.0).float())
    return torch.where(on, cost, torch.zeros_like(cost))


def _m2_rec(env):
    m = _m2_rec_mask(env)
    v = env.scene["robot"].data.root_link_lin_vel_b
    cmd = _m2_cmd(env)
    err = torch.hypot(v[:, 0] - cmd[:, 0], v[:, 1] - cmd[:, 1])
    _d2_stat(env, "m2_rec_share", torch.ones_like(m), m.float())
    _d2_stat(env, "m2_rec_vx", m, v[:, 0])
    _d2_stat(env, "m2_rec_abs_wz_cmd", m, cmd[:, 2].abs())
    return torch.where(m, err.clamp(max=3.0), torch.zeros_like(err))


def _e_flat_mask_term(env):
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded
    m = _flat_tile(env) & ~_loaded(env)
    if M2_ON:                                    # m2a: the seconds after a push at top command are nobody's teacher rows
        m = m & ~_m2_rec_mask(env)
    if M16:
        vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
        m = m & (vx >= 5.5) & (env._xt_b1_lag <= 4)
    env.extras["e_flat_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _d2_stats(env, env_ids):
    out = {}
    for key, a in getattr(env, "_xt_d2_sum", {}).items():
        cnt, total = (float(v) for v in a)
        if cnt > 0:
            out[key] = total / cnt
        a.zero_()
    c2 = getattr(env, "_xt_d2_stop_n", None)
    if c2 is not None and float(c2[0]) > 0:
        out["resample_stop_of_cohort"] = float(c2[1] / c2[0])
        c2.zero_()
    c = getattr(env, "_xt_d2_n", None)
    if c is not None and float(c[0]) > 0:
        out["resample_free_frac"] = float(c[1] / c[0])
        tot = float(c[2:8].sum())
        for i in range(6):
            out[f"resample_kind{i + 1}_frac"] = float(c[2 + i]) / max(tot, 1.0)
        out["resample_cohort_of_free"] = tot / max(float(c[1]), 1.0)
        c.zero_()
    co = getattr(env, "_xt_d2_obs_n", None)                   # m17: top-command rows on hard tiles
    if co is not None and float(co[0]) > 0:
        out["resample_obs_top_of_all"] = float(co[2] / co[0])
        out["resample_obs_top_of_hard"] = float(co[2] / co[1].clamp(min=1.0))
        co.zero_()
    ob = env.__dict__.get("_xt_d2_obs")
    if ob is not None and bool(ob["on"].any()):               # the cohort right now: share of robots, their trunk speed
        out["obs_top_rows_frac"] = float(ob["on"].float().mean())
        out["obs_top_mean_vx"] = float(env.scene["robot"].data.root_link_lin_vel_b[ob["on"], 0].mean())
    return out


# ===== m30 (4 Dec, objective 5): own calf-hip contact ends the episode; knee flexion past its no-load speed =====
M30_CALFHIP = os.environ.get("XT_M30_CALFHIP", "0") == "1"
M30_W_FLEX = float(os.environ.get("XT_M30_W_FLEX", 0.0))
M30_FLEX_WIDTH = float(os.environ.get("XT_M30_FLEX_WIDTH", 1.0))
_M30_KNEE_NL = 24.33 / 2.0      # measured curve's zero (motor side 24.33 rad/s), knee gear 2, nominal speed scale


def _m30_knee_act(env, st):
    """(knee actuator, column of each _D2State calf in that actuator), cached."""
    c = env.__dict__.get("_xt_m30_knee")
    if c is None:
        from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator
        robot = env.scene["robot"]
        _, names = robot.find_joints([f"{l}_calf_joint" for l in ("FL", "FR", "RL", "RR")], preserve_order=True)
        hit = None
        for a in robot.actuators:
            if not isinstance(a, MeasuredLegActuator):
                continue
            tn = list(a._target_names)
            cols = [next((i for i, t in enumerate(tn) if t == n or t.endswith("/" + n)), None) for n in names]
            if all(v is not None for v in cols):
                hit = (a, torch.tensor(cols, dtype=torch.long, device=env.device))
        assert hit is not None, "m30: no measured knee actuator covering the four calves"
        c = env._xt_m30_knee = hit
    return c


def _m30_flex(env):
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    a, cols = _m30_knee_act(env, st)
    vnl = _M30_KNEE_NL * a.velocity_limit_motor[:, cols] / a.vel_nominal[:, cols]
    flex = -env.scene["robot"].data.joint_vel[:, st.calf]             # + = the knee folds (toward the -2.80 stop)
    over = flex - vnl
    ex = (over / M30_FLEX_WIDTH).clamp(0.0, 2.0)
    on = env.episode_length_buf > 1
    cost = ex.square().sum(dim=1)
    allr = torch.ones_like(on)
    big = over.max(dim=1).values
    _d2_stat(env, "m30_flex_over_share", allr, (on & (big > 0.0)).float())
    _d2_stat(env, "m30_flex_excess", allr, torch.where(on, big.clamp(min=0.0), torch.zeros_like(big)))
    return torch.where(on, cost, torch.zeros_like(cost))


# ===== m31 (4 Dec night): wheel-gap floor per actuator lag + a push-recovery floor =====
M31_GAP = tuple(float(v) for v in os.environ.get("XT_M31_GAP", "").split(",")) if os.environ.get("XT_M31_GAP") else None
assert M31_GAP is None or len(M31_GAP) == 7, M31_GAP


def _m31_gap(env):
    from .phase4_arm20a_env_cfg import _wheel_ids
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]                # wheel centres, order FL, RL, FR, RR
    d = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    vx = env.command_manager.get_command("twist")[:, 0]
    rows = (env.episode_length_buf > 1) & _flat_tile(env) & ~_loaded(env) & (vx > 3.0)
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is None:
        lag = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    floor = torch.full_like(d, M31_GAP[0])
    for i, steps in enumerate((2, 4, 6)):
        floor = torch.where(lag == steps, torch.full_like(d, M31_GAP[1 + i]), floor)
    rec = _m2_rec_mask(env)
    floor = torch.where(rec, torch.full_like(d, M31_GAP[4]), floor)
    cost = ((floor - d) / M31_GAP[5]).clamp(0.0, 3.0).square()
    for steps in (0, 2, 4, 6):
        m = rows & (lag == steps) & ~rec
        _d2_stat(env, f"m31_gap_below_lag{steps}", m, (d < floor).float())
    _d2_stat(env, "m31_gap_below_push", rows & rec, (d < floor).float())
    _d2_stat(env, "m31_gap_d_mean", rows, d)
    return torch.where(rows, cost, torch.zeros_like(cost))


# ===== m34 (4 Dec night): front-knee extension hinge at no-load =====
M34_W_FEXT = float(os.environ.get("XT_M34_W_FEXT", 0.0))
M34_FEXT_WIDTH = float(os.environ.get("XT_M34_FEXT_WIDTH", 1.0))
M34_FEXT_ONSET = float(os.environ.get("XT_M34_FEXT_ONSET", 1.0))   # design review 253: 0.8 x v_nl, width 2, weight 1


def _m34_fext(env):
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    a, cols = _m30_knee_act(env, st)
    vnl = _M30_KNEE_NL * a.velocity_limit_motor[:, cols] / a.vel_nominal[:, cols]
    ext = env.scene["robot"].data.joint_vel[:, st.calf]              # + = the knee extends (toward the straight stop)
    over = (ext - vnl)[:, :2]                                         # _D2State calf order FL, FR, RL, RR -> front two
    ex = ((ext - M34_FEXT_ONSET * vnl)[:, :2] / M34_FEXT_WIDTH).clamp(0.0, 2.0)   # cost onset (stat stays at v_nl)
    on = env.episode_length_buf > 1
    cost = ex.square().sum(dim=1)
    allr = torch.ones_like(on)
    big = over.max(dim=1).values
    _d2_stat(env, "m34_fext_over_share", allr, (on & (big > 0.0)).float())
    _d2_stat(env, "m34_fext_excess", allr, torch.where(on, big.clamp(min=0.0), torch.zeros_like(big)))
    return torch.where(on, cost, torch.zeros_like(cost))


# ===== m35 (4 Dec): per-transition terrain class for the copy stage (design review 254) =====
M35_ON = os.environ.get("XT_M35", "0") == "1"
M35_MILD = tuple((p.split(":")[0], int(p.split(":")[1])) for p in os.environ.get("XT_M35_MILD", "").split(",") if p)


def _m35_cls_term(env):
    # tile under the robot from the twist command's grid lookup (the same one _flat_tile / e_flat_mask use: the grid is
    # centred on the world origin, tile (r, c) spans fixed squares, -1 off the grid). NOT nearest terrain origin: the a15
    # course puts its origin RUNUP_M before the course start, so origins are not all tile centres (design review 255).
    from .phase4_arm20g_env_cfg import _loaded, _twist
    terr = env.scene.terrain
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    row, col = _twist(env).current_tiles()
    inside = (row >= 0) & (col >= 0)
    ok = inside & ~_loaded(env)
    if M2_ON:
        ok = ok & ~_m2_rec_mask(env)
    slope = torch.zeros_like(ok)
    if D2_SLOPE_NAME in names:
        slope = ok & (col == names.index(D2_SLOPE_NAME))
    mild = torch.zeros_like(ok)
    for nm, rmax in M35_MILD:
        if nm in names:
            mild = mild | ((col == names.index(nm)) & (row <= rmax))
    mild = mild & ok
    rel = torch.zeros_like(ok)
    for p36 in os.environ.get("XT_M36_REL", "").split(","):
        if p36:
            nm36, lo36, hi36 = p36.split(":")
            if nm36 in names:
                rel = rel | ((col == names.index(nm36)) & (row >= int(lo36)) & (row <= int(hi36)))
    rel = rel & ok
    env.extras["m35_cls"] = slope.long() + 2 * mild.long() + 4 * rel.long()
    _d2_stat(env, "m36_rel_share", torch.ones_like(ok), rel.float())
    allm = torch.ones_like(ok)
    _d2_stat(env, "m35_slope_share", allm, slope.float())
    _d2_stat(env, "m35_mild_share", allm, mild.float())
    moved = inside & ((row != terr.terrain_levels.long()) | (col != terr.terrain_types.long()))
    _d2_stat(env, "m35_tile_moved", allm, moved.float())
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


# ===== m36 (4 Dec): pin a share of robots on the admitted mild rows =====
M36_PIN = tuple((p.split(":")[0], int(p.split(":")[1]), int(p.split(":")[2]), float(p.split(":")[3]))
                for p in os.environ.get("XT_M36_PIN", "").split(",") if p)


def _m36_pin(env, env_ids):
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    terr = env.scene.terrain
    if env_ids is None or len(env_ids) == 0:
        return {}
    ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=env.device)
    ids = ids.to(env.device, dtype=torch.long)
    n = 0
    for nm, lo, hi, p in M36_PIN:
        if nm not in names:
            continue
        on = ids[terr.terrain_types[ids] == names.index(nm)]
        on = on[torch.rand(on.numel(), device=env.device) < p]
        if on.numel():
            hi2 = min(hi, terr.terrain_origins.shape[0] - 1)
            lv = torch.randint(lo, hi2 + 1, (on.numel(),), device=env.device)
            terr.terrain_levels[on] = lv.to(terr.terrain_levels.dtype)
            terr.env_origins[on] = terr.terrain_origins[terr.terrain_levels[on], terr.terrain_types[on]]
            n += int(on.numel())
    return {"pinned_now": float(n)}


M36_OBS_GAP = tuple(float(v) for v in os.environ.get("XT_M36_OBS_GAP", "").split(",")) if os.environ.get("XT_M36_OBS_GAP") else None
M36_OBS_COLS = tuple(s for s in os.environ.get("XT_M36_OBS_COLS", "obstacles,random_rough").split(",") if s)


def _m36_obs_gap(env):
    """4 Dec (autopilot): same-side front-rear wheel distance floor on ROUGH tiles (the m31 floor only covers flat tiles):
    the m36a blocks10 self-contacts are FL / RL wheel against wheel (laptop replay W33 s25; zero5 minimum gaps 168-179 mm on
    the self-contact runs). Rows: robot on a column in XT_M36_OBS_COLS now (current_tiles), unloaded, command > cxmin.
    Cost = weight x clip((floor - d) / width, 0, 3)^2. XT_M36_OBS_GAP = "floor,width,weight,cxmin"."""
    from .phase4_arm20a_env_cfg import _wheel_ids
    from .phase4_arm20g_env_cfg import _loaded, _twist
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    _, col = _twist(env).current_tiles()
    on = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for nm in M36_OBS_COLS:
        if nm in names:
            on = on | (col == names.index(nm))
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]                # wheel centres, order FL, RL, FR, RR
    d = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    vx = env.command_manager.get_command("twist")[:, 0]
    rows = (env.episode_length_buf > 1) & on & ~_loaded(env) & (vx > M36_OBS_GAP[3])
    cost = ((M36_OBS_GAP[0] - d) / M36_OBS_GAP[1]).clamp(0.0, 3.0).square()
    _d2_stat(env, "m36_obs_gap_below", rows, (d < M36_OBS_GAP[0]).float())
    _d2_stat(env, "m36_obs_gap_d_min", rows, d)
    return torch.where(rows, cost, torch.zeros_like(cost))


def arm21d2_env_cfg(play=False):
    cfg = arm21b1c_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    cfg.commands["twist"] = _d2_cmd_cfg(tw)(**vars(tw))
    r = cfg.rewards
    r["d_track"] = RewardTermCfg(func=_d2_term("track"), weight=D2_W["track"])
    r["d_over"] = RewardTermCfg(func=_d2_term("over"), weight=-D2_W["over"])
    if D2_W["lin"] > 0.0:
        r["d_lin"] = RewardTermCfg(func=_d2_term("lin"), weight=D2_W["lin"])
    if D2_W["brake"] > 0.0:
        r["d_brake"] = RewardTermCfg(func=_d2_term("brake"), weight=-D2_W["brake"])
    if D2_W["pitch"] > 0.0:
        r["d_pitch"] = RewardTermCfg(func=_d2_term("pitch"), weight=-D2_W["pitch"])
    r["d_yaw"] = RewardTermCfg(func=_d2_term("yaw"), weight=D2_W["yaw"])
    r["d_calf"] = RewardTermCfg(func=_d2_term("calf"), weight=-D2_W["calf"])
    r["d_tuckx"] = RewardTermCfg(func=_d2_term("tuckx"), weight=-D2_W["tuckx"])
    r["d_trackw"] = RewardTermCfg(func=_d2_term("trackw"), weight=-D2_W["trackw"])
    if D6_W["scrub"] > 0.0:
        r["d_scrub"] = RewardTermCfg(func=_d2_term("scrub"), weight=-D6_W["scrub"])
    if D6_W["dwell"] > 0.0:
        r["d_dwell"] = RewardTermCfg(func=_d2_term("dwell"), weight=-D6_W["dwell"])
    if D6_W["guard"] > 0.0:
        r["d_guard"] = RewardTermCfg(func=_d2_term("guard"), weight=D6_W["guard"])
    if E_ON:
        r["e_lim"] = RewardTermCfg(func=_e_term("lim"), weight=-1.0)
        r["e_over"] = RewardTermCfg(func=_e_term("over"), weight=-E["w_over"])
        if E["w_speed"] > 0.0:
            r["e_speed"] = RewardTermCfg(func=_e_term("speed"), weight=E["w_speed"])
        if E["w_fa"] > 0.0:
            r["e_fa"] = RewardTermCfg(func=_e_term("fa"), weight=-E["w_fa"])
        if E["w_trk"] > 0.0:
            r["e_trk"] = RewardTermCfg(func=_e_term("trk"), weight=-E["w_trk"])
    if E_FLAT:
        cfg.terminations["e_flat_mask"] = TerminationTermCfg(func=_e_flat_mask_term)
    if M35_ON:
        cfg.terminations["m35_cls"] = TerminationTermCfg(func=_m35_cls_term)
        print(f"[INFO] m35: terrain class record on (slope column {D2_SLOPE_NAME}, mild rows {M35_MILD})", flush=True)
    if B4_FRAC > 0.0:
        cfg.events["b4_step"] = _C1EventTermCfg(func=_b4_step, mode="interval", interval_range_s=(0.02, 0.02))
        cfg.terminations["b4_jit_mask"] = TerminationTermCfg(func=_b4_mask_term)
    if _W5_PTS:
        from mjlab.managers.event_manager import EventTermCfg as _W5Cfg, requires_model_fields as _w5_req
        cfg.events["w5_wheel_max"] = _W5Cfg(func=_w5_req("dof_damping")(_w5_reset), mode="reset")
        if W8 and W8_CHG:
            cfg.events["w8_change"] = _W5Cfg(func=_w5_req("dof_damping")(_w8_step), mode="interval",
                                             interval_range_s=(0.02, 0.02))
        if W8:
            cfg.terminations["w8_publish"] = TerminationTermCfg(func=_w8_publish)
    import dataclasses as _m2dc
    if M2["mirror"] > 0.0:
        cfg.events["leg_motor_law"] = _m2dc.replace(cfg.events["leg_motor_law"], func=_m2_leg_law)
    if M2["push"] > 0.0 or M2["w_rec"] > 0.0:
        cfg.events["push_force"] = _m2dc.replace(cfg.events["push_force"], func=_M2Push)
    if M2["w_gap"] > 0.0:
        r["m2_gap"] = RewardTermCfg(func=_m2_gap, weight=-M2["w_gap"])
    if B5_W > 0.0:
        r["b5_hinge"] = RewardTermCfg(func=_b5_hinge, weight=-B5_W)
    if M2["w_knee"] > 0.0:
        r["m2_knee"] = RewardTermCfg(func=_m2_knee, weight=-M2["w_knee"])
    if M2["w_rec"] > 0.0:
        r["m2_rec"] = RewardTermCfg(func=_m2_rec, weight=-M2["w_rec"])
    if M30_CALFHIP:                                  # m30: own calf-hip contact ends the episode (C1 port)
        cfg.scene.sensors = (*cfg.scene.sensors, *(
            _C1ContactCfg(name=name,
                          primary=_C1ContactMatch(mode="geom", entity="robot", pattern=rf"{leg}_calf_collision[123]"),
                          secondary=_C1ContactMatch(mode="geom", entity="robot", pattern=f"{leg}_hip_collision"),
                          fields=("found", "force"), reduce="netforce", num_slots=1)
            for leg, name in zip(_C1_LEGS, _C1_CONTACTS)
        ))
        terms = cfg.terminations
        assert terms["b1_contact"].func is _b1b_contact, ("M30_B1B_CONTACT_ANCHOR", terms["b1_contact"].func)
        terms["b1_contact"] = _c1_replace(terms["b1_contact"], func=_c1_b1_contact)
        terms["c1_calf_hip"] = TerminationTermCfg(func=_c1_calf_hip)
        if "b1_contact_fail" in r:
            assert r["b1_contact_fail"].func is _b1b_fail, ("M30_B1B_COST_ANCHOR", r["b1_contact_fail"].func)
            r["b1_contact_fail"] = _c1_replace(r["b1_contact_fail"], func=_c1_contact_fail)
        print(f"[INFO] m30: own calf-hip termination on ({', '.join(_C1_CONTACTS)}); "
              f"b1_contact_fail charges B1 or C1: {'b1_contact_fail' in r}", flush=True)
    if M31_GAP is not None:
        r["m31_gap"] = RewardTermCfg(func=_m31_gap, weight=-M31_GAP[6])
        print(f"[INFO] m31: wheel-gap floor per lag {M31_GAP[:4]} m, push-recovery floor {M31_GAP[4]} m, width "
              f"{M31_GAP[5]}, weight {M31_GAP[6]}", flush=True)
    if M34_W_FEXT > 0.0:
        r["m34_fext"] = RewardTermCfg(func=_m34_fext, weight=-M34_W_FEXT)
        print(f"[INFO] m34: front-knee extension hinge weight {M34_W_FEXT} width {M34_FEXT_WIDTH} rad/s, onset "
              f"{M34_FEXT_ONSET} x v_nl {_M30_KNEE_NL:.3f} x speed scale", flush=True)
    if M36_OBS_GAP is not None:
        r["m36_obs_gap"] = RewardTermCfg(func=_m36_obs_gap, weight=-M36_OBS_GAP[2])
        print(f"[INFO] m36: rough-tile wheel-gap floor {M36_OBS_GAP} on {M36_OBS_COLS}", flush=True)
    if M30_W_FLEX > 0.0:
        r["m30_flex"] = RewardTermCfg(func=_m30_flex, weight=-M30_W_FLEX)
        print(f"[INFO] m30: knee flexion hinge weight {M30_W_FLEX} width {M30_FLEX_WIDTH} rad/s at v_nl "
              f"{_M30_KNEE_NL:.3f} x speed scale", flush=True)
    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)
    if D2_SLOPE > 0.0:                                                    # m18s: slope column, appended last
        from mjlab.terrains.heightfield_terrains import HfPyramidSlopedTerrainCfg
        gen = cfg.scene.terrain.terrain_generator
        ref = gen.sub_terrains["flat"]
        gen.sub_terrains[D2_SLOPE_NAME] = HfPyramidSlopedTerrainCfg(
            proportion=D2_SLOPE / max(1e-9, 1.0 - D2_SLOPE) * sum(float(v.proportion) for v in gen.sub_terrains.values()),
            size=ref.size, slope_range=D2_SLOPE_RANGE, platform_width=2.0, border_width=0.25, inverted=True)
        gen.num_cols = len(gen.sub_terrains)
        tw2 = cfg.commands["twist"]
        tw2.dash_terrains = tuple(gen.sub_terrains)
        tw2.dash_frac_by_terrain = {**tw2.dash_frac_by_terrain, D2_SLOPE_NAME: 0.0}
        cfg.curriculum["d2_slope_stats"] = CurriculumTermCfg(func=_d2_slope_stats)
        if D2_SLOPE_WHEAD > 0.0:
            cfg.rewards["d2_slope_head"] = RewardTermCfg(func=_d2_slope_head, weight=-D2_SLOPE_WHEAD)
        if D2_SLOPE_PIN:
            cfg.curriculum["d2_slope_pin"] = CurriculumTermCfg(func=_d2_slope_pin)
    if M36_PIN:
        cfg.curriculum["m36_pin"] = CurriculumTermCfg(func=_m36_pin)
    if M37_ON:
        assert B4_FRAC > 0.0, "m37 needs the drifting-delay copy mask (XT_B4_JIT_FRAC > 0)"
        cfg.events["m37_reset"] = _C1EventTermCfg(func=_m37_reset, mode="reset")
        print(f"[INFO] m37: missed ticks {M37_MISS}, gain spread {M37_KP}, overspeed floor {M37_OS}, motor {M37_MOTOR}, "
              f"perturbed-row window {M37_WIN}", flush=True)
        print(f"[INFO] m36: mild-row pin {M36_PIN}", flush=True)
    return cfg


# ===== m37 (5 Dec, sim2real plan 263): missed ticks, gain spread, overspeed braking floor =====
def _m37_f(name):
    return tuple(float(v) for v in os.environ.get(name, "").split(",") if v)


M37_MISS = _m37_f("XT_M37_MISS")
M37_KP = _m37_f("XT_M37_KP")
M37_OS = _m37_f("XT_M37_OS")
M37_MOTOR = _m37_f("XT_M37_MOTOR")     # m39: "frac,tlo,thi,slo,shi" leg torque x U(tlo,thi), no-load speed x U(slo,shi)
M37_MOTOR_BC = float(os.environ.get("XT_M37_MOTOR_BC", "0"))   # 1 = weaker-motor envs keep the full copy weight
M37_WIN = int(os.environ.get("XT_M37_WIN", "10"))
M37_ON = bool(M37_MISS or M37_KP or M37_OS or M37_MOTOR)


def _m37_install(env):
    """Wrap the action manager once: missed ticks keep the previous processed targets of the affected envs."""
    am = env.action_manager
    orig = am.process_action
    terms = list(am._terms.values())

    def process_action(action):
        prev = [t._processed_actions.clone() for t in terms]
        orig(action)
        p = env._xt_m37_p
        rep = env._xt_m37_rep
        miss = (torch.rand(env.num_envs, device=env.device) < p) | rep
        miss = miss & (env.episode_length_buf > 2)
        if M37_MISS and len(M37_MISS) > 2:
            env._xt_m37_rep = miss & (torch.rand(env.num_envs, device=env.device) < M37_MISS[2]) & ~rep
        else:
            env._xt_m37_rep = torch.zeros_like(miss)
        if miss.any():
            for t, pv in zip(terms, prev):
                t._processed_actions[miss] = pv[miss]
        env._xt_m37_left = torch.where(miss, torch.full_like(env._xt_m37_left, M37_WIN),
                                       torch.clamp(env._xt_m37_left - 1, min=0))
        _d2_stat(env, "m37_miss_share", p > 0.0, miss.float())

    am.process_action = process_action
    env._xt_m37_hooked = True


def _m37_reset(env, env_ids):
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_m37_p"):
        env._xt_m37_p = torch.zeros(n, device=dev)
        env._xt_m37_rep = torch.zeros(n, dtype=torch.bool, device=dev)
        env._xt_m37_left = torch.zeros(n, dtype=torch.long, device=dev)
        env._xt_m37_pers = torch.zeros(n, dtype=torch.bool, device=dev)
    if M37_MISS and not getattr(env, "_xt_m37_hooked", False):
        _m37_install(env)
    ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=dev)
    ids = ids.to(dev, dtype=torch.long)
    k = ids.numel()
    if k == 0:
        return
    env._xt_m37_left[ids] = 0
    env._xt_m37_rep[ids] = False
    pers = torch.zeros(k, dtype=torch.bool, device=dev)
    if M37_MISS:
        on = torch.rand(k, device=dev) < M37_MISS[0]
        env._xt_m37_p[ids] = torch.where(on, torch.rand(k, device=dev) * M37_MISS[1], torch.zeros(k, device=dev))
    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator
    legs = [a for a in env.scene["robot"].actuators if isinstance(a, MeasuredLegActuator)]
    if M37_KP:
        fr, lo, hi, dlo, dhi, res = M37_KP
        on = torch.rand(k, device=dev) < fr
        pers |= on
        kps = lo + torch.rand(k, device=dev) * (hi - lo)
        kds = dlo + torch.rand(k, device=dev) * (dhi - dlo)
        for a in legs:
            nj = a.stiffness.shape[1]
            r = 1.0 + (torch.rand(k, 1, device=dev) * 2.0 - 1.0) * res
            ks = torch.where(on[:, None], kps[:, None] * r, torch.ones(k, 1, device=dev)).expand(k, nj)
            ds = torch.where(on[:, None], kds[:, None] * r, torch.ones(k, 1, device=dev)).expand(k, nj)
            a.stiffness[ids] = a.default_stiffness[ids] * ks
            a.damping[ids] = a.default_damping[ids] * ds
    if M37_OS:
        fr, alo, ahi = M37_OS
        on = torch.rand(k, device=dev) < fr
        pers |= on
        al = torch.where(on, alo + torch.rand(k, device=dev) * (ahi - alo), torch.zeros(k, device=dev))
        for a in legs:
            a.os_alpha[ids] = al[:, None].expand(k, a.os_alpha.shape[1])
    if M37_MOTOR:                                   # m39: weaker motors (battery sag / hot windings), per env, all legs
        fr, tlo, thi, slo, shi = M37_MOTOR
        on = torch.rand(k, device=dev) < fr
        if M37_MOTOR_BC < 0.5:
            pers |= on
        ts = torch.where(on, tlo + torch.rand(k, device=dev) * (thi - tlo), torch.ones(k, device=dev))
        ss = torch.where(on, slo + torch.rand(k, device=dev) * (shi - slo), torch.ones(k, device=dev))
        for a in legs:
            nj = a.saturation_effort.shape[1]
            a.saturation_effort[ids] = a.sat_nominal[ids] * ts[:, None].expand(k, nj)
            a.velocity_limit_motor[ids] = a.vel_nominal[ids] * ss[:, None].expand(k, nj)
        _d2_stat(env, "m37_motor_tscale", on, ts)
    env._xt_m37_pers[ids] = pers


def _m37_pert(env):
    if not hasattr(env, "_xt_m37_pers"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    m = env._xt_m37_pers | (env._xt_m37_left > 0)
    _d2_stat(env, "m37_pert_share", torch.ones_like(m), m.float())
    return m


def _d2_slope_pin(env, env_ids):
    """m18v: robots on the slope column get a fixed-distribution terrain level at reset (runs after terrain_levels)."""
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    terr = env.scene.terrain
    if D2_SLOPE_NAME not in names or env_ids is None or len(env_ids) == 0:
        return {}
    ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=env.device)
    ids = ids.to(env.device, dtype=torch.long)
    on = ids[terr.terrain_types[ids] == names.index(D2_SLOPE_NAME)]
    if on.numel():
        lo, hi = D2_SLOPE_PIN
        hi = min(hi, terr.terrain_origins.shape[0] - 1)
        lv = torch.randint(lo, hi + 1, (on.numel(),), device=env.device)
        terr.terrain_levels[on] = lv.to(terr.terrain_levels.dtype)
        terr.env_origins[on] = terr.terrain_origins[terr.terrain_levels[on], terr.terrain_types[on]]
    return {"pinned_now": float(on.numel())}


def _d2_slope_head(env):
    """m18t: |heading error| (rad, capped at 1) of the slope cohort's climbing rows against their start heading."""
    sh = env.__dict__.get("_xt_d2_slope_hd")
    if sh is None:
        return torch.zeros(env.num_envs, device=env.device)
    err = torch.remainder(env.scene["robot"].data.heading_w - sh["yaw"] + torch.pi, 2 * torch.pi) - torch.pi
    return sh["on"].float() * err.abs().clamp(max=1.0)


def _d2_slope_stats(env, env_ids):
    """m18s: how many reset rows landed on the slope column and got a climbing command; mean forward speed and
    pitch of the robots on that column now (signed nose-up incline from projected gravity)."""
    out = {}
    cs = env.__dict__.get("_xt_d2_slope_n")
    if cs is not None and float(cs[0]) > 0:
        out["slope_rows_of_resets"] = float(cs[1] / cs[0])
        out["slope_climb_of_resets"] = float(cs[2] / cs[0])
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    if D2_SLOPE_NAME in names:
        on = env.scene.terrain.terrain_types == names.index(D2_SLOPE_NAME)
        if bool(on.any()):
            d = env.scene["robot"].data
            out["slope_envs_frac"] = float(on.float().mean())
            out["slope_vx"] = float(d.root_link_lin_vel_b[on, 0].mean())
            out["slope_incline"] = float((-d.projected_gravity_b[on, 0]).mean())
            out["slope_level"] = float(env.scene.terrain.terrain_levels[on].float().mean())
            sh = env.__dict__.get("_xt_d2_slope_hd")
            if sh is not None and bool(sh["on"].any()):
                err = torch.remainder(d.heading_w - sh["yaw"] + torch.pi, 2 * torch.pi) - torch.pi
                out["slope_head_err_deg"] = float(torch.rad2deg(err[sh["on"]].abs()).mean())
                out["slope_climb_rows_frac"] = float(sh["on"].float().mean())
    return out


def _w8_draw(env, k, dev):
    """m28: k draws of W: nominal band with prob pnom, else the wide band (low end ramped)."""
    lo = W8[3]
    if W8_RAMP:
        _, _, u = _w5_range(env)
        f = min(max(u / max(W8_RAMP[0], 1e-9), 0.0), 1.0)
        lo = W8_RAMP[1] + f * (W8[3] - W8_RAMP[1])
    nom = W8[1] + (W8[2] - W8[1]) * torch.rand(k, device=dev)
    wide = lo + (W8[4] - lo) * torch.rand(k, device=dev)
    allm = torch.ones(1, dtype=torch.bool, device=dev)
    _d2_stat(env, "w8_lo_eff", allm, torch.full((1,), lo, device=dev))
    return torch.where(torch.rand(k, device=dev) < W8[0], nom, wide)


def _w8_set(env, ids, w):
    env._xt_w5[ids] = w
    d = _w5_damping(w)
    eg, ag = torch.meshgrid(ids.int(), env._xt_w5_adr.int(), indexing="ij")
    field = env.sim.model.dof_damping
    field[eg, ag] = d.unsqueeze(1).expand(int(ids.numel()), 4).contiguous().to(field.dtype)


def _w8_step(env, env_ids):
    """m28: mid-episode wheel-limit change (the friend: every 2-6 s, 30 % of envs get a new W)."""
    if not hasattr(env, "_xt_w8_next") or not hasattr(env, "_xt_w5_adr"):
        return
    dev = env.device
    now = float(env.common_step_counter) * env.step_dt
    due = (env._xt_w8_next <= now).nonzero(as_tuple=False).flatten()
    if due.numel() == 0:
        return
    k = int(due.numel())
    env._xt_w8_next[due] = now + W8_CHG[1] + (W8_CHG[2] - W8_CHG[1]) * torch.rand(k, device=dev)
    chg = due[torch.rand(k, device=dev) < W8_CHG[0]]
    if chg.numel():
        _w8_set(env, chg, _w8_draw(env, int(chg.numel()), dev))
    allm = torch.ones(1, dtype=torch.bool, device=dev)
    _d2_stat(env, "w8_changes_per_step", allm, torch.full((1,), float(chg.numel()), device=dev))


def _w8_publish(env):
    w = getattr(env, "_xt_w5", None)
    env.extras["w8_W"] = w if w is not None else torch.full((env.num_envs,), 40.0, device=env.device)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def arm21d2_runner_cfg():
    cfg = arm21b1_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.joint_bc:TrackBCPPO"
    if E_FLAT:
        cfg.algorithm.anchor_mask_key = "e_flat_mask"
    cfg.save_interval = int(os.environ.get("XT_D2_SAVE", 10))
    cfg.max_iterations = int(os.environ.get("XT_D2_UPDATES", 100))
    return cfg
# ===================== end Objective D2 =====================

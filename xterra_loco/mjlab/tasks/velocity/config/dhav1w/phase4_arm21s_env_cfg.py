"""Arm21S1 (26 Nov, ChatGPT Rounds 95-97, Soumil's go via "ask GPT first"): sprint-only PPO from YS3-620 with the joint BC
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
# S-RL1 (Soumil 26 Nov: no 40 rad/s cap; xTerra only said derating MAY start above ~40): XT_S_CLIP 0 = keep the normal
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
    return (flag | tw.is_dash_env) & straight & (col == tw.flat_col) & (tw.time_since_resample >= S_SETTLE) \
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
    # reward audit (ChatGPT Round 97 item 2): per-term reward rate (value x weight, per second) on sprint samples, from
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
    """Arm21S2 dedicated sprint expert (ChatGPT Round 98): flat terrain only, nearly every env a straight sprint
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
    """Arm21SX speed curriculum sprint expert (26 Nov, Soumil "Yes, from YS3 init"): Arm21S2 (mostly flat, monotonic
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
    """R3D1 (ChatGPT Round 99): constrained PPO on the R3D0 Robust3 clone. Arm21SX env (mostly flat, sprint cohort + flat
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
# TQS (26 Nov): requested-torque usage per joint at the policy step (Soumil's 95 % rule; ChatGPT Round 101 form).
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
    # TQS4 (Soumil 26 Nov: "not at exactly the limit or very near to it for too long"): per joint, consecutive policy
    # steps at u >= RUN_U; cost ((run - RUN_FREE) / 3)^2 capped at 4, mean over joints and worst joint
    near = u >= RUN_U
    if getattr(st, "run", None) is None:
        st.run = torch.zeros_like(u)
    st.run = torch.where(near, st.run + 1.0, torch.zeros_like(st.run))
    st.run[env.episode_length_buf <= 1] = 0.0
    rc = ((st.run - RUN_FREE) / 3.0).clamp(0.0, 2.0).square()
    # TQS6 (Soumil: "thighs are barely used"): at 7 m/s the REAR thighs never reach their limit (tau rms 16.6 vs 29 N m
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
    """TQS: R3D1 env + measured leg law on every env + requested-torque costs; no wheel-speed cost (Soumil: no omega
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
# TQW-H0 (26 Nov, ChatGPT Round 102 Stage B): substep requested-torque tracking, adaptive per-joint occupancy cost,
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
# TQFit env side (26 Nov, ChatGPT Round 103)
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

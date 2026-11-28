"""One-off (26 Nov, ChatGPT Round 102 Stage B = TQW-H0): adds to phase4_arm21s_env_cfg.py
  * a PHYSICS-SUBSTEP requested-torque tracker: env.sim.step is wrapped once; before every physics substep it computes
    each joint's requested-torque usage u (same signed envelope as _tq_update: measured legs, DC wheels) and keeps
    the max per policy tick, the continuous time at u >= 0.98 and the per-substep sustained cost
    ((T - 0.04) / 0.04)^2 (capped at 4);
  * per-joint ADAPTIVE occupancy cost  sum_i lambda_i clip((U_i - 0.90) / 0.05, 0, 1), U_i = tick max of u;
    lambda_i starts 0.05 legs / 0.10 wheels and every XT_TQH_EVERY policy steps moves by 0.5 (p_i - XT_TQH_TARGET),
    clipped to [0, 0.6], p_i = EMA of (U_i >= 0.95) on sprint-mask samples;
  * sustained cost (mean / worst joint of the tick-mean substep cost), weights XT_TQH_WSM / XT_TQH_WSW;
  * leg-extension cost: rho = |hip -> wheel| / (L1 + L2) from the knee angle (planar two-link, L1 0.25, L2 0.2209),
    mean_i max(0, (rho_i - 0.93) / 0.04)^2, weight XT_TQH_WEXT;
  * H1 option: rear-thigh negative power while the rear wheel is off the ground (swing), per 100 W, weight XT_TQH_WH1;
and arm21tqh_env_cfg (= Arm21TQS env with those terms; the old shoulder / run / wheel-request terms off by env vars).
Registers Phase4-Arm21TQH. Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w"
p = ROOT + r"\phase4_arm21s_env_cfg.py"
s = open(p, encoding="utf-8").read()
if "arm21tqh_env_cfg" not in s:
    s = s.rstrip("\n") + '''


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
    return cfg
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("env cfg patched")

q = ROOT + r"\__init__.py"
t = open(q, encoding="utf-8").read()
if "Arm21TQH" not in t:
    old = "arm21tqs_env_cfg, arm21tqw_runner_cfg  # noqa: E402"
    assert old in t
    t = t.replace(old, "arm21tqs_env_cfg, arm21tqw_runner_cfg, arm21tqh_env_cfg  # noqa: E402")
    t = t.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQH\",\n"
        "    env_cfg=arm21tqh_env_cfg(),\n    play_env_cfg=arm21tqh_env_cfg(play=True),\n"
        "    rl_cfg=arm21r3d1_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("registered")

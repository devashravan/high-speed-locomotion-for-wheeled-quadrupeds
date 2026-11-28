"""Objective B2b (Codex 120): B2 with drift measured in the TRACK frame, and cleaner push-clock bookkeeping.
Idempotent; apply after patch_objb2.py.

Changes, via XT_B2_TRACK=1 (default on for task ObjB2b):
  * at each push onset store the heading psi0, the world position p0 and vx0 (vx0 = body vx of the previous policy
    step, i.e. before the force acted);
  * b2_vy   -> (v_world . n0 / 0.25)^2, n0 = the unit vector perpendicular to psi0 (cross-track speed, includes the part
               a yaw swing turns into sideways motion);
  * b2_xtrk (new) -> ((p - p0) . n0 / 0.15)^2 clipped 4, weight XT_B2_WXTRK (default 0.5): cross-track displacement since
               the onset, i.e. what the evaluator's "side m" measures;
  * window clock, prev flag and vx0 cleared at the first step of every episode.
Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB2b (runner arm21b1c_runner_cfg).
Usage: patch_objb2b.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

ENV = '''

# ===================== Objective B2b (Codex 120): track-frame drift =====================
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
    m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device) if lag is None else \\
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
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21b2b_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB2b",
    env_cfg=arm21b2b_env_cfg(),
    play_env_cfg=arm21b2b_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

for name, text, mark in (("phase4_arm21s_env_cfg.py", ENV, "def arm21b2b_env_cfg"), ("__init__.py", REG, "Phase4-ObjB2b")):
    p = os.path.join(d, name)
    s = open(p, encoding="utf-8", newline="").read()
    if mark in s:
        print("already patched:", name)
        continue
    eol = "\r\n" if "\r\n" in s else "\n"
    open(p, "w", encoding="utf-8", newline="").write(s.rstrip("\r\n") + eol + text.replace("\n", eol))
    print("patched:", name)

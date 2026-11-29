"""Objective B2 (27 Nov night, the team lead: push recovery with no sideways drift and high speed; targets roll <= 8 deg,
side shift <= 0.30 m, vx dip <= 0.35 m/s, settle <= 1.0 s). Idempotent; apply after patch_objb1/1b/1c.

arm21b2_env_cfg = arm21b1c_env_cfg (fixed per-episode lag 0/10/20/30 ms, first leg-leg contact ends the episode,
BC hold on 0 ms episodes) plus:
  * pushes more often and over a range: 150-300 N x 0.1 s, cooldown 2.5-5 s, always lateral (the env had 250 N every
    5-10 s; pure exam envs stay unpushed);
  * post-push recovery costs, for B2_WIN s after each push onset (env-side clock from the push event's own state):
      b2_vy    (vy_body / 0.25)^2         lateral speed (the evaluator's settle threshold 0.25 m/s)
      b2_roll  (roll / 3 deg)^2           roll (settle threshold 3 deg)
      b2_dip   (max(0, vx0 - vx) / 0.35)^2  forward speed lost vs the speed at the push onset
      b2_yaw   (wz - wz_cmd)^2 / 0.5^2   yaw-rate error (a yaw swing turns into sideways drift)
    each clipped at 4, weights -XT_B2_W* (defaults 0.5 / 0.5 / 0.5 / 0.3);
  * the BC hold now covers 0 ms episodes OUTSIDE the post-push window only (XT_B_BC_LAGMAX still sets the lag);
  * read-outs: pushes per interval, mean |vy|, |roll|, dip and vx at onset inside the window, share of pushes at
    vx >= 5.
Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB2 (runner = arm21b1c_runner_cfg).
Usage: patch_objb2.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

FIX = '''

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
'''

ENV = '''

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
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21b2_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB2",
    env_cfg=arm21b2_env_cfg(),
    play_env_cfg=arm21b2_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

for name, text, mark in (("phase4_arm21s_env_cfg.py", ENV, "def arm21b2_env_cfg"), ("__init__.py", REG, "Phase4-ObjB2"),
                         ("phase4_arm21s_env_cfg.py", FIX, "_arm21b2_base_cfg")):
    p = os.path.join(d, name)
    s = open(p, encoding="utf-8", newline="").read()
    if mark in s:
        print("already patched:", name)
        continue
    eol = "\r\n" if "\r\n" in s else "\n"
    open(p, "w", encoding="utf-8", newline="").write(s.rstrip("\r\n") + eol + text.replace("\n", eol))
    print("patched:", name)

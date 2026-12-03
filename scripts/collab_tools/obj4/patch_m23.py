"""m23 (drift fix step 2, 4 Dec; Claude + Codex 233-235). On top of the m22 env patch, all off unless set:
  XT_B5_SPRINT=1  drifting delay acts only while the env sprints (command vx > 5.5, |vy| < 0.2, |wz| < 0.3, flat tile,
                  unloaded); outside the sprint a drift env returns to its episode's fixed lag.
  XT_B5_W=w       hinge penalty weight on the closest same-side wheel-centre approach WITHIN the last policy step
                  (linear interpolation from wheel positions and velocities), below XT_B5_D (default 0.22 m), active
                  for XT_B5_WIN s (default 0.2) after a delay rise >= 2 physics steps ending >= 3 steps (>= 10 ms up to
                  >= 15 ms), gate latched at the rise if the command vx > 5 (stays on into braking).
  b4_jit_mask (copy weight x XT_B4_JIT_BCW) = drift env currently sprinting OR inside a rise window.
Usage: python patch_m23.py <env_m22.py> <env_m23.py>"""
import sys

src, dst = sys.argv[1:3]
s = open(src, encoding="utf-8").read()
reps = [
    ('''def _b4_step(env, env_ids):
    """m22: every policy step, drifting-delay envs redraw their lag with probability p (uniform 0..B4_MAX)."""
    if not hasattr(env, "_xt_b4_jit") or not hasattr(env, "_xt_b1_lag"):
        return
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    ids = ids[env._xt_b4_jit[ids]]
    if ids.numel() == 0:
        return
    ids = ids[torch.rand(ids.numel(), device=env.device) < env._xt_b4_p[ids]]
    if ids.numel() == 0:
        return
    lag = torch.randint(0, B4_MAX + 1, (ids.numel(),), device=env.device)
    env._xt_b1_lag[ids] = lag
    for a in env.scene["robot"].actuators:
        a.set_lags(lag, ids)
''',
     '''B5_SPRINT = os.environ.get("XT_B5_SPRINT", "0") == "1"
B5_W = float(os.environ.get("XT_B5_W", "0"))
B5_D = float(os.environ.get("XT_B5_D", "0.22"))
B5_WIN = float(os.environ.get("XT_B5_WIN", "0.2"))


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
'''),
    ('''def _b4_mask_term(env):
    m = getattr(env, "_xt_b4_jit", None)
    env.extras["b4_jit_mask"] = m.clone() if m is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
''',
     '''def _b4_mask_term(env):
    m = getattr(env, "_xt_b4_jit", None)
    m = m.clone() if m is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if B5_SPRINT and hasattr(env, "_xt_b1_lag"):
        m = m & _b5_sprinting(env)
        if hasattr(env, "_xt_b5_t"):
            m = m | ((env._xt_b5_t < B5_WIN) & env._xt_b5_gate)
    env.extras["b4_jit_mask"] = m
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
'''),
    ('''    if B4_FRAC > 0.0:
        _b4_reset(env, env_ids)
''',
     '''    if B4_FRAC > 0.0:
        _b4_reset(env, env_ids)
    if hasattr(env, "_xt_b5_t"):
        env._xt_b5_base[env_ids] = lag
        env._xt_b5_t[env_ids] = 1e9
        env._xt_b5_gate[env_ids] = False
'''),
    ('''    if M2["w_gap"] > 0.0:
        r["m2_gap"] = RewardTermCfg(func=_m2_gap, weight=-M2["w_gap"])
''',
     '''    if M2["w_gap"] > 0.0:
        r["m2_gap"] = RewardTermCfg(func=_m2_gap, weight=-M2["w_gap"])
    if B5_W > 0.0:
        r["b5_hinge"] = RewardTermCfg(func=_b5_hinge, weight=-B5_W)
'''),
]
for a, b in reps:
    assert s.count(a) == 1, ("anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

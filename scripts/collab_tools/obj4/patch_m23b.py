"""m23b (4 Dec, drift fix: phase-targeted jump exposure, Codex 233 #2). On top of the m23 env patch, off unless set:
  XT_B5_JUMP="lo,hi,hold_s,gap_lo_s,gap_hi_s"  drift-capable envs that sprint AND move faster than XT_B5_VMIN (m/s, actual
      forward speed, default 6.0) get scripted delay jumps: lag lo (physics steps) normally, hi for hold_s, then back to
      lo; the next jump after a gap drawn uniformly in [gap_lo, gap_hi] s. Each jump start is a qualifying rise (opens the
      220 mm hinge window, gate latched). Drift-capable envs that are not fast return to their episode lag.
  copy-weight mask = (drift-capable AND fast) OR inside a rise window.
Usage: python patch_m23b.py <env_m23.py> <env_m23b.py>"""
import sys

src, dst = sys.argv[1:3]
s = open(src, encoding="utf-8").read()
reps = [
    ('''B5_WIN = float(os.environ.get("XT_B5_WIN", "0.2"))
''',
     '''B5_WIN = float(os.environ.get("XT_B5_WIN", "0.2"))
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
'''),
    ('''    if B5_SPRINT:
        sp = _b5_sprinting(env)
''',
     '''    if B5_JUMP:
        _b5_jump_step(env, ids)
        return
    if B5_SPRINT:
        sp = _b5_sprinting(env)
'''),
    ('''    if B5_SPRINT and hasattr(env, "_xt_b1_lag"):
        m = m & _b5_sprinting(env)
''',
     '''    if B5_JUMP and hasattr(env, "_xt_b5_fast"):
        m = m & env._xt_b5_fast
        if hasattr(env, "_xt_b5_t"):
            m = m | ((env._xt_b5_t < B5_WIN) & env._xt_b5_gate)
    elif B5_SPRINT and hasattr(env, "_xt_b1_lag"):
        m = m & _b5_sprinting(env)
'''),
    ('''        env._xt_b5_gate[env_ids] = False
''',
     '''        env._xt_b5_gate[env_ids] = False
    if hasattr(env, "_xt_b5_jt"):
        env._xt_b5_jt[env_ids] = 0.0
        env._xt_b5_inj[env_ids] = False
'''),
]
for a, b in reps:
    assert s.count(a) == 1, ("anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

"""m24 (objective 5, 4 Dec): the organiser's wheel change in training + a global copy-weight multiplier.
Env (phase4_arm21s_env_cfg.py), all off unless XT_W5_SCHED is set:
  XT_W5_SCHED  "u:lo:hi,u:lo:hi,..." piecewise-linear schedule over training updates (u counted from the start of this
               run) of the range of the wheel's actual max speed W (rad/s); at every reset each env draws W uniformly
               in [lo, hi] (XT_W5_EDGE = share of resets put on the two endpoints, half each)
  XT_W5_STEPS  policy steps per update (= STAGE_STEPS, default 48)
  The env's four wheel joints get the starter kit's damping d(W) = (14 x (1 - W / 45) - 0.2) / W (40 -> 0.0339, the
  XML value). env._xt_w5 holds each env's W; stats w5_lo / w5_hi / w5_W in the training log.
TrackBC (joint_bc.py): XT_W5_BCW multiplies the copy weight of EVERY row (default 1 = off).
Usage: python patch_m24.py <env_src> <env_dst> <bc_src> <bc_dst>"""
import sys

env_src, env_dst, bc_src, bc_dst = sys.argv[1:5]
s = open(env_src, encoding="utf-8").read()
reps = [
    ('''def _b1_set_lag(env, env_ids):''',
     '''W5_SCHED = os.environ.get("XT_W5_SCHED", "")
W5_STEPS = int(os.environ.get("XT_W5_STEPS", "48"))
W5_EDGE = float(os.environ.get("XT_W5_EDGE", "0"))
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


def _b1_set_lag(env, env_ids):'''),
    ('''    if B4_FRAC > 0.0:
        cfg.events["b4_step"] = _C1EventTermCfg(func=_b4_step, mode="interval", interval_range_s=(0.02, 0.02))
        cfg.terminations["b4_jit_mask"] = TerminationTermCfg(func=_b4_mask_term)
''',
     '''    if B4_FRAC > 0.0:
        cfg.events["b4_step"] = _C1EventTermCfg(func=_b4_step, mode="interval", interval_range_s=(0.02, 0.02))
        cfg.terminations["b4_jit_mask"] = TerminationTermCfg(func=_b4_mask_term)
    if _W5_PTS:
        from mjlab.managers.event_manager import EventTermCfg as _W5Cfg, requires_model_fields as _w5_req
        cfg.events["w5_wheel_max"] = _W5Cfg(func=_w5_req("dof_damping")(_w5_reset), mode="reset")
'''),
]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)

s = open(bc_src, encoding="utf-8").read()
a = '''            sets = dict(sets)
            sets["b4_jit"] = jm
        return w, tgt, sets
'''
b = '''            sets = dict(sets)
            sets["b4_jit"] = jm
        w = w * float(os.environ.get("XT_W5_BCW", "1.0"))   # m24: global copy-weight multiplier (objective 5 PPO arm)
        return w, tgt, sets
'''
assert s.count(a) == 1, ("bc anchor", s.count(a))
s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

"""m28 (4 Dec, objective 5; team lead: "Port it yourself"). Port of the friend's WheelW method (ww1 -> model_5500) into
our stack, plus the W-aware teacher fixes of plans/obj5_m28_plan.md. Applied on the m26 sources (env cfg + joint_bc);
every switch is off by default.

Env
  XT_W8="pnom,nom_lo,nom_hi,lo,hi"   wheel limit W drawn at every reset: with prob pnom uniform [nom_lo, nom_hi],
                                     else uniform [lo_eff, hi] (the friend: 0.5, 34-36, 30-40).
  XT_W8_RAMP="updates,lo0"           lo_eff ramps from lo0 to lo over `updates` actor updates (counted from this run's
                                     start, as _w5_range does; the friend's resume-counter bug is avoided the same way).
  XT_W8_CHG="p,t_lo,t_hi"            mid-episode change: every U(t_lo, t_hi) s each env redraws W with probability p
                                     (the friend: 0.3, 2, 6). Interval event every policy step.
  extras["w8_W"]                     every env's current W, published every step (always-False termination term).
TrackBC
  XT_W8_TEACH="mode,r0,r1,k"         the teacher rows' labels come from a W-aware teacher on XT_W8_BASE (m22 jit), with
                                     each transition's recorded W (wteach.py maths): mode 0 view x 40/W, 1 ramped view,
                                     2 ramped view + wheel effort mapped to the real wheel (rho cap k), 3 ramped view +
                                     drive <= k x limit.
  XT_W8_TURN=1                       turn rows also use the W-aware teacher (instead of XT_D2_TURN_JIT).
Usage: python patch_m28.py <env_src> <env_dst> <bc_src> <bc_dst>"""
import sys

env_src, env_dst, bc_src, bc_dst = sys.argv[1:5]
s = open(env_src, encoding="utf-8").read()

CONSTS = '''W8 = tuple(float(v) for v in os.environ.get("XT_W8", "").split(",") if v)              # m28: pnom, nom_lo, nom_hi, lo, hi
W8_RAMP = tuple(float(v) for v in os.environ.get("XT_W8_RAMP", "").split(",") if v)    # m28: updates, lo0
W8_CHG = tuple(float(v) for v in os.environ.get("XT_W8_CHG", "").split(",") if v)      # m28: p, t_lo, t_hi
'''

W8RESET = '''    if W8:                                       # m28: the friend's W distribution (+ ramp of the low end)
        w = _w8_draw(env, k, dev)
        nx = getattr(env, "_xt_w8_next", None)
        if nx is None:
            nx = env._xt_w8_next = torch.full((n,), 1e9, device=dev)
        if W8_CHG:
            now = float(env.common_step_counter) * env.step_dt
            nx[env_ids] = now + W8_CHG[1] + (W8_CHG[2] - W8_CHG[1]) * torch.rand(k, device=dev)
    env._xt_w5[env_ids] = w
'''

REG = '''        cfg.events["w5_wheel_max"] = _W5Cfg(func=_w5_req("dof_damping")(_w5_reset), mode="reset")
        if W8 and W8_CHG:
            cfg.events["w8_change"] = _W5Cfg(func=_w5_req("dof_damping")(_w8_step), mode="interval",
                                             interval_range_s=(0.02, 0.02))
        if W8:
            cfg.terminations["w8_publish"] = TerminationTermCfg(func=_w8_publish)
'''

FUNCS = '''def _w8_draw(env, k, dev):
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


def arm21d2_runner_cfg():'''

reps = [
    ('W5_OUT = tuple(float(v) for v in os.environ.get("XT_W5_OUT", "").split(",") if v)   # m26: frac, w_lo, w_hi\n',
     'W5_OUT = tuple(float(v) for v in os.environ.get("XT_W5_OUT", "").split(",") if v)   # m26: frac, w_lo, w_hi\n' + CONSTS),
    ('    env._xt_w5[env_ids] = w\n', W8RESET),
    ('        cfg.events["w5_wheel_max"] = _W5Cfg(func=_w5_req("dof_damping")(_w5_reset), mode="reset")\n', REG),
    ('def arm21d2_runner_cfg():', FUNCS),
]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)

# ------------------------------------------------------------------ TrackBC
s = open(bc_src, encoding="utf-8").read()
TEACH_FN = '''

def _w8_teach(base, x, W, mode: int, r0: float, r1: float, k: float):
    """m28: W-aware teacher on the m22 jit `base` for a batch x [n, 360] with per-row wheel limit W [n] (wteach.py)."""
    h = x.shape[-1] // ONE_STEP_WIDTH
    n = x.shape[0]
    wh = [3, 7, 11, 15]
    jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
    w = jv[:, :, wh] * 20.0
    g = (40.0 / W.clamp(min=10.0)).view(n, 1, 1)
    Wv = W.clamp(min=10.0).view(n, 1, 1)
    if mode == 0:
        f = g.expand_as(w)
    else:
        f = 1.0 + (g - 1.0) * ((w.abs() / Wv - r0) / (r1 - r0)).clamp(0.0, 1.0)
    ws = w * f
    jv[:, :, wh] = ws / 20.0
    x2 = x.clone()
    x2[:, 25 * h:41 * h] = jv.reshape(n, -1)
    out = base(x2)
    if mode < 2:
        return out
    lim = lambda v: 14.0 * (1.0 - v / 45.0).clamp(0.05, 1.0)   # noqa: E731
    t = 5.0 * out[:, wh]
    wn = w[:, h - 1]
    if mode == 2:
        wsn = ws[:, h - 1]
        rho = 0.5 * (t - wsn) / lim(wsn)
        if k > 0.0:
            rho = rho.clamp(max=k)
        t2 = torch.where(rho > 0.0, wn + 2.0 * rho * lim(wn), t)
    else:
        t2 = torch.where(wn > 5.0, torch.minimum(t, wn + k * lim(wn) / 0.5), t)
    out2 = out.clone()
    out2[:, wh] = t2.clamp(-45.0, 45.0) / 5.0
    return out2


# ===== Objective D2 TrackBC (27 Nov, design review 144 / 145) =====
class TrackBCPPO('''

breps = [
    ('\n# ===== Objective D2 TrackBC (27 Nov, design review 144 / 145) =====\nclass TrackBCPPO(', TEACH_FN),
    # teacher rows: W-aware labels
    ('''            if bool(pm.any()):
                sp = min(max((self._updates_done - self._actor_freeze + 1) / self._p_ramp, 0.0), 1.0)
                tt = self._p_jit(a[pm]).to(tgt.dtype)
''',
     '''            if bool(pm.any()):
                sp = min(max((self._updates_done - self._actor_freeze + 1) / self._p_ramp, 0.0), 1.0)
                w8t = os.environ.get("XT_W8_TEACH", "")
                if w8t and "xt_w8" in obs.keys():           # m28: W-aware teacher with each row's recorded wheel limit
                    if getattr(self, "_w8_base", None) is None:
                        self._w8_base = torch.jit.load(os.environ["XT_W8_BASE"], map_location=a.device)
                        self._w8_base.eval()
                    md, r0, r1, kk = (float(v) for v in w8t.split(","))
                    tt = _w8_teach(self._w8_base, a[pm], obs["xt_w8"].reshape(-1)[pm].to(a.dtype), int(md), r0, r1, kk).to(tgt.dtype)
                else:
                    tt = self._p_jit(a[pm]).to(tgt.dtype)
'''),
    # turn rows
    ('''        t = sets["turn"] & (not self._d2_turn_parent)
        if bool(t.any()):
            if self._d2_jit is None:
                self._d2_jit = torch.jit.load(self._d2_path, map_location=a.device)
                self._d2_jit.eval()
            tgt[t] = self._d2_jit(a[t]).to(tgt.dtype)
''',
     '''        t = sets["turn"] & (not self._d2_turn_parent)
        if bool(t.any()):
            w8t = os.environ.get("XT_W8_TEACH", "")
            if os.environ.get("XT_W8_TURN", "0") == "1" and w8t and "xt_w8" in obs.keys():   # m28: W-aware turn labels
                if getattr(self, "_w8_base", None) is None:
                    self._w8_base = torch.jit.load(os.environ["XT_W8_BASE"], map_location=a.device)
                    self._w8_base.eval()
                md, r0, r1, kk = (float(v) for v in w8t.split(","))
                tgt[t] = _w8_teach(self._w8_base, a[t], obs["xt_w8"].reshape(-1)[t].to(a.dtype), int(md), r0, r1, kk).to(tgt.dtype)
            else:
                if self._d2_jit is None:
                    self._d2_jit = torch.jit.load(self._d2_path, map_location=a.device)
                    self._d2_jit.eval()
                tgt[t] = self._d2_jit(a[t]).to(tgt.dtype)
'''),
    # recorder
    ('''        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
''',
     '''        if os.environ.get("XT_W8", ""):                                # m28: record each transition's wheel limit W
            st8 = self.storage
            if getattr(self, "_w8_buf", None) is None:
                self._w8_buf = torch.full((st8.num_transitions_per_env, st8.num_envs), 40.0, device=self.device)
                self._w8_pending = None
            row8 = self._w8_buf[st8.step]
            if self._w8_pending is None:
                row8.fill_(40.0)
            else:
                row8.copy_(self._w8_pending)
            m8 = extras.get("w8_W") if extras else None
            self._w8_pending = None if m8 is None else m8.to(row8.device).float().view(-1).clone()
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
'''),
    ('''        if jit_on:
            self.storage.observations["xt_jit"] = self._b4_buf.clone().float().unsqueeze(-1)
''',
     '''        if jit_on:
            self.storage.observations["xt_jit"] = self._b4_buf.clone().float().unsqueeze(-1)
        w8_on = getattr(self, "_w8_buf", None) is not None
        if w8_on:
            self.storage.observations["xt_w8"] = self._w8_buf.clone().unsqueeze(-1)
'''),
    ('''        if jit_on:
            out["b4_jit_frac"] = float(self._b4_buf.float().mean())
''',
     '''        if w8_on:
            out["w8_buf_mean"] = float(self._w8_buf.mean())
            out["w8_buf_min"] = float(self._w8_buf.min())
            if "xt_w8" in self.storage.observations.keys():
                del self.storage.observations["xt_w8"]
        if jit_on:
            out["b4_jit_frac"] = float(self._b4_buf.float().mean())
'''),
]
for a, b in breps:
    assert s.count(a) == 1, ("bc anchor", a[:70], s.count(a))
    s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

"""m22 (objective 4, autopilot 3 Dec): drifting actuator delay in training + weaker copy pull on those rows.
Env (phase4_arm21s_env_cfg.py), all off unless XT_B4_JIT_FRAC > 0:
  XT_B4_JIT_FRAC   share of envs (drawn at every reset) whose delay drifts inside the episode
  XT_B4_JIT_MAX    max lag in physics steps (4 = 20 ms)
  XT_B4_TAU        "lo,hi" ms: per-env hold time tau, log-uniform; each policy step the lag is redrawn uniformly in
                   [0, max] with probability 1 - exp(-20 ms / tau) (tau 20 ms ~ redraw every step, 500 ms ~ slow drift)
  extras["b4_jit_mask"] flags those envs.
TrackBC (joint_bc.py): records b4_jit_mask per transition (same carry-over as the anchor mask) and multiplies the copy
weight on those rows by XT_B4_JIT_BCW (default 0.1), so PPO decides there.
Usage: python patch_m22.py <env_src> <env_dst> <bc_src> <bc_dst>"""
import sys

env_src, env_dst, bc_src, bc_dst = sys.argv[1:5]
s = open(env_src, encoding="utf-8").read()
reps = [
    ('''def _b1_set_lag(env, env_ids):''',
     '''B4_FRAC = float(os.environ.get("XT_B4_JIT_FRAC", "0"))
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


def _b4_step(env, env_ids):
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


def _b4_mask_term(env):
    m = getattr(env, "_xt_b4_jit", None)
    env.extras["b4_jit_mask"] = m.clone() if m is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _b1_set_lag(env, env_ids):'''),
    ('''    for a in env.scene["robot"].actuators:
        a.set_lags(lag, env_ids)


def _b1_stats(env, env_ids):''',
     '''    for a in env.scene["robot"].actuators:
        a.set_lags(lag, env_ids)
    if B4_FRAC > 0.0:
        _b4_reset(env, env_ids)


def _b1_stats(env, env_ids):'''),
    ('''    if E_FLAT:
        cfg.terminations["e_flat_mask"] = TerminationTermCfg(func=_e_flat_mask_term)
''',
     '''    if E_FLAT:
        cfg.terminations["e_flat_mask"] = TerminationTermCfg(func=_e_flat_mask_term)
    if B4_FRAC > 0.0:
        cfg.events["b4_step"] = _C1EventTermCfg(func=_b4_step, mode="interval", interval_range_s=(0.02, 0.02))
        cfg.terminations["b4_jit_mask"] = TerminationTermCfg(func=_b4_mask_term)
'''),
]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)

s = open(bc_src, encoding="utf-8").read()
reps = [
    ('''            sets = dict(sets)
            sets["slope_climb"] = climb
        return w, tgt, sets
''',
     '''            sets = dict(sets)
            sets["slope_climb"] = climb
        if "xt_jit" in obs.keys():                 # m22: drifting-delay rows, weaker copy pull (PPO decides there)
            jm = obs["xt_jit"].reshape(-1) > 0.5
            w = torch.where(jm, w * float(os.environ.get("XT_B4_JIT_BCW", "0.1")), w)
            sets = dict(sets)
            sets["b4_jit"] = jm
        return w, tgt, sets
'''),
    ('''    def update(self) -> dict[str, float]:
        flat_on = self._e_flat and getattr(self, "_anchor_mask_buf", None) is not None
        if flat_on:                              # e5: per-transition "flat tile, unloaded" flag for _d2_target
            self.storage.observations["xt_flat"] = self._anchor_mask_buf.clone().float().unsqueeze(-1)
''',
     '''    def process_env_step(self, obs, rewards, dones, extras) -> None:
        if float(os.environ.get("XT_B4_JIT_FRAC", "0")) > 0.0:        # m22: record the drifting-delay flag
            st = self.storage
            if getattr(self, "_b4_buf", None) is None:
                self._b4_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
                self._b4_pending = None
            row = self._b4_buf[st.step]
            if self._b4_pending is None:
                row.zero_()
            else:
                row.copy_(self._b4_pending)
            m = extras.get("b4_jit_mask") if extras else None
            self._b4_pending = (None if m is None else
                                m.to(row.device).bool().view(-1) & ~dones.to(row.device).bool().view(-1))
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
        flat_on = self._e_flat and getattr(self, "_anchor_mask_buf", None) is not None
        if flat_on:                              # e5: per-transition "flat tile, unloaded" flag for _d2_target
            self.storage.observations["xt_flat"] = self._anchor_mask_buf.clone().float().unsqueeze(-1)
        jit_on = getattr(self, "_b4_buf", None) is not None
        if jit_on:
            self.storage.observations["xt_jit"] = self._b4_buf.clone().float().unsqueeze(-1)
'''),
    ('''        if flat_on and "xt_flat" in self.storage.observations.keys():     # kept until after the diagnostics above
            del self.storage.observations["xt_flat"]
        return out
''',
     '''        if flat_on and "xt_flat" in self.storage.observations.keys():     # kept until after the diagnostics above
            del self.storage.observations["xt_flat"]
        if jit_on:
            out["b4_jit_frac"] = float(self._b4_buf.float().mean())
            if "xt_jit" in self.storage.observations.keys():
                del self.storage.observations["xt_jit"]
        return out
'''),
]
for a, b in reps:
    assert s.count(a) == 1, ("bc anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

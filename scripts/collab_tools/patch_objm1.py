"""Plan M short trial (27 Nov, the team lead "Run the trial"; Codex 137 / 138): one network = b1d_1076 when unloaded,
teammate B-at-3-m/s when it carries a payload. BC + DAgger, no PPO. Idempotent patch; apply after patch_objc1 / objc2.

rl/relabel_bc.py  + MergeBCPPO(RelabelBCPPO)
    student = the resumed policy (1076). Frozen teachers: T0 = XT_W2A_TEACHER (1076 checkpoint), T1 = XT_M_JIT (teammate B's
    TorchScript, 720 inputs) fed a 12-frame history rebuilt per env from the newest frames exactly as R3SprintBCPPO
    (verified against the evaluator: error 0), with the forward command of EVERY frame clamped to [-0.5, XT_M_CAP].
    Label = T0 + w (T1 - T0), w = gate x ramp: gate = the env says "payload >= XT_M_KG kg" (extras["m_loaded"]) AND the
    newest command is straight (|vy| < 0.1, |wz| < 0.2); ramp = 0 for the first XT_M_WARM ticks of an episode (common
    1076 launch), rising to 1 at tick XT_M_RAMP. Labels are computed at act time and stored with the transition.
    DAgger: teacher-driven episodes (prob. beta) execute the label plus the student's own sampling noise.
    Loss = XT_M_WU x MSE(unloaded part) + XT_M_WL x MSE(loaded part), each averaged over its own weight.
tasks/.../phase4_arm21s_env_cfg.py  + arm21m1_env_cfg = arm21c1_env_cfg + a term publishing extras["m_loaded"];
    arm21m1_runner_cfg = arm21b1c_runner_cfg with the algorithm class swapped.
Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjM1 (runner ObjC1Runner).
Usage: patch_objm1.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

ALG = '''

# ===== Plan M MergeBC (27 Nov, Codex 137 / 138) =====
class MergeBCPPO(RelabelBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ.setdefault("XT_W2A_BETA", "1.0:5,0.5:10")
        super().__init__(actor, critic, storage, **kwargs)
        self._m_path = os.environ["XT_M_JIT"]
        self._m_cap = float(os.environ.get("XT_M_CAP", "3.0"))
        self._m_warm = int(os.environ.get("XT_M_WARM", "10"))
        self._m_ramp = int(os.environ.get("XT_M_RAMP", "25"))
        assert self._m_ramp > self._m_warm >= 0
        self._m_wu = float(os.environ.get("XT_M_WU", "2.0"))
        self._m_wl = float(os.environ.get("XT_M_WL", "1.0"))
        self._m_key = os.environ.get("XT_M_KEY", "m_loaded")
        st = self.storage
        t, n = st.num_transitions_per_env, st.num_envs
        self._m_lab = torch.zeros(t, n, 16, device=self.device)
        self._m_w = torch.zeros(t, n, device=self.device)
        self._m_gap = torch.zeros(t, n, device=self.device)        # |T1 - T0| at the visited state (logging)
        self._m_gate = torch.zeros(n, dtype=torch.bool, device=self.device)   # gate of the NEXT observation
        self._m_age = torch.zeros(n, dtype=torch.long, device=self.device)    # policy ticks since the env's reset
        self._m_jit = None
        self._m_hist = None           # [N, 12, 60]
        self._m_fill = None
        print(f"[INFO] MergeBCPPO: jit {self._m_path} cap {self._m_cap} warm {self._m_warm} ramp {self._m_ramp} "
              f"weights unloaded {self._m_wu} loaded {self._m_wl} beta {self._w2a_beta}")

    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        actions = EstimatorPPO.act(self, obs)
        mu = self.actor.output_distribution_params[0].detach()
        a = obs["actor"]
        n = a.shape[0]
        h = a.shape[-1] // ONE_STEP_WIDTH
        if self._m_jit is None:
            self._m_jit = torch.jit.load(self._m_path, map_location=a.device)
            self._m_jit.eval()
        f = R3SprintBCPPO._frames(a, h)                                  # [N, h, 60]
        full = torch.cat([f[:, :1].expand(n, 12 - h, f.shape[-1]), f], dim=1)
        if self._m_hist is None:
            self._m_hist = full.clone()
            self._m_fill = torch.zeros(n, dtype=torch.bool, device=a.device)
        else:
            hist = torch.cat([self._m_hist[:, 1:], f[:, -1:]], dim=1)
            self._m_hist = torch.where(self._m_fill[:, None, None], full, hist)
            self._m_fill = torch.zeros_like(self._m_fill)
        with torch.no_grad():
            x12 = R3SprintBCPPO._flat(self._m_hist).clone()
            x12[:, 0:36:3] = x12[:, 0:36:3].clamp(min=-0.5, max=self._m_cap)   # forward command of each of the 12 frames
            arp = self._m_jit(x12)
            self._w2a_teacher(obs, stochastic_output=True)
            base = self._w2a_teacher.output_distribution_params[0].detach()
        cy, cw = a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        straight = (cy.abs() < 0.1) & (cw.abs() < 0.2)
        ramp = ((self._m_age.float() - self._m_warm) / float(self._m_ramp - self._m_warm)).clamp(0.0, 1.0)
        w = (self._m_gate & straight).float() * ramp
        label = base + w.unsqueeze(-1) * (arp - base)
        k = self.storage.step
        self._m_lab[k] = label
        self._m_w[k] = w
        self._m_gap[k] = (arp - base).abs().mean(-1)
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(n, actions.device)
        if self._beta() == 0.0:
            self._w2a_mask.zero_()
        if self._w2a_mask.any():
            t_act = label + (actions - mu)
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        self._m_age += 1
        return actions

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        dn = dones.to(self.device).bool().view(-1)
        m = extras.get(self._m_key) if extras else None
        self._m_gate = torch.zeros_like(dn) if m is None else (m.to(self.device).bool().view(-1) & ~dn)
        self._m_age[dn] = 0
        if self._m_fill is not None:
            self._m_fill = self._m_fill | dn

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._m_lab.flatten(0, 1)
        w_all = self._m_w.flatten()
        m = obs_all.batch_size[0]
        assert lab_all.shape[0] == m
        out = {"w2a_beta": self._beta(), "w2a_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "m_loaded_frac": float((w_all > 0.5).float().mean()), "m_ramp_frac": float(((w_all > 0) & (w_all <= 0.5)).float().mean()),
               "m_teacher_gap_loaded": float(self._m_gap.flatten()[w_all > 0.5].mean()) if bool((w_all > 0.5).any()) else 0.0}
        tot = tu = tl = gn = 0.0
        n = 0
        params = list(self._raw_actor.mlp.parameters())
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                per = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                w = w_all[chunk]
                lu = (per * (1.0 - w)).sum() / (1.0 - w).sum().clamp_min(1.0)
                ll = (per * w).sum() / w.sum().clamp_min(1.0)
                loss = self._m_wu * lu + self._m_wl * ll
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                gn += float(nn.utils.clip_grad_norm_(params, self.max_grad_norm))
                self._w2a_opt.step()
                tot += float(loss.detach())
                tu += float(lu.detach())
                tl += float(ll.detach())
                n += 1
        with torch.no_grad():                                  # fit after the update, by label set, legs / wheels apart
            ids = torch.randperm(m, device=self.device)[:32768]
            self.actor(obs_all[ids], stochastic_output=True)
            dd = (self.actor.output_distribution_params[0] - lab_all[ids]).abs()
            legs = [i for i in range(16) if i not in WHEEL_COLS]
            for name, sel in (("unl", w_all[ids] == 0), ("load", w_all[ids] > 0.5)):
                if bool(sel.any()):
                    out[f"m_abs_{name}_legs"] = float(dd[sel][:, legs].mean())
                    out[f"m_abs_{name}_wheels"] = float(dd[sel][:, list(WHEEL_COLS)].mean())
        b0 = self._beta()
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        if self._beta() != b0:        # schedule step: redraw EVERY env (the parent redraws only at resets, so in a
            self._w2a_mask = self._draw(self._w2a_mask.numel(), self._w2a_mask.device)   # short run beta would not bite)
        out.update({"w2a_bc": tot / max(n, 1), "m_bc_unl": tu / max(n, 1), "m_bc_load": tl / max(n, 1),
                    "m_grad_norm": gn / max(n, 1), "w2a_minibatches": float(n)})
        return out
# ===== end Plan M MergeBC =====
'''

ENV = '''

# ===================== Plan M (27 Nov): load-gated merge of 1076 and teammate B-at-3, no PPO =====================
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
'''

REG = '''

from .phase4_arm21s_env_cfg import ObjC1Runner as _ObjM1Runner, arm21m1_env_cfg, arm21m1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjM1",
    env_cfg=arm21m1_env_cfg(),
    play_env_cfg=arm21m1_env_cfg(play=True),
    rl_cfg=arm21m1_runner_cfg(),
    runner_cls=_ObjM1Runner,
)
'''

ALG_HEAD, ALG_END = "# ===== Plan M MergeBC (27 Nov, Codex 137 / 138) =====", "# ===== end Plan M MergeBC ====="
ENV_HEAD = "# ===================== Plan M (27 Nov): load-gated merge of 1076 and teammate B-at-3, no PPO ====================="
ENV_END = "# ===================== end Plan M ====================="
assert ALG_HEAD in ALG and ALG_END in ALG and ENV_HEAD in ENV and ENV_END in ENV
targets = (
    (os.path.join(root, "xterra_loco", "mjlab", "rl", "relabel_bc.py"), ALG, "class MergeBCPPO(", ALG_HEAD, ALG_END,
     ("class RelabelBCPPO(EstimatorPPO):", "class R3SprintBCPPO(")),
    (os.path.join(d, "phase4_arm21s_env_cfg.py"), ENV, "def arm21m1_env_cfg(", ENV_HEAD, ENV_END,
     ("def arm21c1_env_cfg(", "class ObjC1Runner(")),
    (os.path.join(d, "__init__.py"), REG, 'Phase4-ObjM1"', None, None, ('Phase4-ObjC1"',)),
)
for path, block, marker, head, end, anchors in targets:
    s = open(path, encoding="utf-8", newline="").read()
    name = os.path.basename(path)
    for a in anchors:
        assert a in s, f"M1_PATCH_ANCHOR: {path}: {a!r} not found"
    compile(block, name + " M1 block", "exec")
    eol = "\r\n" if "\r\n" in s else "\n"
    body = block.replace("\n", eol).strip("\r\n")
    suffix = ""
    if marker in s:
        if head is None or body in s:
            print("already patched:", name)
            continue
        assert s.count(head) == 1 and s.count(end) == 1, f"M1_PATCH_MARKERS: {path}"
        i = s.index(head)
        suffix = s[s.index(end, i) + len(end):].strip("\r\n")
        s = s[:i]
        print("replacing the installed M1 block:", name)
    new = s.rstrip("\r\n") + eol + eol + eol + body + eol + ((eol + eol + suffix + eol) if suffix else "")
    compile(new, path, "exec")
    open(path, "w", encoding="utf-8", newline="").write(new)
    print("patched:", name)

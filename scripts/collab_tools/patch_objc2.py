"""Objective C replan step 2 (27 Nov, the team lead "Build step 2"; Codex 135): distil the front-shift wrapper into the
network by BC + DAgger. No PPO. Idempotent patch; apply after patch_objb1 / b1b / b1c / b3 / objc1.

rl/relabel_bc.py  + FrontShiftBCPPO(RelabelBCPPO)
    teacher = frozen copy of the start policy (XT_W2A_TEACHER). For a sample with gate g (1 = this env carries a
    front load, from extras[XT_C2_KEY] published by the env; 0 otherwise) the label is the wrapper's action
        mu_teacher(obs with joint_pos frames - g D and last_action frames - g D / scale) + g D / scale,
    D = XT_C2_DQ (16 rad, deploy joint order), i.e. tools/offset_wrap.py fully ramped. DAgger as W2A: episodes are
    driven by the teacher (its label + its noise) with probability beta, else by the student; every sample is labelled
    at the state visited. Loss = MSE on the 16 action means, gated samples weighted XT_C2_WGATE. Adam on the actor MLP.
    The actor's inputs are unchanged, so the student has to infer the load from its own observation history.
tasks/.../phase4_arm21s_env_cfg.py  + arm21c2_env_cfg = arm21c1_env_cfg + a term publishing extras["c2_front"]
    (loaded, >= XT_C2_KG kg, whole-COM shift x >= XT_C2_XMIN, |y| <= XT_C2_YMAX; any terrain) + exposure logging;
    arm21c2_runner_cfg = arm21b1c_runner_cfg with the algorithm class swapped.
Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjC2 (runner ObjC1Runner).
Usage: patch_objc2.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

ALG = '''

# ===== Objective C2 FrontShift (27 Nov, Codex 135) =====
# Distil the front-shift wrapper (collab/tools/offset_wrap.py) into the network. See collab/tools/patch_objc2.py.
C2_SCALE = (0.125, 0.25, 0.25, 1.0) * 4          # deploy.yaml action scales per joint (wheel entries unused)


class FrontShiftBCPPO(RelabelBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ.setdefault("XT_W2A_BETA", "1.0:10,0.5:15,0.25:15,0:40")
        super().__init__(actor, critic, storage, **kwargs)
        dq = [float(v) for v in os.environ["XT_C2_DQ"].split(",")]
        assert len(dq) == 16 and all(dq[k] == 0.0 for k in WHEEL_COLS), "XT_C2_DQ: 16 values, wheels 0"
        self._c2_dq = torch.tensor(dq, device=self.device)
        self._c2_da = self._c2_dq / torch.tensor(C2_SCALE, device=self.device)
        self._c2_key = os.environ.get("XT_C2_KEY", "c2_front")
        self._c2_wg = float(os.environ.get("XT_C2_WGATE", "1.0"))
        st = self.storage
        self._c2_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
        self._c2_gate = torch.zeros(st.num_envs, dtype=torch.bool, device=self.device)   # gate of the NEXT observation
        self._c2_prev = None
        self._c2_la = [0.0, 0.0]
        print(f"[INFO] FrontShiftBCPPO: dq {dq}  key {self._c2_key}  gate weight {self._c2_wg}  beta {self._w2a_beta}")

    def _c2_shift(self, obs, g):
        """Copy of obs with the actor's joint_pos frames - g dq and last_action frames - g da (g: [B] float)."""
        a = obs["actor"]
        hist = a.shape[-1] // ONE_STEP_WIDTH
        assert a.shape[-1] == hist * ONE_STEP_WIDTH and hist >= 1
        jp0, la0 = 9 * hist, 41 * hist                    # term-major: command, ang_vel, gravity (3 each), then joint_pos
        b = a.clone()
        gg = g.unsqueeze(-1)
        for j in range(hist):
            b[..., jp0 + 16 * j:jp0 + 16 * (j + 1)] -= gg * self._c2_dq
            b[..., la0 + 16 * j:la0 + 16 * (j + 1)] -= gg * self._c2_da
        out = obs.clone()
        out["actor"] = b
        return out

    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        actions = EstimatorPPO.act(self, obs)             # the student's action (not RelabelBCPPO.act: no command remap)
        n = actions.shape[0]
        # layout self-check: the newest last_action frame of the observation is the action executed one step ago
        a = obs["actor"]
        hist = a.shape[-1] // ONE_STEP_WIDTH
        if self._c2_prev is not None:
            la = a[:, 41 * hist + 16 * (hist - 1):41 * hist + 16 * hist]
            self._c2_la[0] += float((la - self._c2_prev).abs().mean(-1).median())
            self._c2_la[1] += 1.0
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(n, actions.device)
        if self._beta() == 0.0:                           # Codex 136: no teacher episode carries into the student-only phase
            self._w2a_mask.zero_()
        if self._w2a_mask.any():
            g = self._c2_gate.to(actions.device).float()
            with torch.no_grad():
                t_act = self._w2a_teacher(self._c2_shift(obs, g), stochastic_output=True) + g.unsqueeze(-1) * self._c2_da
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        self._c2_prev = actions.detach().clone()
        return actions

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self._c2_buf[self.storage.step].copy_(self._c2_gate)          # gate of the observation stored in this transition
        super().process_env_step(obs, rewards, dones, extras)
        d = dones.to(self.device).bool().view(-1)
        m = extras.get(self._c2_key) if extras else None
        # the env's mask describes the episode that produced the NEXT observation; a reset env's new load is not known yet
        self._c2_gate = torch.zeros_like(d) if m is None else (m.to(self.device).bool().view(-1) & ~d)

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        g_all = self._c2_buf.flatten().float()
        m = obs_all.batch_size[0]
        assert g_all.shape[0] == m
        out = {"w2a_beta": self._beta(), "w2a_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "c2_gate_frac": float(g_all.mean()),
               "c2_la_check": self._c2_la[0] / max(self._c2_la[1], 1.0)}
        self._c2_la = [0.0, 0.0]
        tot = eg = eu = 0.0
        ng = nu = n = 0
        for _ in range(self._w2a_epochs):
            perm = torch.randperm(m, device=self.device)
            for chunk in perm.split(self._w2a_mb):
                o, g = obs_all[chunk], g_all[chunk]
                with torch.no_grad():
                    self._w2a_teacher(self._c2_shift(o, g), stochastic_output=True)
                    tgt = self._w2a_teacher.output_distribution_params[0].detach() + g.unsqueeze(-1) * self._c2_da
                self.actor(o, stochastic_output=True)
                mu = self.actor.output_distribution_params[0]
                per = (mu - tgt).square().mean(-1)
                w = 1.0 + (self._c2_wg - 1.0) * g
                loss = (w * per).sum() / w.sum()
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                pd = per.detach()
                if bool((g > 0).any()):
                    eg += float(pd[g > 0].mean())
                    ng += 1
                if bool((g == 0).any()):
                    eu += float(pd[g == 0].mean())
                    nu += 1
                n += 1
        # after the update: how much of the shift the student has on gated samples (1 = the full offset, 0 = none),
        # measured against the UNSHIFTED teacher along the offset direction; and the same on ungated samples (want 0)
        with torch.no_grad():
            ids = torch.randperm(m, device=self.device)[:16384]
            o, g = obs_all[ids], g_all[ids]
            self._w2a_teacher(o, stochastic_output=True)
            base = self._w2a_teacher.output_distribution_params[0]
            self.actor(o, stochastic_output=True)
            proj = ((self.actor.output_distribution_params[0] - base) * self._c2_da).sum(-1) / self._c2_da.square().sum()
            if bool((g > 0).any()):
                out["c2_shift_learned_gated"] = float(proj[g > 0].mean())
            if bool((g == 0).any()):
                out["c2_shift_learned_ungated"] = float(proj[g == 0].mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"w2a_bc": tot / max(n, 1), "c2_bc_gated": eg / max(ng, 1), "c2_bc_ungated": eu / max(nu, 1),
                    "w2a_minibatches": float(n)})
        return out
# ===== end Objective C2 FrontShift =====
'''

ENV = '''

# ===================== Objective C2 (27 Nov): distil the front-shift wrapper, no PPO =====================
C2_KG = float(os.environ.get("XT_C2_KG", 8.0))
C2_XMIN = float(os.environ.get("XT_C2_XMIN", 0.05))
C2_YMAX = float(os.environ.get("XT_C2_YMAX", 0.03))


def _c2_front_term(env):
    """extras["c2_front"]: this env carries a front load (>= C2_KG kg, whole-robot COM shift x >= C2_XMIN m and
    |y| <= C2_YMAX m, any terrain). Terminates nothing. Also accumulates exposure counts for _c2_stats."""
    n, dev = env.num_envs, env.device
    kg, sh = getattr(env, "_xt_payload_kg", None), getattr(env, "_xt_payload_shift", None)
    loaded = getattr(env, "_xt_loaded", None)
    if kg is None or sh is None or loaded is None:
        m = torch.zeros(n, dtype=torch.bool, device=dev)
        loaded = m
    else:
        m = loaded & (kg >= C2_KG) & (sh[:, 0] >= C2_XMIN) & (sh[:, 1].abs() <= C2_YMAX)
    env.extras["c2_front"] = m
    st = getattr(env, "_xt_c1_exposure", None)
    acc = env.__dict__.setdefault("_xt_c2_acc", torch.zeros(5, device=dev))
    if st is not None:
        bars = env.scene.terrain.terrain_types == st.bars_col
        flat = env.scene.terrain.terrain_types == st.names.index("flat")
        acc += torch.stack((torch.tensor(float(n), device=dev), m.float().sum(), (m & bars).float().sum(),
                            (m & flat).float().sum(), loaded.float().sum()))
    return torch.zeros(n, dtype=torch.bool, device=dev)


def _c2_stats(env, env_ids):
    acc = getattr(env, "_xt_c2_acc", None)
    if acc is None or float(acc[0]) <= 0:
        return {}
    a = acc.tolist()
    out = {"c2_front_frac": a[1] / a[0], "c2_front_bars_frac": a[2] / a[0], "c2_front_flat_frac": a[3] / a[0],
           "c2_loaded_frac": a[4] / a[0]}
    acc.zero_()
    return out


def arm21c2_env_cfg(play=False):
    cfg = arm21c1_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["c2_front"] = TerminationTermCfg(func=_c2_front_term)
    cfg.curriculum["c2_stats"] = CurriculumTermCfg(func=_c2_stats)
    return cfg


def arm21c2_runner_cfg():
    cfg = arm21b1c_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:FrontShiftBCPPO"
    cfg.save_interval = int(os.environ.get("XT_C2_SAVE", 10))
    cfg.max_iterations = int(os.environ.get("XT_C2_UPDATES", 80))
    return cfg


class ObjC2Runner(ObjC1Runner):
    """Codex 136: a full-size resume restores the parent's terrain assignment (the probe sat ~99.6 % on bars), which
    would override this run's shares. Keep the fresh assignment drawn from the launch shares."""

    def _restore_terrain(self, state) -> None:
        print("[INFO] ObjC2: parent terrain assignment NOT restored; using the launch shares")

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        result = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        env = self.env.unwrapped
        names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
        counts = torch.bincount(env.scene.terrain.terrain_types, minlength=len(names)).tolist()
        print("[INFO] ObjC2 terrain envs: " + ", ".join(f"{n} {c}" for n, c in zip(names, counts)))
        return result
# ===================== end Objective C2 =====================
'''

REG = '''

from .phase4_arm21s_env_cfg import ObjC2Runner as _ObjC2Runner, arm21c2_env_cfg, arm21c2_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjC2",
    env_cfg=arm21c2_env_cfg(),
    play_env_cfg=arm21c2_env_cfg(play=True),
    rl_cfg=arm21c2_runner_cfg(),
    runner_cls=_ObjC2Runner,
)
'''

ALG_HEAD, ALG_END = "# ===== Objective C2 FrontShift (27 Nov, Codex 135) =====", "# ===== end Objective C2 FrontShift ====="
ENV_HEAD = "# ===================== Objective C2 (27 Nov): distil the front-shift wrapper, no PPO ====================="
ENV_END = "# ===================== end Objective C2 ====================="
assert ALG_HEAD in ALG and ALG_END in ALG and ENV_HEAD in ENV and ENV_END in ENV
targets = (
    (os.path.join(root, "xterra_loco", "mjlab", "rl", "relabel_bc.py"), ALG, "class FrontShiftBCPPO(", ALG_HEAD, ALG_END,
     ("class RelabelBCPPO(EstimatorPPO):", "from .estimator import")),
    (os.path.join(d, "phase4_arm21s_env_cfg.py"), ENV, "def arm21c2_env_cfg(", ENV_HEAD, ENV_END,
     ("def arm21c1_env_cfg(", "class ObjC1Runner(")),
    (os.path.join(d, "__init__.py"), REG, 'Phase4-ObjC2"', None, None, ('Phase4-ObjC1"',)),
)
for path, block, marker, head, end, anchors in targets:
    s = open(path, encoding="utf-8", newline="").read()
    name = os.path.basename(path)
    for a in anchors:
        assert a in s, f"C2_PATCH_ANCHOR: {path}: {a!r} not found"
    compile(block, name + " C2 block", "exec")
    eol = "\r\n" if "\r\n" in s else "\n"
    body = block.replace("\n", eol).strip("\r\n")
    suffix = ""
    if marker in s:
        if head is None:                                   # __init__.py: migrate the first version's runner import
            old = "import ObjC1Runner as _ObjC2Runner"
            if old in s:
                open(path, "w", encoding="utf-8", newline="").write(s.replace(old, "import ObjC2Runner as _ObjC2Runner"))
                print("migrated the ObjC2 runner import:", name)
            else:
                print("already patched:", name)
            continue
        if body in s:
            print("already patched:", name)
            continue
        assert s.count(head) == 1, f"C2_PATCH_HEAD: {path}"
        i = s.index(head)
        if end in s[i:]:                                   # Codex 136: replace only between the markers, keep what follows
            assert s.count(end) == 1, f"C2_PATCH_END: {path}"
            suffix = s[s.index(end, i) + len(end):].strip("\r\n")
        else:                                              # first (unmarked) version: only if it is the file's last block
            assert s[i:].count(head.split(" Objective")[0] + " ") == 1, f"C2_PATCH_SUFFIX: {path}"
        s = s[:i]
        print("replacing the installed C2 block:", name)
    new = s.rstrip("\r\n") + eol + eol + eol + body + eol + ((eol + eol + suffix + eol) if suffix else "")
    compile(new, path, "exec")
    open(path, "w", encoding="utf-8", newline="").write(new)
    print("patched:", name)

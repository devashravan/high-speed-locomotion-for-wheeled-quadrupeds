"""Objective D short trial (27 Nov, the team lead "okay lets go"; Codex 142): give b1d_1076 its parent's (a1e_919) turning
back. BC + DAgger only, no PPO. Idempotent patch; apply after patch_objb1 / b1b / b1c (and the others in the chain).

rl/relabel_bc.py  + TurnBCPPO(RelabelBCPPO)
    student = the resumed policy (1076). Frozen teachers: T0 = XT_W2A_TEACHER (1076 checkpoint), T1 = XT_D_JIT (919's
    TorchScript, same 360-wide input as the student). Label = T0 + w (T1 - T0) with a COMMAND gate from the newest frame:
      w = ramp(|wz|, XT_D_WZ_LO .. XT_D_WZ_HI) x ramp-down(vx, XT_D_VX_FULL .. XT_D_VX_OFF) x [|vy| <= XT_D_VY_MAX] x [vx >= -0.05]
    i.e. 919 only for yaw commands (no sideways command, Codex 142) at forward commands where 919 is delay-safe
    (<= 4.5 m/s, fading out by 5.0); everything else (straight, sprint, sideways, reverse) keeps 1076's own action.
    Labels are computed at act time and stored with the transition. DAgger: teacher-driven envs (prob. beta, redrawn at
    resets and at every schedule step) execute the label plus the student's own sampling noise.
    Loss = XT_D_WP x MSE over the protected part (weight 1 - w) + XT_D_WT x MSE over the turn part (weight w), each
    averaged over its own weight. XT_D_SELF_JIT (optional, 1076's TorchScript): logs |jit - T0| = input / output parity.
tasks/.../phase4_arm21s_env_cfg.py  + arm21d1_env_cfg = arm21b1c_env_cfg (the env 1076 was trained in: delays 0-30 ms);
    arm21d1_runner_cfg = arm21b1c_runner_cfg with the algorithm class swapped.
Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD1 (runner Dhav1wVelocityRunner, as B1c).
Usage: patch_objd1.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

ALG = '''

# ===== Objective D TurnBC (27 Nov, Codex 142) =====
class TurnBCPPO(RelabelBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ.setdefault("XT_W2A_BETA", "1.0:5,0.5:10")
        super().__init__(actor, critic, storage, **kwargs)
        self._d_path = os.environ["XT_D_JIT"]
        self._d_selfpath = os.environ.get("XT_D_SELF_JIT", "")
        self._d_wz = (float(os.environ.get("XT_D_WZ_LO", "0.1")), float(os.environ.get("XT_D_WZ_HI", "0.3")))
        self._d_vx = (float(os.environ.get("XT_D_VX_FULL", "4.5")), float(os.environ.get("XT_D_VX_OFF", "5.0")))
        self._d_vy = float(os.environ.get("XT_D_VY_MAX", "0.05"))
        assert self._d_wz[1] > self._d_wz[0] >= 0 and self._d_vx[1] > self._d_vx[0]
        self._d_wp = float(os.environ.get("XT_D_WP", "4.0"))
        self._d_wt = float(os.environ.get("XT_D_WT", "1.0"))
        st = self.storage
        t, n = st.num_transitions_per_env, st.num_envs
        self._d_lab = torch.zeros(t, n, 16, device=self.device)
        self._d_w = torch.zeros(t, n, device=self.device)
        self._d_gap = torch.zeros(t, n, device=self.device)        # |T1 - T0| at the visited state (logging)
        self._d_par = torch.zeros(t, device=self.device)           # |student-parent jit - T0| (parity)
        self._d_jit = None
        self._d_self = None
        print(f"[INFO] TurnBCPPO: turn teacher {self._d_path} gate |wz| {self._d_wz} vx {self._d_vx} |vy| <= {self._d_vy} "
              f"weights protect {self._d_wp} turn {self._d_wt} beta {self._w2a_beta}")

    def _gate(self, a):
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        wz = ((cw.abs() - self._d_wz[0]) / (self._d_wz[1] - self._d_wz[0])).clamp(0.0, 1.0)
        vx = ((self._d_vx[1] - cx) / (self._d_vx[1] - self._d_vx[0])).clamp(0.0, 1.0)
        return wz * vx * (cy.abs() <= self._d_vy).float() * (cx >= -0.05).float()

    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        actions = EstimatorPPO.act(self, obs)
        mu = self.actor.output_distribution_params[0].detach()
        a = obs["actor"]
        n = a.shape[0]
        if self._d_jit is None:
            self._d_jit = torch.jit.load(self._d_path, map_location=a.device)
            self._d_jit.eval()
            if self._d_selfpath:
                self._d_self = torch.jit.load(self._d_selfpath, map_location=a.device)
                self._d_self.eval()
        with torch.no_grad():
            turn = self._d_jit(a)
            self._w2a_teacher(obs, stochastic_output=True)
            base = self._w2a_teacher.output_distribution_params[0].detach()
            w = self._gate(a)
            k = self.storage.step
            if self._d_self is not None:
                self._d_par[k] = (self._d_self(a) - base).abs().mean()
        label = base + w.unsqueeze(-1) * (turn - base)
        self._d_lab[k] = label
        self._d_w[k] = w
        self._d_gap[k] = (turn - base).abs().mean(-1)
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(n, actions.device)
        if self._beta() == 0.0:
            self._w2a_mask.zero_()
        if self._w2a_mask.any():
            t_act = label + (actions - mu)
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        return actions

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._d_lab.flatten(0, 1)
        w_all = self._d_w.flatten()
        m = obs_all.batch_size[0]
        assert lab_all.shape[0] == m
        on = w_all > 0.5
        out = {"w2a_beta": self._beta(), "w2a_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "d_turn_frac": float(on.float().mean()), "d_blend_frac": float(((w_all > 0) & ~on).float().mean()),
               "d_teacher_gap_turn": float(self._d_gap.flatten()[on].mean()) if bool(on.any()) else 0.0,
               "d_teacher_gap_other": float(self._d_gap.flatten()[w_all == 0].mean()) if bool((w_all == 0).any()) else 0.0,
               "d_self_jit_parity": float(self._d_par.mean())}
        tot = tp = tt = gn = 0.0
        n = 0
        params = list(self._raw_actor.mlp.parameters())
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                per = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                w = w_all[chunk]
                lp = (per * (1.0 - w)).sum() / (1.0 - w).sum().clamp_min(1.0)
                lt = (per * w).sum() / w.sum().clamp_min(1.0)
                loss = self._d_wp * lp + self._d_wt * lt
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                gn += float(nn.utils.clip_grad_norm_(params, self.max_grad_norm))
                self._w2a_opt.step()
                tot += float(loss.detach())
                tp += float(lp.detach())
                tt += float(lt.detach())
                n += 1
        with torch.no_grad():                                  # fit after the update, by label set, legs / wheels apart
            ids = torch.randperm(m, device=self.device)[:32768]
            self.actor(obs_all[ids], stochastic_output=True)
            dd = (self.actor.output_distribution_params[0] - lab_all[ids]).abs()
            legs = [i for i in range(16) if i not in WHEEL_COLS]
            a = obs_all["actor"][ids]
            h = a.shape[-1] // ONE_STEP_WIDTH
            cx = a[:, 3 * (h - 1)]
            for name, sel in (("prot", w_all[ids] == 0), ("turn", w_all[ids] > 0.5), ("sprint", (w_all[ids] == 0) & (cx >= 5.5))):
                if bool(sel.any()):
                    out[f"d_abs_{name}_legs"] = float(dd[sel][:, legs].mean())
                    out[f"d_abs_{name}_wheels"] = float(dd[sel][:, list(WHEEL_COLS)].mean())
            out["d_sprint_frac"] = float((cx >= 5.5).float().mean())
        b0 = self._beta()
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        if self._beta() != b0:        # schedule step: redraw every env (the parent redraws only at resets)
            self._w2a_mask = self._draw(self._w2a_mask.numel(), self._w2a_mask.device)
        out.update({"w2a_bc": tot / max(n, 1), "d_bc_prot": tp / max(n, 1), "d_bc_turn": tt / max(n, 1),
                    "d_grad_norm": gn / max(n, 1), "w2a_minibatches": float(n)})
        return out
# ===== end Objective D TurnBC =====
'''

ENV = '''

# ===================== Objective D1 (27 Nov): command-gated copy of a1e_919's turning onto b1d_1076, no PPO =====================
def arm21d1_env_cfg(play=False):
    return arm21b1c_env_cfg(play)


def arm21d1_runner_cfg():
    cfg = arm21b1c_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:TurnBCPPO"
    cfg.save_interval = int(os.environ.get("XT_D_SAVE", 5))
    cfg.max_iterations = int(os.environ.get("XT_D_UPDATES", 15))
    return cfg
# ===================== end Objective D1 =====================
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21d1_env_cfg, arm21d1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD1",
    env_cfg=arm21d1_env_cfg(),
    play_env_cfg=arm21d1_env_cfg(play=True),
    rl_cfg=arm21d1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

ALG_HEAD, ALG_END = "# ===== Objective D TurnBC (27 Nov, Codex 142) =====", "# ===== end Objective D TurnBC ====="
ENV_HEAD = "# ===================== Objective D1 (27 Nov): command-gated copy of a1e_919's turning onto b1d_1076, no PPO ====================="
ENV_END = "# ===================== end Objective D1 ====================="
assert ALG_HEAD in ALG and ALG_END in ALG and ENV_HEAD in ENV and ENV_END in ENV
targets = (
    (os.path.join(root, "xterra_loco", "mjlab", "rl", "relabel_bc.py"), ALG, "class TurnBCPPO(", ALG_HEAD, ALG_END,
     ("class RelabelBCPPO(EstimatorPPO):",)),
    (os.path.join(d, "phase4_arm21s_env_cfg.py"), ENV, "def arm21d1_env_cfg(", ENV_HEAD, ENV_END,
     ("def arm21b1c_env_cfg(", "def arm21b1c_runner_cfg(")),
    (os.path.join(d, "__init__.py"), REG, 'Phase4-ObjD1"', None, None, ('Phase4-ObjB1c"',)),
)
for path, block, marker, head, end, anchors in targets:
    s = open(path, encoding="utf-8", newline="").read()
    name = os.path.basename(path)
    for a in anchors:
        assert a in s, f"D1_PATCH_ANCHOR: {path}: {a!r} not found"
    compile(block, name + " D1 block", "exec")
    eol = "\r\n" if "\r\n" in s else "\n"
    body = block.replace("\n", eol).strip("\r\n")
    suffix = ""
    if marker in s:
        if head is None or body in s:
            print("already patched:", name)
            continue
        assert s.count(head) == 1 and s.count(end) == 1, f"D1_PATCH_MARKERS: {path}"
        i = s.index(head)
        suffix = s[s.index(end, i) + len(end):].strip("\r\n")
        s = s[:i]
        print("replacing the installed D1 block:", name)
    new = s.rstrip("\r\n") + eol + eol + eol + body + eol + ((eol + eol + suffix + eol) if suffix else "")
    compile(new, path, "exec")
    open(path, "w", encoding="utf-8", newline="").write(new)
    print("patched:", name)

"""One-off (26 Nov): R3D sprint-donor distillation (the team lead "Yes, switch"). Appends R3SprintBCPPO to rl/relabel_bc.py,
adds arm21r3d_runner_cfg to phase4_arm21s_env_cfg.py and registers Phase4-Arm21R3D. Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab"

p = ROOT + r"\rl\relabel_bc.py"
s = open(p, encoding="utf-8").read()
if "class R3SprintBCPPO" not in s:
    s = s.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# R3D (26 Nov, the team lead "Yes, switch", ChatGPT Round 99): sprint-donor distillation. Every PPO run from YS3 stayed in
# YS3's gait family (~5.9-6.0 m/s). Robust3 (teammate A, 12-frame history, same 60-dim frame and deploy contract) holds
# 7.0 m/s with its actions x 0.85, wider same-side wheel gaps than YS3, ~50 % all-wheel flight.
# Labels: the frozen YS3-620 actor mean everywhere (PostureBCPPO with XT_W3A_K = 0: no posture layer); under the sprint
# gate G (newest command vx >= XT_R3_VON, |vy| < 0.1, |wz| < 0.2; XT_R3_BAND > 0 = linear ramp over [VON - BAND, VON])
# label = (1 - G) YS3 + G XT_R3_SCALE * Robust3(obs12). obs12 = per-env 12-frame term-major history rebuilt from the
# student's newest frames (at a reset: the env's own backfilled 6 frames, older half = the oldest frame). Previous-action
# frames = the actions actually executed. DAgger beta schedule as W3A; teacher-driven episodes execute
# label + std noise. Loss = XT_R3_LP x MSE(protected) + XT_R3_LS x MSE(sprint).
# Env vars: XT_W3A_TEACHER (YS3-620 .pt), XT_R3_JIT (Robust3 jit, 720 inputs), XT_R3_SCALE (0.85), XT_R3_VON (6.25),
# XT_R3_BAND (0), XT_R3_LP (2.0), XT_R3_LS (1.0), XT_W2A_BETA / _LR / _EPOCHS / _MB.
_R3_DIMS = (3, 3, 3, 16, 16, 16, 3)


class R3SprintBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._r3_path = os.environ["XT_R3_JIT"]
        self._r3_scale = float(os.environ.get("XT_R3_SCALE", "0.85"))
        self._r3_von = float(os.environ.get("XT_R3_VON", "6.25"))
        self._r3_band = float(os.environ.get("XT_R3_BAND", "0.0"))
        self._r3_lp = float(os.environ.get("XT_R3_LP", "2.0"))
        self._r3_ls = float(os.environ.get("XT_R3_LS", "1.0"))
        self._r3 = None
        self._r3_hist = None           # [N, 12, 60]
        self._r3_fill = None           # [N] rebuild the history at the next act (episode reset)

    @staticmethod
    def _frames(a: torch.Tensor, h: int) -> torch.Tensor:
        """Term-major [N, h * 60] -> [N, h, 60] (frames oldest first, each frame in ACTOR_TERMS order)."""
        n, parts, c = a.shape[0], [], 0
        for d in _R3_DIMS:
            parts.append(a[:, c:c + h * d].reshape(n, h, d))
            c += h * d
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _flat(f: torch.Tensor) -> torch.Tensor:
        n, h, _ = f.shape
        out, c = [], 0
        for d in _R3_DIMS:
            out.append(f[:, :, c:c + d].reshape(n, h * d))
            c += d
        return torch.cat(out, dim=-1)

    def _r3_labels(self, a: torch.Tensor) -> torch.Tensor:
        if self._r3 is None:
            self._r3 = torch.jit.load(self._r3_path, map_location=a.device)
            self._r3.eval()
        h = a.shape[-1] // ONE_STEP_WIDTH
        f = self._frames(a, h)
        n = a.shape[0]
        full = torch.cat([f[:, :1].expand(n, 12 - h, f.shape[-1]), f], dim=1)
        if self._r3_hist is None:
            self._r3_hist = full.clone()
            self._r3_fill = torch.zeros(n, dtype=torch.bool, device=a.device)
        else:
            hist = torch.cat([self._r3_hist[:, 1:], f[:, -1:]], dim=1)
            self._r3_hist = torch.where(self._r3_fill[:, None, None], full, hist)
            self._r3_fill = torch.zeros_like(self._r3_fill)
        with torch.no_grad():
            return self._r3(self._flat(self._r3_hist)) * self._r3_scale

    def _r3_gate(self, a: torch.Tensor) -> torch.Tensor:
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        straight = ((cy.abs() < 0.1) & (cw.abs() < 0.2)).float()
        if self._r3_band > 0.0:
            return straight * ((cx - (self._r3_von - self._r3_band)) / self._r3_band).clamp(0.0, 1.0)
        return straight * (cx >= self._r3_von).float()

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        a = obs["actor"]
        r = self._r3_labels(a)
        g = self._r3_gate(a)
        return lab + g.unsqueeze(-1) * (r - lab), sd, g

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        if self._r3_fill is not None:
            self._r3_fill = self._r3_fill | dones.to(self._r3_fill.device).bool().view(-1)

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        spr = self._p_active.flatten(0, 1) > 0.5
        m = obs_all.batch_size[0]
        out = {"r3_beta": self._beta(), "r3_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "r3_sprint_frac": float(spr.float().mean())}
        tot = ts = tp = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                sw = spr[chunk].float()
                pw = 1.0 - sw
                ls = (err * sw).sum() / sw.sum().clamp_min(1.0)
                lp = (err * pw).sum() / pw.sum().clamp_min(1.0)
                loss = self._r3_lp * lp + self._r3_ls * ls
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                ts += float(ls.detach())
                tp += float(lp.detach())
                n += 1
        with torch.no_grad():                       # sprint fit after the update, legs / wheels apart
            ids = spr.nonzero().squeeze(1)[:8192]
            if ids.numel():
                self.actor(obs_all[ids], stochastic_output=True)
                d = (self.actor.output_distribution_params[0] - lab_all[ids]).square()
                out["r3_fit_sprint_legs"] = float(d[:, [i for i in range(16) if i not in WHEEL_COLS]].mean())
                out["r3_fit_sprint_wheels"] = float(d[:, list(WHEEL_COLS)].mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"r3_bc": tot / max(n, 1), "r3_bc_sprint": ts / max(n, 1), "r3_bc_protected": tp / max(n, 1)})
        return out
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("relabel_bc patched")

q = ROOT + r"\tasks\velocity\config\dhav1w\phase4_arm21s_env_cfg.py"
t = open(q, encoding="utf-8").read()
if "arm21r3d_runner_cfg" not in t:
    t = t.rstrip("\n") + '''


def arm21r3d_runner_cfg():
    """R3D (rl/relabel_bc.py R3SprintBCPPO): BC + DAgger, YS3-620 labels everywhere, 0.85 x Robust3 under the sprint gate;
    no PPO step. Env = Arm21S1 (YS3's env + the flat sprint cohort, XT_S_* at launch)."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:R3SprintBCPPO"
    cfg.save_interval = 10
    return cfg
'''
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("env cfg patched")

r = ROOT + r"\tasks\velocity\config\dhav1w\__init__.py"
u = open(r, encoding="utf-8").read()
if "Arm21R3D" not in u:
    old = "arm21sx_env_cfg, arm21sx_runner_cfg  # noqa: E402"
    assert old in u
    u = u.replace(old, "arm21sx_env_cfg, arm21sx_runner_cfg, arm21r3d_runner_cfg  # noqa: E402")
    u = u.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D\",\n"
        "    env_cfg=arm21s1_env_cfg(),\n    play_env_cfg=arm21s1_env_cfg(play=True),\n"
        "    rl_cfg=arm21r3d_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(r, "w", encoding="utf-8", newline="").write(u)
    print("registered")

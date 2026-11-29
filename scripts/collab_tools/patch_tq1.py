"""One-off (26 Nov, ChatGPT Round 101 TQ1, the team lead "Yes, start TQ1"): torque-projected BC + DAgger of YS3-620 onto itself.
Appends TorqueProjBCPPO to rl/relabel_bc.py, arm21tq1_runner_cfg to phase4_arm21s_env_cfg.py, registers Phase4-Arm21TQ1
(env = Arm21Y0, YS3's training env). Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab"

p = ROOT + r"\rl\relabel_bc.py"
s = open(p, encoding="utf-8").read()
if "class TorqueProjBCPPO" not in s:
    s = s.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# TQ1 (26 Nov, the team lead's 95 % torque rule, ChatGPT Round 101): torque-projected distillation of YS3-620 onto itself.
# Label = the frozen YS3-620 action mean projected so the PD torque it requests, predicted from the newest observation
# frame (q_rel, omega = joint_vel_rel / 0.05), stays inside the signed torque-speed envelope shrunk by a margin:
#   legs (kp 40, kd 1, scales 0.125 / 0.25 / 0.25): judge's measured dyno curve (motoring: min(38.71, 53.34 - 0.9759 w
#     - 0.04997 w^2), zero at 24.33 rad/s motor side; knee 2:1 -> torque x2, speed / 2; braking at the plateau),
#     limits x (1 - XT_TQ_MARGIN);
#   wheels (kd 0.5 velocity, scale 5): deploy.yaml DC line (sat 14, v_nl 45), limits x (1 - XT_TQ_WMARGIN).
# tau = kp (s a - q) - kd w (legs), kd (s a - w) (wheels) -> a clamped to the feasible interval. Teacher-driven DAgger
# episodes execute the projected label (+ std noise). No PPO. Env vars: XT_W3A_TEACHER (YS3 .pt), XT_TQ_MARGIN (0.08),
# XT_TQ_WMARGIN (0.15), XT_W2A_BETA / _LR / _EPOCHS / _MB.
_TQ_KP = [40.0, 40.0, 40.0, 0.0] * 4
_TQ_KD = [1.0, 1.0, 1.0, 0.5] * 4
_TQ_S = [0.125, 0.25, 0.25, 5.0] * 4
_TQ_POS = [1.0, 1.0, 1.0, 0.0] * 4
_TQ_GEAR = [1.0, 1.0, 2.0, 1.0] * 4


def tq_project(a: torch.Tensor, x: torch.Tensor, m_leg: float, m_wheel: float):
    """Project actions a [N, 16] (policy order) into the margin-shrunk torque envelope at the state of obs x."""
    dev = a.device
    kp, kd, s, pos, gear = (torch.tensor(v, device=dev).unsqueeze(0) for v in (_TQ_KP, _TQ_KD, _TQ_S, _TQ_POS, _TQ_GEAR))
    h = x.shape[-1] // ONE_STEP_WIDTH
    jp0, jv0 = 9 * h + 16 * (h - 1), 25 * h + 16 * (h - 1)
    q = x[:, jp0:jp0 + 16]
    w = x[:, jv0:jv0 + 16] / 0.05
    # legs: measured curve
    wm = w.abs() * gear
    t = torch.minimum(torch.full_like(wm, 38.71), 53.34 - 0.9759 * wm - 0.04997 * wm * wm).clamp(min=0.0)
    t = torch.where(wm >= 24.33, torch.zeros_like(t), t)
    drive, brake = gear * t, 38.71 * gear
    hi_l = torch.where(w >= 0.0, drive, brake)
    lo_l = torch.where(w >= 0.0, -brake, -drive)
    # wheels: DC line, v_corner = 2 v_nl
    wc = w.clamp(-90.0, 90.0)
    hi_w = torch.minimum(14.0 * (1.0 - wc / 45.0), torch.full_like(wc, 14.0))
    lo_w = torch.maximum(14.0 * (-1.0 - wc / 45.0), torch.full_like(wc, -14.0))
    m = pos * m_leg + (1.0 - pos) * m_wheel
    hi = pos * hi_l + (1.0 - pos) * hi_w
    lo = pos * lo_l + (1.0 - pos) * lo_w
    hi = hi - m * hi.abs()
    lo = lo + m * lo.abs()
    kpc = kp.clamp(min=1e-6)
    a_hi = pos * (((hi + kd * w) / kpc + q) / s) + (1.0 - pos) * ((hi / kd + w) / s)
    a_lo = pos * (((lo + kd * w) / kpc + q) / s) + (1.0 - pos) * ((lo / kd + w) / s)
    a_hi, a_lo = torch.maximum(a_hi, a_lo), torch.minimum(a_hi, a_lo)
    out = torch.maximum(torch.minimum(a, a_hi), a_lo)
    return out, (out - a).abs()


class TorqueProjBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._tq_m = float(os.environ.get("XT_TQ_MARGIN", "0.08"))
        self._tq_mw = float(os.environ.get("XT_TQ_WMARGIN", "0.15"))
        self._tq_acc = None

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        proj, d = tq_project(lab, obs["actor"], self._tq_m, self._tq_mw)
        changed = (d > 1e-6).float()
        acc = torch.stack((changed[:, [i for i in range(16) if i % 4 != 3]].mean(), changed[:, 3::4].mean(),
                           d[:, [i for i in range(16) if i % 4 != 3]].mean(), d[:, 3::4].mean()))
        self._tq_acc = acc if self._tq_acc is None else self._tq_acc + acc
        self._tq_n = getattr(self, "_tq_n", 0) + 1
        return proj, sd, changed.max(dim=1)[0]

    def update(self) -> dict[str, float]:
        out = super().update()
        if self._tq_acc is not None:
            a = self._tq_acc / max(self._tq_n, 1)
            out.update({"tq_proj_frac_legs": float(a[0]), "tq_proj_frac_wheels": float(a[1]),
                        "tq_proj_mag_legs": float(a[2]), "tq_proj_mag_wheels": float(a[3])})
            self._tq_acc = None                     # created in inference mode during act: drop it
            self._tq_n = 0
        return out
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("relabel_bc patched")

q = ROOT + r"\tasks\velocity\config\dhav1w\phase4_arm21s_env_cfg.py"
t = open(q, encoding="utf-8").read()
if "arm21tq1_runner_cfg" not in t:
    t = t.rstrip("\n") + '''


def arm21tq1_runner_cfg():
    """TQ1 (rl/relabel_bc.py TorqueProjBCPPO): BC + DAgger of torque-projected YS3-620 onto itself; no PPO.
    Env = Arm21Y0 (YS3's training env)."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:TorqueProjBCPPO"
    cfg.save_interval = 10
    return cfg
'''
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("env cfg patched")

r = ROOT + r"\tasks\velocity\config\dhav1w\__init__.py"
u = open(r, encoding="utf-8").read()
if "Arm21TQ1" not in u:
    old = "arm21r3d1_env_cfg, arm21r3d1_runner_cfg  # noqa: E402"
    assert old in u
    u = u.replace(old, "arm21r3d1_env_cfg, arm21r3d1_runner_cfg, arm21tq1_runner_cfg  # noqa: E402")
    u = u.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQ1\",\n"
        "    env_cfg=arm21y0_env_cfg(),\n    play_env_cfg=arm21y0_env_cfg(play=True),\n"
        "    rl_cfg=arm21tq1_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(r, "w", encoding="utf-8", newline="").write(u)
    print("registered")

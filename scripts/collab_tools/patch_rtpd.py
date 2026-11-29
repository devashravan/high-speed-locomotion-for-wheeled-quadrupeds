"""One-off (26 Nov, the team lead "Yes, distil the push"): RearThighPushBCPPO in rl/relabel_bc.py — BC + DAgger of the H1 @925
policy with the rtp.py rear-thigh push added to its labels (XT_RTP_DTAU N m while the rear thigh retracts faster than
XT_RTP_WON rad/s in a straight sprint, PD request clamped to (1 - XT_RTP_MARGIN) of the measured curve). Loss = mean MSE
over all 16 + XT_RTP_WTHIGH x mean MSE on the two rear-thigh columns. arm21rtpd_runner_cfg + Phase4-Arm21RTPD
(env = Arm21TQS). Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab"
p = ROOT + r"\rl\relabel_bc.py"
s = open(p, encoding="utf-8").read()
if "class RearThighPushBCPPO" not in s:
    s = s.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# RTPD (26 Nov): distil the rear-thigh push (collab/tools/rtp.py; +0.07 m/s at a fixed 7 m/s with 4-6 N m as a wrapper)
# into the network, so the gait can co-adapt in a later fine-tune.
def rtp_labels(a: torch.Tensor, x: torch.Tensor, dtau: float, w_on: float, margin: float) -> torch.Tensor:
    out = a.clone()
    h = x.shape[-1] // ONE_STEP_WIDTH
    c0 = 3 * (h - 1)
    cx, cy, cw = x[:, c0], x[:, c0 + 1], x[:, c0 + 2]
    sprint = ((cx >= 5.5) & (cy.abs() < 0.2) & (cw.abs() < 0.3)).float()
    jp0, jv0 = 9 * h + 16 * (h - 1), 25 * h + 16 * (h - 1)
    for c in (9, 13):
        q, w = x[:, jp0 + c], x[:, jv0 + c] / 0.05
        g = sprint * (w - w_on).clamp(0.0, 1.0)
        ap = a[:, c] + g * dtau / 10.0
        wm = w.abs()
        t = torch.minimum(torch.full_like(wm, 38.71), 53.34 - 0.9759 * wm - 0.04997 * wm * wm).clamp(min=0.0)
        t = torch.where(wm >= 24.33, torch.zeros_like(t), t)
        hi = torch.where(w >= 0.0, t, torch.full_like(t, 38.71)) * (1.0 - margin)
        lo = -torch.where(w >= 0.0, torch.full_like(t, 38.71), t) * (1.0 - margin)
        a_hi, a_lo = ((hi + w) / 40.0 + q) / 0.25, ((lo + w) / 40.0 + q) / 0.25
        out[:, c] = torch.maximum(torch.minimum(ap, a_hi), a_lo)
    return out


class RearThighPushBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._rtp = (float(os.environ.get("XT_RTP_DTAU", "6.0")), float(os.environ.get("XT_RTP_WON", "1.0")),
                     float(os.environ.get("XT_RTP_MARGIN", "0.08")))
        self._rtp_w = float(os.environ.get("XT_RTP_WTHIGH", "2.0"))

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        out = rtp_labels(lab, obs["actor"], *self._rtp)
        d = (out - lab)[:, [9, 13]].abs()
        return out, sd, (d > 1e-6).float().max(dim=1)[0]

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        act_all = self._p_active.flatten(0, 1)
        m = obs_all.batch_size[0]
        out = {"rtpd_beta": self._beta(), "rtpd_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "rtpd_push_active": float(act_all.mean())}
        ta = tt = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square()
                la, lt = err.mean(), err[:, [9, 13]].mean()
                loss = la + self._rtp_w * lt
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                ta += float(la.detach())
                tt += float(lt.detach())
                n += 1
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"rtpd_bc_all": ta / max(n, 1), "rtpd_bc_rear_thigh": tt / max(n, 1)})
        return out
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("relabel_bc patched")

q = ROOT + r"\tasks\velocity\config\dhav1w\phase4_arm21s_env_cfg.py"
t = open(q, encoding="utf-8").read()
if "arm21rtpd_runner_cfg" not in t:
    t = t.rstrip("\n") + '''


def arm21rtpd_runner_cfg():
    """RTPD (rl/relabel_bc.py RearThighPushBCPPO): BC + DAgger of a policy with the rear-thigh push added; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:RearThighPushBCPPO"
    cfg.save_interval = 10
    return cfg
'''
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("env cfg patched")

r = ROOT + r"\tasks\velocity\config\dhav1w\__init__.py"
u = open(r, encoding="utf-8").read()
if "Arm21RTPD" not in u:
    old = "arm21tqw_runner_cfg, arm21tqh_env_cfg  # noqa: E402"
    assert old in u
    u = u.replace(old, "arm21tqw_runner_cfg, arm21tqh_env_cfg, arm21rtpd_runner_cfg  # noqa: E402")
    u = u.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21RTPD\",\n"
        "    env_cfg=arm21tqs_env_cfg(),\n    play_env_cfg=arm21tqs_env_cfg(play=True),\n"
        "    rl_cfg=arm21rtpd_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(r, "w", encoding="utf-8", newline="").write(u)
    print("registered")

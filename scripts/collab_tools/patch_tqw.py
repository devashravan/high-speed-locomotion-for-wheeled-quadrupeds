"""One-off (26 Nov, ChatGPT Round 102 Stage A, the team lead "Yes, step 2"): wheel-only projected BC. Appends WheelProjBCPPO to
rl/relabel_bc.py (teacher = frozen clone @718 via XT_W3A_TEACHER; label legs = teacher legs, wheels = the teacher's wheel
actions projected into the DC envelope x (1 - XT_TQ_WMARGIN) at the current wheel speed; loss = mean MSE legs +
XT_TQ_WWHEEL x mean MSE wheels), adds arm21tqw_runner_cfg and registers Phase4-Arm21TQW (env = Arm21TQS: sprint lane,
measured legs on every env). Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab"
p = ROOT + r"\rl\relabel_bc.py"
s = open(p, encoding="utf-8").read()
if "class WheelProjBCPPO" not in s:
    s = s.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# TQW Stage A (26 Nov, ChatGPT Round 102): wheel-only projected imitation of the fast clone. Legs copy the frozen
# teacher exactly; wheel labels are the teacher's wheel actions projected so the requested wheel torque stays within
# (1 - XT_TQ_WMARGIN) of the DC line at the current wheel speed. Loss = legs MSE + XT_TQ_WWHEEL x wheels MSE.
class WheelProjBCPPO(TorqueProjBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self._tq_m = 1e6                       # legs effectively unprojected (margin irrelevant: wheels-only below)
        self._tq_ww = float(os.environ.get("XT_TQ_WWHEEL", "2.0"))

    def _posture_labels(self, obs):
        lab, sd, _ = PostureBCPPO._posture_labels(self, obs)
        proj, d = tq_project(lab, obs["actor"], 0.0, self._tq_mw)
        out = lab.clone()
        out[:, 3::4] = proj[:, 3::4]
        changed = (d[:, 3::4] > 1e-6).float()
        acc = torch.stack((torch.zeros((), device=lab.device), changed.mean(), torch.zeros((), device=lab.device),
                           d[:, 3::4].mean()))
        self._tq_acc = acc if self._tq_acc is None else self._tq_acc + acc
        self._tq_n = getattr(self, "_tq_n", 0) + 1
        return out, sd, changed.max(dim=1)[0]

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        m = obs_all.batch_size[0]
        wcols = [3, 7, 11, 15]
        lcols = [i for i in range(16) if i not in wcols]
        out = {"tqw_beta": self._beta(), "tqw_teacher_env_frac": float(self._w2a_mask.float().mean())}
        tl = tw = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square()
                ll, lw = err[:, lcols].mean(), err[:, wcols].mean()
                loss = ll + self._tq_ww * lw
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tl += float(ll.detach())
                tw += float(lw.detach())
                n += 1
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"tqw_bc_legs": tl / max(n, 1), "tqw_bc_wheels": tw / max(n, 1)})
        if self._tq_acc is not None:
            a = self._tq_acc / max(self._tq_n, 1)
            out.update({"tqw_proj_frac_wheels": float(a[1]), "tqw_proj_mag_wheels": float(a[3])})
            self._tq_acc = None
            self._tq_n = 0
        return out
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("relabel_bc patched")

q = ROOT + r"\tasks\velocity\config\dhav1w\phase4_arm21s_env_cfg.py"
t = open(q, encoding="utf-8").read()
if "arm21tqw_runner_cfg" not in t:
    t = t.rstrip("\n") + '''


def arm21tqw_runner_cfg():
    """TQW Stage A (rl/relabel_bc.py WheelProjBCPPO): wheel-only projected BC + DAgger of the fast clone; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:WheelProjBCPPO"
    cfg.save_interval = 10
    return cfg
'''
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("env cfg patched")

r = ROOT + r"\tasks\velocity\config\dhav1w\__init__.py"
u = open(r, encoding="utf-8").read()
if "Arm21TQW" not in u:
    old = "arm21tq1_runner_cfg, arm21tqs_env_cfg  # noqa: E402"
    assert old in u
    u = u.replace(old, "arm21tq1_runner_cfg, arm21tqs_env_cfg, arm21tqw_runner_cfg  # noqa: E402")
    u = u.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQW\",\n"
        "    env_cfg=arm21tqs_env_cfg(),\n    play_env_cfg=arm21tqs_env_cfg(play=True),\n"
        "    rl_cfg=arm21tqw_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(r, "w", encoding="utf-8", newline="").write(u)
    print("registered")

"""Objective A1 (27 Nov, the team lead "Yes, train baseline"; Codex 110 option (a)): distil the sprint-gated knee wrapper
"s15" into YS3-620 with BC + DAgger (no PPO).
* rl/relabel_bc.py: knee_labels() = the batched equivalent of collab/tools/gov95.py mode 'none' with a knee guard
  (argv[8] m0,m1,m2,tp,B), leg-target offsets (argv[9] rear thigh, rear calf, front thigh, front calf) and the
  forward-command gate on both (argv[10] lo,hi,all); KneeGuardBCPPO(PostureBCPPO): labels = knee_labels(frozen teacher
  mean, obs); loss = MSE(all) + XT_KG_WLEG x MSE(thigh + calf columns).
  Env vars: XT_W3A_TEACHER (YS3-620 .pt), XT_KG_GUARD ("0.05,0.15,0.30,0.02,15"), XT_KG_OFFS ("0.03,-0.08,0,0"),
  XT_KG_GATE ("5.0,6.0"), XT_KG_WLEG (2.0), XT_W2A_BETA / _LR / _EPOCHS / _MB.
* config: arm21a1_runner_cfg(); task Phase4-ObjA1 on the Arm21S1 env (YS3's env + the flat sprint cohort).
Idempotent. Usage: patch_obja1.py <path to xterra_loco/mjlab>"""
import sys

ROOT = sys.argv[1].rstrip("/\\")
SEP = "\\" if "\\" in ROOT else "/"
p = SEP.join((ROOT, "rl", "relabel_bc.py"))
s = open(p, encoding="utf-8").read()
if "class KneeGuardBCPPO" not in s:
    s = s.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# Objective A1 (27 Nov): the rear knees of YS3 reach their straight stop (-0.86 rad) in swing at sprint speed (wheel
# inertia), which the judge says derates the joint on hardware. The no-training wrapper "s15" (collab/tools/gov95.py)
# fixes it: a swing brake on the calf torque near the stop + small leg-target offsets, both gated on the forward
# command. This distils it: labels = knee_labels(frozen YS3 mean, obs).
_KG_CALF_DEF = (-1.440000057220459, -1.440000057220459, -1.3752800226211548, -1.3752800226211548)   # FL FR RL RR


def knee_labels(a: torch.Tensor, x: torch.Tensor, guard, offs, gate) -> torch.Tensor:
    """a [N, 16] teacher actions, x [N, 60 h] actor obs. guard = (m0, m1, m2, tp, B); offs = (rear thigh, rear calf,
    front thigh, front calf) target offsets in rad; gate = (lo, hi) forward command in m/s (0 below lo, 1 above hi)."""
    dev = a.device
    h = x.shape[-1] // ONE_STEP_WIDTH
    jp0, jv0 = 9 * h + 16 * (h - 1), 25 * h + 16 * (h - 1)
    cols = [2, 6, 10, 14]
    q = x[:, jp0:jp0 + 16][:, cols]
    w = x[:, jv0:jv0 + 16][:, cols] / 0.05
    og = ((x[:, 3 * (h - 1)] - gate[0]) / (gate[1] - gate[0])).clamp(0.0, 1.0).unsqueeze(1)
    dth, dc, fth, fc = offs
    roff = torch.zeros(1, 16, device=dev)
    roff[0, 9] = roff[0, 13] = dth / 0.25
    roff[0, 10] = roff[0, 14] = dc / 0.25
    roff[0, 1] = roff[0, 5] = fth / 0.25
    roff[0, 2] = roff[0, 6] = fc / 0.25
    out = a + og * roff
    m0, m1, m2, tp, b = guard
    stop = torch.tensor([-0.86 - d for d in _KG_CALF_DEF], device=dev).unsqueeze(0)      # relative to the default pose
    m = stop - (q + w * tp)
    up = ((m - m1) / (m2 - m1)).clamp(0.0, 1.0)
    dn = ((m1 - m) / (m1 - m0)).clamp(0.0, 1.0)
    a_g = (q + (77.42 * up - b * dn + 1.0 * w) / 40.0) / 0.25
    cur = out[:, cols]
    gd = torch.minimum(cur, a_g)
    out[:, cols] = og * gd + (1.0 - og) * cur
    return out


class KneeGuardBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._kg_guard = tuple(float(v) for v in os.environ.get("XT_KG_GUARD", "0.05,0.15,0.30,0.02,15").split(","))
        self._kg_offs = tuple(float(v) for v in os.environ.get("XT_KG_OFFS", "0.03,-0.08,0,0").split(","))
        self._kg_gate = tuple(float(v) for v in os.environ.get("XT_KG_GATE", "5.0,6.0").split(","))
        self._kg_w = float(os.environ.get("XT_KG_WLEG", "2.0"))
        assert len(self._kg_guard) == 5 and len(self._kg_offs) == 4 and len(self._kg_gate) == 2

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        out = knee_labels(lab, obs["actor"], self._kg_guard, self._kg_offs, self._kg_gate)
        return out, sd, ((out - lab).abs() > 1e-6).float().max(dim=1)[0]

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        act_all = self._p_active.flatten(0, 1)
        m = obs_all.batch_size[0]
        legc = [1, 2, 5, 6, 9, 10, 13, 14]
        out = {"kg_beta": self._beta(), "kg_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "kg_label_changed": float(act_all.mean())}
        ta = tl = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square()
                la, ll = err.mean(), err[:, legc].mean()
                loss = la + self._kg_w * ll
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                ta += float(la.detach())
                tl += float(ll.detach())
                n += 1
        with torch.no_grad():                                   # error on the samples the wrapper actually changed
            ids = act_all.nonzero().squeeze(1)[:8192]
            if ids.numel():
                self.actor(obs_all[ids], stochastic_output=True)
                e = (self.actor.output_distribution_params[0] - lab_all[ids]).square()
                out["kg_bc_changed_legs"] = float(e[:, legc].mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"kg_bc_all": ta / max(n, 1), "kg_bc_thigh_calf": tl / max(n, 1)})
        return out
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("relabel_bc patched")

q = SEP.join((ROOT, "tasks", "velocity", "config", "dhav1w", "phase4_arm21s_env_cfg.py"))
t = open(q, encoding="utf-8").read()
if "arm21a1_runner_cfg" not in t:
    t = t.rstrip("\n") + '''


def arm21a1_runner_cfg():
    """Objective A1 (rl/relabel_bc.py KneeGuardBCPPO): BC + DAgger of YS3-620 + the sprint-gated knee wrapper; no PPO."""
    from .phase4_arm21y_env_cfg import arm21ys_runner_cfg
    cfg = arm21ys_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.relabel_bc:KneeGuardBCPPO"
    cfg.save_interval = 10
    return cfg
'''
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("env cfg patched")

r = SEP.join((ROOT, "tasks", "velocity", "config", "dhav1w", "__init__.py"))
u = open(r, encoding="utf-8").read()
if "Phase4-ObjA1" not in u:
    u = u.rstrip("\n") + (
        '\n\nfrom .phase4_arm21s_env_cfg import arm21a1_runner_cfg  # noqa: E402\n\n'
        'register_mjlab_task(\n    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1",\n'
        '    env_cfg=arm21s1_env_cfg(),\n    play_env_cfg=arm21s1_env_cfg(play=True),\n'
        '    rl_cfg=arm21a1_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n')
    open(r, "w", encoding="utf-8", newline="").write(u)
    print("registered")

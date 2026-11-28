"""Objective A1, Codex review 111 fixes to KneeGuardBCPPO (rl/relabel_bc.py). Idempotent.
1. Teacher-driven envs execute the DETERMINISTIC label (noise x XT_KG_NOISE, default 0): Gaussian noise added after the
   guard could undo an active brake.
2. When beta reaches 0 the teacher mask is cleared, so the last segment is entirely student-driven (the mask is only
   redrawn at episode resets otherwise).
3. Logs the rollout-wide share of teacher-driven steps (kg_teacher_step_frac).
Usage: patch_obja1b.py <path to xterra_loco/mjlab>"""
import sys

ROOT = sys.argv[1].rstrip("/\\")
SEP = "\\" if "\\" in ROOT else "/"
p = SEP.join((ROOT, "rl", "relabel_bc.py"))
s = open(p, encoding="utf-8").read()
assert "class KneeGuardBCPPO" in s, "apply patch_obja1.py first"
if "XT_KG_NOISE" not in s:
    a = '        self._kg_w = float(os.environ.get("XT_KG_WLEG", "2.0"))\n'
    assert s.count(a) == 1
    s = s.replace(a, a + '        self._kg_noise = float(os.environ.get("XT_KG_NOISE", "0.0"))\n'
                         '        self._kg_ts, self._kg_tn = 0.0, 0\n')
    b = '        return out, sd, ((out - lab).abs() > 1e-6).float().max(dim=1)[0]\n'
    assert s.count(b) == 1
    s = s.replace(b, '        return out, sd * self._kg_noise, ((out - lab).abs() > 1e-6).float().max(dim=1)[0]\n'
                     '\n'
                     '    def act(self, obs):\n'
                     '        if self._w2a_mask is not None and self._beta() <= 0.0 and bool(self._w2a_mask.any()):\n'
                     '            self._w2a_mask = torch.zeros_like(self._w2a_mask)     # beta 0: all envs student-driven\n'
                     '        actions = super().act(obs)\n'
                     '        self._kg_ts += float(self._w2a_mask.float().mean())\n'
                     '        self._kg_tn += 1\n'
                     '        return actions\n')
    c = '               "kg_label_changed": float(act_all.mean())}\n'
    assert s.count(c) == 1
    s = s.replace(c, c + '        out["kg_teacher_step_frac"] = self._kg_ts / max(self._kg_tn, 1)\n'
                         '        self._kg_ts, self._kg_tn = 0.0, 0\n')
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("KneeGuardBCPPO fixed")
else:
    print("already fixed")

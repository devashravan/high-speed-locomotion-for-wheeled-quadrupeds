"""Objective A1b (27 Nov, the team lead "Yes, run it"): per-sample weight in KneeGuardBCPPO.update. Samples whose label the
wrapper changed (brake or offsets active) get weight XT_KG_WCHG (default 1 = the A1 behaviour), the others weight 1;
the loss is the weighted mean of [MSE over the 16 actions + XT_KG_WLEG x MSE over the thigh / calf columns].
Idempotent. Usage: patch_obja1c.py <path to xterra_loco/mjlab>"""
import sys

ROOT = sys.argv[1].rstrip("/\\")
SEP = "\\" if "\\" in ROOT else "/"
p = SEP.join((ROOT, "rl", "relabel_bc.py"))
s = open(p, encoding="utf-8").read()
assert "XT_KG_NOISE" in s, "apply patch_obja1.py and patch_obja1b.py first"
if "XT_KG_WCHG" not in s:
    a = '        self._kg_noise = float(os.environ.get("XT_KG_NOISE", "0.0"))\n'
    assert s.count(a) == 1
    s = s.replace(a, a + '        self._kg_wchg = float(os.environ.get("XT_KG_WCHG", "1.0"))\n')
    b = ('                la, ll = err.mean(), err[:, legc].mean()\n'
         '                loss = la + self._kg_w * ll\n')
    assert s.count(b) == 1
    s = s.replace(b, '                la, ll = err.mean(), err[:, legc].mean()\n'
                     '                wgt = 1.0 + (self._kg_wchg - 1.0) * act_all[chunk]\n'
                     '                per = err.mean(dim=1) + self._kg_w * err[:, legc].mean(dim=1)\n'
                     '                loss = (wgt * per).sum() / wgt.sum()\n')
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("sample weighting added")
else:
    print("already there")

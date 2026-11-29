"""Mars side (28 Nov): second step of tools/patch_duty.py for MY copy of the battery evaluator: also count the physics
substeps with |joint speed| > 40 rad/s (the team lead's wheel rule is about the actual wheel speed, a single-instant peak
says little) and the number of substeps of the run. duty.npz gains over40 (16,) and n_sub. Idempotent.
Usage: patch_duty2.py <path to eval_scenario_dhav1w.py>"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "XT_EVAL_DUTY" not in s:
    raise SystemExit("patch_duty.py first")
if "_dyw40" in s:
    print("already patched (2)")
    raise SystemExit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)


rep("    _dy95_hist, _dy985_hist = [], []\n",
    "    _dy95_hist, _dy985_hist = [], []\n"
    "    _dyw40, _dyn = np.zeros(NUM_JOINTS, dtype=np.int64), 0\n")
rep("            _dy985 += _o985\n",
    "            _dy985 += _o985\n"
    "            _dyw40 += np.abs(dq_step) > 40.0\n"
    "            _dyn += 1\n")
rep("                   \"burst985\": _dy_best.copy(), \"dq_peak\": dq_peak.copy(),\n",
    "                   \"burst985\": _dy_best.copy(), \"dq_peak\": dq_peak.copy(),\n"
    "                   \"over40\": _dyw40.copy(), \"n_sub\": np.asarray(_dyn),\n")
open(p, "w", encoding="utf-8", newline="").write(s)
print("patched (2)")

"""eval_obj4.py (4 Dec, objective 5: organiser's hardware change, actual max wheel speed 33-35 rad/s).
XT_WHEEL_W=<rad/s> sets the wheel joint damping to the starter kit's own formula (dhav1w_constants.py):
    damping = (14 * (1 - W / 45) - 0.2) / W        (40 -> 0.0339 [the XML value], 35 -> 0.0832, 33 -> 0.1071)
and makes the "wheel over max" metric use W. Unset = unchanged (XML damping, 40).
Usage: python patch_wheel_w.py <eval_obj4.py>"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
assert "XT_WHEEL_W" not in s, "already patched"
a1 = "WHEEL_MAX_SPEED = 40.0 "
assert s.count(a1) == 1
s = s.replace(a1, 'WHEEL_MAX_SPEED = float(os.environ.get("XT_WHEEL_W", "") or 40.0) ', 1)
a2 = "    sim_dt = model.opt.timestep\n    decimation = max(1, int(round(rt.policy_dt / sim_dt)))\n"
assert s.count(a2) == 1
s = s.replace(a2,
              '    _ww = float(os.environ.get("XT_WHEEL_W", "") or 0.0)   # obj5: actual max wheel speed -> wheel joint damping\n'
              "    if _ww > 0:\n"
              "        model.dof_damping[np.asarray(idx.dof_idx, dtype=int)[np.asarray(WHEEL_COLS)]] = (14.0 * (1.0 - _ww / 45.0) - 0.2) / _ww\n"
              + a2, 1)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)

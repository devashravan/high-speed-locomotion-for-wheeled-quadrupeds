"""eval_obj4.py (4 Dec, drift fix oracle check): XT_ORACLE="dxf_mm,dxr_mm,t_start_s,dur_s" adds a stance shift to the leg
targets (front wheels dxf mm forward, rear wheels dxr mm forward, default-pose leg Jacobian as in obj3/stance.py) while
t_start <= profile time < t_start + dur. The policy does not see it (its last-action input is unchanged). Off unless set.
Usage: python patch_oracle.py <eval_obj4.py>"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
assert "XT_ORACLE" not in s, "already patched"
a1 = '_XT_LAT_SCRIPT = tuple(float(v) for v in os.environ.get("XT_LAT_SCRIPT", "").split(",") if v)'
assert s.count(a1) == 1
s = s.replace(a1, a1 + '\n_XT_ORACLE = tuple(float(v) for v in os.environ.get("XT_ORACLE", "").split(",") if v)   # obj4 oracle\n#', 1)
a2 = "            clipped_t = np.clip(raw_t, rt.target_lo[act_joint], rt.target_hi[act_joint])\n"
assert s.count(a2) == 1
s = s.replace(a2,
              "            if _XT_ORACLE and _XT_ORACLE[2] <= tp < _XT_ORACLE[2] + _XT_ORACLE[3]:\n"
              "                _f, _r = _XT_ORACLE[0] / 10.0, _XT_ORACLE[1] / 10.0\n"
              "                raw_t = raw_t.copy()\n"
              "                raw_t[[1, 5]] += -0.0287 * _f\n"
              "                raw_t[[2, 6]] += 0.0010 * _f\n"
              "                raw_t[[9, 13]] += -0.0197 * _r\n"
              "                raw_t[[10, 14]] += -0.0155 * _r\n" + a2)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)

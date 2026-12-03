"""eval_obj4.py (4 Dec, drift fix step 1): scripted actuator delay. Off unless XT_LAT_SCRIPT is set:
  XT_LAT_SCRIPT="base_ms,jump_ms,t0_s,hold_s"  delay = jump_ms while t0 <= profile time < t0 + hold, else base_ms
(profile time = time after the settle phase, as in --cmd-schedule). Overrides --latency-ms and XT_LAT_TAU_MS.
Usage: python patch_script_delay.py <eval_obj4.py>"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
assert "XT_LAT_SCRIPT" not in s, "already patched"
reps = [
    ('_XT_OBS_LAG_P = float(os.environ.get("XT_OBS_LAG_P", "0"))',
     '_XT_OBS_LAG_P = float(os.environ.get("XT_OBS_LAG_P", "0"))\n'
     '_XT_LAT_SCRIPT = tuple(float(v) for v in os.environ.get("XT_LAT_SCRIPT", "").split(",") if v)   # obj4 replay'),
    ("            if _XT_LAT_TAU > 0 and case.latency_ms[1] > case.latency_ms[0]:\n",
     "            if _XT_LAT_SCRIPT:\n"
     "                _b, _j, _t0, _h = _XT_LAT_SCRIPT\n"
     "                lag_ms = _j if _t0 <= tp < _t0 + _h else _b\n"
     "            elif _XT_LAT_TAU > 0 and case.latency_ms[1] > case.latency_ms[0]:\n"),
]
for a, b in reps:
    assert s.count(a) == 1, ("anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)

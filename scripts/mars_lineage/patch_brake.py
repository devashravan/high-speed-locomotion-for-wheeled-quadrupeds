"""Mars side (28 Nov night; review meet: "For braking, flip the existing curve for now"; open since 26 Nov): opt-in
switch in MY copy of the evaluator's actuator model. With XT_LEG_BRAKE=mirror the measured leg law limits BRAKING torque
by the same curve as motoring (min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), zero from 24.33 rad/s; knee x2 torque at x2
joint speed) instead of the 38.71 plateau. Without the variable nothing changes. The patched text is compiled before it
replaces the file. Idempotent. Usage: patch_brake.py <path to _actuator.py>"""
import os
import py_compile
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "_XT_BRAKE_MIRROR" in s:
    print("already patched (brake)")
    raise SystemExit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)


rep("import numpy as np\n",
    "import numpy as np\n\n"
    "import os as _os\n"
    "_XT_BRAKE_MIRROR = _os.environ.get(\"XT_LEG_BRAKE\", \"\") == \"mirror\"\n"
    "if _XT_BRAKE_MIRROR:\n"
    "    print(\"[INFO] XT_LEG_BRAKE=mirror: leg braking limited by the motoring curve\", flush=True)\n")
rep("            brake = MEASURED_LEG_PLATEAU * self.gear[m] * scale\n",
    "            brake = MEASURED_LEG_PLATEAU * self.gear[m] * scale\n"
    "            if _XT_BRAKE_MIRROR:\n"
    "                brake = drive\n")
_old2 = "            brake = MEASURED_LEG_PLATEAU * self.gear[j] * scale\n"
if s.count(_old2) == 1:                                     # per-joint variant, only in some copies of the file
    rep(_old2, _old2 + "            if _XT_BRAKE_MIRROR:\n                brake = drive\n")
assert s.count("MEASURED_LEG_PLATEAU * self.gear[") == s.count("brake = drive"), "an unpatched braking line is left"
tmp = p + ".brake_tmp.py"
open(tmp, "w", encoding="utf-8", newline="").write(s)
py_compile.compile(tmp, doraise=True)
if not os.path.exists(p + ".pre_brake"):
    open(p + ".pre_brake", "w", encoding="utf-8", newline="").write(open(p, encoding="utf-8").read())
os.replace(tmp, p)
print("patched (brake)")

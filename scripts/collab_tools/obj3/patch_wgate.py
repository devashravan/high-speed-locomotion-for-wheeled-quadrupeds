"""stance.py + spanel3.py (autopilot 3 Dec): wheel-speed gate w_on (rule only once the wheels have nearly stopped)."""
import os
H = os.path.dirname(os.path.abspath(__file__))
fs = os.path.join(H, "stance.py")
s = open(fs, encoding="utf-8").read()
reps = [
    ("Usage: python stance.py <in_jit> <out_jit> kappa h_ref cap dx_f dx_r v_off",
     "Wheel gate (autopilot 3 Dec, after braking pitch got worse): with w_on > 0 the gate is also multiplied by\n"
     "  clamp((w_on + 2 - mean |wheel speed|) / 2, 0, 1), wheel speed (rad/s) from the policy's own joint-velocity input\n"
     "  (term at 25 h, newest frame, scale 0.05), so the rule only acts once the wheels have nearly stopped. 0 = off.\n"
     "Usage: python stance.py <in_jit> <out_jit> kappa h_ref cap dx_f dx_r v_off [w_on]"),
    ("dx_f: float, dx_r: float, v_off: float):", "dx_f: float, dx_r: float, v_off: float, w_on: float = 0.0):"),
    ("        self.v_off = v_off\n", "        self.v_off = v_off\n        self.w_on = w_on\n"),
    ("        g = gv * gs\n",
     "        g = gv * gs\n"
     "        if self.w_on > 0.0:\n"
     "            wv = x[:, 25 * h + 16 * (h - 1):25 * h + 16 * h][:, 3::4].abs().mean(1, keepdim=True) / 0.05\n"
     "            g = g * torch.clamp((self.w_on + 2.0 - wv) / 2.0, 0.0, 1.0)\n"),
    ("    k = [float(v) for v in sys.argv[3:9]]", "    k = [float(v) for v in sys.argv[3:10]]"),
    ('dict(zip("kappa h_ref cap dx_f dx_r v_off".split(), k))', 'dict(zip("kappa h_ref cap dx_f dx_r v_off w_on".split(), k))'),
]
for a, b in reps:
    assert s.count(a) == 1, a[:50]
    s = s.replace(a, b)
open(fs, "w", encoding="utf-8", newline="\n").write(s)
fp = os.path.join(H, "spanel3.py")
p = open(fp, encoding="utf-8").read()
a1 = 'KNOBS = ("kappa", "h_ref", "cap", "dx_f", "dx_r", "v_off")'
a2 = 'OFF = dict(kappa=0.0, h_ref=0.0, cap=0.1, dx_f=0.0, dx_r=0.0, v_off=3.5)'
assert p.count(a1) == 1 and p.count(a2) == 1
p = p.replace(a1, 'KNOBS = ("kappa", "h_ref", "cap", "dx_f", "dx_r", "v_off", "w_on")')
p = p.replace(a2, 'OFF = dict(kappa=0.0, h_ref=0.0, cap=0.1, dx_f=0.0, dx_r=0.0, v_off=3.5, w_on=0.0)')
open(fp, "w", encoding="utf-8", newline="\n").write(p)
print("patched")

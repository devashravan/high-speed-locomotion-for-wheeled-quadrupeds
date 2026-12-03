"""smooth.py + spanel.py (3 Dec): release gate jr / jw (limits fade out on a roll / pitch-rate jolt)."""
import os
H = os.path.dirname(os.path.abspath(__file__))
fs = os.path.join(H, "smooth.py")
s = open(fs, encoding="utf-8").read()
reps = [
    ("  g      gate: 0 = always on; 1 = on only at high commands, weight ramps 0 -> 1 between command vx 4.5 and 5.5\n",
     "  g      gate: 0 = always on; 1 = on only at high commands, weight ramps 0 -> 1 between command vx 4.5 and 5.5\n"
     "  jr, jw release (3 Dec, after the obstacle failure): the limits fade out when the largest |roll rate| or |pitch rate|\n"
     "         in the policy's own gyro history (h frames, 0.12 s) exceeds jr deg/s, fully off at jr + jw. Off: jr 1e6.\n"),
    ('Usage: python smooth.py <in_jit> <out_jit> alpha r_fc r_rc r_th e_ca e_th g"""',
     'Usage: python smooth.py <in_jit> <out_jit> alpha r_fc r_rc r_th e_ca e_th g [jr jw]"""'),
    ("e_ca: float, e_th: float, g: float):",
     "e_ca: float, e_th: float, g: float,\n                 jr: float = 1e6, jw: float = 50.0):"),
    ("        self.g = g\n", "        self.g = g\n        self.jr = jr\n        self.jw = jw\n"),
    ("            a = a0 + w * (a - a0)\n",
     "            a = a0 + w * (a - a0)\n"
     "        if self.jr < 1e5:\n"
     "            gy = x[:, 3 * h:6 * h].reshape(x.shape[0], 3, h)          # term-major: (x, y, z) each over h frames\n"
     "            rate = torch.amax(torch.abs(gy[:, 0:2, :]), dim=(1, 2)) / 0.25 * 57.29578   # deg/s, roll / pitch\n"
     "            rel = torch.clamp((rate - self.jr) / self.jw, 0.0, 1.0).unsqueeze(1)\n"
     "            a = a + rel * (a0 - a)\n"),
    ("    k = [float(v) for v in sys.argv[3:10]]", "    k = [float(v) for v in sys.argv[3:12]]"),
    ('    print("saved", sys.argv[2], dict(zip("alpha r_fc r_rc r_th e_ca e_th g".split(), k)))',
     '    print("saved", sys.argv[2], dict(zip("alpha r_fc r_rc r_th e_ca e_th g jr jw".split(), k)))'),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(fs, "w", encoding="utf-8", newline="\n").write(s)
fp = os.path.join(H, "spanel.py")
p = open(fp, encoding="utf-8").read()
a1 = 'KNOBS = ("alpha", "r_fc", "r_rc", "r_th", "e_ca", "e_th", "g")'
a2 = 'OFF = dict(alpha=1.0, r_fc=1000.0, r_rc=1000.0, r_th=1000.0, e_ca=1000.0, e_th=1000.0, g=0.0)'
assert p.count(a1) == 1 and p.count(a2) == 1
p = p.replace(a1, 'KNOBS = ("alpha", "r_fc", "r_rc", "r_th", "e_ca", "e_th", "g", "jr", "jw")')
p = p.replace(a2, 'OFF = dict(alpha=1.0, r_fc=1000.0, r_rc=1000.0, r_th=1000.0, e_ca=1000.0, e_th=1000.0, g=0.0, jr=1e6, jw=50.0)')
open(fp, "w", encoding="utf-8", newline="\n").write(p)
print("patched")

"""One-off (26 Nov): add the wc option (share of the real command W3B sees under G) to turn_teacher.py."""
p = r"D:\inter iit\collab\tools\turn_teacher.py"
s = open(p, encoding="utf-8").read()
if "self.wc" in s:
    raise SystemExit("already patched")
rep = [
    ("def __init__(self, base, T: float, sw: float, h: float, k: float, kb: float, wd: float):",
     "def __init__(self, base, T: float, sw: float, h: float, k: float, kb: float, wd: float, wc: float = 0.0):"),
    ("        self.T, self.sw, self.h, self.k, self.kb, self.wd = T, sw, h, k, kb, wd\n",
     "        self.T, self.sw, self.h, self.k, self.kb, self.wd, self.wc = T, sw, h, k, kb, wd, wc\n"),
    ("        xb[:, 0:18] = x[:, 0:18] * (1.0 - g)\n",
     "        xb[:, 0:18] = x[:, 0:18] * (1.0 - g + g * self.wc)\n"),
    ("    T, sw, h, k, kb, wd = (float(s) for s in sys.argv[3:9])\n",
     "    T, sw, h, k, kb, wd = (float(s) for s in sys.argv[3:9])\n    wc = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0\n"),
    ("m = torch.jit.script(TurnTeacher(base, T, sw, h, k, kb, wd))",
     "m = torch.jit.script(TurnTeacher(base, T, sw, h, k, kb, wd, wc))"),
    ("Usage: turn_teacher.py <in_jit> <out_jit> T sw h k kb wheel_damp",
     "Usage: turn_teacher.py <in_jit> <out_jit> T sw h k kb wheel_damp [wc]\n"
     "  wc: share of the real command W3B sees under G (0: zero command, it stands and holds heading; 1: the real\n"
     "  command, its own skid-turn supplies the yaw torque while the offsets lift and replace the wheels)"),
]
for a, b in rep:
    assert a in s, a
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

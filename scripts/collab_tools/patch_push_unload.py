"""One-off (26 Nov): generalise push_teacher.py with a lift component az (early unloading) and a pulse window [u0, u1].
Slip audit: the rear wheels slide FORWARD over the ground at +1.3-1.5 m/s while down (65-70 % of the time) = braking."""
p = r"D:\inter iit\collab\tools\push_teacher.py"
s = open(p, encoding="utf-8").read()
rep = [
    ("def __init__(self, base, ax: float, mode: int, legs: List[float], gov: float, jcap: float):",
     "def __init__(self, base, ax: float, mode: int, legs: List[float], gov: float, jcap: float, az: float = 0.0,\n"
     "                 u0: float = 0.35, u1: float = 0.90):"),
    ("        self.ax, self.mode, self.gov, self.jcap = ax, mode, gov, jcap\n",
     "        self.ax, self.mode, self.gov, self.jcap = ax, mode, gov, jcap\n        self.az, self.u0, self.u1 = az, u0, u1\n"),
    ("            if not bool(((u >= 0.35) & (u <= 0.90)).item()):", "            if not bool(((u >= self.u0) & (u <= self.u1)).item()):"),
    ("            b = torch.sin(3.14159265 * (u - 0.35) / 0.55) ** 2\n            dx = -self.ax * b * g\n",
     "            b = torch.sin(3.14159265 * (u - self.u0) / (self.u1 - self.u0)) ** 2\n            dx = -self.ax * b * g\n"
     "            dz = self.az * b * g\n"),
    ("                y1, y2 = d * dx / det, -bb * dx / det", "                y1, y2 = (d * dx - bb * dz) / det, (-bb * dx + p * dz) / det"),
    ("    m = torch.jit.script(PushTeacher(base, ax, mode, legs, gov, jcap))",
     "    az = float(sys.argv[8]) / 1000.0 if len(sys.argv) > 8 else 0.0\n"
     "    u0 = float(sys.argv[9]) if len(sys.argv) > 9 else 0.35\n"
     "    u1 = float(sys.argv[10]) if len(sys.argv) > 10 else 0.90\n"
     "    m = torch.jit.script(PushTeacher(base, ax, mode, legs, gov, jcap, az, u0, u1))"),
]
for a, b in rep:
    assert a in s, a
    s = s.replace(a, b)
s = s.replace("Usage: push_teacher.py <in_jit> <out_jit> ax_mm mode legs(1111 = FL FR RL RR) gov [jcap]",
              "Usage: push_teacher.py <in_jit> <out_jit> ax_mm mode legs(1111 = FL FR RL RR) gov [jcap az_mm u0 u1]\n"
              "  az > 0 lifts the wheel (early unloading; use mode 1, the Jacobian, for any az)")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

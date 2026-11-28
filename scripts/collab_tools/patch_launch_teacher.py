"""One-off patch (25 Nov): gain options (kp, cap, zcap) and a combined 'both' mode (front-forward + pitch feedback)."""
p = r"D:\inter iit\collab\tools\launch_teacher.py"
s = open(p, encoding="utf-8").read()
s = s.replace("    def __init__(self, base, mode: int, ramp_t: float):",
              "    def __init__(self, base, mode: int, ramp_t: float, kp: float = 0.35, cap_deg: float = 4.0, "
              "zcap: float = 0.015):", 1)
s = s.replace("        self.ramp_t = ramp_t\n",
              "        self.ramp_t = ramp_t\n        self.kp, self.cap, self.zcap = kp, math.radians(cap_deg), zcap\n", 1)
s = s.replace("        if self.mode == 2:\n", "        if self.mode == 2 or self.mode == 4:\n", 1)
s = s.replace("            dth = torch.clamp(0.35 * e + 0.04 * rate, 0.0, math.radians(4.0))",
              "            dth = torch.clamp(self.kp * e + 0.04 * rate, 0.0, self.cap)", 1)
i, j = s.index("            if self.mode == 1:\n"), s.index("        self.dq.add_(")
new_loop = (
    "            dx = torch.zeros(1)[0]\n"
    "            dz = torch.zeros(1)[0]\n"
    "            if (self.mode == 1 or self.mode == 4) and n < 2:\n"
    "                xw = -self.l1 * torch.sin(t1) - self.l2 * torch.sin(t1 + t2)\n"
    "                dx = torch.clamp(0.4 * torch.clamp(-0.05 - xw, min=0.0), 0.0, 0.03)\n"
    "            if self.mode == 2 or self.mode == 4:\n"
    "                dz = torch.clamp(-dth * self.xhip[n], -self.zcap, self.zcap)\n"
    "            st = self.jac_step(t1, t2, dx, dz)\n"
    "            target[2 * n] = g * st[0]\n"
    "            target[2 * n + 1] = g * st[1]\n")
s = s[:i] + new_loop + s[j:]
s = s.replace("    T = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0\n",
              "    T = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0\n"
              "    kp, cap, zc = (float(v) for v in (sys.argv[5:8] if len(sys.argv) > 7 else (0.35, 4.0, 0.015)))\n", 1)
s = s.replace('LaunchTeacher(base, {"none": 0, "fwd": 1, "pitch": 2, "ramp": 3}[mode], T)',
              'LaunchTeacher(base, {"none": 0, "fwd": 1, "pitch": 2, "ramp": 3, "both": 4}[mode], T, kp, cap, zc)', 1)
s = s.replace('print(f"saved {dst} mode {mode} T {T} |', 'print(f"saved {dst} mode {mode} T {T} kp {kp} cap {cap} zcap {zc} |', 1)
open(p, "w", encoding="utf-8").write(s)
print("patched", s.count("self.mode == 4"), "mode-4 checks")

"""One-off patch (26 Nov, W3B-2): make the front-forward boundary / gain / cap of launch_teacher.py parameters
(xmin, kx, dxmax; defaults -0.05, 0.4, 0.03 = previous behaviour)."""
p = r"D:\inter iit\collab\tools\launch_teacher.py"
s = open(p, encoding="utf-8").read()
s = s.replace("zcap: float = 0.015):", "zcap: float = 0.015, xmin: float = -0.05, kx: float = 0.4, dxmax: float = 0.03):", 1)
s = s.replace("        self.kp, self.cap, self.zcap = kp, math.radians(cap_deg), zcap\n",
              "        self.kp, self.cap, self.zcap = kp, math.radians(cap_deg), zcap\n"
              "        self.xmin, self.kx, self.dxmax = xmin, kx, dxmax\n", 1)
s = s.replace("dx = torch.clamp(0.4 * torch.clamp(-0.05 - xw, min=0.0), 0.0, 0.03)",
              "dx = torch.clamp(self.kx * torch.clamp(self.xmin - xw, min=0.0), 0.0, self.dxmax)", 1)
open(p, "w", encoding="utf-8").write(s)
print("xmin uses:", s.count("self.xmin"))

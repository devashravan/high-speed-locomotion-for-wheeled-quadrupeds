p = "bturn.py"
s = open(p, encoding="utf-8").read()
old = "gy_s = torch.stack([gy[:, :, 0], gy[:, :, 1], gy[:, :, 2] - 0.25 * self.ks * wt], dim=2).reshape(n, 3 * h)"
assert old in s
new = ("sh = wt\n"
       "        if self.ge > 0.0:\n"
       "            # the base is shown at most GE rad/s of yaw-rate error (a step in the yaw command made it react to the whole\n"
       "            # target at once: 13-17 deg roll in the first 0.1 s)\n"
       "            sh = wmeas + (wt - wmeas).clamp(-self.ge, self.ge)\n"
       "            sh = torch.where(wt.abs() > 1e-6, sh, torch.zeros_like(sh))\n"
       "        gy_s = torch.stack([gy[:, :, 0], gy[:, :, 1], gy[:, :, 2] - 0.25 * self.ks * sh], dim=2).reshape(n, 3 * h)")
s = s.replace(old, new)
s = s.replace("        self.y0, self.y1 = 0.0, 0.0\n", "        self.y0, self.y1 = 0.0, 0.0\n        self.ge = 0.0\n", 1)
s = s.replace('"cc0", "cc1", "w0", "w1"):', '"cc0", "cc1", "w0", "w1", "ge"):')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

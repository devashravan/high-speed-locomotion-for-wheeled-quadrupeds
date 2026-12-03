"""Patch (3 Dec, plan 223 step 2d): counter-steering inside the incline gate.
  ys=K   the yaw command the policy SEES becomes cmd_wz - K x (measured yaw rate - cmd_wz) on every frame
         (the policy steers against the turn with its own yaw control)
  wd=K:L wheel differential: left wheels + K x e / 2, right wheels - K x e / 2 (rad/s of wheel target), e = measured
         yaw rate - cmd_wz, limited to +-L rad/s total difference (a left turn, e > 0, speeds the left wheels up)"""
p = r"D:\inter iit\collab\slopes_m17\vbias.py"
s = open(p, encoding="utf-8").read()
reps = [
    ("        self.b25 = 0.0       # > 0: bias at a 25 deg incline, linear from b at the ramp end (0 = b everywhere)\n",
     "        self.b25 = 0.0       # > 0: bias at a 25 deg incline, linear from b at the ramp end (0 = b everywhere)\n"
     "        self.ys = 0.0        # counter-steer gain on the shown yaw command (0 = off)\n"
     "        self.wdk, self.wdl = 0.0, 0.0   # wheel differential gain (rad/s per rad/s) and limit (rad/s); 0 = off\n"),
    ("        add = bb * g\n",
     "        add = bb * g\n"
     "        wbs = 3 * h\n"
     "        wz3 = (x[:, wbs + 3 * (h - 3) + 2] + x[:, wbs + 3 * (h - 2) + 2] + x[:, wbs + 3 * (h - 1) + 2]) / (3.0 * 0.25)\n"
     "        e_w = wz3 - x[:, 3 * (h - 1) + 2]\n"
     "        if self.ys > 0.0:\n"
     "            cwz = x[:, 2:3 * h:3] - (self.ys * e_w * g).unsqueeze(1)\n"
     "            x = torch.cat([torch.stack([x[:, 0:3 * h:3], x[:, 1:3 * h:3], cwz], dim=2).reshape(x.shape[0], 3 * h),\n"
     "                           x[:, 3 * h:]], dim=1)\n"),
    ("        if self.wsym == 1:\n",
     "        if self.wdk > 0.0:\n"
     "            dlt = (self.wdk * e_w).clamp(-self.wdl, self.wdl) * g / 5.0       # action units (target = 5 x action)\n"
     "            sgn = torch.tensor([0.5, -0.5, 0.5, -0.5], device=x.device, dtype=x.dtype)   # FL, FR, RL, RR\n"
     "            w3 = out[:, 3::4] + dlt.unsqueeze(1) * sgn.unsqueeze(0)\n"
     "            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], w3], dim=2).reshape(n, 16)\n"
     "        if self.wsym == 1:\n"),
    ('    m.b25 = float(kv.get("b25", 0.0))\n',
     '    m.b25 = float(kv.get("b25", 0.0))\n'
     '    m.ys = float(kv.get("ys", 0.0))\n'
     '    if "wd" in kv:\n'
     '        m.wdk, m.wdl = (float(v) for v in kv["wd"].split(":"))\n'),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)

q = r"D:\inter iit\collab\slopes_m17\opt\panel.py"
s = open(q, encoding="utf-8").read()
a = '''    if th.get("b25", 0.0):
        sp += f",b25={th['b25']:g}"'''
b = a + '''
    if th.get("ys", 0.0):
        sp += f",ys={th['ys']:g}"
    if th.get("wdk", 0.0):
        sp += f",wd={th['wdk']:g}:{th['wdl']:g}"'''
assert s.count(a) == 1
s = s.replace(a, b)
open(q, "w", encoding="utf-8", newline="\n").write(s)

u = r"D:\inter iit\collab\slopes_m17\opt\uphill.py"
s = open(u, encoding="utf-8").read()
a = '''        if "yf" in kv:
            th["yf0"], th["yf1"] = (float(x) for x in kv["yf"].split(":"))'''
b = a + '''
        if "ys" in kv:
            th["ys"] = float(kv["ys"])
        if "wd" in kv:
            th["wdk"], th["wdl"] = (float(x) for x in kv["wd"].split(":"))'''
assert s.count(a) == 1
s = s.replace(a, b)
open(u, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

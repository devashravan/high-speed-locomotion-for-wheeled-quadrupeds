"""Patch (3 Dec, plan 223 step 1): diagnostic / fix options for vbias.py.
  wsym=1   inside the gate, each axle's left and right wheel targets are set to their mean (no steering by wheels)
  yf=E0:E1 yaw guard: the bias fades out as |measured yaw rate - yaw command| (mean of the newest 3 frames) goes
           from E0 to E1 rad/s (0 = off)
  b25=B    bias at 25 deg incline (sin 0.423); between the ramp end and 25 deg the bias goes linearly from b to B
           (0 = off, b everywhere)"""
p = r"D:\inter iit\collab\slopes_m17\vbias.py"
s = open(p, encoding="utf-8").read()
reps = [
    ("        self.wcap = 0.0      # > 0: wheel speed target limited to wcap rad/s inside the gate (wheel target = 5 x action)\n",
     "        self.wcap = 0.0      # > 0: wheel speed target limited to wcap rad/s inside the gate (wheel target = 5 x action)\n"
     "        self.wsym = 0        # 1: inside the gate, left / right wheel targets of each axle set to their mean\n"
     "        self.yf0, self.yf1 = 0.0, 0.0   # yaw guard: bias fades out between these yaw-rate errors (rad/s); 0 = off\n"
     "        self.b25 = 0.0       # > 0: bias at a 25 deg incline, linear from b at the ramp end (0 = b everywhere)\n"),
    ("        add = self.b * g\n",
     "        bb = torch.full_like(gx, self.b)\n"
     "        if self.b25 > 0.0:\n"
     "            f25 = ((-gx - self.s1) / (0.4226 - self.s1)).clamp(0.0, 1.0)\n"
     "            bb = self.b + f25 * (self.b25 - self.b)\n"
     "        if self.yf1 > 0.0:\n"
     "            wb = 3 * h\n"
     "            wzm = (x[:, wb + 3 * (h - 3) + 2] + x[:, wb + 3 * (h - 2) + 2] + x[:, wb + 3 * (h - 1) + 2]) / (3.0 * 0.25)\n"
     "            err = (wzm - x[:, 3 * (h - 1) + 2]).abs()\n"
     "            g = g * ((self.yf1 - err) / (self.yf1 - self.yf0)).clamp(0.0, 1.0)\n"
     "        add = bb * g\n"),
    ("        if self.wcap > 0.0:\n            lim = self.wcap / 5.0\n",
     "        if self.wsym == 1:\n"
     "            wl = out[:, 3::4]\n"
     "            fm = 0.5 * (wl[:, 0] + wl[:, 1])\n"
     "            rm = 0.5 * (wl[:, 2] + wl[:, 3])\n"
     "            ws = torch.stack([fm, fm, rm, rm], dim=1)\n"
     "            w2 = wl + g.unsqueeze(1) * (ws - wl)\n"
     "            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], w2], dim=2).reshape(n, 16)\n"
     "        if self.wcap > 0.0:\n            lim = self.wcap / 5.0\n"),
    ('    m.wcap = float(kv.get("wcap", 0.0))\n',
     '    m.wcap = float(kv.get("wcap", 0.0))\n'
     '    m.wsym = int(float(kv.get("wsym", 0)))\n'
     '    if "yf" in kv:\n'
     '        m.yf0, m.yf1 = (float(v) for v in kv["yf"].split(":"))\n'
     '        assert 0.0 <= m.yf0 < m.yf1\n'
     '    m.b25 = float(kv.get("b25", 0.0))\n'),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

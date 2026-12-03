"""One-off patch (3 Dec): add ih (history incline gate) and wcap (wheel target clamp in the gate) to vbias.py."""
import shutil

p = r"D:\inter iit\collab\slopes_m17\vbias.py"
shutil.copy(p, p.replace("vbias.py", "vbias_v1_backup.py"))
s = open(p, encoding="utf-8").read()
reps = [
    ("        self.wm = 0.0\n\n    def _mean",
     "        self.wm = 0.0\n"
     "        self.ih = 0          # 1 = incline from the SMALLEST nose-up tilt over the whole history (ignores block-edge pitch)\n"
     "        self.wcap = 0.0      # > 0: wheel speed target limited to wcap rad/s inside the gate (wheel target = 5 x action)\n"
     "\n    def _mean"),
    ("        gx = x[:, 6 * h + 3 * (h - 1)]\n",
     "        if self.ih == 1:\n"
     "            gx = torch.amax(x[:, 6 * h:9 * h:3], dim=1)       # largest gx = smallest nose-up incline over the frames\n"
     "        else:\n"
     "            gx = x[:, 6 * h + 3 * (h - 1)]\n"),
    ("            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], wt], dim=2).reshape(n, 16)\n        return out\n",
     "            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], wt], dim=2).reshape(n, 16)\n"
     "        if self.wcap > 0.0:\n"
     "            lim = self.wcap / 5.0\n"
     "            w0 = out[:, 3::4]\n"
     "            w1 = w0 + g.unsqueeze(1) * (w0.clamp(-lim, lim) - w0)\n"
     "            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], w1], dim=2).reshape(n, 16)\n"
     "        return out\n"),
    ('    m.wm = float(kv.get("wm", 0.0))\n',
     '    m.wm = float(kv.get("wm", 0.0))\n'
     '    m.ih = int(float(kv.get("ih", 0)))\n'
     '    m.wcap = float(kv.get("wcap", 0.0))\n'
     '    assert m.ih in (0, 1) and (m.wcap == 0.0 or 30.0 <= m.wcap <= 45.0)\n'),
    ('    print("max action change at 15 deg, command 7:", float((sm(x) - p(x)).abs().max()))\n',
     '    print("max action change at 15 deg, command 7:", float((sm(x) - p(x)).abs().max()))\n'
     '    if m.ih == 1:\n'
     '        x2 = x.clone()\n'
     '        x2[:, 36:51:3] = 0.0          # nose-up in the newest frame only (a block edge)\n'
     '        print("  nose-up in the newest frame only: max change", float((sm(x2) - p(x2)).abs().max()), "(0 expected)")\n'),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

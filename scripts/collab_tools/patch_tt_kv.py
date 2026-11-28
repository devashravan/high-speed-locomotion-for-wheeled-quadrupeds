"""One-off (26 Nov): drift feedback for turn_teacher.py. Under G, W3B is told (-kv vx_f, -kv vy_f, wc wz) in every command
frame, vx_f / vy_f = 0.2 s EMA of W3B's own estimator output (body velocity): its velocity tracking cancels the walk-off."""
p = r"D:\inter iit\collab\tools\turn_teacher.py"
s = open(p, encoding="utf-8").read()
if "self.kv" in s:
    raise SystemExit("already patched")
rep = [
    ("kb: float, wd: float, wc: float = 0.0):", "kb: float, wd: float, wc: float = 0.0, kv: float = 0.0):"),
    ("        self.dt, self.ramp = 0.02, 0.4\n",
     "        self.dt, self.ramp = 0.02, 0.4\n        self.kv = kv\n"
     "        self.slices: List[List[int]] = [[int(a), int(b)] for a, b in base.slices]\n"
     "        self.register_buffer(\"vf\", torch.zeros(2))\n"),
    ("        xb = x.clone()\n        xb[:, 0:18] = x[:, 0:18] * (1.0 - g + g * self.wc)\n",
     "        xb = x.clone()\n        xb[:, 0:18] = x[:, 0:18] * (1.0 - g + g * self.wc)\n"
     "        if self.kv > 0.0 and bool((g > 0.5).item()):\n"
     "            parts: List[torch.Tensor] = []\n"
     "            for ab in self.slices:\n"
     "                parts.append(x[:, ab[0]:ab[1]])\n"
     "            vh = self.base.estimator(torch.cat(parts, -1))[0, 0:2]\n"
     "            self.vf.add_(0.0952 * (vh - self.vf))\n"
     "            for f in range(6):\n"
     "                xb[0, 3 * f] = -self.kv * self.vf[0]\n"
     "                xb[0, 3 * f + 1] = -self.kv * self.vf[1]\n"
     "        elif not bool((g > 0.5).item()):\n"
     "            self.vf.zero_()\n"),
    ("    wc = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0\n",
     "    wc = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0\n    kv = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0\n"),
    ("TurnTeacher(base, T, sw, h, k, kb, wd, wc))", "TurnTeacher(base, T, sw, h, k, kb, wd, wc, kv))"),
    ("T sw h k kb wheel_damp [wc]\n", "T sw h k kb wheel_damp [wc] [kv]\n"
     "  kv: drift feedback, W3B is told (-kv vx_f, -kv vy_f) from its own estimator (0.2 s EMA)\n"),
]
for a, b in rep:
    assert a in s, a
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

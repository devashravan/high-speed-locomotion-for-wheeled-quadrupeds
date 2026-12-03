"""One-off edit (1 Dec): forward-command cap inside a hard turn (bturn.py); yaw / sideways scale in the carried frame (gshift.py)."""
p = "bturn.py"
s = open(p, encoding="utf-8").read()
if "self.cc1" not in s:
    old = "        v = 0.97 * cx.clamp(min=1.0)\n        wt = g * torch.sign(cw) * torch.minimum(cw.abs(), self.a / v)    # (n, h) target yaw rate of the frame\n"
    new = ("        # forward cap inside a hard turn: the sprint gait cannot turn (X4: (6.5, 0, 0.5) -> 3.44 m/s, 0.58 rad/s), the\n"
           "        # 5 m/s trot can (4.24, 0.52); so the base is shown at most CC1 m/s once the yaw command reaches W1\n"
           "        cxs = torch.minimum(cx, self.cc0 - (self.cc0 - self.cc1) * g * ((cw.abs() - self.w0) / (self.w1 - self.w0)).clamp(0.0, 1.0))\n"
           "        v = 0.97 * cxs.clamp(min=1.0)\n"
           "        wt = g * torch.sign(cw) * torch.minimum(cw.abs(), self.a / v)    # (n, h) target yaw rate of the frame\n")
    assert old in s
    s = s.replace(old, new)
    old = "cmd_s = torch.stack([cx, cy * (1.0 - g * self.hy) + self.ksy * v * wt, cw * (1.0 - g * self.kh)], dim=2).reshape(n, 3 * h)"
    assert old in s
    s = s.replace(old, "cmd_s = torch.stack([cxs, cy * (1.0 - g * self.hy) + self.ksy * v * wt, cw * (1.0 - g * self.kh)], dim=2).reshape(n, 3 * h)")
    s = s.replace("        self.y0, self.y1 = 0.0, 0.0\n", "        self.y0, self.y1 = 0.0, 0.0\n        self.cc0, self.cc1, self.w0, self.w1 = 100.0, 100.0, 0.2, 0.45\n", 1)
    s = s.replace('"sl", "tl", "hy", "kc", "hmax", "ksy"):', '"sl", "tl", "hy", "kc", "hmax", "ksy", "cc0", "cc1", "w0", "w1"):')
    s = s.replace("A (m/s2) caps the lateral acceleration v x w that is asked for.",
                  "A (m/s2) caps the lateral acceleration v x w that is asked for.\ncc0 / cc1 / w0 / w1: the forward command shown to the base is at most CC0 -> CC1 as the yaw command goes W0 -> W1.")
    assert "self.cc0, self.cc1" in s and '"cc0", "cc1"' in s
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("bturn.py patched")

p = "gshift.py"
s = open(p, encoding="utf-8").read()
if "self.kcw" not in s:
    old = "        cmd_s = torch.stack([cxs, cy, cw], dim=2).reshape(n, 3 * h)\n"
    assert old in s
    s = s.replace(old, "        # carried, the base turns / side-steps 10-25 % more than on the spot: it is shown that much less\n"
                       "        cmd_s = torch.stack([cxs, cy * (1.0 - b * (1.0 - self.kcy)), cw * (1.0 - b * (1.0 - self.kcw))], dim=2).reshape(n, 3 * h)\n")
    s = s.replace("        self.kb = 0.0\n", "        self.kb = 0.0\n        self.kcw, self.kcy = 1.0, 1.0\n", 1)
    s = s.replace('    m.kb = float(kv.get("kb", 0.0))\n', '    m.kb = float(kv.get("kb", 0.0))\n    m.kcw = float(kv.get("kcw", 1.0))\n    m.kcy = float(kv.get("kcy", 1.0))\n')
    assert "self.kcw, self.kcy = 1.0, 1.0" in s and 'kv.get("kcw"' in s
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("gshift.py patched")

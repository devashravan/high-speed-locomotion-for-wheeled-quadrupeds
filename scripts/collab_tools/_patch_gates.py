"""One-off edit (1 Dec): small-command gates in bturn.py / deltalat.py and the sideways cap for the donor."""
p = "bturn.py"
s = open(p, encoding="utf-8").read()
if "self.y1 > self.y0" not in s:
    s = s.replace("        g = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)\n        v = 0.97 * cx.clamp(min=1.0)",
                  "        g = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)\n        if self.y1 > self.y0:\n"
                  "            g = g * ((cw.abs() - self.y0) / (self.y1 - self.y0)).clamp(0.0, 1.0)\n        v = 0.97 * cx.clamp(min=1.0)")
    assert "self.y1 > self.y0" in s
    s = s.replace("        self.kp = 0.0\n        self.ksy = 0.0\n", "        self.kp = 0.0\n        self.ksy = 0.0\n        self.y0, self.y1 = 0.0, 0.0\n")
    s = s.replace('    m.c0, m.c1 = (float(v) for v in kv.get("c", "3.6:4.2").split(":"))\n',
                  '    m.c0, m.c1 = (float(v) for v in kv.get("c", "3.6:4.2").split(":"))\n    m.y0, m.y1 = (float(v) for v in kv.get("y", "0:0").split(":"))\n')
    s = s.replace("A (m/s2) caps the lateral acceleration v x w that is asked for.",
                  "A (m/s2) caps the lateral acceleration v x w that is asked for.\ny=Y0:Y1: the whole rule fades in with the size of the yaw command (|cw| Y0 -> Y1), so the small steering corrections of\n"
                  "a dash (line driver: peaks 0.13-0.17 rad/s) stay those of the base.")
    assert "self.y0, self.y1 = 0.0, 0.0" in s and 'kv.get("y", "0:0")' in s
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("bturn.py patched")

p = "deltalat.py"
s = open(p, encoding="utf-8").read()
if "self.ycap" not in s:
    s = s.replace("        g = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)\n",
                  "        g = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)\n        if self.y1 > self.y0:\n"
                  "            g = g * ((cy.abs() - self.y0) / (self.y1 - self.y0)).clamp(0.0, 1.0)\n")
    s = s.replace("        d = self.donor(x) - self.donor(xs)\n",
                  "        cyd = cy.clamp(-self.ycap, self.ycap)                            # the donor never sees more than YCAP sideways\n"
                  "        xd = torch.cat([torch.stack([cx, cyd, cw], dim=2).reshape(n, 3 * h), x[:, 3 * h:]], dim=1)\n"
                  "        d = self.donor(xd) - self.donor(xs)\n")
    s = s.replace("        self.hy, self.hw = 1.0, 0.0\n", "        self.hy, self.hw = 1.0, 0.0\n        self.y0, self.y1 = 0.0, 0.0\n        self.ycap = 10.0\n")
    s = s.replace('    m.k = float(kv.get("k", 1.0))\n',
                  '    m.k = float(kv.get("k", 1.0))\n    m.y0, m.y1 = (float(v) for v in kv.get("y", "0:0").split(":"))\n    m.ycap = float(kv.get("ycap", 10.0))\n')
    s = s.replace('Usage: deltalat.py <m13_jit> <donor_jit> <out_jit> "c=3.6:4.2,k=1,j=hip,ax=y" (ax: y = sideways, w = yaw, yw = both) """',
                  'y=Y0:Y1 fades the rule in with the size of the sideways command; ycap=C: the donor is shown at most C m/s sideways\n'
                  '(p4_track2 at (5, 1, 0) rolls the trunk 17 deg; at 0.5 it is clean).\n'
                  'Usage: deltalat.py <m13_jit> <donor_jit> <out_jit> "c=3.6:4.2,k=1,j=hip,ax=y,y=0.1:0.2,ycap=0.6" (ax: y, w or yw) """')
    assert "self.ycap = 10.0" in s and "xd = torch.cat" in s and 'kv.get("ycap"' in s
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("deltalat.py patched")

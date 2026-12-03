"""One-off patch (3 Dec): history incline gate over the last hk frames (1 = newest only, 6 = whole history).
ih=1 stays accepted and means hk=6. Also teaches panel.py the hk key."""
p = r"D:\inter iit\collab\slopes_m17\vbias.py"
s = open(p, encoding="utf-8").read()
reps = [
    ("        self.ih = 0          # 1 = incline from the SMALLEST nose-up tilt over the whole history (ignores block-edge pitch)\n",
     "        self.ih = 0          # 1 = incline from the SMALLEST nose-up tilt over the whole history (ignores block-edge pitch)\n"
     "        self.hk = 1          # frames used for that minimum (newest hk frames); ih=1 sets hk = 6\n"),
    ("        if self.ih == 1:\n            gx = torch.amax(x[:, 6 * h:9 * h:3], dim=1)       # largest gx = smallest nose-up incline over the frames\n",
     "        if self.hk > 1:\n            gx = torch.amax(x[:, 6 * h + 3 * (h - self.hk):9 * h:3], dim=1)   # largest gx = smallest nose-up incline\n"),
    ('    m.ih = int(float(kv.get("ih", 0)))\n',
     '    m.ih = int(float(kv.get("ih", 0)))\n    m.hk = 6 if m.ih == 1 else int(float(kv.get("hk", 1)))\n    assert 1 <= m.hk <= 6\n'),
    ("    if m.ih == 1:\n        x2 = x.clone()\n",
     "    if m.hk > 1:\n        x2 = x.clone()\n"),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)

q = r"D:\inter iit\collab\slopes_m17\opt\panel.py"
s = open(q, encoding="utf-8").read()
reps = [
    ('''    if th.get("ih", 0):
        sp += ",ih=1"''',
     '''    if th.get("ih", 0):
        sp += ",ih=1"
    if th.get("hk", 1) > 1:
        sp += f",hk={int(th['hk'])}"'''),
    ('''    if th.get("ih", 0):          # smallest incline over the policy's 6-frame history (samples are policy steps)
        inc = np.min(np.stack([np.concatenate([np.full(k, inc[0]), inc[:len(inc) - k]]) for k in range(6)]), axis=0)''',
     '''    hk = 6 if th.get("ih", 0) else int(th.get("hk", 1))
    if hk > 1:                   # smallest incline over the newest hk policy frames (samples are policy steps)
        inc = np.min(np.stack([np.concatenate([np.full(k, inc[0]), inc[:len(inc) - k]]) for k in range(hk)]), axis=0)'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(q, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

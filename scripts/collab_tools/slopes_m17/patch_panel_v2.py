"""One-off patch (3 Dec): panel.spec_of / _gate learn the rule's new options ih (history incline gate) and wcap."""
p = r"D:\inter iit\collab\slopes_m17\opt\panel.py"
s = open(p, encoding="utf-8").read()
reps = [
    ('''    return (f"b={th['b']:.3f},s={th['s0']:.4f}:{th['s0'] + th['ws']:.4f},"
            f"c={th['c0']:.3f}:{th['c0'] + th['wc']:.3f},wm={th['wm']:.3f}")''',
     '''    sp = (f"b={th['b']:.3f},s={th['s0']:.4f}:{th['s0'] + th['ws']:.4f},"
          f"c={th['c0']:.3f}:{th['c0'] + th['wc']:.3f},wm={th['wm']:.3f}")
    if th.get("ih", 0):
        sp += ",ih=1"
    if th.get("wcap", 0.0):
        sp += f",wcap={th['wcap']:g}"
    return sp'''),
    ('''    return ((-np.sin(z["pitch"]) - th["s0"]) / th["ws"]).clip(0, 1) * ((z["cmd_vx"] - th["c0"]) / th["wc"]).clip(0, 1)''',
     '''    inc = -np.sin(z["pitch"])
    if th.get("ih", 0):          # smallest incline over the policy's 6-frame history (samples are policy steps)
        inc = np.min(np.stack([np.concatenate([np.full(k, inc[0]), inc[:len(inc) - k]]) for k in range(6)]), axis=0)
    return ((inc - th["s0"]) / th["ws"]).clip(0, 1) * ((z["cmd_vx"] - th["c0"]) / th["wc"]).clip(0, 1)'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

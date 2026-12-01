"""One-off (1 Dec): football terrain v5 in the LOCAL evaluator copy. Finding (tools/_wheel_coast.py + the ablations in
tools/football_ablate.txt): with MuJoCo's native convex collision a CYLINDER wheel rolling on a heightfield is braked by
the contact model itself (coast-down 1.006 m/s2 against 0.762 on the plane; a perfectly flat heightfield held m14 at
4.06 m/s). With the libccd pipeline (flag nativeccd="disable") the heightfield matches the plane (0.758). The football
track therefore switches that flag off, unless XT_FB_CCD=native. Usage: python _patch_football5.py"""
P = r"D:\inter iit\rith-eval-local\scripts\_track_builder.py"
s = open(P, encoding="utf-8").read()
old = '''        + ("  <asset>\\n" + "\\n".join(hfields) + "\\n  </asset>\\n" if hfields else "") +
'''
new = '''        + ("  <asset>\\n" + "\\n".join(hfields) + "\\n  </asset>\\n" if hfields else "")
        + ('  <option><flag nativeccd="disable"/></option>\\n'
           if hfields and __import__("os").environ.get("XT_FB_CCD", "libccd") != "native" else "") +
'''
assert s.count(old) == 1
s = s.replace(old, new)
compile(s, P, "exec")
open(P, "w", encoding="utf-8").write(s)
print("patched v5")

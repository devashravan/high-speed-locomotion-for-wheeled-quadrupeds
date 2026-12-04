txt = """
- 4 Dec night: m32 @6100 laptop (0 ms): W34 s1 / s2 / s9 knee 34.3 / 34.1 / 34.8, wheel 32.1 / 32.4 / 32.2, gap 291 / 284 /
  291 (seed 9 fixed: m31 237), 100 m 17.74 / 17.66 / 17.62; W33 s1 knee 33.9, WHEEL 39.4 FAIL, gap 236, 17.94; W35 s1 knee
  34.5, wheel 28.2, gap 290, 17.52. No self-contacts.
  W33 s1 dip (gap_where): t 17.31 s, front-left calf -0.77 (nearly straight) with thigh +1.14, rear +1.15 / -1.87 -> 226 mm
  physics rate; p1 of the run 298.6 -> one irregular stride (same signature as m31 seed 9); teacher same seed 294.
  Wheel: the student stays ~8 points above the teacher (32 vs 24 % at W34) and fails at W33. Mechanism (numbers): near
  31-33 rad/s the wheel limit is ~4.5 N.m, the 0.90 cap leaves ~0.45 N.m; the student's wheel copy error ~0.2 action
  units = 1 rad/s target = 0.5 N.m at kd 0.5 -> symmetric error around a hard cap saturates ~half the time. A one-sided
  student hinge (patch_m29 XT_W9_WB, off in m31 / m32) targets exactly this.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

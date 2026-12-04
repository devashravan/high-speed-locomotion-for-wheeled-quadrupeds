txt = """
- 4 Dec night: m30 @6100 laptop (W34 0 ms s1 / s2): peak 6.588 / 6.604, 100 m 17.30 / 17.24 (m26 s1 6.474 / 17.60);
  rules knee 37.5 / 37.6 %, wheel 92.9 / 93.1 % (FAIL, as X6), wheel > 35 rad/s 17.6 / 14.1 %.
  Same-side wheel gap distribution (gap_where.py, dash window, mm, min / p5 / median): m26 288.6-293.6 / 314-316 / 573-575;
  X6 292.7-298.2 / 318-320 / 579-582; xr119 (caps) 283.6-289.2 / 313-314 / 570-572; m30 @6100 281.8-286.8 / 308-310 /
  572. -> the X6 teacher keeps the wheels FURTHER apart than m26; m30's mid-copy mix and the caps shorten the fore-aft
  spacing (median -3 to -10 mm). Min always at front thigh swung back (+1.2-1.3) with the rear knee folded (-2.0).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

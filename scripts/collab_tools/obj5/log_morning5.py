txt = """
- 5 Dec morning: severity sweep (zero5_sv_*.json, W34, cmd 7, 0 failures): vx uneven 2 / 4 / 6 cm, blocks 5 cm: m26 4.49 /
  2.74 / 2.43 / 2.53; m34 4.81 / 2.88 / 2.48 / 2.56; X6 5.09 / 3.84 / 2.80 / 2.86. qprop screen (zero5_qp_*.json, W34):
  de-trigger only (m34d) blocks10 2.10 (m34 2.06), blk5 2.62, un4 2.97, dash 5.94 (6.12); + drop q0 1.5 k 1.0: 2.15 /
  2.71 / 3.06, dash 5.05 (!); + drop q0 2.0 k 0.8: dash 5.47; m26 + drop: blocks10 7 fails, dash 4.85. => hiding the shake
  signal does NOT release the slow regime (cap learned from other cues); a speed-unaware drop kills the sprint (normal
  sprint Q 2.5-3.5). Flat Qref(v) (qref_flat.py, 14 runs): median 0.3-0.5 below 2.5 m/s, 0.9-1.0 at 3-4, 1.9 at 4.5-5,
  2.6-2.9 at 5-6.5; p90 <= 0.8 / 1.1-1.25 / 2.5 / 3.2-3.6. Codex 254 asked for the m35 plan (rt3s35 teacher, rough rows
  to the teacher, speed-aware proportional rule).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

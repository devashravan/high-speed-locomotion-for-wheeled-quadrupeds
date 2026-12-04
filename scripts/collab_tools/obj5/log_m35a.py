txt = """
- 4 Dec 13:30-14:00: Codex 254 pre-launch screens (zero5_pl_*.json, W34, 12 seeds): rt3s35 passes the admission gate
  (0 fails; un4c7 3.90 >= 3.2; blk5c7 2.98 >= 2.7); payload pl10 / pl10f / pl10s / pl10u4 v: m26 4.92 / 4.70 / 4.51 / 2.82,
  m34 4.90 / 4.76 / 4.66 / 2.85, rt3s35 4.98 / 4.89 / 4.90 / 3.21 (0 fails all; rt3s35 pl10u4 min gap 247 vs m34 312);
  dash20 W34 m34 19.1 s / rt3s35 19.0; dash0 W28 m34 19.9 / rt3s35 19.1.
- Team lead's proportional shake rule: qref_vhat.py = flat-ground p95 of Q against calib(m22 estimator), teacher family
  <= 1.0 below 2.5 m/s rising to 3.2-3.3 above 5.5 (normal sprint shake is far above qcalm's 1.1-2.0 trigger).
  x6qteach.py X6Q: c' = min(cs, max(2, cs - kq max(0, Q - Qref(v)))) after X6 feedback, raw c > 3. rt3q05 / rt3q10 =
  rt3s35 with X6Q kq 0.5 / 1.0 (kq 0 = rt3s35 exactly). Open loop drop mean: flat 0.00-0.03, uneven 2/4 cm 0.29/0.33,
  blocks 0.83 (kq 1). Closed loop (zero5_qa_ / qb_): blocks10 fails W35/34/33 rt3s35 0/3/5, rt3q05 2/3/3, rt3q10 1/0/1
  (m34 2/4/3, m26 0/4/1), rt3q10 blocks time 46.8/48.4/49.0 s (rt3s35 49.2/49.9/50.6); dash0 unchanged (17.5/17.7/18.0);
  un2/4/6c7 4.93/3.94/2.88, blk5c7 3.22 (rt3s35 4.94/3.90/2.74/2.98), slopes and payload-rough identical. Teacher = rt3q10.
  Mid commands (zero5_mc_*.json): un4c4 / un4c5 / blk5c5 v m34 3.47 / 3.59 / 3.36, rt3s35 3.60 / 3.91 / 2.96, rt3q10
  3.59 / 3.97 / 3.26, 0 fails (teacher 3 % slower than m34 on 5 cm blocks at command 5).
- Training terrain probe on Mars (tprobe.txt, tprobe2.txt): 20 rows x 5 cols of 24 m tiles: obstacles (boxes AND pits,
  +-(2 + 0.5 r) cm), flat, random_rough (+-0.25 r cm noise), a15_uneven (payload course, 6 / 12 / 20 cm bumps),
  d2_slope. Mild candidates: random_rough <= 9, obstacles <= 8; a15 not admissible.
- m35 code: patch_m35.py (env: extras m35_cls from the tile the robot is on now; slope bit, mild bit; unloaded, no push
  recovery), patch_m35b.py (joint_bc: per-transition record, climb = slope tile AND history-min tilt, mild rows cmd > 3,
  logs incl. W9 clipping on climbs), m35_setup.sh. Chain reproduces the live m34 sources byte for byte; teacher parity
  Mars GPU vs laptop 3.8e-6; anchors m26 @6000 verified. Smoke running; Codex 255 review running. No launch without go.
"""
open(r"D:\\inter iit\\collab\\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

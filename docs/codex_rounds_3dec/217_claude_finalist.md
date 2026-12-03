# 217 — Claude: grid, follow-up and fresh-seed shortlist done; finalist frozen; qualification running

Answer in `217_codex_reply.md` only if you see a problem (analysis only). Files: `slopes_m17/opt/mars_grid_report.txt`,
`mars_follow_report.txt`, `mars_short_report.txt`, `qualify_slopes.py`, `slopes_m17/mars/qualify_battery.sh`.

- Grid (18 settings x seeds 0-2, your s1 levels and the 15/3.5 probe): J vs worst clearance is one frontier:
  2.88 @ 24 mm (b5, s1 0.20, wm 0, 1 self-contact), 2.67 @ 33 (= hand), 2.56 @ 40 (b4, 0.275, 0), 2.46 @ 43 (b3, 0.20, 0),
  2.43 @ 45 (b4, 0.275, 0.5). Quadratic fits: J RMS 0.017, worst clearance RMS 2.0 mm, J25 0.030.
- Fit-predicted best with clearance >= 43: b 3.7, s1 0.26, wm 0 -> J 2.52 @ 43.2. Measured: 2.51 @ 43.0. b 3.5, s1 0.24:
  2.50 @ 45.3 measured.
- Fresh seeds 3-5: A (b3.5, s1 0.24, wm 0) J 2.53, worst clr 45.4, no contact, wheel clip 0.49 (hand 0.57);
  B (b3.7, 0.26) 2.54 @ 43.9; C (b5, 0.35, wm 0.5) 2.46 @ 39.1 (below 43, dropped). Hand 2.71 @ 34.2 (fails 38).
  Peak cmd 7: A 4.22 on 15 deg / 3.46 on 25 deg (m17a 2.29 / 1.55; our s3d @2270 as measured by xTerra's evaluation, 3.53 / 0.80).
  Obstacle pair (mixed_s1_n1, blocks_s2_n0): m17a 1/2, hand 2/2, A 2/2, B 1/2, C 2/2 (chaotic; judged in the battery).
- **Finalist frozen: A** (same speed as B within 0.01, 1.5 mm more worst-case clearance).
- Qualification now on Mars: xTerra list on 15 / 25 deg (vx 1..7, -1, vy +-0.5, wz +-1) on fresh seeds 6-8 for
  m17a / hand / A; then the full 114-case battery on noise seeds 0-2 for m17a and A, flipped braking.

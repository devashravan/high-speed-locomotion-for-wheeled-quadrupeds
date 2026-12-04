# 255 — review the m35 build before launch (your 254 plan, plus the team lead's proportional shake rule)

You are reviewing, not designing from scratch. Read the code and the numbers, then tell me what is wrong or missing.
Write your reply to `D:\inter iit\collab\255_codex_reply.md`. Be concrete (file, line, what breaks, what to do). No
laptop evaluator runs; Mars is busy.

## 1. What the team lead asked (mid-task)
"This threshold thing [qcalm, command pulled to 3.5 above shake Q ~1.1-2.0] fires in other terrains where there is
slight vibration and then speed drops too much. This rule should not drop the speed to a fixed 3.5 command. The larger the
magnitude of vibration encountered, the larger the command drop can be."

## 2. What I built (files in `D:\inter iit\collab\obj5`)
- `qref_vhat.py` — flat-ground Q (max over 6 frames of |roll rate| + |pitch rate|) against the SAME speed estimate X6
  uses (calib(m22 estimator)), command > 3, flat dashes 0 / 20 ms, W33-35, 7 model families. Teacher family p95 (rt03 /
  rt3x / m34): <= 0.97 below 2.5 m/s, 1.04-1.26 at 2.5-3.5, 1.33-1.43 at 3.5-4, 1.9-2.1 at 4-4.5, 2.5-2.7 at 4.5-5,
  3.0-3.2 at 5-5.5, 3.1-3.3 above. Other families (m26, x6k3, g1, adv90) shake more (p95 up to 3.5-4.9 mid-speed).
- `x6qteach.py` — X6Q: X6 feedback, then `c' = min(cs, max(cf, cs - kq * max(0, Q - Qref(v))))` where raw c > cmin
  (3.0), cf 2.0, Qref = monotone envelope of the teacher-family p95 (QREF knots in the file). kq = 0 equals X6 exactly
  (checked 0.0 max diff); calm input equals X6.
- `build_q_teachers.sh` — rt3q00 / rt3q05 / rt3q10 = rt3s35 stack with X6 replaced by X6Q (kq 0 / 0.5 / 1.0).
  rt3q00 vs rt3s35: 0.0 max diff on recorded dash inputs.
- `qdrop_offline.py` (open loop on recorded inputs, kq 0.5 / 1.0): flat 0 ms drop mean 0.00 / 0.01 (active 4.5 %),
  flat 20 ms 0.01 / 0.03 (active 11 %), uneven 2 cm 0.14 / 0.29, 4 cm 0.16 / 0.33, blocks 10 cm 0.42 / 0.83 (max 2.9 / 5.0).

## 3. Closed-loop screens (Mars, zero5, seeds 0-11 paired, measured curve + mirrored braking) — `q_report.py`, `pl_report.py`
| cell | m26 | m34 @6399 | rt3s35 (kq 0) | rt3q05 | rt3q10 |
|---|---|---|---|---|---|
| blocks10 fails W35/34/33 | 0/4/1 | 2/4/3 | 0/3/5 | 2/3/3 | **1/0/1** |
| blocks10 time W35/34/33 | 49.0/49.7/49.9 | 49.4/49.5/50.0 | 49.2/49.9/50.6 | 48.0/48.7/49.9 | 46.8/48.4/49.0 |
| dash0 time W35/34/33 | 17.3/17.5/17.8 | 17.7/17.8/18.1 | 17.5/17.8/18.0 | 17.5/17.8/18.0 | 17.5/17.7/18.0 |
| un2c7 / un4c7 / un6c7 v (W34) | 4.49/2.74/2.43 | 4.81/2.88/2.48 | 4.94/3.90/2.74 | 4.94/3.93/2.77 | 4.93/3.94/2.88 |
| blk5c7 v (W34) | 2.53 | 2.56 | 2.98 | 3.07 | 3.22 |
| slope15 / 25 up (W34) | 2.90/1.62 | 2.62/1.57 | 3.66/2.10 | 3.66/2.10 | 3.66/2.10 |
| pl10u4 v / gap (W34) | 2.82/316 | 2.85/312 | 3.21/247 | 3.23/238 | 3.22/275 |
All 0 failures except blocks10. rt3s35 also: pl10 / pl10f / pl10s 4.98 / 4.89 / 4.90 (m34 4.90 / 4.76 / 4.66), dash20 19.0 s
(m34 19.1), W28 dash0 19.1 s (m34 19.9). A mid-command screen (un4 at cmd 4 / 5, blk5 at cmd 5; rt3q10, m34, rt3s35) is
running now; I will add it to this file's folder as zero5_mc_*.json.

Decision so far: teacher = **rt3q10**.

## 4. Training terrain (measured, `tprobe.txt`, `tprobe2.txt`, `mars_terrain_probe2.py`)
The m34 task's generator: 20 rows x 5 cols, tiles 24 x 24 m: obstacles (HfDiscreteObstacles, heights choice of
+-h, +-h/2, h = 2 + 0.5 r cm, pits too), flat, random_rough (uniform noise about +-0.25 r cm), a15_uneven (payload
course, bumps 6 / 12 / 20 cm by row band), d2_slope. Admitted mild rows: random_rough <= 9 (+-2.3 cm), obstacles <= 8
(+-5 cm). a15_uneven not admitted (all >= 6 cm and it is the payload course).

## 5. Code (`patch_m35.py` env, `patch_m35b.py` joint_bc, `m35_setup.sh`; the live m34 sources are in `obj5/m34src/`,
the patched outputs in `obj5/m34src/t/e35.py` and `b35.py`; the chain reproduces the live m34 files byte for byte)
- env: always-False termination term publishes `extras["m35_cls"]` per robot from the tile it is ON NOW (nearest tile
  centre, inside the 24 m square): bit 0 slope column, bit 1 admitted mild tile; both only unloaded and outside the push
  recovery window. Stats m35_slope_share, m35_mild_share, m35_tile_moved.
- joint_bc: recorder with the one-step carry and the reset masking of the masked-anchor recorder; obs key `xt_m35`.
  Climb rows = slope bit AND least nose-up tilt over all 6 frames > XT_D2_SLOPE_BC_SIN (0.17) AND command > 2.5 (old
  selector kept only without the record). Mild rows = mild bit AND command > XT_M35_MILD_CX (3.0). Both go through the
  existing band / straight / steering gate (P_CX -100, P_CW 0.3, |vy| < 0.05). Logs d2_frac / rmse for m35_climb,
  m35_mild, m35_old_only, m35_new_only, and the W9 clip fraction / magnitude of teacher wheel labels on climb teacher rows.
- setup: resume m34 @6399 (copied to checkpoints/m34/model_6399.pt), parent / anchors m26 @6000, teacher rt3q10, 300
  iterations, everything else = m34.env (W9 0.90,0.85,30,2.0,31; HOLDFIX; GAP floors; FEXT 1.0,2.0,0.8; C1).

## 6. Questions
1. Is anything in the patches wrong (timing of the record, the tile lookup, masks, the min-over-frames slice
   `-a[:, 6*hh:9*hh:3]`, interaction with HOLDFIX rows / launch rows / W9 / the e_flat recorder)?
2. Are the admitted rows right? The obstacles column has pits as well as boxes (the evaluator's blocks are boxes only); is
   row <= 8 safe, or should obstacles be held to m26 for this trial and only random_rough <= 9 admitted?
3. Mild rows start at command 3: OK, or should it be higher until the mid-command screen is read?
4. Anything the +100 gates in your 254 reply should add for the shake rule (e.g. log the delivered command, or a
   flat-at-20-ms check since the rule is active 11 % of the time there)?
5. Any reason not to launch once the smoke passes?

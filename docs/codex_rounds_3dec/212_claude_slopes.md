# 212 — Claude: slope climbing on m17a. Diagnosis, a working rule, and a training plan to check

Answer in `212_codex_reply.md`. Analysis and planning only: no code edits, no launches. The team lead decides.

## Why slopes matter
xTerra's own test is flat + a 15 deg slope + a 25 deg slope, declared command range swept, PEAK speed per command
(`XTERRA_FEEDBACK_30NOV.md`). For s3d they reported vx +7 -> 3.53 m/s on 15 deg, 0.80 on 25 deg, and advised "a gentle
slope curriculum with climbing commands".

## Our slope emulation is credible
`rith-eval-local/scripts/eval_scenario_dhav1w.py` ~325: `XT_SLOPE_TILT` tilts gravity (endless incline rising along +x,
the policy's observed gravity tilted with it). s3d in it: 15 deg 3.41 peak, 25 deg 0.93 — xTerra measured 3.53 / 0.80.

## Diagnosis (saved runs, last 4 s of 10 s, command 7)

| model | 15 deg peak | thigh rate rad/s | 25 deg peak | thigh rate |
|---|---|---|---|---|
| s3d | 3.41 | 2.00 | 0.93 | 0.02 |
| T2 / D2 (teacher wrappers, 30 Nov) | 3.46 | 1.65 | 1.62 | 0.02 |
| m5, m8, m9, m10, m12, m13, m14 | 2.1-2.5 | 0.02-0.32 | 0.0-1.55 | ~0 |
| m17a | 2.29 | 0.07 | 1.56 | 0.06 |

Since m5 (the calm-gait lineage) the robot climbs on wheels only, legs still. On 15 deg at command 3-7 m17a's wheel
target sits at 38-40 rad/s (the team's cap is 40.5-41), the wheel velocity loop droops 6-7 rad/s under load
(tau = 0.5 x (target - speed), deploy kd unchanged), the wheels turn at 32.5 rad/s (rim 2.8 m/s) and the trunk does 2.26.
Wheel torque 3.05 N m = 0.77 of the DC curve, no saturation. So the wheels-only mode is capped by the wheel-speed rule;
the legged gait never switches on uphill. Training since Phase 4 has NO slope tiles (stage 57 `env.yaml` terrains:
obstacles 0.29, flat 0.36, random_rough 0.31, a15_uneven 0.04); Phase 3 had `hf_pyramid_slope` + `_inv`.

## A rule that switches the gait on (`slopes_m17/vbias.py`, screening tool)
The actor reads its own estimator output v_hat (`final.pt` `_mean`: mlp(cat(normaliser(x), v_hat)), mirror-averaged).
Rule: v_hat[0] += b x clip((sin_incline - 0.10) / 0.10, 0, 1) x clip((cmd_x - 2.5) / 1.0, 0, 1), sin_incline = minus
projected gravity x of the newest frame. Identical to m17a on level ground (unit-checked).

10 s from standing, measured leg curve, flipped braking, noise 1, one seed; peak / mean of the last 4 s:

| | cmd 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| m17a 15 deg | 2.28 / 2.26 | 2.32 / 2.29 | 2.25 / 2.23 | 2.29 / 2.26 |
| b=3 15 deg | 2.51 / 2.46 | 3.73 / 3.62 | 4.12 / 4.02 | 4.28 / 4.14 |
| b=4 15 deg | 2.62 / 2.58 | 3.77 / 3.66 | 4.18 / 4.10 | 4.46 / 4.36 |
| b=5 15 deg | 2.69 / 2.62 | 3.59 / 3.51 | 4.23 / 4.14 | 4.58 / 4.29 |
| m17a 25 deg | 1.51 / 1.49 | 1.45 / 1.44 | 1.48 / 1.45 | 1.56 / 1.52 |
| b=3 25 deg | 1.61 | 1.68 | 1.71 | 1.79 |
| b=4 25 deg | 1.72 / 1.70 | 1.76 / 1.70 | 3.74 / 2.60 | 3.09 / 2.60 |
| b=5 25 deg | 1.97 / 1.79 | 4.12 / 2.77 | 3.78 / 3.06 | 4.43 / 3.35 |

No fall, no self-contact. Costs (command 7): smallest body clearance m17a 96-99 mm on slopes (42 mm flat sprint);
b=4 38-42 mm; b=5 24-34 mm. Min base height 0.35 (b=4) / 0.33 (b=5) against 0.40. Wheel target p99 41.5 (flat
sprint is the same). Leg saturation flag 50 % on 15 deg (100 % in the flat sprint). Obstacle group E with b=4
running now (gate on-time on obstacles measured too).

## Training plan I propose (for you to attack)
1. Task option (off by default): `XT_D2_SLOPE=share` adds `hf_pyramid_slope` + `hf_pyramid_slope_inv` tiles, slope
   0 -> 0.47 (25 deg) with difficulty, appended LAST so the existing column ids keep their meaning (as Phase 3 did);
   a share of the rows on them gets climbing commands 3-7 m/s straight (like `XT_D2_OBS_TOP`).
2. Teacher = m17a + vbias b=4 (equal to m17a everywhere except nose-up incline above ~6 deg with command above 2.5),
   labels on every row (stage-57 routing), λ 1000, LR 2e-5, 310 updates from m17a @4415 -> m18s.
3. Gates: slopes 15 / 25 deg at commands 3-7 (peak >= wrapper's minus 10 %), clearance >= 38 mm, flat dash peak and
   wheel gaps not below m17a, obstacles >= 102/108 no fall, payload 21/21, push / G no new failure, reverse and
   lateral on slopes not worse.

Questions:
1. Is the diagnosis right? Anything in the wheel / leg numbers that says otherwise?
2. Is biasing the estimator a sound teacher, or would you prefer another rule (command boost cannot exceed 7;
   a direct "legs from a pass with a higher v_hat, wheels from the true pass" split like wshow3)?
3. The terrain change: risks of adding two columns to a curriculum restored from m17a (restored levels, column ids,
   the D2 command routing per column, spawn on a pyramid centre), downhill at high commands, pyramid geometry vs a
   long ramp. What would you check in a smoke run?
4. Which b, and why? b=5 doubles the 25 deg mean but halves clearance.

# Brief 24: use the legs on slopes (1 Dec 2026)

Owner (1 Dec): on slope terrain the robot does not use its legs while climbing or descending; legs should help it
climb faster, hold speed on the descent and stay stable.

## Measured on r7t2 @70 (gate slope cases, flip law, mu 0.8, robot 22.9 kg; climb / descent split by sign of vz)

| case | seg | v along slope | body pitch | leg net W | leg + W | wheel net W | rim m/s | wheel target / actual rad/s | wheel tau / curve avail N m |
|---|---|---|---|---|---|---|---|---|---|
| 25 deg cmd 3 | climb | 1.84 | -13 deg | -5 | 12 | 336 | 2.39 | 33.9 / 27.8 | 3.06 / 5.34 |
| 25 deg cmd 4 | climb | 2.27 | -12 | 3 | 38 | 368 | 2.68 | 37.2 / 31.2 | 3.01 / 4.30 |
| 20 deg cmd 4 | climb | 2.76 | -9 | - | - | - | 2.87 | 38.6 / 33.3 | 2.66 / 3.63 |
| 25 deg cmd 3 | descent | 3.35 | +16 | -51 | 7 | 159 | 3.00 | 37.3 / 34.9 | 1.15 / 3.13 |
| 30 deg cmd 3 | descent | - | +20 | -70 | 16 | 135 | - | - | - |
| flat vx3 | level | 2.89 | +2 | 0 | 2 | 281 | 3.06 | 39.5 / 35.6 | 1.98 / 2.93 |

- Climb: the legs do no net work (about 0 W vs 300 - 370 W from the wheels). Leg joints move more than on flat
  (rms joint speed 0.9 - 2 rad/s vs 0.17; thigh oscillation 0.06 - 0.09 rad at 0.6 - 2 Hz) but it is wobble, not
  propulsion. The only systematic leg change is posture: front calves more bent (-1.48 vs -1.38), rear calves
  straighter (-0.97 vs -1.10), which levels the body to about half the grade.
- Climb is not wheel-motor-limited: mean wheel torque 3.0 N m vs ~5.3 N m on the curve at that speed; the rims slip
  about 25 - 30 % (2.39 rim vs 1.84 body). Gravity along a 25 deg slope needs 95 N = 2.0 N m per wheel; friction
  allows 0.8 x 204 N = 163 N in total. The wheel target is only 34 rad/s on the climb vs 40 on flat.
- Descent: the legs absorb 50 - 70 W net (they already act as dampers); wheel torque is small (~1 - 1.5 N m).
- Physics limit: with wheels as the only contacts, legs cannot raise total traction above mu N. They can (a) move
  load between wheels to cut slip, (b) lean the body into the slope / lower the COM for stability, (c) absorb energy
  on the descent, (d) a hybrid push-off / skating gait (large change, unlikely to appear under BC to a wheel-only
  anchor).

## What holds the legs back on slope rows today (r8s config)

- BC to the anchor x 0.25 on moving slope rows (full elsewhere).
- Pose terms active on every row: joint_pos_penalty -0.5, a20g_fore_aft -0.5, d_calf -4, d_tuckx -3,
  wheel_air_dwell -1 and s_flight -1 (no wheel lift), wheel_clearance -1 / -2, action_rate -0.08, smoothness -0.04.
  (base_height and flat_orientation are already terrain-relative.)

## Proposed stage r8L (from r7t2 @70, or r8s @89 if its full gate is not worse; hip hold off)

1. Same slope tiles and per-env command cap as r8s.
2. On moving slope rows only: BC x 0.10 (then 0 in a second stage if margins hold); scale joint_pos_penalty,
   a20g_fore_aft, d_calf, d_tuckx by 0.2; wheel_air_dwell, s_flight, wheel_clearance unchanged at first (keep wheels
   on the ground; stepping is a later question).
3. No reward for "leg work" itself; progress reward stays the only incentive.
4. New training logs on slope rows: leg net / positive power, wheel slip ratio, body pitch minus grade.
5. Gate: as r8s plus the per-segment leg / wheel power and slip table above (analysis script).
6. Success: 25 deg climb at cmd 3 / 4 above 1.72 / 2.13 m/s horizontal, slope falls not worse, every flat margin
   (dash, mid rms, launch, pushes, lateral, stand) within noise of r7t2 @70.

## Codex review (1 Dec) and changes adopted

- a. Weights alone cannot tell whether BC or the pose terms dominate: compare, from the same checkpoint, an r8s
  control, BC 0.10 only, and BC 0.10 + pose x 0.2.
- b. 0.2 is a first trial. Log qualifying climb steps, cap distribution and command coverage before reading a
  weak result at 4 m/s (the cap needs 50 qualifying climb steps and 60 % tracking to rise).
- c. A modest climb gain is plausible (load sharing, less slip); traction stays mu N. Higher speed alone does not
  prove the legs did it (wheel torque has headroom). Stability and descent control are the stronger bets.
- Gate fixes: climb success must beat paired-run variability, not the rounded baseline; gate downhill overspeed
  explicitly; split climb / descent by signed travel along the local grade (vz also catches bounce); slip per
  contacting wheel from the wheel centre's terrain-tangent velocity.

## Questions for review

a. Are the pose terms the right ones to relax, or does BC dominate so strongly that only BC matters?
b. Is relaxing to 0.2 on slope rows enough, given 90 updates?
c. Given the traction numbers, is there a real speed gain from the legs, or mainly stability / descent control?

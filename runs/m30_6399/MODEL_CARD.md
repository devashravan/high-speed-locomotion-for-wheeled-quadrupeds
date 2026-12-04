# m30 @6399 (4 Dec 2026, objective 5: wheel limit 33-35 rad/s)

Stage 1 of the wheel-limit adaptation, trained on Mars from m26 @6000 for 400 updates (6000 -> 6399).

## What was trained

- **Teacher: X6 k3** (`params/x6teach.py`, `params/teacher_x6k3.pt`). It is the team lead's model_5500 plus a continuous
  command-feedback term. It has no wheel-view change and no command threshold. It labels the straight, flat, unloaded rows
  and the climbing rows. Every other row is held to m26 @6000.
- **Own calf-hip termination** (`XT_M30_CALFHIP=1`, `params/patch_m30.py`). A calf touching its own hip ends the episode,
  and the existing -100 failure cost applies. This targets the rear-knee fold that sank m29.
- **Knee flexion hinge** (`XT_M30_W_FLEX=0.25`). It costs knee flexion speed above the knee's no-load speed
  (12.165 rad/s). That is where the organiser's flipped braking law leaves zero torque.
- **Wheel limit per environment at reset.** Half the environments draw 33-35 rad/s, half draw 26-40 rad/s.

## Results

Battery: `params/zero5_m30_6399.json`, 12 seeds per cell, measured leg curve with mirrored braking.

**Against m26 @6000:**

| | m26 @6000 | m30 @6399 |
|---|---|---|
| failures | 5 | 5 (blocks only) |
| 100 m, W 35 / 34 / 33 | 17.27 / 17.51 / 17.80 s | 17.03 / 17.18 / 17.40 s |
| peak speed, W 35 / 34 / 33 | 6.545 / 6.470 / 6.374 | 6.655 / 6.590 / 6.513 |
| 100 m, W 30 / 28 / 26 | loses the stride at W 28 | 18.2 / 18.8 / 20.1 s |
| push | 18.67 s | 18.34 s |
| 20 ms dash | 18.19 s | 17.88 s |

- **Tracking at W 34**, commands 2 to 6 m/s: 2.00 / 2.88 / 4.01 / 4.70 / 5.57 m/s. m26 gives 2.03 / 3.03 / 4.07 / 4.66.
- **Tracking at W 28**, same commands: 2.08 / 3.18 / 4.20 / 4.71 / 5.30 m/s.
- **Slopes:** 2.76 m/s at 15 deg and 1.58 at 25 deg. m26 gives 2.90 and 1.62.
- **Self-contacts** on the flat dash, the push and the brake: none at 0-20 ms. The +100 check found 0 in 180 runs, and the
  final battery found 1, on blocks.

**Known failures. This model is NOT the deliverable:**

- **Wheel gap is below m26's.** The minimum dash gap at W 34 / W 33 is 270.5 / 274.2 mm, against m26's 291.2 / 285.3. On
  blocks at W 33 it is 156.4 against 213.3. Push and brake gaps are also lower. This breaks the team lead's rule that the
  wheels are never closer than the parent's.
- **Motor rules fail.** The rule is that every joint stays at or above 95 % of its torque limit for less than 35 % of the
  dash. Here the rear knee is at about 37.5 % and the wheels at about 93 %, as for X6.

Stage 2 (m31) uses a rule-compliant teacher instead. That teacher is X6 + a wheel drive cap of 0.90 above 27 rad/s + the
rear-knee earlier-return trim of 0.10 rad + rear thighs moved +0.03 rad back. Stage 2 also adds wheel-gap floors per
action delay. See `collab/AUTOPILOT_LOG.md` and `plans/obj5_deep_analysis.md`.

## Files

| file | what it is |
|---|---|
| `model_6399.pt` | checkpoint |
| `model_6399_jit.pt` | policy, md5 b01a10f7a88d1e815ae2bd91bdf88da8 |
| `deploy.yaml` | the official deploy configuration (gains unchanged) |
| `params/` | stage environment, patches, teacher, battery results |

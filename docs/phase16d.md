# Phase 16d: backward, faster walking, posture, knees, yaw hold, up to 7 m/s

Warm start: **p16c_2200**, the best Phase 16c checkpoint. It passed 92/107 on the scenario sweep and 48/54 on the speed ladder, with 23/23 on pushes. Its legs walk at low speed. Four problems remain:

| Problem | Measured on p16c_2200 |
|---|---|
| Backward is broken | at a −1 m/s command it does −0.12 m/s |
| Walking is too slow | at a 2 m/s command it does 1.19 m/s |
| Posture: support shifted back | at speed the front wheels sit 10 cm behind their hips and the rear wheels trail 11 cm (up to 21 cm; up to 44 cm on blocks). The axle midpoint is 6 cm behind the COM, so a bump tips the robot over its front wheels: the blocks and uneven falls. member D's model: front wheels 5 cm ahead of the hips, COM centred. |
| Knees barely move | at 1.5 m/s the rear calves swing ±1.9°, the thighs ±6° |

On top of that, measured speed stalled near 5 m/s; training ceilings ended at 6.25 m/s on flat and 4.5 on rough.

**Off the track:** 8 of its 9 non-stacked sweep failures are line-held rough-terrain dashes where it veers off the line. The line-hold driver asks for up to 1 rad/s of correction for 70–88 % of the run, but the robot turns at only about 15 % of what it is asked (0.13–0.16 of the command) at 3–4 m/s. Its own stride also yaws the body at about 27°/s on rough ground; member D's model yaws at 11°/s, and member D's model needs a correction 0–2 % of the time. Training only practised turning up to 2.5 m/s and never asked for a correction on rough ground at speed. The actor is exactly mirror-equivariant and the drift goes both ways, so this is not a left/right bias.

## What changes

| # | Change | Where |
|---|---|---|
| 1 | **Wheel cap relaxed and direction-aware, inside the policy:** 4 rad/s up to 1.5 m/s, rising to 38 at 3.0 m/s; backward at least 15 rad/s. Exported with the policy. | `rl/phase16d_model.py` (`BackWalkCapMirrorModel`) |
| 2 | **Backward lane:** 8 % of commands at −0.3 to −1.2 m/s. | `Phase16dVelocityCommand` |
| 3 | **Walking speed tracked on its own:** weight 1.5, for 0.3–2.5 m/s in both directions. | `walk_track16d` |
| 4 | **Support under the COM:** the midpoint of the front and rear axles stays within 3 cm of the COM (weight −10). Rear wheels may trail their hips by 8 cm (was 15). Front wheels may sit at most 6 cm behind theirs at speed (was 12). The leading grounded axle stays at least 16 cm ahead (was 12). | `support_centre16d`, `behind_hip`, `front_support`, `front_avg` |
| 5 | **Knees:** calf swing amplitude rewarded up to ±7° (weight 1); the reference's calf trajectory tracked on its own (weight 1); swing lift 6 cm. | `knee_activity16d`, `knee_imitation16d` |
| 6 | **Speed:** ceiling 7 m/s on every terrain (`deploy.yaml` `lin_vel_x` [−1, 7]). The gait reference guides strides up to 6.5 m/s (was 5.5). Touchdown reach (4, reach 20 cm), stance stroke (3) and beyond-roll speed (3.5) weights raised. | `gait_imitation16d`, weights |
| 7 | **Wheels:** cost from 36 rad/s (was 34), CaT from 38.5 (was 37), policy cap 38. Every wheel stays under XTerra's 40 rad/s. | `wheel_overspeed`, `wheel_cat` |
| 8 | **Line-hold lane:** half of the straight segments start 0–15° and 0–0.6 m off their line. The evaluator's own driver then steers the robot back: yaw rate = 2 × the heading error to a point 2 m ahead on the line, clipped at ±1 rad/s. This runs at every speed and on every terrain, the high-speed dashes included. The straight-line hold reward is doubled (4) and so is the straight yaw-rate penalty (−4). | `Phase16dVelocityCommand._line_lane`, `straight_line_hold` |
| 9 | **Steering at speed:** the turning lane now runs up to 4.5 m/s (was 2.5) on 18 % of segments (was 15). The turn rate stays under the 4 m/s² / \|vx\| cap. | turning lane |
| 10 | **Yaw follow:** the yaw-rate error, both wobble and missed corrections, is priced from 2 m/s (weight −2, 0.1 rad/s deadband). | `yaw_follow16d` |
| — | **Unchanged:** the leg speed and torque reserves, actuator delay randomisation (5–20 ms), turning lane, posture terms, and the NaN-safe constraint terms. | |

**The wheel cap:**

| Commanded vx | Wheel cap | Rolling it allows |
|---|---|---|
| 0 to 1.5 m/s | 4 rad/s | 0.34 m/s |
| 2.25 m/s | 21 rad/s | 1.8 m/s |
| 3.0 m/s and above | 38 rad/s | 3.27 m/s |
| backward | at least 15 rad/s | 1.3 m/s |

## Checks (Mac, CPU)

**`test_phase16d.py` passes:**
- config and cap formula;
- exported file with `walk_mix` 1: the worst wheel target equals the cap at every commanded speed.

  | Commanded vx | Worst wheel target |
  |---|---|
  | −1 m/s | 15.0 rad/s |
  | 1 m/s | 4.0 rad/s |
  | 2 m/s | 15.3 rad/s |
  | 3 m/s | 38.0 rad/s |
  | 5 m/s | 38.0 rad/s |

**8-iteration smoke run** (64 envs, warm from p16_1000): it ran cleanly and every new term gave finite values. The backward lane was active (`twist/back_frac` 0.017). The exported policy runs in the latest evaluator, and `deploy.yaml` gives `lin_vel_x` [−1, 7].

**Second smoke run with the yaw-hold block:** clean. The line-hold lane is active (`twist/line_frac` 0.06 in 8 iterations), and `yaw_follow`, `straight_line_hold` and `straight_yaw_rate` all gave finite values.

**Launcher end-to-end test:** passed.

## Run (DOD)

```bash
bash scripts/train_phase16d.sh          # finds logs/**/phase16c/**/model_2200.pt; 4096 envs, 2500 iterations
```

## What to watch

| Log key | Expected |
|---|---|
| `walk_track` | rising |
| `twist/back_frac` | about 0.08 |
| `support_centre` | toward 0 |
| `knee_activity` | rising toward its weight |
| `knee_imitation` | rising |
| `wheel_walk_excess` | near 0 |
| `speed_levels/*` | climbing toward 7; `measured/flat_dash` should pass 6 |
| `twist/line_frac`, `twist/line_wz_abs` | line-hold lane in use |
| `yaw_follow` | toward 0 |
| `straight_line_hold` | rising |
| `Episode_Termination/*` | no rise in falls |

## Choosing a checkpoint

Run the quick 26 (quick-20 plus rough-terrain dashes plus walking) on every 200th checkpoint, then the sweep and ladder on the top 2. Add a backward check at −1 m/s. Compare knee amplitude, the axle midpoint, and the yaw correction gain and yaw wobble on the rough dashes against p16c_2200.

## Knobs

| Area | Variables (defaults) |
|---|---|
| Backward lane | `XT16D_BACK` (0.08), `XT16D_BACK_VX` (1.2) |
| Walk tracking | `XT16D_WALK_TRACK_W` (1.5) |
| No-coasting penalty | `XT16D_WALK_W` (−1) |
| Posture | `XT16D_CENTRE_W` (−10), `XT16D_CENTRE_DB` (0.03), `XT16D_REAR_BACK` (0.08), `XT16D_FRONT_BACK_FAST` (0.06), `XT16D_FRONT_X` (0.16), `XT16D_AVG_BACK` (0.03) |
| Knees | `XT16D_KNEE_ACT_W` (1), `XT16D_KNEE_STD` (0.12 rad), `XT16D_KNEE_IMIT_W` (1), `XT16D_LIFT` (0.06) |
| Gait | `XT16D_IMIT_W` (1.5) |
| Speed | `XT16D_VX_MAX` (7), `XT16D_TOUCHDOWN_REACH_W` (4), `XT16D_STANCE_STROKE_W` (3), `XT16D_BEYOND_ROLL_SPEED_LINEAR_W` (3.5) |
| Yaw hold | `XT16D_LINE` (0.5), `XT16D_LINE_YAW0` (0.26 rad), `XT16D_LINE_Y0` (0.6 m), `XT16D_TURN_VX` (4.5), `XT16D_TURN` (0.18), `XT16D_YAW_FOLLOW_W` (−2), `XT16D_LINE_HOLD_W` (4), `XT16D_STRAIGHT_YAW_W` (−4) |
| Wheel limits | `XT16D_WHEEL_SOFT` (36), `XT16D_WHEEL_HARD` (38.5) |
| Training run | `XT16D_ITERS` (2500), `XT16D_SAVE_EVERY` (100) |

`XT16C_*` and `XT16B_*` knobs still apply underneath.

# Blade Runner test: 150 runs before submission

The Blade Runner test is the team evaluator's 98-run sweep plus 52 new runs. The new runs cover ground types, inclines, ridges, ice, braking, standing calibration and a few hardware faults. It gives one pass count out of 150 per checkpoint.

```bash
bash scripts/eval_bladerunner_dhav1w.sh <checkpoint_jit.pt>                  # all 150 runs
bash scripts/eval_bladerunner_dhav1w.sh <checkpoint_jit.pt> --dry-run        # list them
bash scripts/eval_bladerunner_dhav1w.sh <checkpoint_jit.pt> --groups I,J,K   # only some groups
```

**Output:** `analysis/bladerunner_dhav1w/<run>/<checkpoint>/summary.md` and `summary.csv`, with per-run `metrics.json` files. The summary gives the team evaluator's part out of 98, the new part out of 52, and the total out of 150.

**Requirements:** a `deploy.yaml` next to the checkpoint (or in `params/`). Every "max" below is that file's top forward speed; "min" is its top backward speed.

## Files

| File | What |
|---|---|
| `scripts/eval_bladerunner_dhav1w.sh` | The runner: case list, parallel runs, resume |
| `scripts/eval_bladerunner_dhav1w.py` | Evaluator for the 52 new runs: a copy of `eval_scenario_dhav1w.py` with inclines, new ground, IMU bias, wind, a weak leg, and stop and rest metrics |
| `scripts/_track_builder_br.py` | The new ground types |
| `scripts/_bladerunner_summary.py` | Pass and fail rules, and the summary |
| unchanged | `eval_scenario_dhav1w.py`, `_track_builder.py`, `_sweep_summary.py` (the team evaluator's) |

the team evaluator's 98 runs go through its own `eval_scenario_dhav1w.py` with its own arguments. Their results are identical to its sweep.

## Pass rule

**Every run passes when it:**
- does not fall: roll or pitch past 70°, or the trunk touching the ground;
- completes its distance or its duration (no progress for 5 s counts as stuck);
- has no self-collision.

This is the team evaluator's rule, and its 98 runs are judged by it alone. The summary calls the `_sweep_summary.judge` next to the scripts. On DOD's evaluator (`~/inter_iit_mp1/xterra_eval`) that rule also fails a run that:
- does not survive or recover from a push;
- leaves the track on a line-hold run.

**On DOD:** unpack the Blade Runner files into `xterra_eval`. Its `eval_bladerunner_dhav1w.py` is generated from that evaluator, so all 150 runs share one evaluator version.

**New runs (groups I–O) must also:**
- **come to rest** when the run ends with a zero command: under 0.15 m/s for 0.5 s;
- **hold the stance** (standing runs, `zero_*`), over the window from 1 s after the stop, or from the end of the 1 s settle:
  - drift ≤ 10 cm;
  - yaw drift ≤ 5°;
  - sinking ≤ 2.5 cm.

**Reported but not judged:** stopping time and distance, peak pitch while braking, standing joint drift, wheel overspeed, leg torque saturation and COT.

## How the new conditions are made

- **Ground types** are built from sphere caps, tilted boxes and half-buried capsules over the middle 3 m of the track, like the team evaluator's uneven ground.
  - Over the whole 4 m width, each type also changes what the wheels feel: sliding friction (in patches), rolling resistance, and contact softness for sinking ground.
  - MuJoCo has no loose or deformable ground. The soft contact gives the sinking and energy loss; the shapes give the roughness.
  - A MuJoCo height field was tried and rejected: it gives each wheel about 50 contacts at once and brakes it. A perfectly flat height field cost p16g_700 40 % of its speed.
- **Inclines** tilt gravity, which makes the whole ground an inclined plane under the run. The robot's projected-gravity observation follows the tilted gravity, as a real IMU would.
- **Plateaus** use the team evaluator's `slope` terrain: a ramp up, a 1 m plateau, a ramp down, repeated.

| Ground | Shape | Wheel contact |
|---|---|---|
| grass (football ground) | 0.5–1.5 cm tufts every 0.3 m, over 0.8–2 cm undulation | μ 0.55–0.75 in 2 m patches, rolling resistance ×2, slightly soft |
| grass_wet | same | μ 0.30–0.45 |
| rubble | slabs 8–36 cm across, tilted up to 8°, 35–100 % of 8 cm tall, covering 25 %; plus 1–3 cm loose stones | μ 0.7–0.9, hard |
| gravel (granular) | 0.8–2 cm pebbles every 0.25 m, over 1 cm waves | μ 0.45–0.65 in 1 m patches, rolling ×2.5, soft (about 1 cm sinking) |
| sand | 1.5–3.5 cm dunes and 6 mm ripples | μ 0.40–0.55, rolling ×4, very soft |
| concrete | 3 m slabs with 0–6 mm faulting and 2 cm joints | μ 1.0, rolling ×0.8, stiff |
| ridges | rounded ridges across the track, 3.5–5 cm tall and 35 cm wide, every 0.6–1.5 m | μ 0.75–0.85 |
| ridges_diag | the same at ±30° to the track, so one wheel hits at a time | μ 0.75–0.85 |
| ruts | three 5 cm berms along the track, wandering ±0.3 m sideways | μ 0.6–0.8, slightly soft |

## All 150 runs

"Seeds" are separate runs with different random layouts, push timing or noise. A 100 m dash is from standing, at max speed, holding the track centre line; "60 m dash" is the same over 60 m.

### the scenario sweep: 98 runs

| # | Group | Case | Seeds | What |
|---|---|---|---|---|
| 1 | A dash | dash_flat | 1 | 100 m dash on flat |
| 2–4 | A | dash_uneven | 3 | 100 m dash on 6 cm bumps and potholes |
| 5 | B control | drift_no_hold | 1 | 100 m at max with no heading correction |
| 6 | B | spin_left | 1 | spin in place at max yaw rate, 10 s |
| 7 | B | spin_right | 1 | the same, right |
| 8 | B | turn_left | 1 | max speed with max left yaw, 10 s |
| 9 | B | turn_right | 1 | the same, right |
| 10 | B | backward | 1 | 30 m backward at min speed |
| 11 | B | lateral | 1 | sideways at max vy, 10 s (only when deploy vy max > 0) |
| 12 | B | stop_from_max | 1 | 8 s at max, then stop |
| 13–15 | B | random_cmds | 3 | a random command every 3–5 s for 30 s |
| 16–36 | C payload | m{10,15,20}\_{none, x+7, x−7, y+7, y−7, z+14, corner} | 21 | 100 m dash with 10, 15 or 20 kg and the centre of mass moved 7 cm forward, back, left or right, 14 cm up, or to a corner (+7, +7, +14) |
| 37 | D pushes | stand_left | 1 | 250 N for 0.1 s from the left while standing |
| 38 | D | stand_right | 1 | the same, from the right |
| 39–41 | D | half_left | 3 | push from the left at half speed, 30 m |
| 42–44 | D | half_right | 3 | push from the right at half speed |
| 45–47 | D | max_left | 3 | push from the left during the 100 m dash |
| 48–50 | D | max_right | 3 | push from the right during the dash |
| 51 | D | turn_left_out | 1 | push outward during a max-speed left turn |
| 52 | D | turn_right_out | 1 | the same, right turn |
| 53 | D | brake_front | 1 | push from the front while braking from max |
| 54–56 | D | max_back | 3 | push from behind during the dash |
| 57–59 | D | max_three | 3 | three pushes, alternating sides, during the dash |
| 60–62 | E terrain | uneven_4cm | 3 | 100 m on 4 cm bumps and potholes |
| 63–65 | E | uneven_8cm | 3 | 100 m on 8 cm bumps and potholes |
| 66–68 | E | bars_10cm | 3 | 10 cm bars across the track every 2 m |
| 69–71 | E | blocks_10cm | 3 | random 5–10 cm boxes over 30 % of the track |
| 72–74 | E | step_10cm | 3 | 10 cm kerbs up and down every 2 m |
| 75–77 | E | mixed | 3 | uneven, bars, blocks and steps, 10 m each |
| 78 | F friction | mu_0.3 | 1 | 100 m dash at μ 0.3 |
| 79 | F | mu_0.5 | 1 | at μ 0.5 |
| 80 | F | mu_1.2 | 1 | at μ 1.2 |
| 81–83 | F | patches | 3 | random μ 0.2–1.0 every 5 m |
| 84 | F | split_left_ice | 1 | left wheels on μ 0.2 ice |
| 85 | F | split_right_ice | 1 | right wheels on ice |
| 86 | F | drop_and_brake | 1 | onto μ 0.2 at full speed, then brake on it |
| 87 | F | turn_mu_0.3 | 1 | max-speed left turn at μ 0.3 |
| 88 | G sim-to-real | latency_10ms | 1 | dash with 10 ms actuator delay |
| 89 | G | latency_20ms | 1 | 20 ms |
| 90 | G | latency_30ms | 1 | 30 ms |
| 91–93 | G | noise_bias | 3 | training-level sensor noise and ±0.015 rad encoder offsets |
| 94 | G | kp_0.8 | 1 | leg position gain ×0.8 |
| 95 | G | kp_1.2 | 1 | ×1.2 |
| 96 | G | kd_0.8 | 1 | damping ×0.8 |
| 97 | G | kd_1.2 | 1 | ×1.2 |
| 98 | G | torque_0.8 | 1 | motor torque limit ×0.8 |

### New Blade Runner runs: 52 runs

| # | Group | Case | Seeds | What |
|---|---|---|---|---|
| 99 | I standing / zero calibration | zero_stand | 1 | 30 s at zero command on flat |
| 100 | I | zero_stand_pay20 | 1 | 30 s standing with 20 kg |
| 101 | I | zero_stand_calib | 1 | 30 s standing with a miscalibrated robot: encoder offsets up to ±0.03 rad, IMU tilted 2° in roll and pitch, gyro bias 0.02 rad/s |
| 102 | I | zero_stand_uphill10 | 1 | 20 s standing facing up a 10° incline |
| 103 | I | zero_stand_cross10 | 1 | 20 s standing across a 10° incline |
| 104 | I | zero_stand_after_run | 1 | 8 s at max, stop, then 20 s standing |
| 105–107 | J ground types | grass | 3 | 60 m dash on a football ground |
| 108 | J | grass_pay20 | 1 | the same with 20 kg |
| 109 | J | grass_wet | 1 | wet grass |
| 110–112 | J | rubble | 3 | 60 m on 8 cm rubble |
| 113 | J | rubble_pay10 | 1 | rubble with 10 kg |
| 114–116 | J | gravel | 3 | 60 m on granular ground |
| 117 | J | sand | 1 | 60 m on soft sand |
| 118 | J | concrete | 1 | 60 m on concrete slabs |
| 119 | K inclines and plateaus | lateral_5_left | 1 | 60 m along a 5° side slope, left side down |
| 120 | K | lateral_5_right | 1 | right side down |
| 121 | K | lateral_10_left | 1 | 10° side slope |
| 122 | K | lateral_10_pay20 | 1 | 10° side slope with 20 kg |
| 123 | K | uphill_5 | 1 | 60 m up a 5° slope |
| 124 | K | downhill_5 | 1 | down 5° |
| 125 | K | uphill_10 | 1 | up 10° |
| 126 | K | downhill_10 | 1 | down 10° |
| 127 | K | diagonal_7up_5side | 1 | 7° up and 5° sideways at once |
| 128 | K | plateau_10deg | 1 | 10° ramps up to 35 cm plateaus and down again |
| 129 | K | plateau_15deg | 1 | 15° ramps, 54 cm plateaus |
| 130 | K | plateau_10deg_pay20 | 1 | 10° plateaus with 20 kg |
| 131–133 | L ridges | ridges_5cm | 3 | 60 m over 5 cm ridges across the track |
| 134 | L | ridges_diagonal | 1 | ridges at ±30° |
| 135 | L | ruts | 1 | 5 cm berms along the track |
| 136 | M wet and ice | wet_mu0.4 | 1 | 60 m at μ 0.4 |
| 137 | M | ice_mu0.15 | 1 | 60 m on μ 0.15 ice |
| 138 | M | ice_patches | 1 | random μ 0.08–0.3 every 2 m |
| 139 | M | ice_turn | 1 | half speed with max yaw on μ 0.15, 10 s |
| 140 | M | oil_strip | 1 | 100 m dash over a 1.5 m μ 0.05 strip at full speed |
| 141 | N braking | brake_pay20 | 1 | 8 s at max, then stop, with 20 kg |
| 142 | N | brake_downhill_5 | 1 | the same on a 5° downhill |
| 143 | N | brake_wet | 1 | at μ 0.4 |
| 144 | N | brake_uneven | 1 | on 6 cm bumps and potholes |
| 145 | N | flip_to_reverse | 1 | 8 s at max, then straight to full reverse |
| 146 | N | stop_go | 1 | max and stop three times |
| 147 | O extra robustness | crosswind_30N | 1 | 60 m with a constant 30 N side force |
| 148 | O | weak_leg_FL60 | 1 | 60 m with the front-left leg at 60 % torque |
| 149 | O | imu_bias_run | 1 | 60 m with the miscalibrated IMU from run 101 |
| 150 | O | endurance_300m | 1 | 300 m over grass, gravel, rubble, sand, concrete, ridges and flat, 20 m each, repeated |

## Reference: p1_2159 on the 52 new runs (Mac CPU)

baseline B1 p1_2159 (deploy max 7 m/s) passes **47/52** of the new runs. Groups L–O pass in full.

| Failed run | Why |
|---|---|
| zero_stand_pay20 | creeps backward at a steady ~1.2 cm/s with 20 kg: 36 cm in 30 s |
| zero_stand_calib | the same creep with the miscalibrated IMU and encoders: 36 cm |
| zero_stand_uphill10 | rolls back 13 cm on a 10° incline in 20 s |
| rubble_pay10 | trunk hits the rubble at 40 m |
| plateau_10deg_pay20 | trunk hits a plateau edge at 36 m |

With no payload it stands well: 4 cm in 30 s.

**Typical numbers:**
- Speed held over 60 m: grass 4.7 m/s, gravel 4.5, sand 4.0, rubble 2.7–2.8, concrete 5.6, ridges 3.8.
- Inclines: 4.2 m/s up 10°, 6.9 down 10°.
- Braking from max: stops in 1.0–1.5 s and 1.8–4.2 m.
- Endurance: 300 m at a mean 4.3 m/s.

The new runs take 278 s on 8 Mac cores. the team evaluator's 98 take about as long as its sweep.

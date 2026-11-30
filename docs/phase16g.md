# Phase 16g: stance lock at launch, sprint-reference stride from the legs, honest flat command

Warm start: **p16f_500**. On DOD it scores 95/98 on the sweep without stacked and 44/44 on the ladder. Its two remaining problems, measured from the viewer timeseries:

| Problem | Measured |
|---|---|
| **Launch squat** (a deployment failure for XTerra) | Standing at 0.434 m, the command steps from 0 to v. Within 0.38 s the body drops by: <ul><li>6.6 cm at 4 m/s</li><li>7.7 cm at 5 m/s</li><li>8.6 cm at 6 m/s</li><li>9.3 cm at max</li></ul>It pitches 7° nose down: the front thighs swing back from 0.46 to 0.23 rad and the rear calves fold from −1.40 to −1.91, while the wheels jump to the 39.5 rad/s cap in one step. the sprint reference drops only 2.1–2.4 cm, slowly (about 0.85 s, by which time it's at 3 m/s). Phase 16f's floor sat at 0.37 m, below the stance, so the squat cost almost nothing. While standing it also rises 3.7 cm and sinks back. |
| **Top speed** | It holds 4.6–4.9 m/s on flat at commands of 5, 6 and 7. <ul><li>**Wheels:** 35.5 rad/s mean at the cap (the motor has about 3 Nm left there), about 3.05 m/s.</li><li>**Legs:** add only about 1.5 m/s.</li><li>**the sprint reference:** 5.5 m/s with its wheels at 32 rad/s, so its legs add about 2.7 m/s. It uses 3.25 Hz strides (ours 4.0), a 45° front-thigh swing (ours 19°) and a 52° rear-calf swing (ours 36°).</li></ul> Our legs had headroom (thigh p95 7.6 of 24.3 rad/s, 0 % torque saturation). They were held back by the leg speed cost and by training that taught "a high command doesn't mean faster": the full-stick lane showed up to 7.5 m/s but rewarded the tile's limit. |

## What changes

| # | Change | Where |
|---|---|---|
| 1 | **Stance band.** For 2 s after every launch (×4), the ride height may not fall more than 1.5 cm below the stance captured at the launch: ((drop) / 0.03)², weight −3. On smooth tiles the same applies at all times against 0.43 m. Standing, rising more than 2 cm costs too. | `stance_band16g` |
| 2 | **Leg lock at launch.** For 0.8 s after a launch, fading out, these cost (weight −1): <ul><li>thigh and calf more than 0.08 rad from their launch angles;</li><li>vertical speed;</li><li>pitch rate.</li></ul> The wheels accelerate; the legs don't fold. | `launch_lock16g` |
| 3 | **Smooth wheel spin-up.** Wheel action jumps cost in the first second after a launch (weight −0.05). | `launch_window16g` |
| 4 | **Launch detection.** Any rise of the observed forward command by at least 1.5 m/s is a launch, not just the standing-start lane. The launch lane's share rises from 0.25 to 0.35. | `Phase16gVelocityCommand` |
| 5 | **sprint-reference gait clock** (inside the policy, exported with it): f = clip(1.8 + 0.25·\|vx\|, 2.0, 3.4) Hz. <ul><li>2.05 / 2.3 Hz at 1 / 2 m/s, as before.</li><li>2.8 / 3.05 / 3.3 / 3.4 Hz at 4 / 5 / 6 / 7 m/s (was 3.2 / 3.6 / 4.0 / 4.4).</li><li>the sprint reference runs 2.9 / 3.1 / 3.25 Hz at 4 / 5.2 / 5.5 m/s.</li></ul> | `phase16g_rl_cfg.py`, `gait_freq16g` |
| 6 | **Stride from the legs.** The gait reference asks the legs for what the wheels can't give at their real top speed (35 rad/s, was 38), faded from 7 m/s (was 6.5). Imitation weight goes from 1.5 to 2. Thigh swing amplitude is rewarded up to a 0.20 rad standard deviation at 5 m/s or more (weight 1.5). | `gait_imitation16g`, `knee_imitation16g`, `thigh_swing16g` |
| 7 | **Leg speed cost by terrain.** Strict on rough tiles (from 0.8 of rated speed, weight −3, as in 16e). Relaxed on smooth tiles (from 0.95, weight −1). | `terrain_split16g` |
| 8 | **Honest flat command.** On the flat tile the command the actor sees is the command it's rewarded on, launch lane included. The flat speed limit is 7 m/s (floor and ceiling). Speed is tracked within 0.5 m/s above 3.5 m/s (weight 2). | `Phase16gVelocityCommand._honest_flat`, `fast_track16g` |
| 9 | **Strict on the tiles we fail.** <ul><li>The rough-tile slow lane covers 70 % of forward segments (was 60 %): the actor sees 4–7.5 m/s and is rewarded at 3–3.5.</li><li>More blocks (0.14), steps (0.06) and bars (0.08); flat goes from 0.39 to 0.36.</li><li>Actuator delay is 10–40 ms (was 5–35), for the 30 ms latency self-collision.</li></ul> | `phase16g_env_cfg.py` |
| — | **Unchanged:** 39.5 rad/s wheel cap with the hard penalty at 40, blocks/steps limit 3 m/s, payloads, pushes, and everything from 16b–16f. | |

## Checks (Mac, CPU)

- **`test_phase16g.py` passes:**
  - config: 88 terms, the same clock in env and actor, cap 39.5, flat limit 7, delay lag 2–8;
  - stance band: 0 at the stance, 17 for a 7.7 cm squat in the launch window, 0 on rough tiles outside a launch;
  - launch lock: 0 at the launch pose, 23 for p16f_500's fold, 0 after the window;
  - fast track.
- **Live env (96 envs, 120 steps):**
  - flat envs: no gap between the command the policy sees and the rewarded command (0.0);
  - rough-lane envs: they see 3.5–7.3 m/s and are rewarded at 3.0;
  - launches: detected, with the stance captured;
  - all new terms: finite.
- **2-iteration training run:** clean. The exported policy carries the new clock (f_max 3.4) and the 39.5 rad/s cap, and `deploy.yaml` has lin_vel_x −1 to 7.

## Run (DOD)

```bash
bash scripts/train_phase16g.sh          # finds logs/**/phase16f/**/model_500.pt; 4096 envs, 1200 iterations
```

## What to watch

| Log key | Expected |
|---|---|
| `stance_band`, `launch_lock` | toward 0 |
| `thigh_swing`, `fast_track` | rising |
| `twist/honest_frac`, `twist/launch_events`, `twist/rough_frac` | in use |
| `speed_levels/cap/flat` | 7.0 |
| `wheel_limit` | stays near 0 |
| `Episode_Termination/base_contact` | not rising |

## Evaluating it

Run the usual 98-run sweep (no stacked) and the 44-run ladder. Then run the launch check on the ladder runs:

```bash
python scripts/launch_check_dhav1w.py results/p16g_<ckpt>/ladder
```

It passes a launch at ≤ 2.5 cm drop and ≤ 3° pitch change (the sprint reference level). The checkpoint targets:

| Metric | Target |
|---|---|
| Sweep | ≥ 95/98 |
| Ladder | 44/44 |
| Launch check | every launch |
| Flat held speed at 6–7 m/s | ≥ 5.5 m/s |
| Wheel time above 40 rad/s | < 1 % |
| Leg torque saturation (median) | ≤ 15 % |

## Knobs

| Area | Variables (defaults) |
|---|---|
| Stance | `XT16G_STANCE_W` (−3), `XT16G_BAND` (0.015), `XT16G_LAUNCH_GAIN` (4), `XT16G_STANCE_H` (0.43), `XT16G_LOCK_W` (−1), `XT16G_LOCK_S` (0.8), `XT16G_SPINUP_W` (−0.05), `XT16G_JUMP` (1.5), `XT16G_LAUNCH` (0.35) |
| Gait | `XT16G_F_MAX` (3.4), `XT16G_WHEEL_TOP` (35), `XT16G_IMIT_W` (2), `XT16G_SWING_W` (1.5), `XT16G_SWING_STD` (0.20), `XT16G_LEG_SPEED_SMOOTH_W` (−1), `XT16G_LEG_SPEED_U0` (0.95), `XT16G_LEG_SPEED_ROUGH_W` (−3) |
| Speed | `XT16G_HONEST` (1), `XT16G_VX_MAX` (7), `XT16G_FAST_TRACK_W` (2) |
| Rough / latency | `XT16G_ROUGH` (0.7), `XT16G_LAG_MIN` (2), `XT16G_LAG_MAX` (8) |
| Wheels | `XT16G_WHEEL_CAP` (39.5, never above 40) |
| Training run | `XT16G_ITERS` (1200), `XT16G_SAVE_EVERY` (100) |

`XT16F_*` and older knobs still apply underneath.

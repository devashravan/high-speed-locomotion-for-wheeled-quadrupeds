# Phase 16h: baseline B1 p1_2159 with leg-driven speed to 6 m/s, member A's wheel terms and a strict stance

Warm start and teacher: **p1_2159** (`p1_2159_c70`, team baseline B1, a posture student of e6 @2000).

## The starting point: DOD, latest evaluator

| | p1_2159 | p16g_700 (our best) |
|---|---|---|
| Sweep (98 runs, no stacked) | **98** | 96 |
| Ladder (44 runs) | 43 (falls going backward at −1 m/s with 20 kg) | 44 |
| Dash 100 m / held speed at a 7 m/s command | 18.05 s / 5.97 m/s | 22.99 s / 4.49 m/s |
| Launch drop ≤ 2.5 cm (flat and 20 kg, 3–7 m/s) | 7/10 | 2/10 |
| Sweep runs with a wheel above 40 rad/s | **61** (peak 49.1, up to 34 % of a payload run) | 22 |
| Speed at a −1 m/s command | **−0.38** | −0.96 |
| Speed at a 4 m/s command | **3.50** | 3.92 |
| Leg torque saturation (median) | 37 % | 0 % |

Why p1_2159 is fast, from the ladder runs:

- **The speed comes from its legs:** a 4.2 Hz stride, 0.20 rad front-thigh swing and 0.27 rad rear-calf swing, with real leg torque. Ours swings about half as much (0.07–0.09 and 0.11–0.13 rad), at 0 % torque saturation.
- **Its wheels are about the same as ours:** 36.9 rad/s at 6 m/s.
- **Its launch is gentle:** the wheels are at 3–4 rad/s 0.1 s after the command steps up. Ours jump to 29 rad/s and fold the rear legs.

**Where its wheel overspeed comes from:** the big leg swing adds the calf's rotation to the wheel-joint speed. In our env, a 39.5-capped p1_2159 still exceeds 40 rad/s on 2.5 % of steps (3–7 % at commands of 3 m/s and up; p99 44 rad/s), on flat, curbs, rubble and rough ground.

## Compatibility

p1_2159 was trained with our `EstimatorMLPModel` and has the same 360-input actor layout as ours (6 frames × 60). Its export is mirror-averaged.

`MirrorCapEstimatorModel` loaded from `model_2159.pt` reproduces `model_2159_jit.pt` exactly (max difference 0.0) with the cap off. Its critic has 414 inputs, as ours does. So the warm start transfers the actor, critic and estimator unchanged.

## Why our line stops at 4.5–4.9 m/s

**Rolling limit:** under the 40 rad/s rule, the wheels give about 3.1 m/s; the rest must be leg stroke. From the flat ladder at 7 m/s:
- **p1_2159:** wheels roll 3.20 m/s and the legs add 2.79.
- **p16g_700:** wheels roll 3.06 m/s and the legs add 1.47.

**Why a fast stroke is penalised:** a fast stroke means fast calf rotation (p95 15.2 vs 9.9 rad/s), which adds to the wheel-joint speed and spikes it above 40 at touchdown. In the 16g env, at targets ≥ 5 m/s (reward per step × 1000):

| | p16g_700 | p1_2159 |
|---|---|---|
| `wheel_limit` | −781 | **−59,413** |
| Total | +3,813 | **−55,013** |

Every run since 16b (cap + steep penalties) shrank its stride: 5.67 m/s for p16_1000, then 4.95, 4.83 and 4.49.

## What changes

| # | Change | Where |
|---|---|---|
| 1 | **Wheels: member A's terms.** Off: the steep `wheel_limit` (−10 from 39.5), `wheel_overspeed` from 34 rad/s, and the `wheel_cat` soft termination from 39. In: member A's `wheel_overspeed` (above 44 rad/s, weight −0.005) and `touchdown_rim_match` (−0.5). The rim-match term only charges a wheel that lands spinning against the ground, which is the cause of the joint spikes; stance propulsion stays free. The policy's own cap keeps every wheel target ≤ 39.5. | `phase16h_env_cfg.py`, `touchdown_rim_match16h` |
| 2 | **Stride frequency and calf rotation from member A's gait** (weight 2). Swing std and stride frequency are rewarded up to member A's at each target speed; started fully by 4 m/s, where member A's stride is only half-started (its 4 m/s dip). Table below. | `gait_ref16h` |
| 3 | **Teacher anchor** to the frozen p1_2159 (its whole gait), weight 1 → 0.3 over 1500 updates. Left out: backward and 3.2–4.8 m/s. The actor is frozen for the first 50 updates while the critic adapts. | `AnchorPPO` |
| 4 | **Stance before and at every run, payload included:** <ul><li>**Pre-run stand lock** (−2): leg joint speed, wheel spin, vertical speed, pitch rate and drift > 0.10 rad from the stance cost, until the first launch. The first 0.5 s after a reset is free.</li><li>**Stance band:** −6, ×6 in the 2 s after a launch, ×0.3 while cruising so the stride height isn't charged.</li><li>**Leg lock:** −4, 1.0 s, joints free within 0.06 rad.</li><li>**Wheel ramp:** −4 (wheels ≤ 4 + 60·t rad/s for 0.8 s).</li></ul> | `stand_lock16h`, `stance_band`, `launch_lock`, `wheel_ramp16h` |
| 5 | **Speed cap 6 m/s for this phase:** flat limit, stick, every terrain ceiling and `deploy.yaml` lin_vel_x. 7 comes next. | `XT16H_VX_MAX` |
| 6 | **Our gait-clock and walking-cap terms off**: gait and knee imitation, clock contact, thigh swing, adaptive gait, walking-wheel excess and walk tracking, knee activity. The leg speed cost is off on smooth tiles and −1 from 0.9 of rated speed on rough ones. The leg torque cost goes to −0.5. | |
| 7 | **Reverse and handover:** the backward lane covers 15 % of segments; tight tracking from 2.8 m/s (weight 2.5). | |
| 8 | **p1_2159's PPO settings:** lr 1e-5 (adaptive, KL 0.0075), entropy 0.001, its std kept (legs 0.10–0.30, wheels 0.05–0.40), CaT as in our runs. | `phase16h_rl_cfg.py` |
| — | **Unchanged from 16g:** terrains and shares, honest flat command, rough-tile slow lane, payloads, pushes, 10–40 ms latency, posture terms. | |

member A's stride on the flat ladder (DOD), and the reference built from it:

| Command | Speed held | Stride | Thigh swing std F / R | Calf swing std F / R | Reference (f, thigh F/R, calf F/R) |
|---|---|---|---|---|---|
| 3 | 2.86 | rolling | .003 / .007 | .006 / .022 | — (not asked below 3.5) |
| 4 | 3.52 | 3.67 Hz | .055 / .059 | .029 / .090 | 3.8 Hz, .10/.08, .09/.12 |
| 5 | 4.90 | 4.00 Hz | .148 / .120 | .142 / .166 | 4.0 Hz, .15/.12, .14/.17 |
| 6 | 5.80 | 4.17 Hz | .196 / .127 | .210 / .264 | 4.2 Hz, .20/.13, .21/.26 |

**Run length:** 3000 iterations, saved every 100. Pick by evaluation.

## Checks (Mac, CPU)

- **`test_phase16h.py` passes:**
  - config: 91 terms; steep wheel terms off; member A's overspeed > 44 and rim match on; gait reference, stand lock and stricter launch terms; speed cap 6; history 6; cap 39.5; anchor 1 → 0.3 over 1500; 3000 iterations;
  - p1_2159 reproduced to 0.0, and the export caps its wheels at 39.5 where it asks up to 71;
  - a driven 4.2 Hz stride is read back as 4.4 Hz; the reward is 0.94 for member A's swing, 0.39 for a small one, 0 at 2 m/s;
  - the stand lock is 0 when still, positive for a calf folded 0.35 rad before the run, and free while settling and running.
- **Gait check in this env** (96 envs, 400 steps, targets ≥ 5 m/s, reward per step × 1000):

  | | Before (16g rewards) | After (16h rewards) |
  |---|---|---|
  | p16g_700 (small stride) | +3,813 | **−4,880** |
  | p1_2159 (big stride, capped) | −55,013 | **−935** |

  The fast gait is now the better-paid one.
- **Pre-run and launch costs on p1_2159:**
  - stance band: −1.38 at launch, −0.20 while cruising, −0.11 standing;
  - leg lock: −1.82;
  - stand lock: −0.65, from it moving or sinking before the run in this env, which is what we want fixed.
- **Launcher:** PASS, warm start, anchor 0.0010 → 0.0005 over 3 iterations; resume tested earlier.

## Run (DOD)

```bash
bash scripts/train_phase16h.sh      # P1 defaults to ../team_models/baseline_b1/p1_2159_c70; 4096 envs, 3000 iterations
```

## What to watch

| Log key | Expected |
|---|---|
| `Loss/actor_frozen` | 1 for the first 50 iterations, then gone |
| `Loss/anchor` | small (≈ 0.001 at the start); a steady rise means the policy is drifting from p1_2159 |
| `Episode_Reward/gait_ref` | rising |
| `Episode_Reward/touchdown_rim_match` | toward 0 |
| `Episode_Reward/stand_lock`, `stance_band`, `launch_lock`, `wheel_ramp` | toward 0 |
| `Episode_Reward/fast_track`, `twist/back_frac` | rising / about 0.15 |
| `Episode_Termination/base_contact` | not rising |

Training-log speed is not comparable to the evaluation: with launches, rough tiles, blocks, payloads and pushes, p1_2159 itself averages about 3.7 m/s at targets ≥ 5 in this env. Judge speed by the ladder.

## Evaluating it

Run the usual 98-run sweep (no stacked), the 44-run ladder and the launch check on every 100th checkpoint (ladder speeds to 6). Compare with p1_2159.

| Metric | Target |
|---|---|
| Sweep | ≥ 97/98 |
| Ladder | 44/44 |
| Flat held speed at a 6 m/s command | ≥ 5.8 m/s |
| Speed at a 4 m/s command | ≥ 3.9 |
| Speed at −1 m/s | ≤ −0.85 |
| Launch drop (flat and 20 kg) | ≤ 2.5 cm on every launch |
| Sweep runs with a wheel above 40 rad/s | report; fewer than p1_2159's 61 |

## Knobs

| Area | Variables (defaults) |
|---|---|
| Teacher / anchor | `P1` (folder), `XT16H_TEACHER`, `XT16H_ANCHOR_W0` (1), `XT16H_ANCHOR_W1` (0.3), `XT16H_ANCHOR_FADE` (1500), `XT16H_ANCHOR_LR` (1e-4), `XT16H_FREEZE` (50) |
| PPO | `XT16H_LR` (1e-5), `XT16H_KL` (0.0075), `XT16H_ENTROPY` (0.001), `XT16H_STD_LEG(_MIN)` (0.30 / 0.10), `XT16H_STD_WHEEL(_MIN)` (0.40 / 0.05) |
| Wheels | `XT16H_WHEEL_CAP` (39.5, never above 40), `XT16H_OVERSPEED_W` (−0.005, above 44), `XT16H_RIM_W` (−0.5) |
| Gait | `XT16H_GAIT_W` (2), `XT16H_LEG_SPEED_ROUGH_W` (−1), `XT16H_TORQUE_W` (−0.5) |
| Stance | `XT16H_STAND_W` (−2), `XT16H_STANCE_W` (−6), `XT16H_LAUNCH_GAIN` (6), `XT16H_CRUISE_GAIN` (0.3), `XT16H_LOCK_W` (−4), `XT16H_RAMP_W` (−4), `XT16H_RAMP_RATE` (60) |
| Speed / reverse | `XT16H_VX_MAX` (6), `XT16H_BACK` (0.15), `XT16H_TRACK_ON` (2.8), `XT16H_FAST_TRACK_W` (2.5) |
| Training run | `XT16H_ITERS` (3000), `XT16H_SAVE_EVERY` (100), `XT16H_HISTORY` (6, must match the warm start) |

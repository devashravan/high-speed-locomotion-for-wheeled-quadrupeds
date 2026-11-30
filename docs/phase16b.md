# Phase 16b: p16_1000 continued, stability over speed

p16_1000 is still our best checkpoint: 95/107 on the scenario sweep with the latest evaluator. Viewing it in MuJoCo showed four problems, and a measurement battery confirmed them. The numbers below come from the steady window, t > 4 s, with the latest evaluator.

| Problem | p16_1000 measured |
|---|---|
| Wheels above XTerra's 40 rad/s limit (above it, the hardware hands the joint and wheel states over to base states) | 32 % of the time at 4 m/s, 54 % at 5–6 m/s, peak 41.5 rad/s |
| Pure rolling up to 3 m/s; the legs never step | 0.1° of thigh/calf motion at 1–3 m/s |
| Yaw at 1.5 rad/s: wheels only, legs twitch, the body shakes | 23–29 °/s roll/pitch rate |
| Nose-down at speed, when accelerating and in turns | +3 to +5° (+ = nose down) |
| Front hips tucked inward at speed | −5° at 5–6 m/s (rear −5 to −7°) |

**Causes**
- **Wheel speed:** the wheel feed-forward (cmd / R) asks for about 58 rad/s at 5 m/s. The deploy clip cuts that to 45, and the wheels then run torque-saturated at 40–42 rad/s.
- **Frozen legs:** every gait reward was switched on only above 3 m/s, and every penalty on gait-shaping was at full strength below 3 m/s.

## What changed

The base is the Phase 16 env (the one p16_1000 trained in), warm-started from `runs/p16_1000/model_1000.pt`. Its terrains, speed grid and network carry over exactly.

### 1. Wheel speed

| Piece | Where | Setting |
|---|---|---|
| Hard cap on the 4 wheel targets, applied after the feed-forward | inside the policy (`rl/phase16b_model.py`, `WheelCapMirrorModel`), in training and in the exported TorchScript | 38 rad/s |
| Quadratic cost on measured wheel speed | `wheel_overspeed` | from 34 rad/s; 2.25 per wheel at 40 |
| CaT soft termination | `wheel_cat` | from 37 rad/s |

- `deploy.yaml` and the input/output contract are unchanged. The targets simply never ask for more than 38 rad/s.
- `scripts/test_phase16b.py --jit` checks this. p16_1000 asked for more on 197 of 200 test inputs.
- Rolling alone now tops out at 3.27 m/s, so above that the legs must supply the speed.

### 2. Speed ceiling

- 5 m/s on flat and random rough, 4.5 m/s elsewhere.
- `deploy.yaml` gets `lin_vel_x [-1, 5]`.
- Stability first; speed comes later.

### 3. Legs whenever the robot moves

- A **motion gate**, `m = max(|vx|, |wz|)`, turns on the trot reference (`gait_imitation`, weight 1.5) and the contact clock (`gait_clock_contact`, weight 1.0) from 0.5 m/s, or from 0.5 rad/s of turning.
- **Below the wheels' share of the speed**, the reference is a **hybrid step**: an 8 cm stride with a 4 cm lift, while the wheels carry the rest of the speed. Above it, it is Phase 8's push stride.
- **Penalties that discouraged stepping** now relax on the motion gate from 0.5 m/s instead of from 3 m/s of forward command: action rate, smoothness, vertical speed, soft landing, air dwell, contact cycles and stance symmetry. Joint-position deviation relaxes gradually up to 3 m/s.
- `wheel_air_time` starts at 0.8 m/s.
- **Leg drive** (stroke, protraction, reach) starts at 2.8 m/s, just below the new rolling limit.

### 4. Yaw gait

- A **15 % turning lane**: 0–2.5 m/s at 0.5–1.5 rad/s, with 30 % of those turns on the spot. The trot clock steps the legs, which is the yaw gait.
- `turn_shake` prices roll/pitch rate while turning.
- Yaw tracking weight ×1.5.
- **Yaw target cap:** 4 m/s² / |vx| (tipping is about 4 m/s²).
- `deploy.yaml` gets `ang_vel_z ±1.5`.

### 5. Posture

| Term | What it does | Setting |
|---|---|---|
| `pitch_band` | Prices nose-down at every speed; level to 4° nose-up is free | weight −15 |
| `nose_cat` | CaT on nose-down | from 3° |
| `hip_abs` | Prices hip ab/adduction linearly beyond 2° (the old squared `hip_zero` cost only about 0.008 at 5°) | weight −5 |
| Hip CaT | Tightened from 17° to 7° | |

### 6. Terrain mix

Moves from Phase 16's sprint mix to its full mix over the first 600 iterations.

## Checks before launch (Mac CPU)

- **`test_phase16b.py`: PASS.** It checks the config (terms, gates, ranges, CaT order, hip selector) and that the exported wheel targets never exceed 38 rad/s.
- **3-iteration smoke training** from p16_1000 (32 envs) ran cleanly:
  - warm start transferred the actor and critic;
  - speed grid carried by terrain name;
  - `deploy.yaml` `lin_vel_x [-1, 5]`, `ang_vel_z ±1.5`;
  - the TorchScript file exported;
  - every new term gave finite, sensibly sized values;
  - turning lane active (`twist/turn_frac` > 0).
- **The cap alone, before any training** (battery on the smoke export):
  - wheel peak 38.2–39.9 rad/s, never over 40;
  - but 5 m/s gives only 4.0 m/s, with the nose 8.8° down;
  - so the speed has to come back through the legs. That is what this run teaches.

## Run (DOD)

```bash
bash scripts/train_phase16b.sh          # 4096 envs, 3000 iterations, warm start p16_1000, ~3.5 h
```

## What to watch in the log

| Log key | Expected |
|---|---|
| `wheel_overspeed`, `wheel_cat` | Near 0 after a few hundred iterations |
| `gait_clock_contact`, `gait_imitation` | Rising: the legs are stepping |
| `pitch_band`, `nose_cat`, `hip_abs` | Falling |
| `turn_shake` | Falling |
| `twist/turn_frac` | About 0.15 |
| `speed_levels/*` | Flat should climb back toward 5 m/s |
| `Episode_Termination/*` | Falls stay low |

## Choosing a checkpoint

Choose by evaluation, not by the training log. On every 500th checkpoint, in this order:

1. **The posture / leg / wheel battery** (`p16b_probe.py`):
   - wheel peak under 38 rad/s and never over 40;
   - leg amplitude above 3° at 1–3 m/s;
   - nose within 0 to 4° nose-up;
   - |hip| under 2°;
   - turn shake under 10 °/s.
2. **the team evaluator's 107-run sweep**, against p16_1000 (95).

## Knobs (env vars, read at registration)

| Area | Variables (defaults) |
|---|---|
| Speed and turning limits | `XT16B_VX_MAX` (5.0), `XT16B_WZ_MAX` (1.5) |
| Wheel speed | `XT16B_WHEEL_CAP` (38 rad/s), `XT16B_WHEEL_SOFT` (34), `XT16B_WHEEL_HARD` (37), `XT16B_WHEEL_W` (−2) |
| When the gait switches on | `XT16B_GAIT_V0` / `XT16B_GAIT_V1` (0.5 / 1.0 m/s), `XT16B_YAW_K` (1.0) |
| Low-speed step shape | `XT16B_STRIDE` (0.08 m), `XT16B_LIFT` (0.04 m) |
| Gait weights | `XT16B_IMIT_W` (1.5), `XT16B_CLOCK_W` (1.0) |
| Turning lane | `XT16B_TURN` (0.15), `XT16B_TURN_VX` (2.5), `XT16B_TURN_SPOT` (0.3), `XT16B_TURN_WZ0` (0.5), `XT16B_YAW_ACC` (4.0) |
| Turn shake and yaw tracking | `XT16B_SHAKE_W` (−0.2), `XT16B_YAW_TRACK` (×1.5) |
| Posture | `XT16B_PITCH_W` (−15), `XT16B_NOSE_CAT` (3°), `XT16B_HIP_W` (−5), `XT16B_HIP_CAT` (0.12 rad) |
| Terrain mix | `XT16B_SPRINT_IT` (0), `XT16B_BLEND_IT` (600) |
| Training run | `XT16B_ITERS` (3000), `XT16B_LR` (1e-4), `XT16B_ENTROPY` (0.0005), `XT16B_SAVE_EVERY` (100) |

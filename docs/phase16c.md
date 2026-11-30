# Phase 16c: walk at low speed, roll to gain speed, up to 6.5 m/s

Warm start: **p16b_2700**, the best Phase 16b checkpoint. On the scenario sweep it passed 81/107 and kept its wheels under 40 rad/s, but it has two problems:
- It rolls on its wheels at 1–3 m/s, with thigh/calf motion of only 0.2–0.6°.
- It turns on its wheels: in the videos, yaw at 1.5 rad/s shakes and the legs twitch.

The user's direction:
- At low speed the robot should walk like a legged dog, with the wheels barely used.
- The wheels come in only to gain speed.
- Train up to 6.5 m/s on every terrain without losing stability.

## Why the rewards alone failed in Phase 16b

Phase 16b paid for stepping from 0.5 m/s: a trot reference with an 8 cm stride, a contact clock and air time. The policy earned those rewards by holding the reference leg pose while still rolling. Air-time reward stayed near 0.01 for the whole run.

As long as the wheels can carry the robot, rolling is cheaper than walking, so a reward alone loses.

## What changes

| # | Change | Where |
|---|---|---|
| 1 | **Wheel limit tied to commanded speed, inside the policy** (see table below). Blended in from Phase 16b's flat 38 rad/s cap over the first 800 updates (`walk_mix`, a checkpoint buffer, so resume-safe). Exported in the TorchScript file; deploy contract unchanged. | `rl/phase16c_model.py` (`WalkCapMirrorModel`, `WalkPPO`) |
| 2 | **No coasting:** measured wheel speed more than 2 rad/s above the limit is priced quadratically (weight −1). | `mdp/phase16c.py` `wheel_walk_excess` |
| 3 | **Walking-stride reference:** the wheel share of the trot reference follows the limit, so at 1–2 m/s the reference asks for real strides of 0.2–0.36 m with a 5 cm lift. Gait terms switch on from 0.3 m/s or 0.3 rad/s. Gait weight 1.5, contact clock 1.5, air time 2.0 from 0.3 m/s. | `gait_imitation16c` |
| 4 | **Walking is trained:** 25 % of commands fall in a low-speed lane at 0.3–2.5 m/s. | command cfg |
| 5 | **6.5 m/s ceiling on every terrain**; `deploy.yaml` gets `lin_vel_x [-1, 6.5]`. | speed curriculum |
| — | Unchanged from Phase 16b: the 38 rad/s cap and wheel penalties, posture terms, turning lane, turn shake, NaN-safe constraint terms. | |

**The wheel limit (change 1):**

| Commanded speed | Wheel speed allowed | Rolling speed that allows |
|---|---|---|
| up to 2.0 m/s, and turning on the spot | 3 rad/s | 0.26 m/s |
| 2.0–3.5 m/s | rises linearly to 38 rad/s | |
| 3.5 m/s and above | 38 rad/s | 3.27 m/s |

At 0–2 m/s the legs have to carry the robot. Above 2 m/s the wheels come in to add speed.

**How the 6.5 m/s ceiling stays stable (change 5):** each tile's ceiling rises only while robots on it pass the speed exam without falls. Rough tiles therefore climb toward 6.5 m/s only as fast as they stay stable. Above about 3.3 m/s the speed has to come from the legs (XTerra §5: wheels ≤ 40 rad/s, so rolling gives at most 3.44 m/s).

## Checks (Mac, CPU)

`test_phase16c.py` passes:
- **config:** terms, 6.5 m/s on every terrain, low-speed lane, `WalkCapMirrorModel` + `WalkPPO`;
- **limit formula:** correct at both ends of the blend;
- **exported file:** wheel targets never exceed the limit for the commanded speed written into the observation:

  | Command | Worst wheel target |
  |---|---|
  | 1 m/s | 3.0 rad/s |
  | 2 m/s | 3.0 rad/s |
  | 3 m/s | 26.3 rad/s |
  | 5 m/s | 38.0 rad/s |

The 8-iteration smoke run from p16_1000 (ramp shortened to 5 updates) ran cleanly: `walk_mix` reached 1.0, value loss was about 1.3–2.0, and every new term gave finite values. The launcher's end-to-end test also passed.

## Run (DOD)

```bash
bash scripts/train_phase16c.sh          # finds logs/**/phase16b/**/model_2700.pt; 4096 envs, 3000 iterations
```

## What to watch

| Log key | Expected |
|---|---|
| `walk_mix` | reaches 1 at iteration 800 |
| `wheel_air_time` | rising, well above Phase 16b's ~0.01 |
| `gait_clock_contact`, `gait_imitation` | rising |
| `wheel_walk_excess` | near 0 |
| `twist/error_vel_xy` at low speed | recovering after the ramp |
| `speed_levels/*` | climbing toward 6.5 |
| `Episode_Termination/*` | expect a dip in episode length during the ramp, while the legs learn to walk |

## Choosing a checkpoint

1. **Quick 20** (`~/Desktop/p16_1000/quick20.py`), with leg motion at 2 m/s as the walking check.
2. **Yaw fight.**
3. **the scenario sweep.** Watch drift on rough terrain at 3.5–5 m/s, Phase 16b's weak spot.

## Knobs

| Area | Variables (defaults) |
|---|---|
| Walking limit | `XT16C_WALK_WHEEL` (3 rad/s), `XT16C_WALK_RAMP` (800) |
| Speed ceiling | `XT16C_VX_MAX` (6.5) |
| Gait switch-on | `XT16C_GAIT_V0` / `XT16C_GAIT_V1` (0.3 / 0.6) |
| Gait weights | `XT16C_IMIT_W` (1.5), `XT16C_CLOCK_W` (1.5), `XT16C_AIR_W` (2.0) |
| Gait shape | `XT16C_LIFT` (0.05 m) |
| No-coasting penalty | `XT16C_WALK_W` (−1) |
| Low-speed lane | `XT16C_LOWSPEED` (0.25) |
| Training run | `XT16C_ITERS` (3000), `XT16C_SAVE_EVERY` (100) |

`XT16B_*` and older knobs still apply underneath.

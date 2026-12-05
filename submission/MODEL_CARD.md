# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy (forward, sideways and yaw): checkpoint 7296 of run `m38`. It is
trained and tested under the organiser's actual wheel speed limit (33-35 rad/s, modelled as wheel-joint damping), the
measured leg torque-speed curve and braking = the flipped motoring curve. On flat ground at the top forward command
(7 m/s) it peaks at 6.16-6.29 m/s and covers 100 m from standing in 17.9-18.3 s (W 35 / 34 / 33). It is the
sim-to-real version of the previous submission (m36b @6997): it keeps the same-side front and rear wheels apart under
timing faults (delay that drifts or jumps, missed commands), so it falls far less often when the robot's timing is not
the simulator's. Every joint stays at >= 95 % of its torque limit for at most ~35 % of the dash. It is a single
trained network.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with a behaviour-cloning term
  (`TrackBCPPO`, copy from a rule-wrapped teacher on selected rows); actor MLP `[512, 256, 128]` fed by a
  velocity-estimator MLP `[256, 128]`, critic MLP `[512, 256, 128]`, ELU, fixed LR
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0. Gains as in `deploy.yaml` (unchanged).

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term
holds its own 6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

Term-major matters. A step-major layout of the same numbers is a different
input and the policy will behave like noise with no error raised.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target.

**Critic observation — 414 dims**, privileged: proprioception plus true base
linear velocity, contacts, terrain features and payload. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml` (the same file as for m36b).

## Training

- **Command:** `scripts/mjlab/train.py` (task above), `--num_envs 4096`, one run per stage
  (`bash train/run_stage.sh 67_m38`; stage file `train/stages/67_m38.env`; all 67 stages in `train/LINEAGE.md`).
- **Lineage:** ... → m22 @5342 (drifting delay) → m26 @6000 (wheel limit 33-35) → m35 @6698 (shake rule) →
  m36b @6997 (rough ground at speed) → **m38 @7296**: 300 iterations from 6997.
- **Teacher of the last stage:** g04 (`checkpoints/teachers/g04_for_m38.pt`, rebuilt by
  `train/teachers/build_teacher_67.sh`) = m36b with the two front thigh targets offset by -0.04 rad, gated by the
  forward command (0 below 5.0 m/s, full from 6.5 m/s). The offset was chosen by Steer-Search-Distil
  (`docs/METHOD.md`, section 6): a one-parameter grid over front and rear thigh offsets on common random numbers,
  gated on self-contact under timing faults and stiffer motors; copied with the stage-66 recipe.
- **PPO:** **num_steps_per_env** 48 · **LR** 1e-5 fixed · **epochs** 5 · **minibatches** 8 · **γ** 0.99 · **λ** 0.95 ·
  **entropy** 0.001 · **clip** 0.2 · wheel limit randomised 33-35 rad/s.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0, rsl-rl-lib 5.4.0, PyTorch 2.13.0.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, iteration 7296 | `5b82796ff9812e6ae3bc321ff0ab02f16ff63c35fad3d382164aab261c709556` |
| `final_weights.pt` | full checkpoint (actor, critic, estimator) = `checkpoints/67_m38/model_7296.pt` | `7a1e10b00fb0315d1fa6215ecbb70f3d92cf235a8f5c7c4e59977d82c4510079` |
| `deploy.yaml` | action/observation/gain contract | `d039fa4b58240d32e46a317b8a875bebd036fe202fed7f76bf22f1904753c1e9` |
| `agent.yaml` | runner config | `87e33a97b7d937543185823bfad4dea64c2ac2dacc65d61857270e80bd87be88` |

## Evaluation

**1. Command sweep** — `scripts/eval_policy_dhav1w.py` as shipped (its own motor model), flat terrain, 8 s per
command, 2.5 s transient discarded (means include the acceleration for the fast rows). No run fell.

| Command | Measured mean | Height (m) |
|---|---|---|
| vx −1.00 | vx −0.978 | 0.467 |
| vx −0.50 | vx −0.488 | 0.455 |
| vx 0.00 | vx +0.000 | 0.437 |
| vx +0.50 | vx +0.483 | 0.433 |
| vx +1.00 | vx +0.957 | 0.442 |
| vx +2.00 | vx +1.970 | 0.461 |
| vx +3.00 | vx +2.867 | 0.457 |
| vx +4.00 | vx +3.798 | 0.458 |
| vx +5.00 | vx +4.559 | 0.445 |
| vx +6.00 | vx +5.163 | 0.427 |
| vx +7.00 | vx +5.903 | 0.401 |
| vy −1.00 | vy −0.914 | 0.471 |
| vy −0.50 | vy −0.512 | 0.459 |
| vy +0.50 | vy +0.511 | 0.459 |
| vy +1.00 | vy +0.915 | 0.471 |
| ωz −1.00 | ωz −0.893 | 0.447 |
| ωz −0.50 | ωz −0.446 | 0.436 |
| ωz +0.50 | ωz +0.446 | 0.436 |
| ωz +1.00 | ωz +0.892 | 0.447 |

**2. 100 m dash and battery** — scenario evaluator (`eval/scenario/eval_obj4.py`, battery `eval/scenario/zero5.py`),
measured leg curve, braking = flipped curve, wheel limit W, observation noise, 12 seeds per cell (results:
`logs/eval/m38/`).

| | W 35 | W 34 | W 33 |
|---|---|---|---|
| 100 m dash, command 7 | 17.91 s | 18.11 s | 18.32 s |
| peak forward speed | 6.29 | 6.22 | 6.16 |
| same command, 20 ms action delay | peak 5.77, 18.98 s | 5.72, 19.17 s | 5.67, 19.37 s |

- 0 failures in 12 per W on: dash at 0 / 20 ms, braking, 250 N push at top speed, turning, uneven ground, 15 / 25
  degree slopes, steady commands 2-6, drifting delay (20 ms). 250 N push: 0 failures in 36 per W. 10 cm blocks:
  19 failures in 108 runs (5 / 3 / 11 of 36 at W 35 / 34 / 33; m36b 14 of 108).
- Slopes 15 / 25 deg uphill: 3.23 / 2.15 m/s (W 34). Steady commands 2 / 3 / 4 / 5: 2.01 / 2.92 / 4.04 / 4.74 m/s.
  10 kg payload, dash: 5.12 m/s held, no failure.
- Motor rule (share of the dash at >= 95 % torque, < 35 %): knee 33.7-34.9 % at W 33 / 34 / 35 (9 of 9 dashes), thigh
  <= 25.5 %, others lower.

**3. Sim-to-real** — `eval/scenario/hw2_sweep.py`, command 7, W 34, four tasks (dash, push, brake, uneven 4 cm).
Final qualification on fresh seeds 10000-10059 (never used while choosing), 240 runs per condition:

| condition | m36b (previous submission) | **m38** |
|---|---|---|
| nominal | 0 | **0** |
| delay drifting 0-20 ms | 81 | **6** |
| delay jump 6 → 20 ms | 56 | **0** |
| two missed commands in a row | 34 | **9** |
| motors 20 % stiffer (kp x1.2) | 52 | **30** |
| 2 % missed commands at 6 ms | – | 9 |
| kp x1.2 and kd x1.2 | – | 13 |
| battery sag (realistic bundle) | – | 0 |

- 36 fresh seeds x (dash, uneven), failures of 72: delay drifting 6-30 ms 50 → **12**; 5 % missed commands
  12 → **10**; friction 0.2 (wet grass) 9 → **5**; grip falling 0.5 → 0.2 mid-dash 10 → **9**.
- 12 seeds x 4 tasks, no failures for m38: IMU mounting tilt ±2°, attitude-filter lag 10 / 20 ms, tilt error under
  acceleration (both signs), policy loop at 45.5 / 55.6 Hz, joint friction 0.2 / 0.5 N m, joystick-style ramp, full
  yaw / sideways at speed and release + relaunch (also under drifting delay, where m36b failed 11 of 36), 10 kg
  payload, friction 0.5 / 0.35, the stick past the 7.0 clip. Full reverse (-1 m/s) commanded at cruise: 1 of 24
  (m36b 5). Stale 20 ms sensor frame: uneven 3 of 12 (m36b 6).
- No high-frequency chatter: the lag-1 autocorrelation of the leg action steps is +0.41 to +0.86 (a policy that
  buzzes on hardware shows about -0.7).
- Held speed at command 7, W 35, 3 seeds (mean of the last 8 s of a 20 s run): 6.17 m/s at 0 ms, 5.64 m/s at 20 ms.

## Known limitations

- **Motors stiffer than modelled** (kp x1.2): 30 of 240 runs fail, by pitching nose-over at top speed. The biggest
  remaining sim-to-real risk.
- **10 cm obstacles:** 10 cm blocks fail 19 of 108 runs (more at W 33); a single 10 cm kerb at 2 m/s can stall it.
  A 10 kg load on a front rack can pitch over when braking from 4 m/s.
- **Wet grass** (friction 0.2) on bumps: about 1 run in 7 fails.
- **Delay costs speed:** with 20 ms delay the held speed at command 7 drops from 6.17 to 5.64 m/s. Delays above 30 ms
  are outside the tested envelope; 30 ms is the worst case tested.
- **Under-commanded tracking at mid and high speed:** command 5 gives ~4.7 m/s, command 6 ~5.2-5.3 m/s.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.

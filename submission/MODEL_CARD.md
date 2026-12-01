# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy (checkpoint 3289 of run `m14`). It tracks
forward, sideways and yaw commands, including combinations of them while moving, and
reaches 6.48 m/s on flat ground (100 m from standing in 17.3 s).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` (last stage)
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with an added behaviour-cloning term;
  actor = velocity estimator MLP `[256, 128]` (→ 3) feeding an actor MLP
  `[512, 256, 128]`, mirror-symmetric; critic MLP `[512, 256, 128]`; ELU
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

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

The authoritative machine-readable version of all of this is `deploy.yaml`.
Command range: vx −1.0 … 7.0 m/s, vy ±1.0 m/s, ωz ±1.0 rad/s. Gains and actuator
values are the repository's.

## Training

- **Command:** `python scripts/mjlab/train.py --task <task> --num_envs 4096
  --num_steps_per_env 48 --resume_from <previous checkpoint>`, one run per stage
- **Stages:** 3289 iterations in total over several stages: velocity estimator and speed
  curriculum, sprint with leg propulsion, command tracking and turning, motor torque
  limits, posture, then speed. The last stages copy a *teacher* into the network: the
  previous policy plus simple hand-written rules on its own observations (e.g. a calmer
  start, a longer stride at top speed, sideways and turning inside the trot). No rule is
  shipped; `final.pt` is the network alone. Last stage: 310 iterations.
- **Seed:** 42 · **num_steps_per_env:** 48 · **LR:** 2e-5 fixed · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.001 · **clip** 0.2 ·
  **copy-term weight** 1000
- **Curriculum:** none in the last stages. Terrain: flat, obstacles of 2–10 cm, rough and
  uneven ground. Randomization: action delay 0–30 ms, 250 N pushes, 10 kg payload with
  COM shifts, wheel friction, the measured leg torque-speed curve.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.7
- **Hardware:** 1× NVIDIA GeForce RTX 4070 SUPER

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, iteration 3289 | `d579b6298804ed469aba9f2edfd17e5ebaf7d001fb313b2fe8a9335bc7d1a1aa` |
| `final_weights.pt` | raw training checkpoint of the same iteration | `37c7cde117d2e7013afd3bb82e9d6a0b41123f011460ea9d6c6592fb6e782175` |
| `deploy.yaml` | action/observation/gain contract | `76a1c669be6cc558665f8a81cd7ff015f54953cec0aadcbeb03b93dd3c8a7f3d` |
| `agent.yaml` | runner config, incl. the activation function | `74a7ebb452fb47b18cca99110c6e6dd41dffef38755ebbb660ab7fa2767907af` |

## Evaluation

`scripts/eval_policy_dhav1w.py`, flat terrain, 8 s per command, 2.5 s
transient discarded. Nominal stance height 0.44049 m. Motor law: measured leg
torque-speed curve, braking limited by the same curve.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −0.975 (err 0.025) | 0.467 | no |
| vx −0.50 | vx −0.486 (err 0.014) | 0.455 | no |
| vx 0.00 | vx +0.001 (err 0.001) | 0.438 | no |
| vx +0.50 | vx +0.507 (err 0.007) | 0.435 | no |
| vx +1.00 | vx +0.993 (err 0.007) | 0.446 | no |
| vx +2.00 | vx +2.002 (err 0.002) | 0.466 | no |
| vx +3.00 | vx +2.918 (err 0.082) | 0.461 | no |
| vx +4.00 | vx +3.856 (err 0.144) | 0.459 | no |
| vx +5.00 | vx +4.938 (err 0.062) | 0.449 | no |
| vx +6.00 | vx +5.726 (err 0.274) | 0.430 | no |
| vx +7.00 | vx +5.770 (err 1.230) | 0.419 | no |
| vy −1.00 | vy −0.941 (err 0.059) | 0.472 | no |
| vy −0.50 | vy −0.513 (err 0.013) | 0.459 | no |
| vy +0.50 | vy +0.514 (err 0.014) | 0.459 | no |
| vy +1.00 | vy +0.941 (err 0.059) | 0.472 | no |
| ωz −1.00 | ωz −0.894 (err 0.106) | 0.448 | no |
| ωz −0.50 | ωz −0.447 (err 0.053) | 0.435 | no |
| ωz +0.50 | ωz +0.447 (err 0.053) | 0.435 | no |
| ωz +1.00 | ωz +0.895 (err 0.105) | 0.448 | no |

Aggregate over 19 runs: `vx_err_rms` 0.160 m/s, `yaw_err_rms` 0.079 rad/s,
`track_lin_exp` 0.901, CoT 0.21–0.85 for forward commands, `alive_frac` 1.00, no falls.

The 6 and 7 m/s rows are 8 s means that still include acceleration. Other tests
(xTerra's MuJoCo driver, sensor noise on):

- **100 m dash at the 7 m/s command:** 6.48 m/s peak, 6.36 m/s held, 17.3 s; with
  10 / 20 ms action delay 6.53 / 6.36 m/s peak. No falls.
- **Moving combined commands:** (3, 0.5, 0) → 3.06 / 0.50; (3, 0, 0.5) → 2.86 / 0.51;
  (2, 0, 1) → 1.89 / 0.92 (vx / vy or ωz).
- **Obstacles** (4 and 8 cm uneven ground, 10 cm blocks and bars, mixed) at top speed:
  190 of 216 runs pass.
- **Pushes** of 250 N and sim-to-real cases (delay, noise, gain and torque changes):
  96 of 102 pass, no falls.
- **10 kg payload** (centred and off-centre): 7 of 7 pass; 5.3 m/s at the 7 m/s command.
- **Slopes:** 2.30 m/s on 15°, 1.53 m/s on 25° at the 7 m/s command. No falls.
- **Wheel friction 0.2–1.0:** no leg spread, no falls.

## Known limitations

- **Slopes are slow** (2.30 m/s on 15°). There is no slope in the training terrain.
- **Top speed is about 6.5 m/s**, so the 6 and 7 m/s rows are under-tracked.
- **Sideways at speed is partial:** at 5 m/s forward a 0.5 m/s sideways command
  gives 0.29 m/s.
- **30 ms action delay** gives a leg or wheel self-contact in 9 of 36 dashes.
- **Pushes at top speed** are not always recovered within 4 s (none falls).
- **High motor use in the sprint:** rear knees near their torque limit about half
  the time; wheel speed peaks at 41.2 rad/s.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
python scripts/export_final.py --check submission/final.pt
python scripts/eval_policy_dhav1w.py --policy submission/final.pt --terrain flat \
  --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -1 -0.5 0.5 1 --wz -1 -0.5 0.5 1 \
  --duration 8 --transient 2.5
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository (`CHANGES.md` lists every change from the baseline,
`docs/REPRODUCE_M14.md` the last stage). Robot description (MJCF/STL/URDF):
xTerra Robotics.

# Model card — DHAV-Hy high-speed locomotion (p16j_1700)

A blind, proprioceptive velocity-tracking policy for DHAV-Hy that drives on its wheels up to ~3 m/s and adds a
leg stride on top of the rolling wheels above that. It holds 5.99 m/s at a 7 m/s command on flat ground and
runs the 100 m dash in 17.9 s from a standing start in sim2sim. It passes 142 of the 150 robustness runs below;
the failures are listed under **Known limitations**.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16j` (`scripts/train_phase16j.sh`), checkpoint
  `model_1700` of run `2026-11-29_10-29-29_p16j` (`logs/him_rsl_rl/mjlab/dhav1w/phase16j/`).
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels.
- **Algorithm:** `rsl_rl` PPO via `XTerraOnPolicyRunner`, with left-right symmetry data augmentation
  (`xterra_loco/mjlab/rl/symmetry.py`) and, during training only, a behaviour-cloning anchor to two earlier
  checkpoints of our own (`xterra_loco/mjlab/rl/phase16j_model.py:DualAnchorPPO`).
- **Actor:** `xterra_loco/mjlab/rl/phase16h_model.py:MirrorCapEstimatorModel`
  - MLP `[512, 256, 128]`, ELU;
  - a velocity estimator MLP `[256, 128]`, ELU, trained with its own loss on the true base velocity, whose
    output is fed to the actor;
  - mirror-symmetric output: μ(s) = ½ [ f(s) + M_a f(M_s s) ];
  - a smooth wheel-speed cap at 7.9 action units (39.5 rad/s at the wheel scale 5.0).
- **Critic:** MLP `[512, 256, 128]`, ELU, privileged observations (not used at deploy time).
- **Control:** 50 Hz policy, 200 Hz physics. Leg joints take position targets, wheels take velocity targets.
  Action scales: hip 0.125, thigh / calf 0.25, wheel 5.0.

## Interfaces

**Actor observation.** A 6-frame history, **term-major** (each term holds its own 6 frames contiguously,
oldest first; the first frame is back-filled at reset). Per frame:

| term | dims |
|---|---|
| velocity command (vx, vy, ωz) | 3 |
| base angular velocity (× 0.25) | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

**Action — 16 dims**, per leg in order FL, FR, RL, RR; within each leg hip, thigh, calf, wheel. The first three
are position targets, the fourth a wheel velocity target.

**Velocity limits (`deploy.yaml`, `twist_command`):** `lin_vel_x` [-1.0, 7.0] m/s, `lin_vel_y` [-0.5, 0.5] m/s,
`ang_vel_z` [-1.5, 1.5] rad/s. Full forward stick is 7.0 m/s, which the policy was trained against; it holds
5.96 m/s there.

The authoritative, machine-readable contract (joint order, scales, PD gains, clips, observation layout) is
`deploy.yaml`.

## `final.pt` is TorchScript; `final_weights.pt` is the training checkpoint

- `final.pt` is the TorchScript export the trainer writes next to every checkpoint (`model_1700_jit.pt`). It
  takes the flat, term-major actor vector exactly as `deploy.yaml` describes it and returns the 16 actions, with
  the velocity estimator, the mirror averaging and the wheel cap inside the file. It is the deployed policy.
- `final_weights.pt` is the rsl_rl state-dict checkpoint of the same iteration (`model_1700.pt`: actor, critic,
  estimator, optimiser). The actor is not a plain MLP, so a loader that rebuilds only an MLP from
  `actor_state_dict` will not reproduce it; rebuild it with `MirrorCapEstimatorModel` from `agent.yaml`, or use
  `final.pt`.
- `scripts/eval_hs_dhav1w.sh submission/final.pt` and `scripts/sim2sim_mujoco_dhav1w.py --policy submission/final.pt`
  load `final.pt` directly.

## Training

The policy is the product of a chain of warm-started stages; each continues the previous network.

| Stage | Start from | Iterations | What changed |
|---|---|---|---|
| Phase 16h | team baseline B1 (p1_2159, a posture-trained student of our own team) | 1400 of 3000 | wheel cap 39.5 rad/s, reverse, a stride reference for 3–5 m/s, strict launch stance, teacher anchor |
| Phase 16i | p16h_1400 | 1000 of 1500 | legs at every speed and in turns, free launch, quiet legs before the run, trunk parallel to the ground |
| Phase 16j | p16i_1000 | **1700** of 2500 | p16i_100's high-speed leg stride (anchor), level stance before the run, higher yaw steps, flat cap 6.5 → 7.0 m/s |

- **Phase 16j settings:** 4096 envs, `num_steps_per_env` 24, lr 3e-5 adaptive-KL (`desired_kl` 0.01), 5 epochs,
  8 minibatches, γ 0.99, λ 0.95, entropy 0.002, clip 0.2, leg action-noise std floor 0.12, seed 42.
  Anchors (training only): leg actions toward p16i_100 while running fast and straight (weight 0.5 → 0.1 over
  600 updates), all actions toward p16i_1000 below 3 m/s walking / rolling straight (weight 0.3); the actor was
  frozen for the first 50 updates while the critic learned the new terms. Rewards and curriculum:
  `config/dhav1w/phase16j_env_cfg.py` and the phase configs it builds on (`docs/phase16h.md`, `docs/phase16i.md`,
  `docs/phase16j.md`).
- **Terrain:** flat, random rough, obstacles, steps, curbs, blocks, ridges, rubble, washboard, waves, with a
  per-terrain speed curriculum (flat up to 7.0 m/s).
- **Domain randomisation:** ground friction 0.25–1.5; encoder bias ±0.015 rad; payload / CoM (inertia
  randomisation and a payload up to 20 kg with offsets ±7 cm x / y, +14 cm z); 150–250 N pushes for 0.1 s and
  random yaw moments; leg Kp ×0.8–1.2, Kd ×0.75–1.25, strength ×0.8–1.1; velocity kicks; wheel rolling
  resistance; 10–40 ms actuator delay; the measured leg torque-speed curve.
- **Hardware:** 1× NVIDIA RTX 5090 for Phases 16h and 16j; Phase 16i on a second GPU host.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, iteration 1700 | `6bcfe67695ff9c2f14c5eee07ff6baca7bc717140f6ec95aaeeb2b5c299979bc` |
| `final_weights.pt` | rsl_rl checkpoint, iteration 1700 | `7bd72c5b8ca068a1cf263e9df9cd87c04f8b5f9dc24fffc548e54f088f4cbd4c` |
| `deploy.yaml` | action / observation / gain contract (schema v2) | `e489ba13b0410833c008d072059df8c62c8fc51e721bbef4392d2b103284c9f6` |
| `agent.yaml` | runner config, incl. the actor class and activation | `b59aa9d6de5cb3a8056c017969aa04e2d45a1fb510883b720b08211edcb53471` |

The same files, plus `env.yaml` and the evaluation tables, are in `runs/p16j_1700/`.

## Evaluation

Noise-free MuJoCo sim2sim through `deploy.yaml`, with the measured actuator curves.

**Speed ladder** (every integer forward command, 10 s; pass = no fall, no self-contact, no trunk contact): **44/44**.
Held forward speed (m/s):

| command | −1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|---|
| flat | −0.83 | 0.00 | 0.81 | 1.95 | 3.19 | 3.91 | 5.01 | 5.84 | **5.99** |
| 6 cm uneven | −0.83 | 0.00 | 0.81 | 1.74 | 2.80 | 3.53 | 4.39 | 5.05 | 4.81 |
| 20 kg payload | −0.88 | 0.00 | 0.84 | 1.81 | 2.74 | 3.34 | 3.99 | 4.35 | 4.61 |
| 10 kg corner payload + 3 × 250 N pushes | −0.89 | 0.08 | 0.88 | 1.85 | 2.88 | 3.56 | 4.32 | 4.79 | 4.87 |

**100 m dash** (standing start, 7 m/s command, line heading hold): 17.91 s, held 5.99 m/s, mean 5.59 m/s,
cost of transport 0.74, wheels ≤ 37.5 rad/s, no fall.

**150-run robustness battery: 142/150.** 95/98 on the scenario sweep: dash, control, payload to 20 kg with
CoM offsets, 23/23 push cases, 10 cm bars / blocks, friction 0.3–1.2 and split ice, 10–30 ms latency,
observation noise, ±20 % Kp / Kd / torque all pass; the three 10 cm step runs fail (self-collision). 47/52 on
the extra runs: standing calibration, ground types, inclines and plateaus, ridges, wet and ice, braking, extra
robustness. Tables in `runs/p16j_1700/tests/`.

## Known limitations

- **10 cm steps at full stick self-collide.** All three 10 cm step runs at 7 m/s end in leg-to-leg contact
  (the robot still finishes the 100 m; wheels peak at 44 rad/s there).
- **Rough ground with payload can fail.** Rubble at full stick leaves the track; rubble with 10 kg, and a 10°
  plateau with 20 kg, end in a trunk contact.
- **Lateral commands are not tracked.** A 0.5 m/s side command gives ~0.00–0.07 m/s; the robot does not step
  sideways.
- **Yaw is under-tracked.** A 1.5 rad/s spin on the spot gives 1.03 rad/s; at full forward stick with full yaw
  it turns at 0.72 rad/s and slows to 2.1 m/s.
- **It stands about 8.7° nose-down and levels out when it starts.** In every launch the pitch changes by
  9–12.5° in the first second (the body drop stays ≤ 2.3 cm). It does not fall, but the launch is not level.
- **Standing still on a 10° uphill or a 10° cross-slope, it creeps** (85 cm and 14 cm during the run, against a
  10 cm limit).
- **Top speed is ~6 m/s, not 7.** It holds 5.84 / 5.99 at 6 / 7 m/s on flat and less with payload or on rough
  ground (table above). Above ~3 m/s the wheels are at ~36 rad/s and the extra speed comes from the leg stride.
- **Legs run near their torque limits at full speed:** 47–60 % of steps saturate a leg joint at 6–7 m/s, and
  braking from full speed can ask the calves for more than the flipped motor curve allows on hardware.
- **Wheel clip in `deploy.yaml` is ±45 rad/s,** the value it trained with. The training wheel cap keeps the
  commanded speed at ≤ 39.5 rad/s; the measured peak is 37.5 rad/s on flat and 44 rad/s over 10 cm steps.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
python scripts/check_submission.py submission
```

Training: `scripts/train_phase16h.sh` → `scripts/train_phase16i.sh` → `scripts/train_phase16j.sh`, each
warm-started from the checkpoint in the table above (paths in each launcher's header).

## Provenance

Config, training code and model architecture: this repository. Robot description (MJCF/STL/URDF): xTerra
Robotics. Left-right symmetry augmentation follows Mittal et al., ICRA 2024.

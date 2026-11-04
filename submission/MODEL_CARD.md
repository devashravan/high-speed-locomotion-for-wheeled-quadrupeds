# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy with a learned base-velocity
estimator in front of the actor, and the first of our checkpoints that climbs
stairs. Trained from xTerra's Phase1 recipe through our Phase2 (estimator +
tracking-gated curricula) and Phase3 Stages 1-3 (energy, PS push, stairs,
stair stepping). Checkpoint `runs/p3_s3/model_7299.pt`; this folder holds its
TorchScript export. It replaces `runs/p3_s1d/model_4299`, which stalled at
the first riser of 8-10 cm stairs.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3` with `XT_STAGE=3`
  (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py`),
  warm-started through Stage 1 (`runs/p3_s1d/model_4299`) and Stage 2
  (model_5800) from `xTerra-...-Phase2` (`runs/p2_run5/model_3500`).
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels.
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) via
  `xterra_loco.mjlab.rl.estimator:EstimatorPPO` (stock PPO plus a separate
  Adam step for the estimator), runner `Dhav1wVelocityRunner`
  (`XTerraOnPolicyRunner`). Adaptive-KL LR schedule.
- **Actor:** `xterra_loco.mjlab.rl.estimator:EstimatorMLPModel`
  - estimator MLP 324 → 256 → 128 → 3 (ELU): reads the actor history minus
    the command terms (columns 18:342) and predicts body-frame linear velocity;
    trained by MSE against the simulator's true velocity, never by PPO.
  - actor MLP 363 → 512 → 256 → 128 → 16 (ELU) on
    `[360-d actor obs, stop-grad(v̂)]`.
  - no observation normalization; Gaussian head, per-dim std capped at 0.5.
- **Critic:** MLP `[512, 256, 128]`, ELU, 414-d privileged input.
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term
holds its own 6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command (vx, vy, ωz) | 3 |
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

The authoritative machine-readable version of all of this is `deploy.yaml`
(xTerra's schema v2, unchanged; nothing about the estimator is in it).

**Trained command range** (`deploy.yaml` → `twist_command`): vx −1.0 … 4.0 m/s
(the speed curriculum's box at iteration 7299, at its 4.0 ceiling), vy ±0.5
m/s, ωz ±1.0 rad/s. On the stairs terrain training capped commands at 1.0 m/s
and 0.3 rad/s. The trainer writes `params/deploy.yaml` at run start, with the
curriculum's starting box (vx ±0.5); the range here is the box the checkpoint
actually reached. The contract is otherwise byte-identical to model_4299's.
Pose command held at nominal (ranges `[0, 0]`).

## `final.pt` is TorchScript, not a state dict

The actor is not a plain MLP (its first layer is 363 wide), so a state-dict
checkpoint cannot be rebuilt by a loader that assumes one. `final.pt` is
therefore the model's own deployment export
(`EstimatorMLPModel.as_jit()`, scripted with `torch.jit.script`): input the
flat 360-d actor vector exactly as `deploy.yaml` describes it, output the 16
actions, estimator inside. `torch.jit.load("submission/final.pt")` is all
that is needed; `scripts/sim2sim_mujoco_dhav1w.py` and
`scripts/eval_policy_dhav1w.py` take that path automatically.

The export is bit-identical to the training-time deterministic forward
(max |Δaction| = 0 on random inputs). The state-dict checkpoint it came from
is `runs/p3_s3/model_7299.pt` with its `params/`; regenerate this folder with

```bash
python scripts/export_policy_jit.py runs/p3_s3/model_7299.pt --submission
```

then set `twist_command.lin_vel_x` in `deploy.yaml` to `[-1.0, 4.0]` (above).

The trainer also writes `model_<N>_jit.pt` next to every checkpoint it saves.

## Training

- **Command:** `scripts/train_phase3.ps1 -Stage 3 -Iters 1500 -Envs 2048
  -From <stage 2 run>/model_5800.pt` (Windows) / `XT_STAGE=3 python
  scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3
  --num_envs 2048 --resume_from <previous checkpoint>`.
- **Stages:** xTerra Phase1 recipe → Phase2 (estimator, velocity curriculum
  gated on tracking error, terrain curriculum gated on tracking, 30 s
  episodes; `runs/p2_run5/model_3500`) → Phase3 Stage 1, 3500 → 4299 (energy,
  envelope, overshoot fix) → Stage 2, 4299 → 5800 (stairs column, bounded
  energy bonus, 150–250 N force pushes, self-collision) → Stage 3, 5800 → 7299
  (stair stepping: a training-only riser-contact flag that pays a lifted leg,
  charges pushing on a riser and lifting both wheels of a pair together, and
  pays the rise of the ground under the body; risers 5–12 cm, treads
  40 → 20 cm). Every change from the baseline, with formulas, is in
  `CHANGES.md`.
- **Seed:** 42 · **envs:** 3072 (Stages 1–2), 2048 (Stage 3) ·
  **num_steps_per_env:** 24 · **LR:** 1e-3 adaptive-KL (`desired_kl` 0.01) ·
  **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 ·
  **entropy** 0.003 · **clip** 0.2 · **estimator LR** 1e-3.
- **Curriculum:** speed cap raised when the fleet tracks the current cap
  (rel. error < 20 % or abs. error < 0.15 m/s, falls < 8 %, abs. error
  < 0.35 m/s), lowered on the reverse; terrain level promoted on
  distance-along-command ratio ≥ 0.9 (0.5 on stairs), demoted on < 0.4 or a
  fall. Terrain: flat, rough, slopes, discrete obstacles, and 4-step
  up-and-down staircases (risers 5 → 12 cm, treads 40 → 20 cm by level).
- **Domain randomization:** wheel friction 0.25–1.5; base pseudo-inertia
  scaled −7 % … +43 % (≈ a 10 kg payload) with COM offsets ±7 cm x/y and
  −3 … +14 cm z, one draw per episode; horizontal force pushes 150–250 N for
  0.1 s every 5–10 s; leg actuator delay 1–4 physics steps; observation noise
  on the actor group; self-collision on.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.11.0+cu128, NumPy 2.4.6, Python 3.12.13.
- **Hardware:** 1× NVIDIA RTX 4050 Laptop (6 GB).

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript deployment policy, iteration 7299 | `bb42cdcb0e208b98aad010583236db31527495aa909a6a3bba62aa88d4d60197` |
| `deploy.yaml` | action/observation/gain contract (schema v2) | `a37a3feaeebc6238d47df2c3f618db94b2156ef22890466f554f65f9a4402ceb` |
| `agent.yaml` | runner config, incl. activation and model classes | `44b775fc044866e74698eed0d7cd16049e2f52592e38e0f6bd98e54ff5efe14d` |

## Evaluation

All numbers are noise-free MuJoCo sim2sim through `deploy.yaml`, from this
`final.pt` / `runs/p3_s3/model_7299.pt`. Robot mass 22.9 kg; "10 kg" is a
10 kg payload at +14 cm. Per-test tables: `runs/p3_s3/tests/`.

**Flat, 6 s per command, 2 s transient discarded** (xTerra's main-branch
`eval_policy_dhav1w.py`, unmodified, loading this `final.pt`):

| Command | Measured | Fell |
|---|---|---|
| vx 0.00 | vx +0.004 | no |
| vx +1.00 | vx +1.053 (err RMS 0.053) | no |
| vx +3.00 | vx +3.102 (err RMS 0.103), ωz +0.083 | no |
| ωz −1.00 | ωz −0.809 | no |
| ωz +1.00 | ωz +0.817 | no |

**Stairs, 20 steps, 1.5 m/s command, 4 m run-up** (`tests/stairs_20steps.md`):

| Riser / tread | 0 kg | 10 kg |
|---|---|---|
| 8 cm / 35 cm | all 20 steps, ~8 s | all 20 |
| 8 cm / 20 cm | all 20, ~4 s | all 20 |
| 10 cm / 35 cm | all 20, ~9 s | all 20 |
| 10 cm / 20 cm | all 20, ~9 s | all 20 |

The front wheels leave each riser ~0.18 s apart (one at a time, not a hop).
model_4299 stalled at the first riser in every case. The "FELL" rows in that
table all come after the climb: the robot keeps driving and leaves the 8 m
wide test landing over its end or side.

**Obstacle course** (`scripts/eval_obstacle_course.py`, one rollout: flat →
8 cm bumps → 3 × 10 cm steps up and a 30 cm drop back → 10 cm hurdle → ramp
to 60 cm → 60 cm drop → flat): passes everything up to the 60 cm drop with
and without 10 kg. Without payload it lands the drop at 69.6° pitch; with
10 kg it flips there (73°).

**Scenario suite** (`tests/flat.md`, `tests/payload.md`):

| Scenario | Command | Result |
|---|---|---|
| flat | 3.0 m/s | 3.09 / 3.06 m/s (0 / 10 kg), CoT 0.46 / 0.36 |
| turn at speed | 2.0 m/s + 0.6 rad/s | 0.60 rad/s |
| 250 N × 0.1 s side push | 2.0 m/s | recovered |
| 6 cm bump field | 1.5 m/s | 1.50 / 1.44 m/s (0 / 10 kg), no falls |

## Known limitations

- **Drifts left on a straight command in MuJoCo.** +0.08–0.09 rad/s at 3 m/s
  (14.6 m sideways over 31 m), +0.04 at 2 m/s; ~0.01 in the training sim. It
  holds a lopsided rear stance that is yaw-neutral in MuJoCo-Warp only, and
  only partly answers a corrective yaw command. With an operator steering it
  is a small trim; in an open-loop straight-line test it shows. Phase3 Stage 4
  (yaw-moment randomization + stance symmetry) is the fix in training.
- **60 cm drops are landed nose-down** (69.6°) and flip with 10 kg.
- **Top speed is 3.1 m/s**, below the 3.44 m/s rolling limit, though the
  speed curriculum trained to 4.0 m/s commands.
- **Yaw tracking at the top of the range is ~81 %** (±1.0 rad/s → ±0.81).
- **Lateral motion is weak.** Trained only to ±0.5 m/s; the sideways stepping
  gait (Phase3 Stage 5) is not in this checkpoint.
- **No fall recovery.**
- **Not hardware-validated.** Simulation only; friction and payload were
  randomized but the actuator curve is the repo's first-order model.
- **The velocity estimator is proprioceptive only** and not checked against a
  real IMU.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
python scripts/test_suite_dhav1w.py -p runs/p3_s3/model_7299.pt
python scripts/eval_obstacle_course.py -p runs/p3_s3/model_7299.pt
```

## Provenance

Config and code: this repository (`CHANGES.md` lists every change from
xTerra's baseline). Robot description (MJCF/STL/URDF): xTerra Robotics.
Velocity-estimator design after the concurrent-estimator pattern in recent
blind-locomotion work; wheel/energy terms adapted from Yang et al.,
arXiv 2601.10723.

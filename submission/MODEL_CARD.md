# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy with a learned base-velocity
estimator in front of the actor. Trained from xTerra's Phase1 recipe through
our Phase2 (estimator + tracking-gated curricula) and Phase3 Stage 1 (energy
term, envelope match, overshoot fix). Checkpoint `runs/p3_s1d/model_4299.pt`;
this folder holds its TorchScript export.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3` with `XT_STAGE=1`
  (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py`),
  warm-started from `xTerra-...-Phase2` (`runs/p2_run5/model_3500`).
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
  - no observation normalization; Gaussian head, per-dim std capped at 0.6.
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
(the speed curriculum's box at iteration 4299), vy ±0.5 m/s, ωz ±1.0 rad/s.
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
is `runs/p3_s1d/model_4299.pt` with its `params/`; regenerate this folder with

```bash
python scripts/export_policy_jit.py runs/p3_s1d/model_4299.pt --submission
```

The trainer also writes `model_<N>_jit.pt` next to every checkpoint it saves.

## Training

- **Command:** `scripts/train_phase3.ps1 -Stage 1` (Windows) /
  `XT_STAGE=1 python scripts/mjlab/train.py --task
  xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 --num_envs 3072
  --resume_from <previous checkpoint>`.
- **Stages:** xTerra Phase1 recipe → Phase2 (estimator, velocity curriculum
  gated on tracking error, terrain curriculum gated on tracking, 30 s
  episodes; `runs/p2_run5/model_3500`) → Phase3 Stage 1 for 800 iterations
  (3500 → 4299, resumed across four runs after machine crashes).
  Every change from the baseline, with formulas, is in `CHANGES.md`.
- **Seed:** 42 · **envs:** 3072 · **num_steps_per_env:** 24 · **LR:** 1e-3
  adaptive-KL (`desired_kl` 0.01) · **epochs:** 5 · **minibatches:** 8 ·
  **γ** 0.99 · **λ** 0.95 · **entropy** 0.005 · **clip** 0.2 ·
  **estimator LR** 1e-3.
- **Curriculum:** speed cap raised when the fleet tracks the current cap
  (rel. error < 20 % or abs. error < 0.15 m/s, falls < 8 %, abs. error
  < 0.35 m/s), lowered on the reverse; terrain level promoted on
  distance-along-command ratio ≥ 0.9, demoted on < 0.4 or a fall. Terrain:
  flat, rough, slopes, discrete obstacles to 10 cm.
- **Domain randomization:** wheel friction 0.25–1.5; base pseudo-inertia
  scaled −7 % … +43 % (≈ a 10 kg payload) with COM offsets ±7 cm x/y and
  −3 … +14 cm z, re-drawn every 4–6 s with 20 % of envs held at nominal;
  velocity pushes to ±0.8 m/s every 5–10 s; leg actuator delay 1–4 physics
  steps; observation noise on the actor group.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.11.0+cu128, NumPy 2.4.6, Python 3.12.13.
- **Hardware:** 1× NVIDIA RTX 4050 Laptop (6 GB).

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript deployment policy, iteration 4299 | `51a73728979e848dbe4d75d3a1ed1f24282812dee9f4e03867c8c7ef2955f180` |
| `deploy.yaml` | action/observation/gain contract (schema v2) | `9a6faef345e4899ecd3be03d0e394fba6685348ca61b3f55ef8b92e6d0ed6d6b` |
| `agent.yaml` | runner config, incl. activation and model classes | `5a6632bb4e2a72549dd7605cac5b3a74793c785f5a7e1fb3fac0838cee9748b7` |

## Evaluation

All numbers are noise-free MuJoCo sim2sim through `deploy.yaml`
(`scripts/eval_policy_dhav1w.py`, `scripts/test_suite_dhav1w.py`), from this
`final.pt`. Robot mass 22.9 kg; "10 kg" is a 10 kg payload at +14 cm.

**Flat, 6 s per command, 2 s transient discarded** (xTerra's main-branch
evaluator, unmodified):

| Command | Measured | Fell |
|---|---|---|
| vx 0.00 | vx +0.032 | no |
| vx +1.00 | vx +0.981 (err RMS 0.019) | no |
| vx +3.00 | vx +2.933 (err RMS 0.071) | no |
| ωz −1.00 | ωz −0.771 | no |
| ωz +1.00 | ωz +0.768 | no |

**Full `scripts/eval_hs_dhav1w.sh submission/final.pt` sweep** (flat, vx
−2 … 3, vy ±1.5, ωz ±2, pose sweeps; 31 rollouts): 0 falls, `alive_frac`
1.00, mean `vx_err_rms` 0.043 m/s, mean yaw error RMS 0.103 rad/s. (The
sweep's mean CoT, 1.51, is dominated by the zero- and low-velocity commands
where CoT = P/(m·g·v) diverges; at 3 m/s it is 0.45.)

**Top speed, flat, 8 s:** 3.06 m/s at a 3.5 m/s command, 3.08 m/s at 4.0 m/s
(wheels at 37.8 rad/s of the 40 rad/s limit; the legs are not adding
propulsion). CoT 0.45 at 3 m/s (0.35 with 10 kg).

**Scenario suite** (`runs/p3_s1d/test_suite/summary.md`), each without and
with 10 kg:

| Scenario | Command | Result |
|---|---|---|
| flat | 3.0 m/s | 2.95 / 2.92 m/s, no falls |
| turn at speed | 2.0 m/s + 0.6 rad/s | 0.50 / 0.44 rad/s |
| 250 N × 0.1 s side push | 2.0 m/s | recovered, both |
| 6 cm / 10 cm bump fields | 1.5 m/s | 1.46–1.52 / 1.36–1.43 m/s, no falls |
| single 10 cm step | 1.0 m/s | climbed, 0.91 / 0.69 m/s |
| 8 cm / 10 cm stairs | 1.0 m/s | no fall, but stalls at the first riser |
| 10 cm / 30 cm drop | 1.5 m/s | landed, no falls |
| 2 m drop | 1.5 m/s | fell (out of envelope) |

## Known limitations

- **Top speed is 3.1 m/s, below the 3.44 m/s rolling limit.** The previous
  checkpoint (`runs/p2_run5/model_3500`) reached 3.55 m/s with a leg-push
  gait but overshot low commands and fell on stairs with 10 kg; the energy
  and slip terms added in Stage 1 removed the push and the speed with it.
  Recovering it without the falls is the open item.
- **Yaw tracking at the top of the range is ~77 %** (±1.0 rad/s → ±0.77).
  Turns at 2 m/s with 10 kg are slower still (0.44 of 0.6 rad/s).
- **Lateral motion is weak.** Trained only to ±0.5 m/s and not verified on
  hardware-like friction; the stepping gait for sideways motion (Phase3
  Stage 3) is not in this checkpoint.
- **Stairs are not climbed**, only survived: on 8–10 cm risers the robot
  stops rather than steps. Single 10 cm curbs are climbed.
- **No fall recovery.** Beyond ~30 cm drops or a 2 m fall it does not get up.
- **Not hardware-validated.** Simulation only; friction and payload were
  randomized but the actuator curve is the repo's first-order model.
- **The velocity estimator is proprioceptive only.** It has not been checked
  against a real IMU; a persistent bias in the real sensors would shift it.
- **Zero-command stance** settles at 0.434–0.435 m against the nominal
  0.44049 m.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
python scripts/test_suite_dhav1w.py -p runs/p3_s1d/model_4299.pt
```

## Provenance

Config and code: this repository (`CHANGES.md` lists every change from
xTerra's baseline). Robot description (MJCF/STL/URDF): xTerra Robotics.
Velocity-estimator design after the concurrent-estimator pattern in recent
blind-locomotion work; wheel/energy terms adapted from Yang et al.,
arXiv 2601.10723.

# Model card — DHAV-Hy high-speed locomotion (Robust3 `model_1000`)

A blind velocity-tracking policy for DHAV-Hy that runs a leg-assisted gallop
above the wheels' rolling limit (~3.4 m/s): the wheels roll near their
no-load speed and the stance legs sweep the hubs backward under the body.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3-Dhav1w-Phase3`
- **Run / checkpoint:** `logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint10_robust3/phase3/2026-11-17_19-10-54/model_1000.pt`
- **Code:** branch `rith-run` (this commit). Config: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/highspeed_stride3_gait_sprint10_robust3_env_cfg.py`, runner `highspeed_stride3_gait_sprint10_robust_rl_cfg.py`.
- **Robot:** DHAV-Hy, 16 DoF: 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels. Official `dhav1w.xml`, actuator constants from `dhav1w_constants.py` (unchanged), kp 40 / kd 1.0 (legs), wheel kd 0.5.
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with constraints-as-terminations (CaT) and a supervised velocity-estimator step; this stage adds a teacher anchor (KL to the warm-start policy on the fast flat dash).
- **Actor:** velocity-estimator MLP actor (`xterra_loco/mjlab/rl/velocity_estimator.py`, `VelocityEstimatorMLPModel`): an estimator MLP reads the actor history (command terms removed) and outputs the body-frame linear velocity (vx, vy, vz); the detached estimate is appended to the observation and the policy MLP (`[512, 256, 128]`, ELU) outputs the 16 actions. Left-right mirror-equivariant. Exact widths and activations: `agent.yaml`.
- **Critic:** MLP on privileged observations (true velocity, contacts, terrain, payload); training only.
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity targets. Action scales hip 0.125, thigh / calf 0.25, wheel 5.0 (unchanged).

## Interfaces

**Actor observation — 720 dims.** A 12-frame history, **term-major** (each term holds its own 12 frames contiguously, oldest first). Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command (vx, vy, wz) | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

The velocity estimator is inside `final.pt`; the controller sends only the 720 dims above.

**Action — 16 dims**, interleaved per leg FL, FR, RL, RR; within each leg hip, thigh, calf (position targets), wheel (velocity target).

**Command limits (`deploy.yaml`):** forward vx −1.0 to **7.5 m/s**, yaw rate **±0.5 rad/s**, lateral as trained. The forward limit is set below the trained envelope (9 m/s) on purpose: it is the highest limit that passed our pre-submission checks (below). `deploy.yaml` is the authoritative contract.

## Training

Lineage (each stage a warm start of the previous one, same network):

1. `highspeed_stride3` / `stride3_gait`: a stroke gait where the stance legs sweep the hubs backward (Hound-style motor-operating-region terms).
2. Sprint 3-9: speed envelope, CaT (calf stop margin, hip tuck, tilt, wheel gap), self-contact termination, 12-frame history (exact weight surgery from 6 frames), evaluator contact model (wheel condim 6).
3. Speed 1-6: speed envelope by tracking ratio, one-sided touchdown rim-speed match, stance leg height; Speed6 `model_1000` holds 7.76 m/s.
4. Robust7.7 (Q1): per-env robustness lanes (grass, payload, push, turn) with severity curricula, curbs, stall penalty, teacher anchor.
5. Robust2: lane gate relative to the speed lane, rough ground to 10 cm, payload lane 5-10 kg (judge's cap) over the whole-robot COM box.
6. **Robust3 (this run):** curbs at the full stick inside the dashes, `heading_hold` to π and a straight-line (`line_drift`) penalty, gentler launch (`launch_accel` 4.0 → 1.5). Warm start Robust7.7 `model_1300`, 1500 iterations; `model_1000` chosen by evaluation (below). Exact rollout settings: `agent.yaml`.

Randomisation in this stage includes payload 5-11 kg on every env (0.6 of the COM box) and 5-10 kg over the full whole-robot COM box (±7 / ±7 / +14 cm) in the payload lane, pushes up to 300 N / 0.1 s, friction 0.4-1.2, rolling resistance and contact softness, motor torque / speed ×0.85-1.10, actuator latency 0-40 ms, encoder bias. Details: repo `docs/doc.md` §49-57, `CHANGES.md` §39-48.

## Evaluation

All in MuJoCo with the official `dhav1w.xml`, the policy at this `deploy.yaml` (7.5 m/s / ±0.5 rad/s), heading hold off (no driver correction). Full results: `docs/doc.md` §59.

**Scenario sweep** (`scripts/eval_scenario_dhav1w.sh`: dash, control, 10 kg payload × COM shifts, 250 N pushes, uneven 4-8 cm / 10 cm bars, blocks, step, mixed, friction 0.3-1.2, latency / noise / gain errors, stacked cases; 3 seeds, 93 runs):

| | result |
|---|---|
| runs passed | 81 / 93 |
| in-spec falls / stuck / self-contact | **0 / 0 / 0** |
| failing in-spec cases | the 3 sideways / corner 10 kg payload dashes (the robot turns and leaves the track; no fall) |
| failing beyond-spec cases | 9 stacked worst cases (10 kg corner + 3 pushes + random friction + 20 ms + noise) |
| same sweep at a 7.7 limit | 81 / 93, the same failures |

**Terrain at 10 seeds** (dash groups, 71 runs): 67 / 71 passed; 3 falls (10 cm blocks ×2, mixed course ×1), 1 wheel brush.

**Speed:** held 7.51 m/s at a 7.5 command and 7.75 at 8.5 (flat, 100 m from standing). Motor use with nominal motors: thigh on its torque-speed limit 8 / 12 / 46 % of the time at 5 / 6 / 7 m/s.

**Hardware-like ladder** (`scripts/hw_ladder_dhav1w.sh`: motors ×0.85-0.90, latency 20-40 ms, leg kp ×0.3 within 0.05 rad of a joint limit, friction 0.5, 0 / 10 kg, flat / 6 cm uneven, 3 seeds, 24 runs per limit): falls 1 / 4 / 1 / 1 at 5.5 / 6.0 / 6.5 / 7.0 m/s, all on the uneven track (0 in 48 flat runs); self-contact ≤ 0.02 s in 5 of 96 runs; 10 kg flat 100 m in 21.4-21.7 s.

## Known limitations

- **Off-centre payload:** with 10 kg shifting the whole robot's COM ±7 cm sideways (or at a corner) the gait holds a steady ~0.2 rad/s yaw rate and turns off a straight line within ~5-20 m; it follows only a small part of a corrective yaw command under that load.
- **10 cm blocks / mixed terrain at speed:** ~4 % falls per run at 10 seeds; most falls happen within ~2-3 s of a standing start, while still accelerating onto the feature.
- **Torque and joint margin under weak motors:** with motors ×0.85-0.90 and joint derating the thigh and calf run at their torque limit (p95 1.00) and the calf reaches its extension stop.
- **Gait:** a gallop with no wheel on the ground ~60 % of the time and ~37 ms stances; low yaw authority at speed.
- **Lowering the forward limit does not reduce these failures** (they move between limits); for a cautious first run, command a lower stick instead.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript export of the whole actor (estimator + policy), `model_1000_jit.pt` | `3ef5de455c48c8ec8053cff8a427939472e83d0134b659e077638b068ddd4a04` |
| `final_weights.pt` | the raw checkpoint `model_1000.pt` | `7edd1fe2a5c9270f6da649cc7e3dfbbf9f3dc72c180581ada8be142a1e039b74` |
| `deploy.yaml` | the run's deploy contract, `lin_vel_x` max 7.5, `ang_vel_z` ±0.5 | `e2f5d7996ee138cdc6a44d71953dab634fdcc958ecb7b54432b4f10da381c734` |
| `agent.yaml` | the run's runner / model config | `9fd27e48a6a3c5a27343386364b38527186a1f0122faf41825100c99d1222d07` |

## Reproducing

```bash
python scripts/export_final.py --check submission/final.pt
scripts/eval_scenario_dhav1w.sh submission/final.pt --seeds 3          # scenario sweep at the deploy limits
scripts/hw_ladder_dhav1w.sh submission/final.pt --limits "5.5 6.0 6.5 7.0"
```

## Provenance

Config and code: this repository (`rith-run`). Robot description (MJCF / STL / URDF) and actuator characterisation: xTerra Robotics. Velocity estimator after Zhou, Liu & Wang (IROS 2025); constraints as terminations after Chane-Sane et al. (IROS 2024); motor-operating-region terms after Shin et al. (2023, KAIST Hound).

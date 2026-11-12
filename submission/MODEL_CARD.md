# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy. It runs the 100 m dash from a standing start in
18.25 s (5.48 m/s average, 6.07 m/s top) and keeps its footing on 10 cm bumps, steps, stairs,
30 cm drops, 250 N side pushes and a 10 kg payload. Above the wheels' rolling limit (3.44 m/s) it
drives itself forward with its legs in a trot. The weights are a checkpoint soup [9]: the average
of `model_13500` and `model_14799` (Phase3-Course run) and `model_17000` (Phase3-Turn run,
resumed from 14799), a single network with the same architecture as each of them.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course` and
  `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn` (stage 5)
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO [1, 2] (rsl-rl-lib 5.4.0) via `EstimatorPPO` and
  `XTerraOnPolicyRunner`; actor `EstimatorMLPModel`: a velocity estimator MLP 324 → 256 → 128 → 3
  [5] feeding an actor MLP 363 → 512 → 256 → 128 → 16, mirror-symmetric [10]; critic MLP
  `[512, 256, 128]`; ELU, adaptive-KL LR schedule
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity targets. Action
  scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term holds its own
6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

Term-major matters. A step-major layout of the same numbers is a different input and the policy
will behave like noise with no error raised.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each leg hip, thigh,
calf, wheel. The first three are position targets, the fourth is a wheel velocity target.

**Critic observation — 414 dims**, privileged: proprioception plus true base linear velocity,
contacts, terrain scan and payload. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml`, including the
command range: vx −1.0 … 5.0 m/s, vy ±0.5 m/s, ωz ±1.0 rad/s, base-pose command at nominal.
Training went up to 6.0 m/s; the deploy limit is 5.0 because 6.0 gives no more speed and more
falls on rough terrain (see Evaluation).

## Training

- **Command:** `python scripts/mjlab/train.py --task <task> --num_envs 4096 --resume_from <previous checkpoint>`,
  one run per stage; the exact commands are in `CHANGES.md`
- **Stages:** Phase2 (velocity estimator, tracking-gated curricula) → 3500 → Phase3 Stages 1–4
  (energy term [6], pushes, stairs, mirror-symmetric actor) → 7800 → Stage 5 (sprint commands,
  leg propulsion past the rolling limit) → 9799 → Sprint and Sprint2 (the evaluator's wheel
  contact, skidding-wheel penalty) → 11800 → Course (terrain-capped target speed, obstacles to
  20 cm) → 13500, 14799 → Turn (turning sprint commands, side pushes) → 17000. Checkpoints 13500,
  14799 and 17000 are averaged with `scripts/soup_checkpoints.py`.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-3 adaptive-KL (`desired_kl` 0.01) ·
  **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.001 ·
  **clip** 0.2 · **estimator LR** 1e-3
- **Curriculum:** a fleet-wide forward speed cap raised while the fleet tracks it (up to
  4.0 m/s) [7], plus sprint commands of 3.5–6 m/s on 70 % of eligible envs; terrain levels
  promoted on distance covered along the command [8] over flat, rough, slopes, obstacles up to
  20 cm and stair hills with 5–12 cm risers. Domain randomization [11]: wheel friction 0.25–1.5,
  trunk mass −1 … +11 kg with COM offsets ±7 cm x/y and −3 … +14 cm z, 150–250 N pushes for
  0.1–0.15 s, yaw moment ±1.5 N m, encoder bias, 1–4 step leg actuator delay, actor observation
  noise.
- **Stack:** mjlab 1.5.3 [4], MuJoCo 3.10.0 [3], MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.11.0+cu128, NumPy 2.4.6, Python 3.12.13
- **Hardware:** one desktop GPU workstation, 4096 envs, ~2 s per iteration

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (`soup_13500_14799_17000_jit.pt`) | `3339e295456959386708f157c89ad680d7b6ded136965835e5bad309ca06fdcf` |
| `final_weights.pt` | raw averaged checkpoint (`soup_13500_14799_17000.pt`) | `6faaaa242cb30670476c002035eb702ec24b9fa052c84c9a0f049cd412fab311` |
| `deploy.yaml` | action/observation/gain contract (schema v2) | `68a0ab650b85d5c6393d547a47b5cfefa78b9a6be29d00cabeb0d32613be1806` |
| `agent.yaml` | runner config, incl. the activation function and the mirror flag | `6d1ce0c89c80d90d994bc017c569f3940950b8541fe80246b564ead7e30d257f` |

## Evaluation

`scripts/eval_policy_dhav1w.py`, flat terrain, 8 s per command, 2.5 s transient discarded.
Measured is the mean over the rest of the run; err is its distance from the command. Nominal
stance height 0.44049 m.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −1.012 (err 0.012) | 0.443 | no |
| vx −0.50 | vx −0.403 (err 0.097) | 0.435 | no |
| vx 0.00 | vx −0.000 (err 0.000) | 0.440 | no |
| vx +0.50 | vx +0.513 (err 0.013) | 0.448 | no |
| vx +1.00 | vx +1.115 (err 0.115) | 0.451 | no |
| vx +2.00 | vx +2.237 (err 0.237) | 0.449 | no |
| vx +3.00 | vx +2.943 (err 0.057) | 0.470 | no |
| vx +5.00 | vx +5.725 (err 0.725) | 0.427 | no |
| vy −0.50 | vy −0.487 (err 0.013) | 0.452 | no |
| vy +0.50 | vy +0.487 (err 0.013) | 0.452 | no |
| ωz −1.00 | ωz −0.939 (err 0.061) | 0.445 | no |
| ωz −0.50 | ωz −0.427 (err 0.073) | 0.443 | no |
| ωz +0.50 | ωz +0.423 (err 0.077) | 0.443 | no |
| ωz +1.00 | ωz +0.938 (err 0.062) | 0.446 | no |

Aggregate over 14 runs: `vx_err_rms` 0.106 m/s, `track_lin_exp` 0.915, CoT 0.59 (0.22–0.46 for
forward commands of 0.5–3 m/s, 0.91 at 5 m/s), `alive_frac` 1.00, no falls. At a 5 m/s command
it runs faster than commanded.

Further tests, all through xTerra's MuJoCo driver and this `deploy.yaml`:

- **100 m dash** (`scripts/sim_gap_sweep.py --configs eval --repeats 5`, standing start, 5 start
  headings): 18.25 ± 0.04 s at a 5 m/s command, 5.48 m/s average; 5 m/s after 2.7 s, 5.95 m/s
  over the second 50 m, 6.07 m/s top. At a 6 m/s command: 18.33 s, and 20 failures in 67 runs
  on the 11-terrain sprint against 14 at 5 m/s.
- **250 N side push for 0.1 s at a 5 m/s command** (left and right, 0 and 10 kg): 4 / 4
  recovered, max roll 16°, speed dip under 0.3 m/s, only the wheels touch the ground.
- **Scenario suite** (`scripts/test_suite_dhav1w.py`, 0 and 10 kg): 20 / 22 pass — flat 3 m/s,
  turning 2 m/s + 0.6 rad/s, 250 N push at 2 m/s, uneven 6 and 10 cm, 10 cm step, 8 and 10 cm
  stairs at 1 m/s, 10 and 30 cm drops; both 2 m drop runs fall. Self-collision 0 in every passing
  run except 0.4 % of steps in the 0 kg push and 0.2 % on 10 cm stairs with 10 kg.
- **100 m sprint on 11 terrain types** (`sprint_eval_dhav1w.py`, 5 m/s, 3 layouts each): at
  medium difficulty (obstacles 10 cm, steps 9 cm, rough 6 cm, rubble 10 cm) every terrain is
  finished without a fall except stair hills, at 3.3–4.9 m/s average.
- **Obstacle course** (`scripts/eval_course_dhav1w.py`): finished at 1 m/s (53.5 m in 56.9 s);
  at 3 and 5 m/s it clears the bumps, 10–20 cm blocks, stairs, drop, 12 cm hurdles and the 150 N
  push.

## Known limitations

- **Stairs at full speed.** Every stair-hill run at a 5 m/s command ends in a fall or a body
  contact. At 1 m/s it climbs the 8 and 10 cm stairs with and without payload.
- **Obstacles well above 10 cm at full speed.** At a 5 m/s command, 18 cm blocks (3 of 3 runs),
  15 cm steps (2 of 3) and a 15° side slope (3 of 3) fail; it cannot climb a 25° slope.
- **The obstacle course's 1.4 m walled corridor** with a 90° turn fails at 2 m/s and above.
- **No heading hold.** A push or an obstacle leaves the robot pointing 6–10° off; the driver has
  to steer it back.
- **2 m drops** end in a fall.
- **Top speed is about 6 m/s**, reached at the 5 m/s deploy limit. With 10 kg the cruise drops to
  5.2 m/s.
- **Averaged weights.** The parents come from two runs with the same contract and architecture
  (their `deploy.yaml` files are identical, `agent.yaml` differs only in `run_name`). The
  submitted `deploy.yaml` is theirs with the forward limit lowered from 6.0 to 5.0 m/s.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
python scripts/soup_checkpoints.py runs/p3_soup/soup_13500_14799_17000.pt <course run>/model_13500.pt <course run>/model_14799.pt <turn run>/model_17000.pt
python scripts/export_policy_jit.py runs/p3_soup/soup_13500_14799_17000.pt
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository; `CHANGES.md` lists every change from the baseline. Robot
description (MJCF/STL/URDF): xTerra Robotics.

## References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization
   Algorithms.* arXiv:1707.06347, 2017.
2. RSL-RL, ETH Zurich Robotic Systems Lab. <https://github.com/leggedrobotics/rsl_rl>
3. E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
4. mjlab. <https://github.com/mujocolab/mjlab>
5. Zhou, Liu, Wang. *Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in
   Complex Terrains.* IROS 2025. (Concurrent velocity estimator.)
6. B. Liang et al. *Adaptive Energy Regularization for Autonomous Gait Transition and
   Energy-Efficient Quadruped Locomotion.* ICRA 2025, arXiv:2403.20001. (Bounded,
   tracking-gated energy term.)
7. G. B. Margolis, G. Yang, K. Paigwar, T. Chen, P. Agrawal. *Rapid Locomotion via Reinforcement
   Learning.* RSS 2022, arXiv:2205.02824. (Velocity curriculum.)
8. N. Rudin, D. Hoeller, P. Reist, M. Hutter. *Learning to Walk in Minutes Using Massively
   Parallel Deep Reinforcement Learning.* CoRL 2021, arXiv:2109.11978. (Terrain curriculum.)
9. M. Wortsman et al. *Model soups: averaging weights of multiple fine-tuned models improves
   accuracy without increasing inference time.* ICML 2022, arXiv:2203.05482.
10. M. Mittal, N. Rudin, V. Klemm, A. Allshire, M. Hutter. *Symmetry Considerations for Learning
    Task Symmetric Robot Policies.* ICRA 2024, arXiv:2403.04359.
11. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel. *Domain Randomization for
    Transferring Deep Neural Networks from Simulation to the Real World.* IROS 2017,
    arXiv:1703.06907.

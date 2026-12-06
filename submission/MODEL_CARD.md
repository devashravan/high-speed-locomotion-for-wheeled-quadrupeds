# Model card — DHAV-Hy high-speed locomotion (Tiger @7496)

A blind velocity-tracking policy for DHAV-Hy:
- **100 m dash:** 18.25 s from a standing start, holding 6.18 m/s.
- **Field grounds:** all 25 finished (grass, turf, mud, gravel, cobblestone and others) in 538.2 s in total.
- **Robustness battery:** 147 of 150 runs passed.

It drives on its wheels at low speed and adds a leg-driven trot above the wheels' rolling limit (3.44 m/s at
40 rad/s).

The weights are **Tiger @7496**, m36b @6997 trained for another 500 PPO updates. The fine-tune targets payload at a
corner or to one side, plus a side push toward that load. Every other state is held to m36b by a copy loss. It is
deployed with the wheel velocity capped at **35 rad/s** (`deploy.yaml`). `CHANGES.md` in this folder lists what changed
from m36b at 35 rad/s ("m36bw35") and the measured differences.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Tiger`
  (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_tiger_env_cfg.py`). It is built on `Phase4-W33`, the
  repository's fine-tuning task for m36b (plans 41 and 42).
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF: 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) and 4 driven wheels.
- **Algorithm:** `rsl_rl` PPO [1, 2] (rsl-rl-lib 5.4.0), class `TrackBCPPO` (`xterra_loco/mjlab/rl/joint_bc_m22.py`):
  PPO plus a copy loss toward the parent policy on the rows that should not change.
  - **Actor:** `EstimatorMLPModel`. A velocity-estimator MLP (324 → 256 → 128 → 3) [5] feeds an actor MLP
    (363 → 512 → 256 → 128 → 16). The actor is mirror-symmetric [10].
  - **Critic:** MLP `[512, 256, 128]`, ELU activations.
- **Control:** 50 Hz. Leg joints take position targets and wheels take velocity targets. Action scales: hip 0.125,
  thigh and calf 0.25, wheel 5.0. Wheel targets are clipped at ±35 rad/s.

## Interfaces

**Actor observation — 360 dims.** A 6-frame history laid out **term-major**: each term holds its own 6 frames
contiguously, oldest first. Each frame has 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (relative to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

Term-major matters. A step-major layout of the same numbers is a different input, and the policy will behave like noise
with no error raised.

**Action — 16 dims**, interleaved per leg in the order FL, FR, RL, RR, and within each leg hip, thigh, calf, wheel. The
first three are position targets; the fourth is a wheel velocity target.

**Critic observation** (training only, not available at deploy time): privileged proprioception plus the true base
velocity, contacts, terrain scan, payload and external forces.

The authoritative machine-readable version of all of this is `deploy.yaml`. It includes:
- the command range: vx −1.0 … 7.0 m/s, vy ±0.5 m/s, ωz ±1.0 rad/s, base pose at nominal;
- the wheel limit of 35 rad/s, in both the wheel action clip and `actuator.velocity_limit`.

Apart from the wheel limit it is m36b's contract unchanged.

## Training

- **Command:** `ITERS=500 NUM_ENVS=4096 bash scripts/rl_ownfast/tiger_train.sh tiger cuda:0`. This is a full resume
  of `runs/m36b_6997/model_6997.pt` (actor, critic and estimator weights), so the counter goes 6997 → 7496.
- **Lineage:** m36b @6997 comes from the repository's speed line, documented in the root `CHANGES.md` and the
  `plans/rl_ownfast/` notes up to plan 42. Tiger adds 500 updates on top of it.
- **What Tiger changes:**
  - side and corner payloads of 10–15 kg on 45 % of resets;
  - 250 N lateral pushes, half of those on side-loaded robots aimed at the loaded side;
  - a level-under-load cost: roll beyond 2° and roll rate, scaled by payload mass;
  - a yaw-steady cost: yaw-rate error on straight commands under load;
  - the copy loss reduced to 0.1 of its weight on side-loaded robots and on loaded robots for 2 s after a push.
- **Kept from the W33 route:**
  - copy loss toward m36b at λ = 1000 on every other row;
  - wheel free-spin limit at 33–35 rad/s, with 15 % of robots on the older plant;
  - action delays of 0 / 10 / 15 / 20 ms, plus a drifting delay on 20 % of robots;
  - 10-update critic warm-up with the actor frozen.
- **Seed:** 42 · **num_steps_per_env:** 48 · **LR:** 1e-5 fixed (copy-loss optimizers 1e-5 too; the velocity estimator
  is frozen, estimator LR 0) · **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 ·
  **λ** 0.95 · **entropy** 0.001 · **clip** 0.2 · **max grad norm** 1.0
- **Stack:** mjlab 1.5.3 [4], MuJoCo [3], rsl-rl-lib 5.4.0, PyTorch, Python 3.12 (the `dhav` environment of
  `requirements.txt`).
- **Hardware:** one desktop GPU workstation, 4096 envs, 500 updates.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (`runs/tiger_7496/model_7496_jit.pt`) | `0626b534932edaabab1e2de5a525f30d9653403800acfbf57a60d764e12f8240` |
| `final_weights.pt` | training checkpoint (`runs/tiger_7496/model_7496.pt`) | `80b39441f8194510de9546241f4f36ff58cbcd854b012487906d3f372f6b560e` |
| `deploy.yaml` | action/observation/gain contract (schema v2), wheel limit 35 rad/s | `eade5964b4c040a701218f778628642f30a42023d827c08bf91caaff1604dfdb` |
| `agent.yaml` | runner config of the Tiger run, including the activation function and the mirror flag | `fe4e347a16029caf95b1fd3fee8917b50fe100bcfca324674e2bdd0b04a31fcc` |
| `env.yaml` | environment config of the Tiger run | `267b35d9eec151737a2289f261682ea446223c6474f34ea5185e1055f8408435` |
| `CHANGES.md` | what changed from m36b at 35 rad/s, with measured differences | — |

The same files, with the training run's own `params/` folder, are in `runs/tiger_7496/`. The parent is in
`runs/m36b_6997/`.

## Evaluation

All runs below use the team evaluator: the measured actuator curve, sensor noise on, heading hold "line", and this
`deploy.yaml`. m36b at 35 rad/s is given as the reference.

`scripts/eval_policy_dhav1w.py`, flat terrain, 8 s per command, 2.5 s transient discarded. Measured is the mean over
the rest of the run; err is its distance from the command. Nominal stance height 0.44049 m.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −0.967 (err 0.033) | 0.467 | no |
| vx −0.50 | vx −0.480 (err 0.020) | 0.455 | no |
| vx +0.00 | vx +0.000 (err 0.000) | 0.437 | no |
| vx +0.50 | vx +0.461 (err 0.039) | 0.432 | no |
| vx +1.00 | vx +0.931 (err 0.069) | 0.442 | no |
| vx +2.00 | vx +1.930 (err 0.070) | 0.461 | no |
| vx +3.00 | vx +2.916 (err 0.084) | 0.462 | no |
| vx +5.00 | vx +4.720 (err 0.280) | 0.432 | no |
| vx +7.00 | vx +5.517 (err 1.483) | 0.399 | no |
| vy −0.50 | vy −0.510 (err 0.010) | 0.459 | no |
| vy +0.50 | vy +0.510 (err 0.010) | 0.459 | no |
| ωz −1.00 | ωz −0.893 (err 0.107) | 0.447 | no |
| ωz −0.50 | ωz −0.446 (err 0.054) | 0.435 | no |
| ωz +0.50 | ωz +0.446 (err 0.054) | 0.435 | no |
| ωz +1.00 | ωz +0.893 (err 0.107) | 0.447 | no |

No falls in the 15 runs. Mean CoT is 0.20–0.40 for forward commands of 0.5–3 m/s, 0.74 at 5 m/s and 0.88 at 7 m/s. At
a 7 m/s command, 8 s from standing is too short to reach top speed: the mean from 2.5 s to 8 s is 5.52 m/s. The 100 m
dash below holds 6.18 m/s. This evaluator takes the wheel motor's no-load speed from `deploy.yaml` (35 rad/s).

**Robustness battery, 150 runs** (14 groups: dashes, commands, payload, pushes, rough terrain, friction, actuator
changes, standing, ground types, slopes, ridges, ice, braking, endurance):

| | m36bw35 | Tiger @7496 |
|---|---|---|
| Passed | 143 | **147** |
| Payload, 10 / 15 / 20 kg at centre, ±7 cm in x and y, +14 cm in z, corner | 21 / 21 | 21 / 21 |
| Pushes, 250 N, standing to top speed | 20 / 23 | **23 / 23** |
| Actuator delay 10 / 20 / 30 ms, kp / kd ±20 %, torque 0.8, noise | 10 / 11 | **11 / 11** |
| Falls / self-contact runs | 2 / 2 | 1 / 2 |

**Speed ladder, 44 runs:** every integer command from −1 to 7 m/s on flat, 20 kg at the centre, a 10 kg corner load
with three 250 N pushes (`corner10`), 6 cm uneven ground and sideways. Tiger passes 42 / 44; m36bw35 passes 40. On
`corner10`, Tiger passes at 3 and 7 m/s, where m36bw35 rolled over. Its peak roll there is 29° and 38°.

**Speed:**
- **Flat 100 m:** 18.25 s from standing, held speed 6.18 m/s, 5 m/s reached after 3.50 s.
- **25 field grounds:** all finished, 538.2 s in total (m36bw35 542.1 s).
  - Fastest: flat, sports hall, tartan track, asphalt and football ground, at 18.3–18.7 s.
  - Slowest: wood chips at 27.8 s and long lawn at 32.1 s.
- **Uneven dashes in the battery:** held speed 4.09 m/s (m36bw35 3.93).

**Motor checks, over 69 runs:**
- **Wheels:** mean 29.8 rad/s, above 35 rad/s 2 % of the time.
- **Knees:** above 12.17 rad/s 26 % of the time.
- **Joint stops:** a leg pressed past a stop in 43 runs, by at most 0.19 rad.
- **Thigh heat index:** 1.22, under an assumed 45 % continuous rating.

All four are the same as m36bw35.

## Known limitations

- **Corner load at standstill or reversing.** With 10 kg at a corner and three 250 N pushes, it still rolls over
  standing still and at −1 m/s. The lean toward a corner load is only 1–2° smaller than m36b's: 22.3° peak with 20 kg
  at a corner.
- **Steep plateau with 20 kg.** The 10° plateau with 20 kg ends in a fall, as it does for m36b.
- **Action delay above 20 ms.** It is outside the training range. At 30 ms it finishes the dash but rolls 18–24°. Over
  three seeds on football ground, one run has a brief leg-to-body contact.
- **Self-contact on mixed rough terrain and on rubble with 10 kg:** one battery run each.
- **Launch dip.** Only 3 of 34 standing starts stay within 2.5 cm and 3°. The worst height drop is 11.6 cm.
- **Joint stops and heat.** Legs press past a joint stop by up to 0.19 rad in 43 of 69 runs. Rear knees exceed
  12.17 rad/s 26 % of the time. The thigh heat index of 1.22 is above 1.0 under the assumed ratings. All unchanged
  from m36b.
- **Wheel overspeed from outside forces.** The wheel command never exceeds 35 rad/s. Downhill, after bumps and in hard
  stops, the measured wheel speed briefly exceeds 40 rad/s, in 25 of 150 battery runs.
- **Mid-to-high speed on rough ground.** At a 6–7 m/s command on 6 cm uneven ground it holds 3.3–3.7 m/s.
- **Route gap.** The fine-tuning task has m36b's base task and copy loss, but not every term of m36b's own last
  stages. See `CHANGES.md` §5.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
# the parent, m36b @6997, is in runs/m36b_6997/
ITERS=500 NUM_ENVS=4096 bash scripts/rl_ownfast/tiger_train.sh tiger cuda:0
cp logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_tiger/model_7496_jit.pt submission/final.pt
cp logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_tiger/model_7496.pt     submission/final_weights.pt
# deploy.yaml = runs/m36b_6997/deploy_w35.yaml (m36b's deploy contract with the wheel limit at 35 rad/s)
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. The root `CHANGES.md` covers the line up to m36b; `submission/CHANGES.md` covers
Tiger. Robot description (MJCF/STL/URDF): xTerra Robotics.

## References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization
   Algorithms.* arXiv:1707.06347, 2017.
2. RSL-RL, ETH Zurich Robotic Systems Lab. <https://github.com/leggedrobotics/rsl_rl>
3. E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
4. mjlab. <https://github.com/mujocolab/mjlab>
5. Zhou, Liu, Wang. *Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in
   Complex Terrains.* IROS 2025. (Concurrent velocity estimator.)
6. B. Liang et al. *Adaptive Energy Regularization for Autonomous Gait Transition and
   Energy-Efficient Quadruped Locomotion.* ICRA 2025, arXiv:2403.20001.
7. G. B. Margolis, G. Yang, K. Paigwar, T. Chen, P. Agrawal. *Rapid Locomotion via Reinforcement
   Learning.* RSS 2022, arXiv:2205.02824. (Velocity curriculum.)
8. N. Rudin, D. Hoeller, P. Reist, M. Hutter. *Learning to Walk in Minutes Using Massively
   Parallel Deep Reinforcement Learning.* CoRL 2021, arXiv:2109.11978. (Terrain curriculum.)
9. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel. *Domain Randomization for
   Transferring Deep Neural Networks from Simulation to the Real World.* IROS 2017,
   arXiv:1703.06907.
10. M. Mittal, N. Rudin, V. Klemm, A. Allshire, M. Hutter. *Symmetry Considerations for Learning
    Task Symmetric Robot Policies.* ICRA 2024, arXiv:2403.04359.

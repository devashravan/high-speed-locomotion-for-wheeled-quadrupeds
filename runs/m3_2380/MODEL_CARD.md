# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy: checkpoint 2380 of run `m3`. On flat ground at
the top forward command (7 m/s) it reaches 6.20 m/s and covers 100 m from a standing start in
18.0 s, under the organiser's motor law (measured leg curve, braking = flipped motoring curve).
The wheels run at their 40 rad/s limit and the legs add the rest in a trot. It is a single
trained network. It accelerates in its calm low-speed gait while the wheels are still slow
and switches to the sprint once it is rolling; a hard shake of the trunk sends it back to
the calm gait. That is what lets it meet 10 cm obstacles at the top command without the
front and rear wheels hitting each other.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` (the last stages; the earlier
  ones are listed under Training)
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with an added copy (behaviour-cloning) term,
  `TrackBCPPO` in `xterra_loco/mjlab/rl/joint_bc.py`; actor `EstimatorMLPModel`: a velocity
  estimator MLP 324 → 256 → 128 → 3 feeding an actor MLP 363 → 512 → 256 → 128 → 16,
  mirror-symmetric; critic MLP 414 → 512 → 256 → 128 → 1; ELU; fixed learning rate in the last
  stages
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
linear velocity, contacts, terrain scan and payload. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml`, including the
command range: vx −1.0 … 7.0 m/s, vy ±0.5 m/s, ωz ±1.0 rad/s, base-pose command fixed at
nominal (height 0.44049 m, zero pitch and roll). Gains and actuator values are the
repository's; only the forward command limit was raised.

## Training

- **Command:** `python scripts/mjlab/train.py --task <task> --num_envs 4096 --num_steps_per_env 48 --resume_from <parent checkpoint>`,
  one run per stage, started by `scripts/collab_tools/d5_go.sh`. The settings of each stage are
  environment variables; they are recorded in `CHANGES.md` and `scripts/collab_tools/slurm_payload.sh`.
- **Stages:** checkpoint numbers count PPO updates along the whole lineage. Phase2 / Phase3
  (velocity estimator, curricula, sprint by leg propulsion) → Phase4 stages for command
  tracking and turning (`d2g` 1528), motor torque limits (`e6` 2000), sprint posture (`p1`
  2080), mid- and low-speed posture (`p2` 2160) → `s3b` 2260 → `s3d` 2270 → `m3` 2380 (this
  policy). The last three stages copy a *teacher* into the network. The teacher is the parent
  policy with a fixed, hand-written rule around it:
  - `s3b`, 100 actor updates from `p2`: in the sprint the rear knee folds 0.12 rad deeper
    while the rear thigh swings forward, and the rear knee stands 0.02 rad straighter.
  - `s3d`, from `s3b` 2260: the same fold, plus rear thigh 0.01 rad back, rear knee 0.02 rad
    straighter and front knee 0.025 rad shorter (wider wheel spacing, less nose-up).
  - `m3`, 100 actor updates from `s3d` 2270: **calm whenever slow.** The teacher is `s3d`
    itself, shown a different forward command when the given one is above 5 m/s. While the
    wheels are slow it sees at most (wheel rolling speed + 1 m/s); as the mean wheel speed
    goes from 30 to 36 rad/s the given command comes back. If the trunk is shaken hard
    (largest roll rate + pitch rate over the six stored frames above 5 rad/s) it sees
    2.5 m/s. The rule only uses numbers that are in the observation, so the network can
    learn it. In this stage 75 % of the environments brake with the flipped motoring curve
    and a leg-to-leg or wheel-to-wheel contact ends the episode on every tile.

  In `s3b` and `s3d` the teacher labels apply on straight, flat, unloaded rows commanded above
  5 m/s; in `m3` on every row commanded above 5 m/s. On every other row the network is held
  to `p2`'s own output, so low speed and turning stay as in `p2`.
- **Seed:** 42 · **num_steps_per_env:** 48 · **LR:** 2e-5 fixed · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.001 · **clip** 0.2 ·
  **copy-term weight** 1000 · actor frozen for the first 10 updates of a stage (critic only) ·
  velocity estimator frozen
- **Curriculum:** none in the last stages. 4096 envs on four terrain columns (flat, obstacles
  of 2–10 cm, random rough, uneven with payload). Randomization: action delay of 0 / 10 / 20 /
  30 ms per episode (20 / 20 / 30 / 30 % of episodes), 250 N side pushes for 0.1 s every
  5–10 s, trunk payload and COM-shift cases, the measured leg torque-speed curve.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.7
- **Hardware:** last three stages on 1× NVIDIA RTX 6000 Ada, 4096 envs, about 7 s per update
  (about 13 min per 110 updates); earlier Phase4 stages on 1× NVIDIA GeForce RTX 4070 SUPER

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (run `m3`, iteration 2380) | `dc343e1875ea242ca530846bf0f42c8cfb6192a3bb1751ac0bc5f71493184cdf` |
| `final_weights.pt` | raw training checkpoint of the same iteration (actor, critic, optimizer state) | `6d610c55868dfd6b4097471c738a9228542c2d44be1c9d6b506d5851419b0618` |
| `deploy.yaml` | action/observation/gain contract, forward command limit 7.0 m/s | `d039fa4b58240d32e46a317b8a875bebd036fe202fed7f76bf22f1904753c1e9` |
| `agent.yaml` | runner config, incl. the activation function and the mirror flag | `acf3e4695bdd0a5960d5d33229fe35e7b8cd80a92c38e503634166154860f8ea` |

`python scripts/export_final.py --check submission/final.pt` reports
`TorchScript loads. obs 360 -> action (1, 16)`. The hashes of the two YAML
files are for LF line endings, as the files are stored in the repository.

## Evaluation

**Motor law used for every number in this section unless a line says otherwise:** the
organiser's. Legs (hip, thigh, knee) follow the measured dyno curve: 38.71 N·m up to
9.94 rad/s, falling to zero at 24.33 rad/s (knee ×2 torque, ½ speed). Braking follows the
same curve flipped, so there is no leg torque at all above the no-load speed. Wheels follow
the torque-speed line in `deploy.yaml`. This is the default of `scripts/_actuator.py`.
`--leg-curve linear` and `--leg-brake plateau` bring back the old laws.

`scripts/eval_policy_dhav1w.py` as it is in this repository, flat terrain, 8 s per command,
2.5 s transient discarded. Measured is the mean over the rest of the run; err is its
distance from the command. Nominal stance height 0.44049 m.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −0.399 (err 0.601) | 0.439 | no |
| vx −0.50 | vx −0.195 (err 0.305) | 0.434 | no |
| vx 0.00 | vx −0.001 (err 0.001) | 0.432 | no |
| vx +0.50 | vx +0.219 (err 0.281) | 0.422 | no |
| vx +1.00 | vx +0.801 (err 0.199) | 0.445 | no |
| vx +2.00 | vx +1.935 (err 0.065) | 0.463 | no |
| vx +3.00 | vx +2.738 (err 0.262) | 0.466 | no |
| vx +4.00 | vx +3.324 (err 0.676) | 0.462 | no |
| vx +5.00 | vx +4.799 (err 0.201) | 0.451 | no |
| vx +6.00 | vx +5.560 (err 0.440) | 0.432 | no |
| vx +7.00 | vx +5.715 (err 1.285) | 0.422 | no |
| vy −0.50 | vy −0.000 | 0.445 | no |
| vy +0.50 | vy +0.000 | 0.445 | no |
| ωz −1.00 | ωz −0.961 (err 0.039) | 0.446 | no |
| ωz −0.50 | ωz −0.449 (err 0.051) | 0.432 | no |
| ωz +0.50 | ωz +0.450 (err 0.050) | 0.432 | no |
| ωz +1.00 | ωz +0.962 (err 0.038) | 0.446 | no |

**This table is a mean, not the top speed.** Each row averages seconds 2.5–8 of an 8 s run
from standing. This policy starts gently on purpose, so the 6 and 7 m/s rows still contain
most of the acceleration. The top speed comes from the 100 m dash below: **6.20 m/s peak,
6.09 m/s held** at the 7 m/s command.

Aggregate over 17 runs: `vx_err_rms` 0.284 m/s, `yaw_err_rms` 0.069 rad/s, `track_lin_exp`
0.672, `alive_frac` 1.00, no falls. CoT for forward commands: 0.18 at 0.5 m/s, 0.26–0.44 at
1–4 m/s, 0.64 at 5 m/s, 0.81–0.83 at 6–7 m/s.

Further tests, all through xTerra's MuJoCo driver with this `deploy.yaml`, the same motor law
and sensor noise switched on:

- **100 m dash** from a standing start at the 7 m/s command, 36 noise seeds: top speed
  6.199 m/s (6.172–6.221), held 6.092 m/s, 18.02 s, no fall, no self-contact, closest
  same-side wheel distance 283 mm centre to centre (the wheels touch at 172 mm). With 30 ms
  of action delay: top speed 6.060 m/s (6.010–6.121), held 5.903 m/s, 18.92 s, no fall,
  **2 of 36 runs have a wheel-to-wheel contact** (closest distance 170 mm). Wheel speed peaks
  at 40.6 rad/s. Share of the run in which a motor is asked for 95 % or more of its torque
  limit: wheels 33.2 %, knees 51.0 %, thighs 13.7 %. Nose dip when the sprint starts 3.7°,
  sprint pitch 2.2° nose-up.
- **Obstacle group**, 100 m runs at the top command, 18 cases × 6 noise seeds:
  **85 of 108 pass (79 %)**. Every failure is a leg or wheel self-contact, none is a fall.

  | Terrain | Pass |
  |---|---|
  | 10 cm bars | 18 / 18 |
  | uneven ground, 4 cm | 18 / 18 |
  | uneven ground, 8 cm | 17 / 18 |
  | 10 cm blocks | 14 / 18 |
  | 10 cm step | 12 / 18 |
  | mixed course (uneven, bars, blocks, step in 10 m segments) | 6 / 18 |

- **Scenario battery**, the team's 93 cases at the limits of `deploy.yaml`, three noise
  seeds: **83 / 84 / 81 pass**.

  | Group | Cases | Pass on seeds 0 / 1 / 2 |
  |---|---|---|
  | dash (flat, 6 cm uneven) | 4 | 4 / 4 / 4 |
  | control (spin, turn, reverse, sideways command, stop from top speed, random commands) | 11 | 11 / 11 / 11 |
  | 10 kg payload × COM shift (7 cm forward, back, sideways, 14 cm up, corner) | 7 | 7 / 7 / 7 |
  | 250 N pushes for 0.1 s from the side, back and front (standing, half speed, top speed, turning, braking, three in a row) | 23 | 23 / 23 / 23 |
  | terrain (the obstacle group above) | 18 | 15 / 15 / 12 |
  | friction (0.3, 0.5, 1.2, patches, split, ice strip with braking) | 10 | 10 / 10 / 10 |
  | sim-to-real (10 / 20 / 30 ms delay, noise + encoder bias, kp and kd × 0.8 / 1.2, torque × 0.8) | 11 | 11 / 11 / 11 |
  | stacked worst cases | 9 | 2 / 3 / 3 |

  A stacked case is everything at once: 10 kg at the corner (7 cm forward, 7 cm sideways,
  14 cm up), three 250 N pushes, friction patches of 0.3–1.0, 20 ms delay, sensor noise and
  encoder bias. With the 15, 20 and 25 kg payload cases added (114 cases) the score is
  104 / 105 / 102. The parent `s3d` 2270 scores 76 on seed 0 of the same battery (terrain 7
  of 18).
- **Posture**, three noise seeds per case. Nose dip at the start of the motion 3.0–3.9° at
  the 3, 5 and 7 m/s commands, with 30 ms delay and with a centred 10 kg payload; 5.3–7.7°
  with the 10 kg shifted 7 cm forward. Steady pitch at the top command: 2.1° nose-up, 1.0°
  nose-up at the 5 m/s command, 1.2° nose-down at 3 m/s.
- **Turning while driving**, ±0.5 rad/s commanded. At 1.0 m/s: 0.95 m/s and 0.43–0.44 rad/s.
  At 2.0 m/s: 1.89 m/s and 0.32–0.34 rad/s. At 4.0 m/s: 3.16 m/s and 0.40 rad/s. At 6.0 m/s:
  4.9 m/s and 0.25–0.26 rad/s. At 7.0 m/s: 5.1 m/s and 0.22 rad/s. No fall and no
  self-contact.
- **Braking**, zero command from a steady speed, two noise seeds per speed. From 1.9 m/s:
  0.49 m. From 2.7 m/s: 0.81 m. From 3.4 m/s: 1.19 m. From 4.9 m/s: 2.22 m. From 5.4 m/s:
  2.72 m, below 1 m/s after 0.80 s and standing still after 1.59 s, peak deceleration 0.89 g,
  largest pitch 5.1°. No fall and no self-contact.
- **With full braking torque instead** (the law of the earlier stages; legs still on the
  measured curve): dash, 12 seeds, 6.163 m/s and 6.055 m/s with 30 ms delay, no contact in
  24 runs; scenario battery, seed 0: 86 of 93, terrain 18 of 18.

## Known limitations

- **Lateral commands are not tracked at all.** A ±0.5 m/s lateral command produces
  0.000 m/s. The policy drives forward, backward and turns; it does not strafe.
- **Reverse and slow forward commands are under-tracked.** −1.0 m/s gives −0.40, +0.5 gives
  +0.22, +1.0 gives +0.80. In the middle range +4.0 gives +3.32. The table above is the
  command-to-speed map to use.
- **Top speed is about 6.2 m/s**, reached at the 7 m/s command: 6.20 m/s peak, 6.09 m/s
  held. Asking for more does not give more.
- **The start is gentle by design.** At a command above 5 m/s the first 3 m/s are covered in
  the calm gait, so 100 m takes 18.0 s (17.7 s for the parent, which launches flat out), and
  any short test at a high command reads lower than the top speed.
- **Obstacles at the top command are not safe yet.** 79 % of runs pass under the flipped
  braking curve (41 % for the parent). The mixed course still fails two runs in three: the
  policy speeds up on the uneven segment and meets the next bar fast. With the command limit
  at 3.0 m/s the parent passes 36 of 36 obstacle runs, so **command 3 m/s or less on known
  obstacle ground.**
- **Wheel speed peaks at 40.6 rad/s**, 0.6 above the 40 rad/s design limit, and the knees
  are asked for 95 % or more of their (flipped-curve) torque limit in 51 % of the sprint.
- **The sprint runs nose-up by 2.2°.**
- **Turning at speed is weak.** Above a 6 m/s command the policy gives 0.22–0.26 rad/s of a
  commanded 0.5 rad/s and slows to 4.9–5.1 m/s.
- **A forward-shifted payload makes the start dive.** With 10 kg shifted 7 cm forward the
  nose dips 5.3–7.7°, against 3.0–3.9° otherwise.
- **Everything at once fails on rough ground.** The stacked cases pass 2–3 of 9.
- **30 ms of action delay** leaves a wheel-to-wheel contact in 2 of 36 flat dashes.
- **Not hardware-validated.** Simulation only.
- **Zero-command stance sits 8 mm below nominal** (0.432 vs 0.44049).

## Reproducing

```bash
python scripts/export_final.py --check submission/final.pt
python scripts/eval_policy_dhav1w.py --policy submission/final.pt --terrain flat \
  --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -0.5 0.5 --wz -1 -0.5 0.5 1 \
  --duration 8 --transient 2.5
scripts/eval_hs_dhav1w.sh submission/final.pt
```

The second command reproduces the table above (new motor law by default). The dash, obstacle
and battery numbers come from the team's evaluator copies, which are not part of this
repository.

## Provenance

Config and code: this repository; `CHANGES.md` lists every change from the baseline, and
`scripts/collab_tools/` holds the launch scripts and the task / trainer blocks they apply
(`d5_go.sh`, `slurm_payload.sh`, `patch_objd2.py`, `patch_objd2_alg.txt`, `pwrap.py` for the
teachers). Robot description (MJCF/STL/URDF): xTerra Robotics.

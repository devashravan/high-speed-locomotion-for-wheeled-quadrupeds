# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy: checkpoint 2980 of run `m13`. On flat ground at
the top forward command (7 m/s) it reaches 6.42 m/s and covers 100 m from a standing start in
17.4 s, under the organiser's motor law (measured leg curve, braking = flipped motoring curve). With
10 ms of action delay the same run gives 6.49 m/s and 17.1 s. The wheels run at their 40 rad/s
limit and the legs add the rest in a trot. It tracks forward commands within 0.1 m/s up to
5 m/s, reverse at −1 m/s, turns on the spot, and steps sideways at up to ±1 m/s. It is a single
trained network. It was made from the previous submission of this lineage (`s3d`, checkpoint
2270) in five short stages, each of which copies a *teacher* into the network.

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
command range: vx −1.0 … 7.0 m/s, vy ±1.0 m/s, ωz ±1.0 rad/s, base-pose command fixed at
nominal (height 0.44049 m, zero pitch and roll). Gains and actuator values are the
repository's. Two command limits differ from the baseline file: the forward limit (7.0) and,
new with this checkpoint, the lateral limit (±1.0, it was ±0.5).

## Training

- **Command:** `python scripts/mjlab/train.py --task <task> --num_envs 4096 --num_steps_per_env 48 --resume_from <parent checkpoint>`,
  one run per stage, started by `scripts/collab_tools/mars_m6.sh` (which calls
  `slurm_payload.sh` and `d5_go.sh`). The settings of each stage are environment variables;
  they are recorded in `CHANGES.md` and `scripts/collab_tools/slurm_payload.sh`.
- **Stages:** checkpoint numbers count PPO updates along the whole lineage. Phase2 / Phase3
  (velocity estimator, curricula, sprint by leg propulsion) → Phase4 stages for command
  tracking and turning (`d2g` 1528), motor torque limits (`e6` 2000), posture (`p1` 2080, `p2`
  2160), sprint (`s3b` 2260, `s3d` 2270, the previous submission) → `m3` 2380 → `m5` 2420 →
  `m11` 2499 → `m12` 2740 → `m13` 2980 (this policy).
  Every stage from `s3b` on copies a *teacher* into the network. A teacher is a trained
  policy with fixed, hand-written rules around it; the rules are functions of the 360
  observation numbers only, so the network can learn them. No rule is shipped: `final.pt`
  is the network alone.
  - `m3`, from `s3d` 2270: **calm start.** While the wheels are slow at a command above
    5 m/s the policy is shown at most (wheel rolling speed + 1 m/s), and a strong trunk
    shake lowers the command it sees. It leaves the line in a roll and starts the trot from
    there, instead of launching into the first obstacle.
  - `m5`, from `m3` 2380: **rear-thigh timing lead** in the sprint (+0.17 m/s).
  - `m11`, from `m5` 2420, 80 updates: **launch boost** (wheel speed targets +4 rad/s while
    the wheels are slow at a command above 5–6 m/s); **hip rule** against leg spread on
    slippery floors (while the wheels are slow the hip target may not point outward and is
    pulled back if the leg is out; off during turns and sideways commands); **quiet-ground
    rule** (below about 4.5 m/s, a shaking trunk lowers the seen command to 3.5 m/s, so the
    trot only starts over quiet ground); **forward command correction** (the policy is shown
    the command at which it delivers the asked speed, from −1 to 5 m/s).
  - `m12`, from `m11` 2499, checkpoint after 241 updates: the same teacher plus a **10 %
    longer rear-thigh stride** in the sprint with the front knee 0.01 rad shorter.
  - `m13`, from `m12` 2740, checkpoint after 240 updates: **sideways stepping.** The teacher
    is `m12` itself on every row without a lateral command; on rows with a lateral command at
    a forward command below 0.5–1.0 m/s the action comes from this project's own Phase4
    tracking policy (`runs/p4_track2`, checkpoint 6998, the same 360 → 16 interface), shown a
    corrected lateral command. The task was given pure sideways rows for this stage (40 % of
    the flat command-cohort rows, ±0.15 … 1.0 m/s); before it, no flat row ever carried a
    lateral command.

  In `m11`, `m12` and `m13` the teacher labels every row. In `m3` and `m5` it labels rows
  commanded above 5 m/s and the network is held to its parent elsewhere.
- **Seed:** 42 · **num_steps_per_env:** 48 · **LR:** 2e-5 fixed · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.001 · **clip** 0.2 ·
  **copy-term weight** 1000 · actor frozen for the first 10 updates of a stage (critic only) ·
  velocity estimator frozen · action noise std frozen (mean 0.24)
- **Curriculum:** none in the last stages. 4096 envs on flat ground, obstacles of 2–10 cm,
  random rough ground and uneven ground with payload. Randomization: action delay of 0 / 10 /
  20 / 30 ms per episode (20 / 20 / 30 / 30 % of episodes), 250 N side pushes for 0.1 s every
  5–10 s on the rows that are not sprint rehearsals, trunk payload and COM-shift cases, wheel
  friction, the measured leg torque-speed curve with the braking limit flipped on 75 % of the
  environments. A leg-to-leg or wheel-to-wheel contact ends the episode on every tile.
  **There is no slope in the training terrain.**
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.7
- **Hardware:** stages `m3` to `m13` on 1× NVIDIA GeForce RTX 4070 SUPER, 4096 envs, about
  6 s per update (8 to 30 min per stage)

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (run `m13`, iteration 2980) | `e80558c86aa8b5381a3b8860b5184bda21d4c510f9c563a4aae09e26aadc8134` |
| `final_weights.pt` | raw training checkpoint of the same iteration (actor, critic, optimizer state) | `c8cf831c4f1aab3ea6316670c7de92621d1e757c86f5708ffdf81785e4fdd704` |
| `deploy.yaml` | action/observation/gain contract, forward command limit 7.0 m/s, lateral limit ±1.0 m/s | `76a1c669be6cc558665f8a81cd7ff015f54953cec0aadcbeb03b93dd3c8a7f3d` |
| `agent.yaml` | runner config, incl. the activation function and the mirror flag | `c9b23e8e0031ac3b80cec5a42838193a07707631b0c2320419afa2e063dab4ad` |

`python scripts/export_final.py --check submission/final.pt` reports
`TorchScript loads. obs 360 -> action (1, 16)`. The hashes of the two YAML files are for LF
line endings, as the files are stored in the repository.

## Evaluation

**Motor law used for every number in this section:** the organiser's. Legs (hip, thigh,
knee) follow the measured dyno curve: 38.71 N·m up to 9.94 rad/s, falling to zero at
24.33 rad/s (knee ×2 torque, ½ speed). Braking follows the same curve flipped, so there
is no leg torque at all above the no-load speed. Wheels follow the torque-speed line in
`deploy.yaml`. This is the default of `scripts/_actuator.py`.

`scripts/eval_policy_dhav1w.py` as it is in this repository, flat terrain, 8 s per command,
2.5 s transient discarded. Measured is the mean over the rest of the run; err is its
distance from the command. Nominal stance height 0.44049 m.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −0.979 (err 0.021) | 0.467 | no |
| vx −0.50 | vx −0.490 (err 0.010) | 0.455 | no |
| vx 0.00 | vx +0.001 (err 0.001) | 0.438 | no |
| vx +0.50 | vx +0.492 (err 0.008) | 0.435 | no |
| vx +1.00 | vx +0.994 (err 0.006) | 0.446 | no |
| vx +2.00 | vx +1.999 (err 0.001) | 0.465 | no |
| vx +3.00 | vx +2.911 (err 0.089) | 0.462 | no |
| vx +4.00 | vx +3.833 (err 0.167) | 0.459 | no |
| vx +5.00 | vx +4.917 (err 0.083) | 0.449 | no |
| vx +6.00 | vx +5.629 (err 0.371) | 0.432 | no |
| vx +7.00 | vx +5.882 (err 1.118) | 0.420 | no |
| vy −1.00 | vy −0.936 (err 0.064) | 0.472 | no |
| vy −0.50 | vy −0.513 (err 0.013) | 0.459 | no |
| vy +0.50 | vy +0.513 (err 0.013) | 0.459 | no |
| vy +1.00 | vy +0.942 (err 0.058) | 0.472 | no |
| ωz −1.00 | ωz −0.906 (err 0.094) | 0.448 | no |
| ωz −0.50 | ωz −0.454 (err 0.046) | 0.435 | no |
| ωz +0.50 | ωz +0.454 (err 0.046) | 0.435 | no |
| ωz +1.00 | ωz +0.906 (err 0.094) | 0.448 | no |

**This table is a mean, not the top speed.** Each row averages seconds 2.5–8 of an 8 s run
from standing, so the 6 and 7 m/s rows still contain part of the acceleration. The top speed
comes from the 100 m dash below: **6.42 m/s peak, 6.30 m/s held** at the 7 m/s command.

Aggregate over 19 runs: `vx_err_rms` 0.151 m/s, `yaw_err_rms` 0.077 rad/s, `track_lin_exp`
0.899, `alive_frac` 1.00, no falls. CoT for forward commands: 0.21 at 0.5 m/s, 0.25–0.46 at
1–4 m/s, 0.66 at 5 m/s, 0.83–0.84 at 6–7 m/s.

Further tests, all through xTerra's MuJoCo driver with the same motor law and sensor noise
switched on (the team's evaluator copies; the dash, obstacle and push groups ran with the
previous `deploy.yaml`, which differs from this one only in the lateral command limit):

- **100 m dash** from a standing start at the 7 m/s command, 36 noise seeds per delay:

  | action delay | top speed (range) | held | 100 m | closest same-side wheel distance | runs with a wheel-to-wheel contact |
  |---|---|---|---|---|---|
  | 0 ms | 6.422 (6.364–6.463) | 6.303 | 17.43 s | 287.0 mm | 0 of 36 |
  | 10 ms | 6.488 (6.457–6.519) | 6.402 | 17.11 s | 257.9 mm | 0 of 36 |
  | 20 ms | 6.345 (6.315–6.384) | 6.263 | 17.40 s | 243.5 mm | 0 of 36 |
  | 30 ms | 6.133 (6.074–6.200) | 5.987 | 18.89 s | 170.8 mm | **4 of 36** |

  No fall in any of the 144 runs. The wheels touch at 172 mm. Wheel speed peaks at
  41.0 rad/s. Share of the run in which a motor is asked for 95 % or more of its torque
  limit: wheels 24.0 %, rear knees 52.5 %, thighs 16.7 %. Launch nose dip 3.7°, sprint pitch
  2.1° nose-up.
- **Sideways**, pure lateral command, 8 s from standing: 0.15 → 0.15, 0.25 → 0.27,
  0.5 → 0.52, 0.75 → 0.72, 1.0 → 0.97, −0.5 → −0.50, −1.0 → −0.95 m/s. Forward drift
  0.02–0.09 m/s, yaw drift 0.02–0.03 rad/s. With a 10 kg payload at (5, 5, 10) cm: 0.5 → 0.49.
- **Obstacle group**, 100 m runs at the top command over 4 and 8 cm uneven ground, 10 cm
  bars, 10 cm blocks, a 10 cm step and a mixed course, 6 noise seeds, the step course counted
  once per seed: **84 of 96 pass** (uneven 18 / 18 and 18 / 18, bars 18 / 18, blocks 14 / 18,
  step 5 / 6, mixed 11 / 18). The 12 failures: 7 self-contacts, 3 falls, 2 runs stuck.
- **Pushes**, 250 N for 0.1 s from the side, back and front (standing, half speed, top speed,
  turning, braking, three in a row), 23 cases × 3 noise seeds: **62 of 69 pass.** Six of the
  seven failures are pushes at top speed that are not recovered within the test window (five
  side pushes, one three-in-a-row). **One is a fall:** a front push while braking, pitched
  over at 45.6 m, on one of three seeds.
- **Sim-to-real group** (10 / 20 / 30 ms delay, noise + encoder bias, kp and kd × 0.8 / 1.2,
  torque × 0.8), 11 cases × 3 noise seeds: **33 of 33 pass.**
- **Short command steps** (10 s from standing, no sensor noise; the peak inside the first 5 s
  is given because a short test window sees no more): command 6 → 5.77 m/s by 5 s (6.15 by
  10 s), command 7 → 6.02 m/s by 5 s (6.42 by 10 s). Smallest body clearance at command 7:
  59 mm (calf to trunk).
- **Slopes**, an endless incline rising along the travel direction, emulated in the team's
  evaluator copy by tilting gravity (also in the gravity the policy observes). At the 7 m/s
  command: 2.30 m/s on 15°, 1.52 m/s on 25°. At the 4 m/s command: 2.26 and 1.49. Reverse
  −1: −0.62 on 15°, −0.05 on 25°. Turning on the spot at 1 rad/s: 0.70 on 15°, 0.76 on 25°.
  Sideways 0.5: 0.17 on 15°, 0.04 on 25°. No fall and no self-contact.
- **10 kg payload at (5, 5, 10) cm**, flat, 10 s: command 7 → 5.10 m/s by 5 s (5.39 by 10 s),
  command 4 → 3.62, command 1 → 1.19, reverse −1 → −0.97, turn at 1 rad/s → 0.88.
- **Wheel friction 0.2 to 1.0.** The legs no longer spread on a slippery floor. Widest
  left-right wheel spacing, front / rear (395 mm at rest): standing 412 / 422 mm at friction
  0.2, 399 / 402 at 0.4, 395 / 398 at 0.8; at the start of a dash 431 / 422 at 0.2, 416 / 420
  at 0.4, 406 / 413 at 0.8. No fall.

**Not measured for this checkpoint:** the team's 93-case scenario battery, braking distances,
turning while driving above 2 m/s, stacked worst cases, payload cases other than the one
above. Their values for `s3d` are in the previous version of this card.

## Known limitations

- **The 15° slope is slow.** 2.30 m/s at the top command, where the previous submission
  reached 3.4. The calm start only opens once the wheels are fast, and on a slope they do not
  get there. Training has no slope terrain.
- **A short test window does not see the top speed.** Inside the first 5 s the peak is
  6.02 m/s; the 6.42 comes later in the run.
- **Payload costs speed.** 5.10 m/s inside 5 s with 10 kg off-centre (the previous submission:
  5.46).
- **Sideways stepping is for low forward speed and flat ground.** With a forward command above
  0.5–1.0 m/s the lateral command is ignored. On slopes it gives 0.17 m/s (15°) and 0.04 m/s
  (25°) of a commanded 0.5. Lateral commands below 0.15 m/s were not measured on this
  checkpoint; its teacher does not move below 0.05 m/s.
- **30 ms of action delay** leaves a wheel-to-wheel contact in 4 of 36 dashes; 10 and 20 ms
  leave none.
- **Pushes at top speed are not always recovered in time, and one push case fell** (62 of 69
  push cases pass; the fall is a front push while braking, one seed of three).
- **10 cm blocks at the top command:** 14 of 18 runs clean. Command a lower speed on dense
  obstacles.
- **Top speed is about 6.4 m/s**, reached at the 7 m/s command. Commands above 7 gave less,
  not more, on the parent policies (8 → 6.09, 9 → 5.85 on `s3d`); not re-measured here. The 6
  and 7 m/s rows of the table are under-tracked accordingly.
- **Motor use in the sprint is high.** The rear knees are asked for 95 % or more of their
  torque limit in 52.5 % of the sprint, and a wheel reaches 41.0 rad/s (limit 40).
- **The sprint runs nose-up by 2°.**
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
python scripts/export_final.py --check submission/final.pt
python scripts/eval_policy_dhav1w.py --policy submission/final.pt --terrain flat \
  --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -1 -0.5 0.5 1 --wz -1 -0.5 0.5 1 \
  --duration 8 --transient 2.5
scripts/eval_hs_dhav1w.sh submission/final.pt
```

The second command reproduces the table above. The dash, obstacle, push, slope and friction
numbers come from the team's evaluator copies, which are not part of this repository; the
tools that drive them are in `scripts/collab_tools/` (`xt_list.py`, `vy_scan.py`,
`mu_start.py`, `launch_prof.py`, `blocks_diag.py`, `obst_pair.py`).

## Provenance

Config and code: this repository; `CHANGES.md` lists every change from the baseline, and
`scripts/collab_tools/` holds the launch scripts, the task / trainer blocks they apply
(`mars_m6.sh`, `d5_go.sh`, `slurm_payload.sh`, `patch_objd2.py`, `patch_objd2_alg.txt`) and
the teacher rules (`pwrap.py`, `lboost.py`, `hipcap.py`, `qcalm.py`, `cmdmap3.py`,
`latblend.py`). Robot description (MJCF/STL/URDF): xTerra Robotics.

# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy: checkpoint 3289 of run `m14`. On flat ground at
the top forward command (7 m/s) it reaches 6.48 m/s and covers 100 m from a standing start in
17.3 s, under the organiser's motor law (measured leg curve, braking = flipped motoring curve). With
10 ms of action delay the same run gives 6.53 m/s and 17.0 s. The wheels run at about their
40 rad/s limit and the legs add the rest in a trot. It tracks forward commands within 0.1 m/s
up to 5 m/s, reverse at −1 m/s, turns on the spot, steps sideways at up to ±1 m/s, and, new
with this checkpoint, follows combined commands while moving (sideways and turning inside the
trot, e.g. (3, 0.5, 0) → 3.06 / 0.50 m/s). It is a single trained network. It was made from the
previous submission (`m13`, checkpoint 2980) by one more copy stage.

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
repository's. Two command limits differ from the baseline file: the forward limit (7.0) and the
lateral limit (±1.0). The file is byte-identical to the `m13` submission's.

## Training

- **Command:** `python scripts/mjlab/train.py --task <task> --num_envs 4096 --num_steps_per_env 48 --resume_from <parent checkpoint>`,
  one run per stage, started by `scripts/collab_tools/mars_m6.sh` (which calls
  `slurm_payload.sh` and `d5_go.sh`). The settings of each stage are environment variables;
  they are recorded in `CHANGES.md` and `scripts/collab_tools/slurm_payload.sh`.
- **Stages:** checkpoint numbers count PPO updates along the whole lineage. Phase2 / Phase3
  (velocity estimator, curricula, sprint by leg propulsion) → Phase4 stages for command
  tracking and turning (`d2g` 1528), motor torque limits (`e6` 2000), posture (`p1` 2080, `p2`
  2160), sprint (`s3b` 2260, `s3d` 2270, the previous submission) → `m3` 2380 → `m5` 2420 →
  `m11` 2499 → `m12` 2740 → `m13` 2980 (the previous submission) → `m14` 3289 (this policy).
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
  - `m14`, from `m13` 2980, checkpoint after 310 updates: **velocity vector while moving.**
    The teacher is `m13` with three rules (`docs/REPRODUCE_M14.md`): sideways inside the trot
    (`deltalat.py`, donor the same Phase4 tracker) and yaw inside the trot (`bturn.py`); below
    3.2 m/s a carried frame (`gshift.py`); a top command map (`topmap.py`: asked 6.0–6.5 m/s is
    run as 6.0–7.0). All of it is vetoed back to the plain top-map teacher while the trunk shakes
    or the driver's yaw / lateral command is changing (`veto.py`), so line-hold corrections on
    obstacle courses stay `m13`'s. The task was given mixed (vx, vy, ωz) rows (30 % of the
    command-cohort rows, vx 0.5–6.5), sideways rows (15 %) and top-speed rows (20 %, vx 5.6–7.0).

  In `m11` to `m14` the teacher labels every row. In `m3` and `m5` it labels rows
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
- **Hardware:** stages `m3` to `m14` on 1× NVIDIA GeForce RTX 4070 SUPER, 4096 envs, about
  6 s per update (8 to 30 min per stage)

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (run `m14`, iteration 3289) | `d579b6298804ed469aba9f2edfd17e5ebaf7d001fb313b2fe8a9335bc7d1a1aa` |
| `final_weights.pt` | raw training checkpoint of the same iteration (actor, critic, optimizer state) | `37c7cde117d2e7013afd3bb82e9d6a0b41123f011460ea9d6c6592fb6e782175` |
| `deploy.yaml` | action/observation/gain contract, forward command limit 7.0 m/s, lateral limit ±1.0 m/s | `76a1c669be6cc558665f8a81cd7ff015f54953cec0aadcbeb03b93dd3c8a7f3d` |
| `agent.yaml` | runner config, incl. the activation function and the mirror flag | `74a7ebb452fb47b18cca99110c6e6dd41dffef38755ebbb660ab7fa2767907af` |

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

**This table is a mean, not the top speed.** Each row averages seconds 2.5–8 of an 8 s run
from standing, so the 6 and 7 m/s rows still contain part of the acceleration. The top speed
comes from the 100 m dash below: **6.48 m/s peak, 6.36 m/s held** at the 7 m/s command.

Aggregate over 19 runs: `vx_err_rms` 0.160 m/s, `yaw_err_rms` 0.079 rad/s, `track_lin_exp`
0.901, `alive_frac` 1.00, no falls. CoT for forward commands: 0.21 at 0.5 m/s, 0.25–0.46 at
1–4 m/s, 0.67 at 5 m/s, 0.83–0.85 at 6–7 m/s.

Further tests, all through xTerra's MuJoCo driver with the same motor law and sensor noise
switched on (the team's evaluator copies):

- **100 m dash** from a standing start at the 7 m/s command, 36 noise seeds per delay:

  | action delay | top speed | held | 100 m | closest same-side wheel distance | runs with a wheel-to-wheel contact |
  |---|---|---|---|---|---|
  | 0 ms | 6.475 (6.400–6.513) | 6.356 | 17.31 s | 288.1 mm | 0 of 36 |
  | 10 ms | 6.527 | 6.446 | 17.02 s | 259.1 mm | 0 of 36 |
  | 20 ms | 6.363 | 6.282 | 17.36 s | 246.1 mm | 0 of 36 |
  | 30 ms | 6.143 (6.100–6.208) | 5.997 | 18.84 s | 167.4 mm | **9 of 36** |

  No fall in any of the 144 runs. Launch nose dip 3.8° (mean; 4.5° worst seed); the sprint
  runs 2.0° nose-down. Wheel speed peaks at 41.2 rad/s. Share of time a motor is asked for
  95 % or more of its torque limit at the 7 m/s command: wheels 27.5 %, rear knees 53.3 %,
  thighs 16.1 % (torque graphs and tables: `runs/torque_study_m14/`).
- **Combined commands while moving** (vx, vy, ωz) → reached vx / vy or ωz, flat, 0 ms:
  (3, 0.5, 0) → 3.06 / 0.50; (3, 1, 0) → 3.00 / 0.71; (3, 0, 0.5) → 2.86 / 0.51;
  (3, 0, 1) → 2.72 / 0.86; (2, 0, 1) → 1.89 / 0.92; (5, 0.5, 0) → 4.54 / 0.29;
  (5, 0, 0.5) → 4.15 / 0.43; (5, 0, 1) → 3.53 / 0.79. Command switches between such vectors
  (10 schedules at 0 and 20 ms delay): no fall, no self-contact, largest nose-down after a
  switch 4.6°.
- **Obstacle group**, 100 m runs at the top command over 4 and 8 cm uneven ground, 10 cm
  bars, 10 cm blocks, a 10 cm step and a mixed course, 12 noise seeds: **190 of 216 pass.**
- **Pushes**, 250 N for 0.1 s from the side, back and front (standing, half speed, top speed,
  turning, braking, three in a row), together with the **sim-to-real group** (10 / 20 / 30 ms
  delay, noise + encoder bias, kp and kd × 0.8 / 1.2, torque × 0.8): **96 of 102 pass** on noise
  seeds 0–2 and again 96 of 102 on seeds 3–5. **No fall** (the previous submission fell on the
  front push while braking). Every failure but one is a push at top speed that is not
  recovered inside the 4 s window; the other is a self-contact in the 30 ms delay case.
- **10 kg payload group** (centred, ±7 cm, +14 cm, corner): 7 of 7.
- **Short command steps** (10 s from standing, no sensor noise): command 6 → 6.21 m/s peak,
  command 7 → 6.46 m/s peak (90 % of it after 3.7 s). Smallest body clearance at command 7:
  54 mm (calf to trunk).
- **Slopes**, an endless incline rising along the travel direction, emulated in the team's
  evaluator copy by tilting gravity (also in the gravity the policy observes). At the 7 m/s
  command: 2.30 m/s on 15°, 1.53 m/s on 25°. At the 4 m/s command: 2.28 and 1.52. Reverse
  −1: −0.65 on 15°, −0.13 on 25°. Turning on the spot at 1 rad/s: 0.72–0.78 on 15°, 0.73–0.78
  on 25°. Sideways 0.5: 0.24 on 15°, 0.01 on 25°. No fall and no self-contact.
- **10 kg payload at (5, 5, 10) cm**, flat, 10 s: command 7 → 5.34 m/s (peak 5.43),
  command 4 → 3.63, command 1 → 1.20, reverse −1 → −0.97, sideways 0.5 → 0.50, turn at
  1 rad/s → 0.86 **with one self-contact**.
- **Wheel friction 0.2 to 1.0.** The legs do not spread on a slippery floor. Widest
  left-right wheel spacing, front / rear (395 mm at rest): standing 412 / 421 mm at friction
  0.2, 399 / 402 at 0.4, 395 / 398 at 0.8; at the start of a dash 430 / 421 at 0.2, 414 / 420
  at 0.4, 406 / 412 at 0.8. Turning on the spot opens the track to 468 / 482 mm at 0.2 (the
  stepping turn swings a front hip out). No fall.
- **Football-pitch model** (plane with spherical bumps scaled to a 10 / 20 / 35 mm gap under
  a 3 m straightedge; `docs/FOOTBALL_FIELD_MODEL.md`), 100 m at command 6.5, two pitch layouts
  each, no fall or contact in any run. Mean speed over the 100 m at wheel friction 0.8 / 0.5
  (dry grass) / 0.35 (damp) / 0.2 (wet): 10 mm 5.70 / 5.64 / 5.56 / 5.12; 20 mm 5.62 / 5.58 /
  5.46 / 5.01; 35 mm 5.43 / 5.41 / 5.29 / 4.82 m/s.

**Not measured for this checkpoint:** the team's 93-case scenario battery, braking distances,
stacked worst cases.

## Known limitations

- **The 15° slope is slow.** 2.30 m/s at the top command (the `s3d` submission reached 3.4).
  The calm start only opens once the wheels are fast, and on a slope they do not get there.
  Training has no slope terrain.
- **Payload costs speed.** 5.34 m/s at the top command with 10 kg off-centre, and one
  self-contact when turning on the spot with it (`m13` had none).
- **Sideways at speed is partial.** At 5 m/s forward a 0.5 m/s sideways command gives
  0.29 m/s; at 3 m/s a 1.0 command gives 0.71. On slopes sideways gives 0.24 m/s (15°) and
  0.01 m/s (25°) of a commanded 0.5.
- **30 ms of action delay** leaves a wheel-to-wheel contact in 9 of 36 dashes (`m13`: 4);
  10 and 20 ms leave none.
- **Pushes at top speed are not always recovered inside 4 s** (96 of 102 push and
  sim-to-real cases pass); none of them falls.
- **Top speed is about 6.5 m/s**, reached at the 7 m/s command. The 6 and 7 m/s rows of the
  table are under-tracked accordingly.
- **Motor use in the sprint is high.** The rear knees are asked for 95 % or more of their
  torque limit in 53.3 % of the sprint, and a wheel reaches 41.2 rad/s (limit 40).
- **On a wet pitch (friction 0.2) with 35 mm bumps** the mean over 100 m drops to 4.8 m/s.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
python scripts/export_final.py --check submission/final.pt
python scripts/eval_policy_dhav1w.py --policy submission/final.pt --terrain flat \
  --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -1 -0.5 0.5 1 --wz -1 -0.5 0.5 1 \
  --duration 8 --transient 2.5
scripts/eval_hs_dhav1w.sh submission/final.pt
```

The second command reproduces the table above. The dash, obstacle, push, slope, friction and
pitch numbers come from the team's evaluator copies, which are not part of this repository; the
tools that drive them are in `scripts/collab_tools/` (`mars_dsearch.sh`, `egj.sh`, `xt_list.py`,
`vec_scan.py`, `mu_start.py`, `launch_prof.py`, `football_dash.py`). The training of this
checkpoint is reproduced step by step in `docs/REPRODUCE_M14.md`.

## Provenance

Config and code: this repository; `CHANGES.md` lists every change from the baseline, and
`scripts/collab_tools/` holds the launch scripts, the task / trainer blocks they apply
(`mars_m6.sh`, `d5_go.sh`, `slurm_payload.sh`, `patch_objd2.py`, `patch_objd2_alg.txt`) and
the teacher rules (`pwrap.py`, `lboost.py`, `hipcap.py`, `qcalm.py`, `cmdmap3.py`,
`latblend.py`, `topmap.py`, `deltalat.py`, `bturn.py`, `gshift.py`, `veto.py`). Robot description (MJCF/STL/URDF): xTerra Robotics.

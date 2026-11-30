# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy: checkpoint 2420 of run `m5`. On flat ground at
the top forward command (7 m/s) it reaches 6.37 m/s and covers 100 m from a standing start in
17.7 s, under the organiser's motor law (measured leg curve, braking = flipped motoring curve).
The wheels run at their 40 rad/s limit and the legs add the rest in a quick 4 Hz trot. It is a
single trained network. It accelerates in its calm low-speed gait while the wheels are still
slow and switches to the sprint once it is rolling; a hard shake of the trunk sends it back to
the calm gait. Against its parent `m3` it gains 0.17 m/s and 0.3 s over 100 m from one change
of timing in the sprint: the rear thighs act about 4 ms earlier, so the rear wheels no longer
land while their legs are still speeding up. The rear landing is softer than the parent's.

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
repository's; only the forward command limit was raised. `deploy.yaml` is byte-identical to
the parent `m3`'s.

## Training

- **Command:** `python scripts/mjlab/train.py --task <task> --num_envs 4096 --num_steps_per_env 48 --resume_from <parent checkpoint>`,
  one run per stage, started by `scripts/collab_tools/d5_go.sh`. The settings of each stage are
  environment variables; they are recorded in `CHANGES.md` and `scripts/collab_tools/slurm_payload.sh`.
- **Stages:** checkpoint numbers count PPO updates along the whole lineage. Phase2 / Phase3
  (velocity estimator, curricula, sprint by leg propulsion) → Phase4 stages for command
  tracking and turning (`d2g` 1528), motor torque limits (`e6` 2000), sprint posture (`p1`
  2080), mid- and low-speed posture (`p2` 2160) → `s3b` 2260 → `s3d` 2270 → `m3` 2380 →
  `m5` 2420 (this policy). The last four stages copy a *teacher* into the network. The teacher
  is the parent policy with a fixed, hand-written rule around it:
  - `s3b`, 100 actor updates from `p2`: in the sprint the rear knee folds 0.12 rad deeper
    while the rear thigh swings forward, and the rear knee stands 0.02 rad straighter.
  - `s3d`, from `s3b` 2260: the same fold, plus rear thigh 0.01 rad back, rear knee 0.02 rad
    straighter and front knee 0.025 rad shorter (wider wheel spacing, less nose-up).
  - `m3`, 100 actor updates from `s3d` 2270: **calm whenever slow.** The teacher is `s3d`
    itself, shown a different forward command when the given one is above 5 m/s. While the
    wheels are slow it sees at most (wheel rolling speed + 1 m/s); as the mean wheel speed
    goes from 30 to 36 rad/s the given command comes back. If the trunk is shaken hard
    (largest roll rate + pitch rate over the six stored frames above 5 rad/s) it sees
    2.5 m/s.
  - `m5`, 30 actor updates from `m3` 2380: **rear thighs lead.** The teacher is `m3` with its
    two rear-thigh outputs pushed 20 % further along their last change
    (output = new + 0.2 × (new − previous output), about 4 ms earlier at the 4 Hz stride). The
    rule acts only in a settled straight sprint: forward command above 5.5 m/s, yaw command
    under 0.1 rad/s, mean wheel speed above 34 rad/s, a speed estimate from the legs
    (0.086 × wheel speed + 0.40 × thigh rate, largest over the legs and the six stored frames)
    above 5.6, full from 6.4, and trunk shake under 4 rad/s, zero from 5. Every rule only uses
    numbers that are in the observation, so the network can learn it. The run went on to
    update 2690; checkpoint 2420 was chosen because the obstacle score drifted down in the later
    checkpoints while the flat numbers did not change. What the network took over, measured on
    recorded inputs: on the flat sprint it reproduces 81–94 % of the teacher's change of the
    two rear-thigh outputs, its other 14 outputs differ from `m3`'s by 0.003–0.009 action
    units, it does not depend on the previous action the way the rule does (so off its sprint
    cycle it reacts like `m3`), and it keeps the change while a small yaw command is active,
    where the teacher's rule is off.

  In `s3b` and `s3d` the teacher labels apply on straight, flat, unloaded rows commanded above
  5 m/s; in `m3` and `m5` on every row commanded above 5 m/s. On every other row the network is
  held to an earlier policy's own output (`p2` up to `m3`, `m3` itself in `m5`), so low speed
  and turning stay as they were. In `m3` and `m5` 75 % of the environments brake with the
  flipped motoring curve and a leg-to-leg or wheel-to-wheel contact ends the episode on every
  tile.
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
- **Hardware:** `m5` on 1× NVIDIA GeForce RTX 4070 SUPER, 4096 envs, about 8 s per update
  (45 min for 310 updates, with evaluations running beside it); `s3b` to `m3` on 1× NVIDIA
  RTX 6000 Ada

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (run `m5`, iteration 2420) | `5a0c50b760d1ac613517c80593de98c0b35fcfd7faaaa9a3751c8ae87ece3a33` |
| `final_weights.pt` | raw training checkpoint of the same iteration (actor, critic, optimizer state) | `43d3e70e5e94fd4b4ac311200b32856a94fed648676c89a3921fdf6db4d862c7` |
| `deploy.yaml` | action/observation/gain contract, forward command limit 7.0 m/s | `d039fa4b58240d32e46a317b8a875bebd036fe202fed7f76bf22f1904753c1e9` |
| `agent.yaml` | runner config, incl. the activation function and the mirror flag | `f36de77dfd242a5881dcde3e00e2aea78409c5b420305c542340608f01a03d56` |

`python scripts/export_final.py --check submission/final.pt` reports
`TorchScript loads. obs 360 -> action (1, 16)`. The hashes of the two YAML
files are for LF line endings.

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
| vx +1.00 | vx +0.807 (err 0.193) | 0.446 | no |
| vx +2.00 | vx +1.936 (err 0.064) | 0.463 | no |
| vx +3.00 | vx +2.740 (err 0.260) | 0.466 | no |
| vx +4.00 | vx +3.326 (err 0.674) | 0.462 | no |
| vx +5.00 | vx +4.807 (err 0.193) | 0.450 | no |
| vx +6.00 | vx +5.664 (err 0.336) | 0.432 | no |
| vx +7.00 | vx +5.775 (err 1.225) | 0.423 | no |
| vy −0.50 | vy −0.000 | 0.445 | no |
| vy +0.50 | vy +0.000 | 0.445 | no |
| ωz −1.00 | ωz −0.963 (err 0.037) | 0.446 | no |
| ωz −0.50 | ωz −0.449 (err 0.051) | 0.432 | no |
| ωz +0.50 | ωz +0.450 (err 0.050) | 0.432 | no |
| ωz +1.00 | ωz +0.963 (err 0.037) | 0.446 | no |

**This table is a mean, not the top speed.** Each row averages seconds 2.5–8 of an 8 s run
from standing. This policy starts gently on purpose, so the 6 and 7 m/s rows still contain
most of the acceleration. The top speed comes from the 100 m dash below: **6.37 m/s peak,
6.25 m/s held, 6.27 m/s travelling speed over metres 25 to 100** at the 7 m/s command. Up to
the 5 m/s command every row is within 0.01 m/s of the parent `m3`.

Aggregate over 17 runs: `vx_err_rms` 0.276 m/s, `yaw_err_rms` 0.069 rad/s, `track_lin_exp`
0.679, `alive_frac` 1.00, no falls. CoT for forward commands: 0.18 at 0.5 m/s, 0.26–0.44 at
1–4 m/s, 0.64 at 5 m/s, 0.83–0.85 at 6–7 m/s.

Further tests, all through xTerra's MuJoCo driver with this `deploy.yaml`, the same motor law
and sensor noise switched on. `m3` is the parent, measured the same way on the same seeds.

- **100 m dash** from a standing start at the 7 m/s command, 36 noise seeds: top speed
  6.374 m/s (6.328–6.400), held 6.253 m/s, 17.70 s (`m3`: 6.199, 6.092, 18.02 s), no fall, no
  self-contact, closest same-side wheel distance 286 mm centre to centre (`m3` 283; the wheels
  touch at 172 mm). With 30 ms of action delay: top speed 6.137 m/s (6.081–6.191), held
  5.996 m/s, 18.84 s (`m3`: 6.060, 5.903, 18.92 s), no fall, **2 of 36 runs have a
  self-contact** (`m3` 2 of 36), closest wheel distance 184 mm (`m3` 170). Wheel speed peaks at
  40.5 rad/s. Share of the run in which a motor is asked for 95 % or more of its torque limit:
  wheels 25.9 %, knees 51.4 %, thighs 16.5 %. Nose dip when the sprint starts 3.7°, sprint
  pitch 2.2° nose-up.
- **Landing, measured at the physics rate** at the top command: rear wheels land at 2.10 m/s
  vertically with a 543 N peak load (`m3` 2.36 m/s, 576 N), front wheels at 1.65 m/s with
  426 N (`m3` 1.66 m/s, 416 N). All four wheels are off the ground 38.0 % of the time (`m3`
  38.5 %), step rate 4.0 Hz, mean trunk height 0.417 m.
- **Obstacle group**, 100 m runs at the top command, 18 cases x 24 noise seeds. The three
  cases of the 10 cm step are one and the same run, so there are 16 independent runs per seed:
  **296 of 384 pass (77 %)**, `m3` 304 of 384 (79 %) on the same seeds. Per seed the
  difference is -0.33 runs of 16 (95 % interval -1.00 to +0.29), so it is not a clear
  difference, but it leans against this policy. 14 of the failures are falls (`m3` 9), 2 are
  stuck (`m3` 4), the rest leg or wheel self-contacts. On the six seeds used to choose the
  checkpoint the raw score was 90 of 108; on the 18 seeds run afterwards it was 236 of 324
  (`m3` 85 and 247).

  | Terrain | Pass | `m3` |
  |---|---|---|
  | 10 cm bars | 69 / 72 | 69 / 72 |
  | uneven ground, 4 cm | 72 / 72 | 72 / 72 |
  | uneven ground, 8 cm | 68 / 72 | 68 / 72 |
  | 10 cm blocks | 49 / 72 | 52 / 72 |
  | 10 cm step | 15 / 24 | 14 / 24 |
  | mixed course (uneven, bars, blocks, step in 10 m segments) | 23 / 72 | 29 / 72 |

- **Scenario battery**, the team's 93 cases at the limits of `deploy.yaml`, three noise
  seeds: **81 / 85 / 83 pass** (`m3` 83 / 84 / 81).

  | Group | Cases | Pass on seeds 0 / 1 / 2 |
  |---|---|---|
  | dash (flat, 6 cm uneven) | 4 | 4 / 4 / 4 |
  | control (spin, turn, reverse, sideways command, stop from top speed, random commands) | 11 | 11 / 11 / 11 |
  | 10 kg payload × COM shift (7 cm forward, back, sideways, 14 cm up, corner) | 7 | 7 / 7 / 7 |
  | 250 N pushes for 0.1 s from the side, back and front (standing, half speed, top speed, turning, braking, three in a row) | 23 | 20 / 23 / 22 |
  | terrain (the obstacle group above) | 18 | 16 / 16 / 15 |
  | friction (0.3, 0.5, 1.2, patches, split, ice strip with braking) | 10 | 10 / 10 / 10 |
  | sim-to-real (10 / 20 / 30 ms delay, noise + encoder bias, kp and kd × 0.8 / 1.2, torque × 0.8) | 11 | 11 / 11 / 11 |
  | stacked worst cases | 9 | 2 / 3 / 3 |

  With the 15, 20 and 25 kg payload cases added (114 cases) the score is 102 / 106 / 104.
- **Pushes at top speed, in detail.** No push case ends in a fall or a self-contact. The
  missed cases are the check "speed error back inside tolerance within 4 s", whose tolerance
  is 1.5 × the speed error before the push, so it is tighter for a faster policy. Six traced
  pushes from the left and the right: mean speed 1–4 s after the push 5.68 m/s (`m3` 5.63),
  lowest half-second 5.50 m/s (5.43), 4–6 s after 5.93 m/s (5.88), largest pitch 6.5° and
  roll 9.2° (5.8°, 8.9°). With one fixed tolerance of 1.33 m/s for both policies each
  recovers in 6 of 6.
- **Posture**, three noise seeds per case. Nose dip at the start of the motion 3.0–3.9° at
  the 3, 5 and 7 m/s commands, with 30 ms delay and with a centred 10 kg payload; 5.3–7.7°
  with the 10 kg shifted 7 cm forward. Steady pitch at the top command: 2.2° nose-up, 1.1°
  nose-up at the 5 m/s command, 1.2° nose-down at 3 m/s. On the 36 dash seeds without delay
  the largest nose-down pitch after the start is 0.3° and the largest roll 5.4° (`m3` 0.3°,
  5.2°). With 30 ms delay they are 7.6° on average (worst seed 15.2°) and 12.8° (16.8°); `m3`
  7.5° (16.4°) and 13.0° (33.8°).
- **Turning while driving**, ±0.5 rad/s commanded. At 1.0 m/s: 0.95 m/s and 0.43–0.44 rad/s.
  At 2.0 m/s: 1.89 m/s and 0.32–0.34 rad/s. At 4.0 m/s: 3.16 m/s and 0.40 rad/s. At 6.0 m/s:
  4.9 m/s and 0.25–0.26 rad/s. At 7.0 m/s: 5.1 m/s and 0.22 rad/s. No fall and no
  self-contact.
- **Braking**, zero command from a steady speed, two noise seeds per speed. From 1.9 m/s:
  0.49 m. From 2.7 m/s: 0.81 m. From 3.4 m/s: 1.18 m. From 4.9 m/s: 2.21 m. From 5.5 m/s:
  2.78 m, below 1 m/s after 0.81 s and standing still after 1.72 s, peak deceleration 0.85 g,
  largest pitch 4.4°. No fall and no self-contact.
- **With full braking torque instead** (the law of the earlier stages; legs still on the
  measured curve): dash, 12 seeds, 6.222 m/s and 6.150 m/s with 30 ms delay, 100 m in 17.96 s
  and 18.04 s, no contact in 24 runs; scenario battery, seed 0: 85 of 93, pushes 23 of 23,
  terrain 17 of 18.
- **Action delay.** The timing change pays from 0 to 20 ms of delay and not at 30 ms. Measured
  on the teacher (two noise seeds per point), 100 m against `m3`: −0.32 s at 0 ms, −0.20 at
  5, −0.21 at 10, −0.28 at 15, −0.17 at 20, −0.05 at 25, +0.17 at 30. The trained policy at
  30 ms on 36 seeds: 18.84 s against `m3`'s 18.92 s.

## Known limitations

- **Lateral commands are not tracked at all.** A ±0.5 m/s lateral command produces
  0.000 m/s. The policy drives forward, backward and turns; it does not strafe.
- **Reverse and slow forward commands are under-tracked.** −1.0 m/s gives −0.40, +0.5 gives
  +0.22, +1.0 gives +0.81. In the middle range +4.0 gives +3.33. The table above is the
  command-to-speed map to use.
- **Top speed is about 6.4 m/s**, reached at the 7 m/s command: 6.37 m/s peak, 6.25 m/s
  held. Asking for more does not give more.
- **The start is gentle by design.** At a command above 5 m/s the first 3 m/s are covered in
  the calm gait, which costs about 0.3 s over 100 m against a flat-out start, and any short
  test at a high command reads lower than the top speed.
- **Obstacles at the top command are not safe yet.** 77 % of runs pass under the flipped
  braking curve (79 % for the parent), with 14 falls in 384 runs (parent 9). The mixed course
  fails two runs in three: the policy speeds up on the uneven segment and meets the next bar
  fast. **Command 3 m/s or less on known obstacle ground.**
- **After a push at top speed the speed sags to about 5.5 m/s for 4 s** while the heading is
  corrected, as for the parent; the battery's relative recovery check then fails in 1 to 3 of
  23 push cases.
- **With 30 ms of action delay the whole gait family surges** (speed ripple 0.27 m/s against
  0.05 without delay) and loses 0.57 m/s of travelling speed; 2 of 36 flat dashes then have a
  self-contact.
- **Wheel speed peaks at 40.5 rad/s**, 0.5 above the 40 rad/s design limit (above 40 for
  2.4 % of the sprint, the parent 4.5 %). This is the wheel's speed against the calf in the
  ~20 ms after a front touchdown, when the calf stops rotating as the tyre lands; the motor
  model cannot drive a wheel past 40.0 rad/s. A cap on the front wheel drive at 37.4 rad/s
  (teacher, not trained) still leaves 40.3 and costs 0.11 m/s.
- **The rear knee is asked for 95 % or more of its (flipped-curve) torque limit in 51 % of
  the sprint** (front knee 20 %). Of the 51 points, 27–28 are the swing fold: the knee target
  runs about 1 rad ahead of the joint and the knee rides the falling torque curve at
  11.4 rad/s, where the limit is about 11 N·m. 16 points are the 26–40 ms after push-off in
  which the knee is above its no-load speed (12.2 rad/s), where the limit is zero. In the
  push itself the knee is at about 53 % of its limit. With a knee motor 5 % / 10 % slower
  than the organiser's curve the peak is 6.27 / 6.19 m/s and nothing falls (laptop, 2 seeds).
  A teacher that keeps the knee request inside the curve reaches 31–33 % at a peak of
  6.27–6.31 m/s and 5.8 m/s with 30 ms of delay (wrapper on the parent, not trained).
- **The sprint runs nose-up by 2.2°.**
- **Turning at speed is weak.** Above a 6 m/s command the policy gives 0.22–0.26 rad/s of a
  commanded 0.5 rad/s and slows to 4.9–5.1 m/s.
- **A forward-shifted payload makes the start dive.** With 10 kg shifted 7 cm forward the
  nose dips 5.3–7.7°, against 3.0–3.9° otherwise.
- **Everything at once fails on rough ground.** The stacked cases pass 2–3 of 9.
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

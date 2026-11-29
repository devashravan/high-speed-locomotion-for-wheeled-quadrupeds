# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy: checkpoint 2270 of run `s3d`. On flat ground at
the top forward command (7 m/s) it reaches 6.14 m/s and covers 100 m from a standing start in
17.8 s, with the legs limited by the measured torque-speed curve. The wheels run at their
40 rad/s limit and the legs add the rest in a trot. It is a
single trained network. It was made from the previous policy of this lineage (`p2`, checkpoint
2160) in two short stages that copy a hand-written sprint correction into the network while
every other behaviour is held to the parent.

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
  2080), mid- and low-speed posture (`p2` 2160) → `s3b` 2260 → `s3d` 2270 (this policy).
  The last two stages copy a *teacher* into the network. The teacher is the parent policy
  with a fixed, hand-written correction that acts only in the sprint:
  - `s3b`, 100 actor updates from `p2`: the rear knee folds 0.12 rad deeper while the rear
    thigh swings forward, and the rear knee stands 0.02 rad straighter.
  - `s3d`, from `s3b` 2260: the same fold, plus rear thigh 0.01 rad back, rear knee 0.02 rad
    straighter and front knee 0.025 rad shorter (wider wheel spacing, less nose-up).
    Checkpoint 2270 is the first one after the actor was released.

  Teacher labels apply only on straight, flat, unloaded rows commanded above 5 m/s. On every
  other row the network is held to `p2`'s own output, so low speed, turning and rough terrain
  stay as in `p2`.
- **Seed:** 42 · **num_steps_per_env:** 48 · **LR:** 2e-5 fixed · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.001 · **clip** 0.2 ·
  **copy-term weight** 1000 · actor frozen for the first 10 updates of a stage (critic only) ·
  velocity estimator frozen
- **Curriculum:** none in the last stages. 4096 envs on four terrain columns (flat, obstacles
  of 2–10 cm, random rough, uneven with payload). Randomization: action delay of 0 / 10 / 20 /
  30 ms per episode (20 / 20 / 30 / 30 % of episodes), 250 N side pushes for 0.1 s every
  5–10 s on the rows that are not sprint rehearsals, trunk payload and COM-shift cases, the
  measured leg torque-speed curve with full braking torque. A leg-to-leg or wheel-to-wheel
  contact ends the episode on flat tiles.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.7
- **Hardware:** last two stages on 1× NVIDIA RTX 6000 Ada, 4096 envs, about 7 s per update
  (about 13 min per stage); earlier Phase4 stages on 1× NVIDIA GeForce RTX 4070 SUPER

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (run `s3d`, iteration 2270) | `b74a3d62b881b61d886a13dedbdcf73f59fd6f798af1be5ded6854c8fb0abcac` |
| `final_weights.pt` | raw training checkpoint of the same iteration (actor, critic, optimizer state) | `021435a56c350c3edf0a0a14cc4108d42ecea9bf118fe8c8eebd0d86d99358ab` |
| `deploy.yaml` | action/observation/gain contract, forward command limit 7.0 m/s | `d039fa4b58240d32e46a317b8a875bebd036fe202fed7f76bf22f1904753c1e9` |
| `agent.yaml` | runner config, incl. the activation function and the mirror flag | `8a1e261cd7f858cb4d2fefc935f3284c652b6f42b97b12b9ad9d0042d18b3491` |

`python scripts/export_final.py --check submission/final.pt` reports
`TorchScript loads. obs 360 -> action (1, 16)`. The seven weight matrices of the actor in
`final_weights.pt` are found bit-identical inside `final.pt`. The hashes of the two YAML
files are for LF line endings, as the files are stored in the repository.

## Evaluation

`scripts/eval_policy_dhav1w.py` as it is in this repository, flat terrain, 8 s per command,
2.5 s transient discarded. The script limits every motor by the linear torque-speed line
written in `deploy.yaml`. Measured is the mean over the rest of the run; err is its distance
from the command. Nominal stance height 0.44049 m.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −0.403 (err 0.597) | 0.440 | no |
| vx −0.50 | vx −0.195 (err 0.305) | 0.434 | no |
| vx 0.00 | vx −0.002 (err 0.002) | 0.432 | no |
| vx +0.50 | vx +0.218 (err 0.282) | 0.422 | no |
| vx +1.00 | vx +0.799 (err 0.201) | 0.445 | no |
| vx +2.00 | vx +1.929 (err 0.071) | 0.463 | no |
| vx +3.00 | vx +2.733 (err 0.267) | 0.466 | no |
| vx +4.00 | vx +3.264 (err 0.736) | 0.461 | no |
| vx +5.00 | vx +4.753 (err 0.247) | 0.452 | no |
| vx +6.00 | vx +5.488 (err 0.512) | 0.425 | no |
| vx +7.00 | vx +5.599 (err 1.401) | 0.418 | no |
| vy −0.50 | vy −0.000 | 0.444 | no |
| vy +0.50 | vy +0.000 | 0.444 | no |
| ωz −1.00 | ωz −0.958 (err 0.042) | 0.446 | no |
| ωz −0.50 | ωz −0.459 (err 0.041) | 0.432 | no |
| ωz +0.50 | ωz +0.458 (err 0.042) | 0.432 | no |
| ωz +1.00 | ωz +0.957 (err 0.043) | 0.446 | no |

Aggregate over 17 runs: `vx_err_rms` 0.290 m/s, `yaw_err_rms` 0.067 rad/s, `track_lin_exp`
0.655, `alive_frac` 1.00, no falls. CoT for forward commands: 0.18 at 0.5 m/s, 0.26–0.44 at
1–4 m/s, 0.62 at 5 m/s, 0.72–0.74 at 6–7 m/s. The 6 and 7 m/s rows are the mean of seconds
2.5–8 of an 8 s run, which still includes the end of the acceleration.

The same sweep with the legs limited by the measured torque-speed curve instead of the linear
line (the team's copy of the script; every other row is unchanged to the third decimal):
vx +5.00 → +4.750, vx +6.00 → +5.681, vx +7.00 → +5.852; aggregate `vx_err_rms` 0.268,
`yaw_err_rms` 0.069, `track_lin_exp` 0.672, no falls.

Further tests, all through xTerra's MuJoCo driver with this `deploy.yaml`, the measured leg
torque-speed curve, full braking torque and sensor noise switched on:

- **100 m dash** from a standing start at the 7 m/s command, 12 noise seeds: top speed
  6.139 m/s (6.113–6.178), held speed 6.066 m/s, 17.78 s. With 30 ms of action delay the top
  speed is 6.101 m/s. No fall and no self-contact in the 24 runs. Closest same-side wheel
  distance, centre to centre: 287 mm (202 mm with delay); the wheels touch at 172 mm. Wheel
  speed peaks at 39.8 rad/s. Share of the run in which a motor is asked for 95 % or more of
  its torque limit: wheels 16.8 %, knees 26.9 %, thighs 11.1 %. Launch nose dip 3.2°.
- **Obstacle group**, 100 m runs at the top command over 10 cm bars, 10 cm blocks, a 10 cm
  step, 8 cm uneven ground and a mixed course, 18 cases × 3 noise seeds: 52 of 54 pass. The
  two failures are one run on the 10 cm blocks and one on the mixed course, both a
  wheel-to-wheel contact.

## Known limitations

- **Lateral commands are not tracked at all.** A ±0.5 m/s lateral command produces
  0.000 m/s. The policy drives forward, backward and turns; it does not strafe.
- **Reverse and slow forward commands are under-tracked.** −1.0 m/s gives −0.40, +0.5 gives
  +0.22, +1.0 gives +0.80. In the middle range +4.0 gives +3.26. The table above is the
  command-to-speed map to use.
- **Top speed is about 6.1 m/s**, reached at the 7 m/s command: 6.14 m/s peak, 6.07 m/s
  held in a 100 m dash with the measured leg curve. Asking for more does not give more.
  The motor law matters: over the same 8 s the mean at the 7 m/s command is 5.85 m/s with
  the measured curve and 5.60 m/s with the linear line of `deploy.yaml`. The 100 m dash was
  not run with the linear line.
- **Braking law.** Trained and tested with full braking torque at any joint speed. With
  braking limited like driving ("flip the motoring curve": no torque against an extending
  knee from 12.2 rad/s) this checkpoint was not tested. Its two parents (`p2` 2160 and `s3b`
  2260) were: their flat dash without delay is unaffected, but with 30 ms of delay they
  touch wheels in 15–16 of 36 dashes and they pass only 29 of 54 obstacle runs. Expect the
  same here.
- **Obstacles at full speed are not safe.** 2 of 54 runs at the top command end in a
  wheel-to-wheel contact, and three noise seeds are a small sample.
- **The sprint runs nose-up by 2°.**
- **Not yet measured for this checkpoint:** the 93-case scenario battery (pushes, payload,
  friction, latency), turning while driving, and braking distances. The parent `s3b` 2260
  scores 87 / 85 / 86 of 93 on three noise seeds.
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

The second command reproduces the table above. The numbers quoted for the measured
torque-speed curve, the dash and the obstacle group come from the team's evaluator copies,
which are not part of this repository.

## Provenance

Config and code: this repository; `CHANGES.md` lists every change from the baseline, and
`scripts/collab_tools/` holds the launch scripts and the task / trainer blocks they apply
(`d5_go.sh`, `slurm_payload.sh`, `patch_objd2.py`, `patch_objd2_alg.txt`). Robot description
(MJCF/STL/URDF): xTerra Robotics.

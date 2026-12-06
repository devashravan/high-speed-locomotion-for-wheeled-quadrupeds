# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy (forward, sideways and yaw): checkpoint 7595 of run `m38a`. It is
trained and tested under the organiser's actual wheel speed limit (33-35 rad/s, modelled as wheel-joint damping), the
measured leg torque-speed curve and braking = the flipped motoring curve. It is deployed with a forward command limit
of **6.5 m/s** (`deploy.yaml`). At that command, on flat ground at the 35 rad/s wheel limit, it covers 100 m from
standing in **18.86 s**, peaks at **5.97 m/s** and holds **5.76 m/s** (technical report, Section 7). In a 7 m/s stress
battery (above the deployed limit) it peaks at 5.89-6.07 m/s and covers 100 m in 18.4-19.0 s (W 35 / 34 / 33). It is the previous
submission m38 @7296 with a knee-fold floor copied into the network (stage 68): the knee no longer folds into the
hip, which removes most self-contact failures, makes it far more tolerant of motors stiffer than modelled, and lowers
torque saturation (worst knee <= 30.4 % of the dash at >= 95 % of its limit, against the 35 % rule). It is about
0.5 s slower than m38 over 100 m. It is a single trained network.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with a behaviour-cloning term
  (`TrackBCPPO`, copy from a rule-wrapped teacher on selected rows); actor MLP `[512, 256, 128]` fed by a
  velocity-estimator MLP `[256, 128]`, critic MLP `[512, 256, 128]`, ELU, fixed LR
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0. Gains as in `deploy.yaml` (unchanged).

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
linear velocity, contacts, terrain features and payload. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml`. Its forward command range is -1.0 to
**6.5 m/s** (lowered from 7.0 on 6 Dec; nothing else in the file changed).

## Training

- **Command:** `scripts/mjlab/train.py` (task above), `--num_envs 4096`, one run per stage
  (`bash train/run_stage.sh 68_m38a`; stage file `train/stages/68_m38a.env`; all 68 stages in `train/LINEAGE.md`).
- **Lineage:** ... → m22 @5342 (drifting delay) → m26 @6000 (wheel limit 33-35) → m35 @6698 (shake rule) →
  m36b @6997 (rough ground at speed) → m38 @7296 (sim-to-real front-thigh offset) → **m38a @7595**: 300 iterations
  from 7296.
- **Teacher of the last stage:** f220 (`checkpoints/teachers/f220_for_m38a.pt`, rebuilt by
  `train/teachers/build_teacher_68.sh`) = m38 with the calf targets clamped at >= -2.2 rad (front) and >= -2.0 rad
  (rear); every other output is m38's. Chosen by Steer-Search-Distil (`docs/METHOD.md`, section 7) out of 11 wrappers
  of m38 scored on the team's 1348-case hard-constraint suite (seed 0); copied with the stage-67 recipe. The
  stage-67 teacher (g04: front thigh offset -0.04 rad from command 5.0 m/s) is part of the parent.
- **PPO:** **num_steps_per_env** 48 · **LR** 1e-5 fixed · **epochs** 5 · **minibatches** 8 · **γ** 0.99 · **λ** 0.95 ·
  **entropy** 0.001 · **clip** 0.2 · wheel limit randomised 33-35 rad/s.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0, rsl-rl-lib 5.4.0, PyTorch 2.13.0.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, iteration 7595 | `97cd84179d62c09fd9ddedad28ba7694ee421bcb6a74978f568438abcdeed9c9` |
| `final_weights.pt` | full checkpoint (actor, critic, estimator) = `checkpoints/68_m38a/model_7595.pt` | `3e0791e2005f2a90993ef8cd1c8894538e484e20a0c4dca8dd4b6202341f8d56` |
| `deploy.yaml` | action/observation/gain contract (forward command limit 6.5 m/s) | `e379d0abdc202520de166f22c6b68e6fb5cb948b4d38862160bd7c4aae8cf4d3` |
| `agent.yaml` | runner config | `8248c421224e3feaf16738d62c3d14bd33c036ae5d4de1c6762b56faf88018a1` |

469,139 parameters (the same network size as m36b and m38). One call takes 0.15 ms on one desktop CPU core (CPU
PyTorch, batch 1, 200 timed calls); the Raspberry Pi 4B timing of this architecture (technical report, appendix D) is
5.75 ms mean / 6.50 ms max against the 20 ms budget.

## Evaluation

**1. Command sweep** — `scripts/eval_policy_dhav1w.py` as shipped (its own motor model), flat terrain, 8 s per
command, 2.5 s transient discarded (means include the acceleration for the fast rows). No run fell.

| Command | Measured mean | Height (m) |
|---|---|---|
| vx −1.00 | vx −0.986 | 0.467 |
| vx −0.50 | vx −0.491 | 0.455 |
| vx 0.00 | vx +0.001 | 0.438 |
| vx +0.50 | vx +0.486 | 0.433 |
| vx +1.00 | vx +0.960 | 0.442 |
| vx +2.00 | vx +1.979 | 0.461 |
| vx +3.00 | vx +2.882 | 0.456 |
| vx +4.00 | vx +3.825 | 0.458 |
| vx +5.00 | vx +4.619 | 0.442 |
| vx +6.00 | vx +5.327 | 0.425 |
| vx +6.50 (deployed limit) | vx +5.753 | 0.415 |
| vx +7.00 (above the deployed limit) | vx +5.967 | 0.406 |
| vy −1.00 | vy −0.915 | 0.471 |
| vy −0.50 | vy −0.508 | 0.459 |
| vy +0.50 | vy +0.509 | 0.459 |
| vy +1.00 | vy +0.915 | 0.471 |
| ωz −1.00 | ωz −0.893 | 0.447 |
| ωz −0.50 | ωz −0.445 | 0.435 |
| ωz +0.50 | ωz +0.445 | 0.435 |
| ωz +1.00 | ωz +0.893 | 0.447 |

**2. At the deployed 6.5 m/s command** (technical report, Section 7 and Figure 10): measured leg curve, mirrored
braking, 35 rad/s wheel limit.

| | m38a @7595 |
|---|---|
| 100 m from standing | **18.86 s** |
| peak forward speed | **5.97 m/s** |
| held speed (steady window) | **5.76 m/s** |
| peak on uneven ground / 10 cm blocks / 10 kg payload | 3.82 / 3.45 / 5.19 m/s |
| peak at friction 0.2 / 1.1 | 5.74 / 5.97 m/s |

- In the steady window at 6.5 m/s the thighs and the front knee stay inside their torque-speed envelopes; the rear
  knee runs along its drive limit for 29 % of the window and spins past its no-load speed in swing (report, Figure 9).
- 76-case scenario sweep (another team branch's evaluator, 30 seeds): 2,153 of 2,280 runs passed (94.4 %; m38 93.6 %,
  m36b 90.1 %). Cost of transport over the sweep 0.683 (absolute mechanical work of all 16 motors over total mass x g
  x path length).

**3. 7 m/s stress battery** (above the deployed limit) — scenario evaluator (`eval/scenario/eval_obj4.py`, battery
`eval/scenario/zero5.py`), measured leg curve, braking = flipped curve, wheel limit W, observation noise, 12 seeds per
cell (results: `logs/eval/m38a/`; m38 re-run on the same machine for comparison).

| | W 35 | W 34 | W 33 |
|---|---|---|---|
| 100 m dash, command 7 | 18.37 s | 18.64 s | 18.95 s |
| peak forward speed | 6.07 | 5.98 | 5.89 |
| held speed (dash mean after 80 % of peak) | 5.89 | 5.81 | 5.72 |
| same command, 20 ms action delay | peak 5.71, 19.13 s | 5.64, 19.36 s | 5.58, 19.58 s |
| m38 (same machine), 100 m | 17.91 s | 18.10 s | 18.34 s |

- 0 failures in 12 per W on: dash at 0 / 20 ms, braking (stop in 8.9-9.2 m from ~5.9 m/s; m38 9.5-9.7), turning,
  uneven ground, 15 / 25 degree slopes, steady commands 2-6, uneven 2-8 cm and 5 cm blocks at command 7, 10 kg
  payload (centred, shifted forward / sideways, on 4 cm uneven). 250 N push at top speed: 0 failures in 108. Drifting
  0-20 ms delay: 1 of 36 (one self-contact). 10 cm blocks: 18 failures in 108 runs (4 / 8 / 6 of 36 at
  W 35 / 34 / 33; 6 falls, 6 self-contacts, 6 stalls; m38 23 of 108).
- Slopes 15 / 25 deg uphill: 3.06 / 2.12 m/s (W 34). Uneven 2 / 4 / 6 / 8 cm at command 7: 4.77 / 3.44 / 2.55 /
  2.25 m/s. 10 kg payload, dash: 4.72 m/s mean at W 34, 4.83 m/s at W 35 (shifted 4.59 / 4.49, on 4 cm uneven 2.80; W 34).
- Command tracking (held = last 8 s of a 20 s run, W 34, 0 ms; `vx_tracking_m38a.jsonl`; 7 is above the deployed limit): command 2 / 3 / 4 / 5 / 6 / 7
  → 2.01 / 2.94 / 4.05 / 4.77 / 5.63 / 5.89 m/s (error <= 0.06 m/s up to 4, -0.23 / -0.37 at 5 / 6; at 7 the robot's
  top speed is the limit). At 20 ms: 3.17 / 4.11 / 4.84 / 5.44 / 5.53 at 3-7. W 35: 5.98 m/s held at 7 (5.60 at 20 ms).
- Motor rule (physics rate, `eval/scenario/motor_rules.py`, share of the dash at >= 95 % of the signed torque limit,
  < 35 %): worst knee 28.9-30.4 % at W 33 / 34 / 35 (9 of 9 dashes; rear knees; m38 33.7-34.8 %), thigh 14.3-15.7 %
  (m38 ~24 %), hip 0, wheel 15-20 %. Any wheel above 35 rad/s: 0-6 % of the dash (m38 1-13 %).
- No high-frequency chatter: the lag-1 autocorrelation of the leg action steps in the dash is +0.44 to +0.82 (m38
  +0.29 to +0.84 by the same computation; a policy that buzzes on hardware shows about -0.7).

**4. Sim-to-real** — `eval/scenario/hw2_sweep.py`, command 7 (the stress command, above the deployed 6.5 limit), W 34,
four tasks (dash, push, brake, uneven 4 cm).
Final qualification on fresh seeds 10000-10059 (never used while choosing), 240 runs per condition:

| condition | m36b | m38 (previous submission) | **m38a** |
|---|---|---|---|
| nominal | 0 | 0 | **0** |
| delay drifting 0-20 ms | 81 | 6 | **5** |
| delay jump 6 → 20 ms | 56 | 0 | **0** |
| two missed commands in a row | 34 | 9 | **15** |
| motors 20 % stiffer (kp x1.2) | 52 | 30 | **1** |
| 2 % missed commands at 6 ms | – | 9 | **6** |
| kp x1.2 and kd x1.2 | – | 13 | **4** |
| battery sag (realistic bundle) | – | 0 | **0** |
| total (1920 runs) | – | 67 | **31** |

- Two missed commands during the 250 N push (60 runs): 10 (m38 9).
- 36 fresh seeds x (dash, uneven 4 cm), failures of 72, m38 → m38a: delay drifting 6-30 ms 12 → **13** (m38a: 0 in
  the dash, 13 on uneven ground); delay drifting 10-40 ms (beyond the 30 ms envelope) 38 → **21**; 5 % missed commands
  10 → **12**; friction 0.2 (wet grass) 5 → **6**; grip falling 0.5 → 0.2 mid-dash 9 → **1**.
- 12 seeds x 4 tasks, no failures for m38a: IMU mounting tilt ±2°, attitude-filter lag 10 / 20 ms, mixed IMU errors,
  tilt error under acceleration (both signs), policy loop at 45.5 / 50 / 55.6 Hz on 1 ms physics, joint friction
  0.2 / 0.5 N m, joystick-style ramp, full yaw / sideways at speed and release + relaunch (also under 6 ms and drifting
  delay), grass friction 0.5 / 0.35, 10 kg payload (mid-50 m speed 5.04 m/s; m38 5.12), full reverse at cruise and
  the stick past the command clip (command 10; m38: 1 of 24). Friction 0.2: uneven 2 of 12 (m38 3, plus 1 dash). Stale 20 ms sensor
  frame: uneven 4 of 12 (m38 3).

**5. Hard-constraint suite** — the team's suite (`logs/eval/m38a/suite_1348/`): 1348 cases from the team's
evaluators (scenario suite, m40 simulator cells, Blade Runner and DUNE checks, the rl_ownfast critic battery), after
removing near-duplicates and conditions outside the challenge. Passed per seed, 10 seeds: **m38a 1287.9** (1280-1293),
m38 1252.4, m40 1249.1, m36b 1245.3. The knee floor was chosen on seed 0; on seeds 1-9 m38a passes 1287.6 per seed and
beats m38 on all nine. Another team branch's 76-case sweep (its own evaluator, wheel 40 rad/s), 30 seeds: m38a 71.8,
m38 71.1, m36b 68.5 per seed (`logs/eval/m38a/sweep_76x30/`).

**6. Other checks** (`logs/eval/m38a/extra/`, m36b / m38 / m38a on identical draws): leg peak torque x U[0.75, 1]
with random mirror / plateau braking, 20 cases: 20 / 19 / 20 passed; half gravity, 20 cases x 10 seeds: 176 / 171 /
172; a 0.5 m road between two 15 degree slopes with swerves, drifting 0-20 ms delay, IMU vibration and 2 % packet loss,
10 seeds: 10 / 10 / 10.

## Known limitations

- **Deployed command limit 6.5 m/s:** at 6.5 the 100 m takes 18.86 s (35 rad/s wheel), against 18.37 s at the 7 m/s
  stress command; the stress-battery, sim-to-real and suite numbers above were measured with commands up to 7 m/s.
- **Slower than m38:** about 0.5 s more over 100 m (peak 5.98 against 6.22 m/s at W 34, 7 m/s command). The knee
  floor limits the deepest stride fold.
- **Push recovery time:** in the 76-case sweep, whose stricter rule requires the robot to return to its commanded
  speed and heading within a time limit, 65 of the 330 push runs (all at half or top speed) did not recover in time
  (m38: 33); none fell. The 250 N, 0.1 s push at top speed in the 7 m/s battery: 108 of 108 survived.
- **Two missed commands in a row** at full speed: 15 of 240 runs fail (m38 9): 5 each in the dash, the push and braking.
- **10 cm obstacles:** 10 cm blocks fail 18 of 108 runs; 8-10 cm blocks and bumps at speed remain the main failure
  class of the hard-constraint suite, with stops while carrying a payload.
- **Delay costs speed:** with 20 ms delay the held speed at the 7 m/s stress command drops from 5.98 to 5.60 m/s (W 35). Delays above
  30 ms are outside the tested envelope.
- **Under-commanded tracking at high speed:** command 5 gives ~4.8 m/s, command 6 ~5.6 m/s.
- **Chosen on the team's test suite:** the knee floor was selected on seed 0 of the 1348-case suite, so its seed-0
  score is optimistic; the other seeds and the independent sweeps above show a smaller but consistent gain.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.

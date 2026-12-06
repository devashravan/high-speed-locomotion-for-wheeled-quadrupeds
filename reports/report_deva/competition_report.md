# High-speed blind locomotion for the DHAV-Hy wheeled quadruped: the wheel feed-forward and split-head VPIES line

**Technical report, Inter IIT Tech Meet 15.0 (xTerra Robotics problem statement).** Team 4389. Draft of 30 Nov 2026.

**Scope.** This report covers one line of work in the team's repository: the branches `deva`, `deva-split-arch`, `shravan-split-arch` and `shravan-split-arch-new` (6–28 Nov 2026). The policy the team actually submitted (`submission/final.pt`) came from a different line and is not evaluated here (Section 7.3). The brief prescribes no report template, length or format ("a technical report on findings, experimentations, ablations, training setup, timeline of progress"). We therefore use Markdown and the section order the team requested. Exhaustive commit, run and command details are in the companion file `experiment_evidence.md`.

**Conventions.**
- *Reported* values come from the team's notes, configuration docstrings or `log.md`, each written under its own evaluator.
- *Recomputed* values were measured for this report under one common protocol, P-J (Section 2.3).
- Single-run results are labelled n = 1.
- Iteration counts are PPO updates.

---

## 1. Executive summary

**Objective.** The brief asks for a reinforcement-learning (RL) policy that drives the wheeled-legged quadruped DHAV-Hy as fast as possible, blind, on flat and uneven ground up to about 10 cm. It must never fall or self-collide, track low-speed lateral and yaw commands, stay controllable at speed, carry a 10 kg payload, and resist 250 N pushes. Scoring weights the real 100 m dash at 60%, a hidden simulation evaluation at 25%, the technical report at 10% and a novelty presentation at 5%.

**Approach of this line.** It builds on the Variational Privileged Information Encoder as Scaffold (VPIES) actor (Ma et al., 2026) in three steps:
1. **Wheel feed-forward (`deva`, 10–16 Nov).** A torque-compensated skid-steer feed-forward on the wheel outputs, after Yang et al. (2025).
2. **Split-head VPIES (`deva-split-arch`, 16–23 Nov).** Two VPIES paths, one for the wheels and one for the legs, with the forward command divided between them. Training runs in two stages on the same network: legs only (wheels locked), then wheels unlocked.
3. **Actuator realism and compute (`shravan-split-arch`, `shravan-split-arch-new`, 23–28 Nov).** xTerra's measured leg torque–speed curve in training and evaluation, a 20-frame history sized for the Raspberry Pi 4B, and a heading-error input to the critic.

**Strongest verified result (recomputed, protocol P-J).**
- **Checkpoint:** `model_1300` of run `phase3/2026-11-28_04-11-48` on `shravan-split-arch-new`, commit `b7efd9c`.
- **Flat 100 m dash** from standing at a 6.5 m/s command: **20.41 ± 0.13 s** (mean ± sample SD, 3 seeds; about 4.9 m/s average, peak 5.50–5.54 m/s).
- **Uneven ground:** completed the 100 m dash on 10 cm terrain in 24.4 s (n = 1).
- **Falls and contacts:** none in its 5 runs.

It is the only checkpoint we evaluated that completed every dash without a fall or contact. It is not yet acceptable for deployment:
- **Knee past its stop:** under the judges' final motor law the rear knee passes its joint stop by up to 0.12 rad.
- **Knee overspeed:** the knee reaches 1.33× its zero-torque speed (about 16 rad/s against 12.15 rad/s).
- **The speed it learned did not hold:** later checkpoints of the same run lose it (Figure 2).

**Main contributions.**
1. The split-head VPIES design: a command split between wheel and leg paths, two estimators, and lock-then-unlock training of one network with unchanged parameter shapes.
2. A torque-compensated skid-steer wheel feed-forward.
3. An evaluation toolchain that the whole team adopted as its gate: the 93-case scenario sweep (`143ee7e`) and per-joint torque–speed statistics (`edda53b`).
4. An empirical finding for this robot: above about 3 m/s the speed comes from the legs sweeping the axle backward, the knee is the binding motor, and every wheels-unlocked run in this line earned a 5.4–6.5 m/s training cap and then lost it.

---

## 2. Task and evaluation criteria

### 2.1 Robot, interface and constraints (from the brief, `xTerra Robotics.pdf`)

| Item | Requirement |
| --- | --- |
| Robot | DHAV-Hy: 12 leg joints (hip, thigh, knee per leg) position-controlled, 4 wheels velocity-controlled |
| Policy | Runs at 50 Hz and outputs 16 joint targets. Input is joint states and IMU (inertial measurement unit) data, or a history of them. A single policy is required, with no fall recovery |
| Sensing | Blind: no camera or LiDAR (light detection and ranging) |
| Compute | Raspberry Pi equivalent; the judge later stated about 20 ms per call and history lengths up to 50 frames tried |
| Robustness | Unknown friction. Payload on top with the centre of mass (COM) shifted ±7 cm in x and y and +14 cm in z (whole robot, confirmed 14 Nov). Lateral push 250 N for 0.1 s |
| Failure | Pitch or roll of 70° ends the run. A fall caused by the policy means no re-run |
| Test | 100 m dash from standing on open ground, two attempts, best counted. Cost of transport CoT = E / (m g d) = P / (m g v) |

### 2.2 Scoring and the judge's later clarifications

Score = hidden simulation evaluation (25%) + real 100 m dash (60%) + novelty presentation (5%) + technical report (10%). The judge's clarifications on the team's channel are recorded in `docs/judge_discord.md` on branch `rith-run`:
- One fall or one self-collision in any hidden-simulation case is a fail.
- On hardware, a joint that reaches its limit is derated (its stiffness kp is reduced).
- The final evaluation uses xTerra's actuator constants, not values edited in `deploy.yaml`.
- On 29 Nov the judge ruled that the evaluation uses the measured leg torque–speed curve, with braking given by the same curve flipped.

This last rule is used throughout Section 5. Hip and thigh: τ(ω) = min(38.71, 53.34 − 0.9759|ω| − 0.04997 ω²) N·m, zero at 24.3 rad/s. Knee: twice the torque at half the speed, zero at 12.15 rad/s.

### 2.3 Metrics and protocols used in this report

| Metric | Definition | Better |
| --- | --- | --- |
| 100 m time (s) | Time from the command step to crossing 100 m, from standing, flat ground | lower |
| Held speed (m/s) | Mean forward speed over the steady window of a 12 s constant command | higher |
| Fall | Base contact, roll or pitch past 70°, or bad root state | none |
| Self-collision / body contact | Any leg–trunk or leg–leg contact / any non-wheel contact with the ground | none |
| Joint margin (rad) | Minimum distance of any leg joint to its position stop over the run; negative = past the stop | ≥ 0 |
| Knee speed ratio | Peak leg joint speed ÷ its zero-torque speed (evaluator metric `leg_speed_peak_frac`) | < 1 |
| Training speed cap (m/s) | The forward-speed cap the curriculum has granted on flat terrain (`Curriculum/speed_terrain_levels/cap/flat`) | higher |

**Protocol P-J (recomputed results).**
- **Evaluator:** the team's MuJoCo evaluator `eval_scenario_dhav1w.py` (file hashes in the appendix).
- **Motor law:** measured leg curve with flipped braking (`--leg-curve measured --leg-brake mirror`).
- **Sensor noise:** observation noise ×1 and encoder bias 0.015 rad.
- **Other settings:** no heading assistance, each checkpoint's own `deploy.yaml`, seeds as stated, MuJoCo time step as in the evaluator.
- **Cases:** steady 5.0 and 6.5 m/s commands for 12 s; 100 m dash at a 6.5 m/s command over seeds 0, 1 and 2; a stop from 5.0 m/s at t = 8 s; a 100 m dash on 10 cm uneven ground at a 6.5 m/s command.
- **Comparability:** P-J is not the hidden xTerra evaluation; it is a common yardstick for comparing checkpoints of this line.

*Reported* values in Section 4 come from earlier evaluators: the team's evaluator with the older linear motor law or plateau braking, often noise-free. They cannot be compared directly with P-J numbers.

---

## 3. Background and method

### 3.1 Prior work used by this line (documented influences)

| Source | Idea taken | Where in the code |
| --- | --- | --- |
| Ma et al., "VPIES: Variational Privileged Information Encoder as Scaffold for Legged Locomotion Learning", IEEE RA-L 11(4), 2026, doi:10.1109/LRA.2026.3666686 | Dual-timescale proprioceptive history encoders (short MLP, long causal 1-D convolution) and a velocity estimator; the variational scaffold is removed | `xterra_loco/mjlab/rl/vpies.py`, added on `main` in `0fff851` (5 Nov) and inherited by all four branches |
| Zhou, Liu and Wang, "Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains", IROS 2025, doi:10.1109/IROS60139.2025.11247698 | Concurrent body-velocity estimator trained by regression alongside PPO | `rl/velocity_estimator.py`, `main` `4939e99` (5 Nov) |
| Yang et al., "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection", IROS 2025, arXiv:2601.10723 | Skid-steer wheel kinematics (Eq. 3) as a nominal wheel speed | `rl/wheel_ff_vpies.py`, `deva` `8b7da45` (10 Nov) |
| Liang et al., "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion" (AER), ICRA 2025, arXiv:2403.20001 | Bounded exponential energy bonus | `mdp/rewards.py`, `main` `5c89af2`; switched off at speed in `deva` Phase 3 ("a strong energy term collapses top speed") |
| MARG (arXiv:2509.20036), ULC (arXiv:2507.06905), CTBC (arXiv:2509.02986) | Stumble detection by force ratio; lift timing of diagonal partners | `mdp/rewards.py`, `main` `5c89af2` |
| Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347 | Training algorithm (rsl-rl 5.4.0 PPO with adaptive KL) | all runs |

`docs/wheel_legged_rl_research.md`, the reading list that shipped with xTerra's starter code (`7f3f6fb`), also cites Bjelonic et al. (IROS 2021), Chamorro et al. (ICRA 2024), arXiv:2506.05516 and arXiv:2507.22345. We found no code in these branches that implements them. Two of its citations are wrong: arXiv:2506.05516 is by Deng et al., not Wang et al., and arXiv:2507.22345 is Song et al., "A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability" (RA-L 2026), not "FLORES: Learning Reconfigurable Wheel-Legged Locomotion". Constraints-as-Terminations (Chane-Sane et al., IROS 2024, arXiv:2403.18765) is related work we identified while writing; these branches do not cite it.

### 3.2 Starting baseline

All four branches start from `main` at `21d2684` (6 Nov). That commit holds:
- xTerra's mjlab training stack and its default plain-MLP actor (multilayer perceptron, 512-256-128), 50 Hz, 6-frame observation history;
- the team's VPIES actor and velocity estimator;
- Soumil Mittal's environment changes;
- a scattered-box obstacle terrain.

The 60-value observation frame is fixed by the organizers. It holds the velocity command (3), gyro (3), projected gravity (3), 16 joint positions, 16 joint velocities, 16 last actions and a 3-value pose command.

### 3.3 Final policy of this line: split-head VPIES

```mermaid
flowchart LR
  H["60-value frames, 20-frame history (shravan-split-arch-new; 50 frames earlier)"] --> S{"command split per frame:<br/>v_wheels = sign(vx) min(abs(vx), split_cap x R)<br/>v_legs = vx - v_wheels"}
  S --> W["Wheel path (full 60-value frames, vx := v_wheels):<br/>short encoder (5 frames) + long causal-conv encoder<br/>+ body-velocity estimator"]
  S --> L["Leg path (48 leg columns only, vx := v_legs):<br/>short + long encoders<br/>+ leg-sweep estimator (vx - R x mean wheel speed)"]
  W --> WH["Wheel head MLP 256-128-64 -> 4 residuals"]
  WH --> FF["+ skid-steer feed-forward with torque compensation<br/>soft limit: knee 40 rad/s, max 45 rad/s"]
  L --> LH["Leg head MLP 512-256-128 -> 12 leg targets"]
  FF --> A["16 actions at 50 Hz (TorchScript export, unchanged deploy contract)"]
  LH --> A
```
*Figure 1. Split-head VPIES (`xterra_loco/mjlab/rl/split_vpies.py`, introduced in `4147ca7`, 16 Nov). In stage 1 a `wheels_locked` flag sets the wheel outputs to exactly zero. The flag is a non-persistent buffer, so one checkpoint warm-starts stage 2 under a strict load. Mirror symmetry averages f(s) and its left–right mirror. In `split_cap` R, R = 0.086 m is the wheel radius.*

**Training setup** (`shravan-split-arch-new`, run `2026-11-28_04-11-48`):
- **Hardware and batch:** 4096 parallel environments on one RTX A6000, 4 mini-batches.
- **Optimizer:** PPO with adaptive KL, with the velocity estimators trained by a separate supervised Adam step.
- **Actuators:** measured leg curve in training (since `290a42e`).
- **Episodes:** 8 s.
- **Terrain:** four columns (flat, uneven up to 10 cm, box blocks 5–15 cm, hurdle rings 4–12 cm).
- **Randomization:** as configured in the Phase 1–2 configs (`docs/split_vpies_architecture.md` §5–6): payload 0–15 kg with whole-robot COM shift; pushes 50–250 N; wheel friction 0.3–1.5 in stage 2; encoder bias ±0.015 rad; leg actuator delay 1–4 physics steps (5–20 ms, `dhav1w_constants.py`).
- **Curriculum:** a per-column speed cap moves ±0.1 m/s per episode on tracking error and fall rate. In stage 2 the speed judge waits 0.5 s + |step| / 1.4 m/s² (at most 3 s) after each command change. At-cap commands are held to the episode's end.
- **Warm-start chain:** Phase 1 `model_5999` (wheels locked, 6000 iterations from scratch) → Phase 2 `model_1700` (soft lock, posture and heading fixes) → Phase 3 (wheels unlocked).

---

## 4. Training evolution

### 4.1 Timeline

Dates are commit dates (IST) unless a run ID is given. Run IDs are training start times.

| Date | Branch, commit | Run / checkpoint | Change | Evaluation and outcome | Next step |
| --- | --- | --- | --- | --- | --- |
| 1–6 Nov | `main` `7f3f6fb`…`21d2684` | — | Starter code; VPIES and velocity-estimator actors; env changes; box terrain | — | Base for all four branches |
| 6–10 Nov | `deva` `7b15ec3`…`a7b3047` | not preserved | Team-4389 3-phase ladder configs; mirror symmetry in VPIES (`1af2689`); heading hold | No results recorded | Replaced by the wheel feed-forward actor |
| 10–11 Nov | `deva` `8b7da45`, `bac1e9c`, `e3793bd` | — | Wheel feed-forward VPIES: skid-steer target, command averaged over 25 frames, torque compensation | Reported: rolling tops out at 3.07 m/s over ground (MuJoCo, legs held) | Phase 1 set to a 3.3 m/s target |
| 11–12 Nov | `deva` `027c619`…`1f33c23` | runs 2026-11-11_15-24-31, 19-24-48, 22-17-06 | Phase 2: block stepping with "riser" rewards | Reported: blocks stalled at row ~7.5, then froze; the third run reached the top row but topped out at ~3.0 m/s | Obstacle heights cut to 5–15 cm |
| 13–15 Nov | `deva` `eade05b`…`98b88aa` | runs 1–7 (IDs not preserved) | Phase 3: leg-assisted stroke above 3 m/s, sprint lane | Reported: run 3 model_1600 4.58 m/s at a 4 m/s command; run 6 model_800 4.86 at 4.5, 5.03 m/s by leaning 0.14 rad nose-down; run 7 model_600 ~4.86 m/s nominal at a 5.5 command | Speed attempts above model_600 failed |
| 16 Nov | `deva` `c133779`…`904fcfa` | none recorded | Phase 4: robustness instead of speed (0–25 kg payload envelope, 150–300 N pushes) | Reported for model_600: falls (roll) with 10 kg at the corner COM, with payload + 4 pushes, and on 8 cm uneven ground with payload | **Implemented, no evaluation recorded** |
| 16–17 Nov | `deva-split-arch` `4147ca7`…`131871a` | `phase1/2026-11-17_03-52-53` | Split-head VPIES, Phase 1 legs only (wheels locked by 14 N·m friction) | Reported: model_4500 2.9–3.4 m/s on legs alone, bars 1.46, blocks 1.19 m/s | Donor for stage 2 |
| 17 Nov | `deva-split-arch` `143ee7e` | — | Scenario-sweep evaluator (`eval_scenario_dhav1w.sh/.py`, `_track_builder.py`) | Adopted by the team as its gate (93 cases) | Used for every later comparison |
| 17–18 Nov | `deva-split-arch` `a86b403`, `a8561d5` | `phase2/2026-11-17_22-12-58` → `phase2/2026-11-18_13-34-29` | Stage 2 unlock; split cap 34 → 30 rad/s; soft wheel limit 34 → 36 rad/s; friction floor 0.3 | Reported: the first run plateaued (wheels asked 40–43 rad/s, torque-saturated); the second, model_1500: 4.96 m/s at a 5 m/s command, no falls | Speed found to be gait-limited (Section 5.3) |
| 19–23 Nov | `deva-split-arch` `a78f316`…`2fddbd5` (the branch was rewritten: `914c70f` of 18 Nov is no longer on it) | run 2026-11-23_00-54-10 | "New split-arch training method": ramped wheel-slip and heading penalties | Reported: the cap slid 5.3 → 4.9 m/s by iteration 3000, relative error 0.15–0.18 | Base of `shravan-split-arch` |
| 23 Nov | `shravan-split-arch` `5fe6115`…`8ec2342` | `phase1/2026-11-23_22-34-19` (6000 it) | Phase 1 rework: mirror breakers removed, ramps after the trot forms, landing terms | Training: cap 0.5 → 3.5 m/s (peak at it 2450), 3.1 at the end | model_3000 kept as donor |
| 23 Nov | `shravan-split-arch` `290a42e` | — | Measured leg torque–speed curve in training and evaluation | Reported: old model_4700 nearly unchanged (2.31 vs 2.32 m/s at 2.5) | Used in every later run |
| 24 Nov | `shravan-split-arch` `755b058`…`8492ba2` | `phase2/2026-11-24_16-42-07` | Soft-lock Phase 2: hip-splay −10, heading hold −4, landing impulse −0.1 (braking only) | Reported: lost top speed (3 m/s command: 2.14–2.81 vs 2.94) with short quick steps | Landing weight back to −0.02 |
| 24–25 Nov | `shravan-split-arch` `3947710`, `8190318` | `phase2/2026-11-24_23-40-10`, `phase2b/2026-11-25_14-37-27` | Landing −0.02, heading clip 1 rad; Phase 2b leaky heading reference | Reported: model_1600 matches model_3000 except lateral drift +21/−16° per 10 s | Phase 3 legs-only top speed |
| 25–26 Nov | `shravan-split-arch` `23809b3`, `edda53b` | `phase3/2026-11-25_21-56-54` | Sharper tracking kernel, ceiling 3.5 → 4.0 m/s; per-joint statistics | Training: cap 3.3 → 3.1 m/s, no gain. Reported: rear knees at 92–96% of their zero-torque speed at 3–3.5 m/s | Moved to a Pi-sized network |
| 26 Nov | `shravan-split-arch-new` `62d29fe`, `d9a32a1`, `20b4fdc`, `e49af29` | `phase1/2026-11-26_04-59-15`, `phase2/2026-11-26_16-45-42` | 20-frame history, feed-forward window 20; heading error in the critic; Phase 2b merged | Reported: lateral drift +2.9/−2.6° vs +4.5/−6.5° (20 vs 50 frames). Training Phase 1: cap peak 3.4 m/s | Phase 2 model_1700 = stage-2 donor |
| 27 Nov | `shravan-split-arch-new` `1229b5c`…`8e0bf28` (removed 28 Nov) | `phase3/2026-11-27_03-10-04` (deleted), `phase3a/2026-11-27_17-01-35` (deleted), `phase3/2026-11-27_17-52-23` + resume `20-02-51`, `22-01-34`, `23-01-57` | Stage 2 attempts: wheel limit 40/45 + saturation penalty; raw vx in wheel path; revert to v_wheels; 2.5 s settle; wheel std 0.25 | Training caps: 5.4 m/s (it 1245); 6.1 m/s (it 131, settle 2.5 s); every run slid afterwards (Figure 2). Reported: raw-vx run slid to 2.9 m/s by it 6000 | Branch hard-reset to `e49af29` |
| 28 Nov | `shravan-split-arch-new` `c06415c`, `b7efd9c` | `phase3/2026-11-28_04-11-48` | Stage 2 restart: wheel limit 40/45, no saturation penalty, settle 0.5 s + step / 1.4 m/s², at-cap hold | Training: cap 0.5 → 6.5 m/s (it 1253), then 3.2 by it 3999. **Recomputed: model_1300 best (Section 5)** | Branch tip; no further training recorded |
| 28 Nov | `shravan-split-arch-new` `4e037a4` | — | Rolling heightfield uneven terrain in the evaluator | Evaluator change only | — |

![Figure 2](figures/fig2_stage2_speed_cap.png)

*Figure 2. Flat-terrain speed cap earned during training in each wheels-unlocked run that is still on disk. One panel per run, so lines are never joined across runs. This is a training-curriculum metric (higher is better), not an evaluation score. Source: TensorBoard logs of the runs listed in the panel titles, extracted to `analysis/report_eval/caps.json`.*

### 4.2 Narrative of the decisions

1. **Wheels alone cap the speed near 3 m/s.** The wheel motor's line, 14 (1 − ω/45) N·m, meets the joint's damping, friction and rolling losses near 38.4 rad/s, about 3.3 m/s at a 0.086 m radius. Measured over ground it was 3.07 m/s (`deva` Phase 1 docstring). Faster running therefore needs the stance legs to sweep the axles backward relative to the body. Every branch after `deva` was organized around this fact.
2. **A wheel feed-forward makes rolling easy, but not the stroke.** The feed-forward let the policy roll from the first update. Above 3 m/s the single VPIES head had to learn a sweeping stroke on top of it. Seven Phase 3 runs reached at most about 4.9–5.0 m/s, and the faster checkpoints leaned nose-down or overshot the command (reported).
3. **Splitting the command gave each motor group its own job.** The leg path never sees the wheel columns, so its inputs do not jump when the wheels unlock, and a stage-1 legs-only gait carries into stage 2. Stage 2 reached 4.96 m/s at a 5 m/s command with no falls (reported, model_1500).
4. **Speed became gait-limited, not wheel-limited.** `deva-split-arch`'s wheel-kinematics analysis of model_1500 at 5 m/s:
   - body speed = rim 2.57 + sweep 2.09 + slip 0.29 m/s;
   - duty factor (share of time a wheel is on the ground) 0.19–0.23;
   - no wheel on the ground 42% of the time;
   - rear calves at 9.1–9.9 rad/s against the old 9.52 rad/s no-load speed.
   
   The `shravan-split-arch` work therefore went back to stage 1 to fix the gait itself (posture, landing, heading). Under the newly measured leg curve, the legs-only gait still stopped at about 3.3 m/s, with the rear knees at 92–96% of their zero-torque speed (reported).
5. **Stage 2 kept climbing and sliding.** Each wheels-unlocked attempt earned a 5.4–6.5 m/s training cap and then lost speed (Figure 2). `log.md` tests several explanations, each only partly:
   - The saturation penalty was ruled out by a one-change run.
   - The raw-vx wheel input was reverted after its run drove the wheels backwards at iteration 6000.
   - The wheel action noise reaching its 0.5 cap coincides with the slide, but is "not proven".
   - The 1 s speed-judge settle scored the launch rather than steady running.
   
   The restart on 28 Nov combined the settle fix, the 40/45 rad/s wheel limit and an at-cap hold. It reached the full 6.5 m/s cap at iteration 1253, then slid like the others.

---

## 5. Results and ablations

### 5.1 Recomputed comparison under protocol P-J

Ten checkpoints across both `shravan-*` branches, plus five more from the restart run: 95 rollouts in total, on the cluster's CPU, on 29–30 Nov. Stage-1 checkpoints (wheels locked) are intermediates trained only up to about 3.5 m/s. They appear in the appendix but are not candidates.

| Checkpoint (run, iteration) | Branch, commit | 100 m dash at 6.5 m/s cmd, 3 seeds (s) | Uneven 10 cm dash (s), n = 1 | Falls / contacts (runs) | Min joint margin (rad) | Knee speed ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Restart `2026-11-28_04-11-48`, it 1000 | `shravan-split-arch-new`, `b7efd9c` | 22.29 ± 0.44 | 23.6, with contact | 1 of 5 (uneven) | −0.119 | 1.31 |
| same, it 1100 | same | 21.38 ± 0.13 | 22.7, with contact | 1 of 5 | −0.134 | 1.52 |
| same, it 1200 | same | 20.79 ± 0.18 | 25.2 | 0 of 7 | −0.115 | 1.27 |
| **same, it 1300** | same | **20.41 ± 0.13** | **24.4** | **0 of 5** | −0.121 | 1.33 |
| same, it 1400 | same | 20.50 ± 0.17 | 23.1, with contact | 1 of 5 | −0.119 | 1.73 |
| same, it 1500 | same | 20.69 ± 0.21 | 23.2, with contact | 1 of 5 | −0.101 | 1.67 |
| same, it 3999 (last) | same | did not finish (peak 1.5–2.1 m/s) | did not finish | 1 of 7 | −0.094 | 1.03 |
| v_wheels run `2026-11-27_17-52-23`, it 1800 | `shravan-split-arch-new`, `d758526` (removed; inferred) | fell at 12.5–12.9 m, all 3 seeds | fell at 10.6 m | 5 of 7 | −0.158 | 1.87 |
| Settle-2.5 s run `2026-11-27_22-01-34`, it 200 | `d8e6fa9` (removed; inferred) | fell at 12.4–14.4 m, all 3 seeds | fell at 7.6 m | 7 of 7 | −0.145 | 1.64 |

Values are mean ± sample SD over seeds 0–2. "With contact" means the run finished but recorded a body or self-contact. Steady 6.5 m/s command, held speed (n = 1): it 1200 → 5.20 m/s with steady CoT 0.61; the v_wheels run it 1800 → 4.86 m/s, then fell. Raw records: `analysis/report_eval/summary.json` and `n3r.json`.

**What the table supports.**
- **Within the restart run,** 100 m time improves from iteration 1000 to 1300: 22.29 → 20.41 s, a change of −1.88 s or −8.5% relative to 22.29 s. The peak speed rises from 4.94 to 5.54 m/s. Contacts on uneven ground disappear only at 1200–1300 and return at 1400.
- **The model_1300 time of 20.41 ± 0.13 s comes from 3 seeds.** It is not a confidence interval for the hidden evaluation.
- **The restart run beat both removed attempts under P-J.** Their checkpoints hold more speed at a 5 m/s command (5.34 m/s held for the v_wheels run's it 1800, against 5.09 for restart it 1200, both n = 1). They fall within 15 m of every 6.5 m/s dash.

**What it does not support.**
- **No single change gets the credit.** The restart changed the wheel limit, the settle rule, the at-cap hold and the warm start together, so its result is a combined result.
- **No ranking against reported results.** The reported 4.96 m/s for `deva-split-arch` model_1500 (17–18 Nov) used an earlier motor law and evaluator. Its checkpoint is not available to re-run.

### 5.2 Best observed configuration

| Field | Value |
| --- | --- |
| Branch, commit | `shravan-split-arch-new`, `b7efd9c4…` (run started 28 Nov 04:11; the worktree had no tracked changes) |
| Run, checkpoint | `logs/…/split_vpies/phase3/2026-11-28_04-11-48/model_1300.pt` (md5 `5819f9ea…`), export `model_1300_jit.pt` (md5 `c16fe39d…`) |
| Score under P-J | 100 m 20.41 ± 0.13 s (3 seeds); uneven 10 cm dash 24.4 s (n = 1); no falls or contacts in 5 runs |
| Against the competition objective | Highest speed with no fall or contact in this line. It **violates the judges' motor-law limits**: knee past its stop by 0.12 rad, knee at 1.33× zero-torque speed. On hardware this triggers joint derating |
| Leader on other metrics | Restart it 1400 has the highest single-seed peak (5.57 m/s) but contacts on uneven ground. The v_wheels run it 1800 holds the most speed at 5 m/s but falls at 6.5 m/s |

**Peak and plateau.** Training speed peaked at iteration 1253 (cap 6.5 m/s), and evaluated speed peaked at 1300–1400. From iteration ~1750 the cap slid to 3.2 m/s, and model_3999 can no longer finish a dash. So the best checkpoint has to be selected by evaluation, not taken from the last iteration.

### 5.3 Why speed is limited: evidence

- **Wheels:** at 40 rad/s the wheel motor's torque equals its own losses (above). The soft target limit (knee 40, max 45 rad/s) exists so the head never loses gradient at the clip (`split_vpies.py`).
- **Legs:** the knee is the binding joint in every analysis:
  - 9.1–9.9 rad/s on rear calves at 5 m/s (`deva-split-arch`, reported);
  - 92–96% of its zero-torque speed at 3–3.5 m/s legs-only (`shravan-split-arch`, reported);
  - 1.27–1.87× its zero-torque speed in every stage-2 checkpoint under P-J (recomputed).
- **Training stability:** see Section 6, item 4.

---

## 6. Failed and inconclusive experiments

1. **Block stepping with riser rewards (`deva` Phase 2, three runs).** Blocks stalled at row ~7.5, then froze for 500 iterations, then reached the top row without climbing blocks above 10 cm in evaluation (reported). Decision: heights cut to the brief's ~10 cm and rows re-balanced. The stepping objective was dropped from later branches in favour of terrain columns with fixed caps.
2. **Speed above model_600 with a single head (`deva` Phase 3 → 4).** A 6 m/s ceiling and a front-thigh power reward did not beat ~4.86 m/s (reported). Faster checkpoints leaned 0.14 rad nose-down. Decision: Phase 4 for payload robustness, implemented but with **no recorded evaluation**.
3. **Landing-impulse penalty −0.1 (`8492ba2`).** It lost top speed at a 3 m/s command (2.14–2.81 vs 2.94 m/s) through short, quick steps (260–300 vs ~165 touchdowns per 10 s; reported). The landing term was the largest new cost. Decision: −0.02, braking only.
4. **Stage-2 speed slide (five attempts on 27–28 Nov).** Every wheels-unlocked run lost its earned cap (Figure 2). One-change tests excluded the torque-saturation penalty. Reverting the raw-vx wheel input stopped the collapse to 2.9 m/s but not the slow drift. The wheel action noise at its 0.5 cap coincides with the slide, but `log.md` itself calls this unproven. Suspected cause, untested: noise near the wheel-target limit can only remove speed, and the 1 s judge settle penalized launches. Decision: hard reset and restart. The restart slid too, so **this remains unresolved**.
5. **Raw vx in the wheel path (`c360ef7`).** Removed. By iteration 6000 it drove the wheels backwards at 3 m/s and above, with the legs stepping in place (reported).
6. **Legs-only top-speed phase (`shravan-split-arch` Phase 3).** The cap fell 3.3 → 3.1 m/s over 1500 iterations (training log). No speed gain; the rear knee was already at 92–96% of its zero-torque speed.
7. **Implemented without observed evaluation:**
   - `deva` Phase 4 (payload envelope 0–25 kg);
   - the proposed duty-factor floor (`docs/split_vpies_architecture.md` §8, not coded);
   - the `deva-split-arch` 21–23 Nov "new training method" beyond its training curve.

---

## 7. Contributions and limitations

### 7.1 Contributions, against the closest prior art

| Contribution | Closest verifiable prior art | What this line adds | Where to inspect | Evidence of value |
| --- | --- | --- | --- | --- |
| Split-head VPIES with a forward-command split and staged lock/unlock on one network | VPIES (Ma et al., 2026): one actor with dual-timescale encoders, a scaffold, no wheels | Two VPIES paths with separate estimators (body velocity; leg sweep relative to rolling); per-frame command split; wheel outputs zeroed by a non-persistent flag so stage 1 warm-starts stage 2 strictly; standard-deviation projection so clamped exploration noise keeps its gradient | `rl/split_vpies.py`, `rl/split_vpies_ppo.py` (`4147ca7` onward) | Legs-only gait transferred to wheels-unlocked running (4.96 m/s at 5 m/s, reported). Best P-J checkpoint 20.41 s / 100 m. There is no ablation against a single-head VPIES under P-J |
| Torque-compensated skid-steer wheel feed-forward | Yang et al. (IROS 2025): skid-steer kinematics, Eq. 3 | Rolling-loss and saturating turn-torque terms divided by the wheel loop gain; 25-frame (later 20-frame) command averaging; mirror-equivariant | `rl/wheel_ff_vpies.py` (`8b7da45`, `e3793bd`) | Reported: without compensation the wheel sat 1.5–1.7 rad/s short and the speed curriculum stalled at 0.5 m/s; with it, rolling from the first update |
| Evaluation toolchain adopted team-wide | — (systems contribution) | 93-case scenario sweep (payload, friction, pushes, latency, gain errors, terrain); per-joint torque–speed statistics; rolling heightfield terrain | `scripts/eval_scenario_dhav1w.sh/.py` (`143ee7e`), `edda53b`, `4e037a4` | The team made this sweep its pre-submission check (`docs/doc.md` §53, `rith-run`) and used it in later comparisons (§54–57) |
| Speed decomposition for wheeled-legged running | — (empirical) | Body speed = rim + leg sweep + slip, measured per wheel; identifies the knee as the binding motor | `docs/split_vpies_architecture.md` §7 | Reported for one checkpoint (model_1500); it directed the later work |

Novelty is claimed only as narrowly as above. We know of no cited work that splits the forward command between wheel and leg VPIES paths trained in two stages on one network. We have not surveyed the literature beyond the sources cited here.

### 7.2 Limitations and unresolved conditions

- **No hardware result** exists for any checkpoint of these branches.
- **Pi timing:** a 20-frame split-VPIES export took 13.2 ms mean and 14.3 ms max per call on a Raspberry Pi 4B, paced at 50 Hz (`docs/doc.md` §69 on `rith-run`, file `logs/teammates/deva3/model_1700_jit.pt`). That fits the 20 ms budget but is twice the 5–7 ms that `log.md` estimated from a laptop core.
- **Motor-law compliance:** every stage-2 checkpoint evaluated passes its knee stop and overspeeds its knee under the judges' final law. Nothing in these branches trains against flipped braking.
- **Training stability:** the earned speed is not kept (Figure 2), so checkpoint choice depends on evaluation.
- **Evidence gaps:**
  - The `deva` and `deva-split-arch` runs were trained on a contributor's machine; their checkpoints and logs are not available.
  - Two branches were rewritten (`deva-split-arch`, `shravan-split-arch-new`), and the removed commits survive only as `log.md` notes.
  - Most results are single-seed.
- **Not evaluated here:** payload, pushes, turning, low-speed tracking and CoT across speeds for the best checkpoint.

### 7.3 Relation to the team's submission

None of the four branches changes `submission/final.pt`; it is still xTerra's example policy from `7f3f6fb`. The team's submitted policy, Robust3 `model_1000` (committed on `rith-run` in `412d884`, 20 Nov), was trained in a different line and is outside this report's scope. On the public leaderboard of 21 Nov, measured with xTerra's own evaluator, that policy recorded 7.66 m/s at a 7.5 m/s deploy limit. That evaluator and the protocol differ from P-J, so the number cannot be compared with Section 5.

---

## 8. Conclusion

Against the brief's main criterion, forward speed without a fall or self-collision, the best configuration of this line runs a 100 m dash from standing in 20.41 ± 0.13 s (about 4.9 m/s average, peak 5.5 m/s) in simulation, with no falls or contacts, and completes 10 cm uneven ground. That is `shravan-split-arch-new` @ `b7efd9c`, run `2026-11-28_04-11-48`, `model_1300`, under protocol P-J.

The line's lasting results are:
- the split-head architecture that carries a legs-only gait into wheeled running;
- the measurement that, above about 3.3 m/s, speed comes from leg sweep and the knee binds;
- the evaluation sweep the team adopted.

Two problems block deployment of this line: knee over-travel under the judges' motor law, and training runs that lose their earned speed. Neither has a demonstrated fix in these branches.

---

## 9. References and reproducibility

**Papers** (verified against arXiv, DOI or proceedings records):
1. Y. Ma, H. Yu, K. Guo, B. Xing, X. Ren, D. Zheng. "VPIES: Variational Privileged Information Encoder as Scaffold for Legged Locomotion Learning." IEEE RA-L 11(4):5119–5126, 2026. doi:10.1109/LRA.2026.3666686
2. S. Zhou, S. Liu, R. Wang. "Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains." IROS 2025, pp. 2376–2383. doi:10.1109/IROS60139.2025.11247698
3. X. Yang, W. Yang, K. He, B. Yang, Y. Sui, Y. Mo. "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection." IROS 2025, pp. 18919–18925. arXiv:2601.10723, doi:10.1109/IROS60139.2025.11246912
4. B. Liang et al. "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion." ICRA 2025. arXiv:2403.20001, doi:10.1109/ICRA55743.2025.11128812
5. Y. Dong et al. "MARG: MAstering Risky Gap Terrains for Legged Robots with Elevation Mapping." arXiv:2509.20036, 2025.
6. W. Sun et al. "ULC: A Unified and Fine-Grained Controller for Humanoid Loco-Manipulation." arXiv:2507.06905, 2025.
7. R. Li et al. "CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning." arXiv:2509.02986, 2025.
8. J. Schulman et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
9. Related work identified while writing (not a documented influence): E. Chane-Sane et al. "CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning." IROS 2024. arXiv:2403.18765. N. Rudin et al. "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning." CoRL 2021, PMLR 164.

**Reproduction.** The experiment ledger, Git refs and SHAs, run-to-checkpoint mapping, metric sources, and training and evaluation commands, each marked verified or recorded-but-untested, are in `experiment_evidence.md`.

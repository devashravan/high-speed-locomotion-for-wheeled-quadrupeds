# Leg-Propelled Sprinting on a Wheeled Quadruped: From a Stair Climber to a 6.2 m/s Blind Policy

**Inter IIT Tech Meet: xTerra Robotics high-speed wheeled-quadruped challenge. Technical report for the `own-fast` training line.**
Reviewed revision: `own-fast` at commit `3511f68` (29 Nov 2026). The companion file `own_fast_experiment_appendix.md` holds the full run ledger, pinned commits, checksums and reproduction commands.

---

## Abstract

**Task.** The challenge asks for one blind control policy for DHAV-Hy, a 16-joint wheeled quadruped, that runs a 100 m dash as fast as possible. The same policy must stay controllable, carry a 10 kg payload and recover from 250 N pushes.

**Approach.** Each wheel can roll the robot at most 3.44 m/s (its 40 rad/s speed limit times its 0.086 m radius). Beyond that, this line trains the policy to use its legs for propulsion. The path had four steps:

1. A PPO (proximal policy optimisation) policy with a concurrent velocity estimator and a mirror-equivariant actor.
2. Training on the evaluator's wheel-contact model.
3. A long run of fine-tunes that hold the policy to its parent while fixing one behaviour at a time.
4. The final step: hand-written corrections are first proven as output wrappers around the trained network, then distilled back into the same single network.

**Strongest verified outcome.** The submitted policy is `s3d @2270`, evaluated under the judges' final motor law (the measured leg torque–speed curve, with braking equal to the motoring curve flipped). On a flat 100 m dash from standing at the 7 m/s command, with sensor noise on, it reaches:

| Metric | Model card (36 noise seeds) | Our re-run (6 noise seeds) |
|---|---|---|
| Peak speed | 6.19 m/s | 6.187 m/s |
| Held speed (kept for ≥ 0.5 s) | 6.09 m/s | 6.094 m/s |
| 100 m time | 17.67 s | 17.66 s |
| Falls / self-contacts | 0 / 0 | 0 / 0 |

The held speed is 77 % above the wheels' rolling limit.

**Under the same law, s3d is not fully qualified:**

- With 30 ms of actuator delay, 11 of 36 dashes have a wheel-to-wheel contact.
- It passes only 22 of 54 top-speed runs over 10 cm obstacles, against 52 of 54 under the braking law it was trained with.
- Its knees run past their zero-torque speed. Under a strict knee-speed envelope, the highest speed held with every motor inside its curve is about 5.2 m/s.

**Main contribution.** An engineering method: hand-written corrections are validated as output wrappers in the evaluator, then distilled into one network with a joint PPO + behaviour-cloning loss. The loss holds every untouched command regime to the parent. The method fixed speed tracking, launch posture, turning and sprint posture one at a time without breaking the single 360 → 16 deployment interface.

**Organiser scores.**
- An early stair-climbing policy placed 2nd at 3.7 m/s on the practice leaderboard.
- A 10 Nov weight-averaged "soup" was marked "Not ranked" after a fall and a self-collision.
- No organiser score exists for any policy from 23 Nov onward, including the submitted one. Nothing has been run on hardware.

---

## 1. Task and evaluation

### 1.1 Robot and interface

DHAV-Hy has four legs, each with hip, thigh and knee ("calf") joints driven by position targets, and a driven wheel driven by a velocity target. That makes 16 actions at 50 Hz:

- **Leg actuation.** Leg motors give 38.71 N·m peak; knees are geared ×2 in torque and ×½ in speed.
- **Wheels.** 14 N·m, with a hardware speed limit of 40 rad/s.
- **Rolling limit.** At radius 0.086 m the wheels alone can move the trunk at most 40 × 0.086 = **3.44 m/s**. The 45 rad/s velocity clip would give 3.87 m/s. Anything faster must come from the legs.

**Observation.** The policy is blind: it sees only proprioception. Each 60-value frame holds:
- the velocity command (3);
- base angular velocity (3);
- projected gravity (3);
- joint positions (16) and velocities (16);
- the previous action (16);
- a base-pose command pinned to nominal (3).

Six frames are stacked term by term into a 360-value input.

**Deployment.** The model is a TorchScript file (`final.pt`) plus a `deploy.yaml` that fixes gains, action scales and the command range. The remote control sends only a velocity command (forward vx, lateral vy, yaw rate ωz). The organisers fixed these interfaces. All work here keeps them unchanged.

### 1.2 Competition criteria

The problem statement scores four parts:

| Part | Weight |
|---|---|
| Hidden simulation evaluation | 25 % |
| Real-robot 100 m dash | 60 % |
| Novelty talk | 5 % |
| Report | 10 % |

It also requires:
- staying below 70° of roll or pitch;
- no self-collision;
- recovery from a 250 N, 0.1 s push;
- a ≥ 10 kg payload with its centre of mass shifted up to ±7 cm horizontally and +14 cm up;
- obstacles of about 10 cm;
- low cost of transport (CoT = P/(m g v));
- low-speed lateral and yaw control.

**Organiser clarifications that shaped this work:**
- *4 Nov.* TorchScript is accepted. The `deploy.yaml` speed limit must match training. "The real event is a sprint."
- *10 Nov.* One fall or self-collision fails a hidden scenario.
- *14–16 Nov.* The hidden simulation has no heading controller.
- *29 Nov.* The evaluation uses the measured leg torque–speed curve, and "for the braking you can just flip the motoring curve."

### 1.3 Evaluation protocols used in this report

The line was evaluated under three motor laws. Numbers from different laws are **not comparable**, and every table below names its law.

| Label | Leg motor law | Where it applies |
|---|---|---|
| **L0** | Legacy linear droop law from the starter code | All Phase 2–3 numbers (2–14 Nov) |
| **L1** | Measured dyno curve: motoring torque min(38.71, 53.34 − 0.9759 ω − 0.04997 ω²) N·m, zero at 24.33 rad/s (knee ≈ 12.17 rad/s). Braking held at the 38.71 N·m plateau. | Training and evaluation from 23 Nov; every 26–29 Nov selection |
| **L2** | Same motoring curve; braking is the same curve flipped, so a joint spinning past its no-load speed gets **no** torque at all | The judges' final law (29 Nov); the submitted model card |

**Two team evaluators:**
- **Command sweep.** The xTerra `eval_policy_dhav1w.py`, flat ground, 8 s per command. It reports the mean speed over seconds 2.5–8, which still includes part of the acceleration.
- **Scenario evaluator.** A teammate's `eval_scenario_dhav1w.py`. Its 100 m dash case starts from standing at the deploy maximum command and records:
  - **peak**: the largest single trunk-speed sample;
  - **held**: the highest speed kept for 0.5 s;
  - **100 m time**: the interpolated time at which the trunk passes 100 m;
  - the closest same-side wheel distance (wheels touch at 172 mm);
  - falls and self-contacts.

  Dashes here have sensor noise on and heading assistance "line hold" on. The hidden evaluation has no heading controller.

**Test batteries:**
- **Scenario battery.** 93 cases at the `deploy.yaml` limits: dash, control, 10 kg payload × COM shift, pushes, terrain, friction, sim-to-real perturbations and stacked worst cases. Each is run with three noise seeds. A case passes if there is no fall, no self-collision, the robot finishes, a push is recovered within 4 s, and the robot stays within 2 m of the line.
- **Obstacle group.** 18 cases × 3 seeds = 54 runs over 10 cm bars, 10 cm blocks, a 10 cm step, 8 cm uneven ground and a mixed course, all at the top command.

These are team-built tests, not organiser scores.

**Duty metric.** "Time at ≥ 95 % of the limit" is the team's motor-duty diagnostic. It is the share of physics substeps in which the requested (pre-clip) torque reaches 95 % of the speed-dependent limit. A non-zero request against a zero limit counts as saturated. The team set itself a rule of ≤ 35 % per motor. **This is a team rule; the organisers have published no duty limit.**

---

## 2. Related work and method

### 2.1 Baseline

The xTerra starter supplies the MJCF/URDF robot model, an mjlab/MuJoCo-Warp training task with a plain multilayer perceptron (MLP) actor (360 → 512 → 256 → 128 → 16, ELU), PPO from rsl_rl, and the evaluator driver. Its example policy tracks one axis up to 0.5 m/s. The organisers' own practice-leaderboard baseline ran at 5.54 m/s.

### 2.2 Policy architecture (2 Nov onward)

**Concurrent velocity estimator** (after Zhou, Liu & Wang, IROS 2025, and Ji et al., RA-L 2022). An MLP (324 → 256 → 128 → 3) regresses body velocity from the observation history with the command columns removed, trained by mean-squared error against true velocity alongside PPO. The actor (363 → 512 → 256 → 128 → 16) receives the observation plus the detached estimate. The estimator is exported inside the TorchScript file, so the deployment interface does not change.

**Mirror-equivariant actor** (5 Nov). The mean action is computed as μ(s) = ½[f(s) + M_a f(M_s s)], where M_s and M_a swap left and right legs and flip lateral signs. The policy is therefore exactly symmetric for any weights.
- On the 4 Nov stair climber, wrapping the unchanged weights cut straight-line drift at 3 m/s over 12 s from 14.6 m to 0.4 m (L0, noise-free, single policy).
- Prior art: NET (Abdolhosseini et al. 2019) and Su et al. 2024. The specific parity split was adapted from an external summer-project code base.
- This symmetry wrapper started on this line and was later reused by two sibling team lines.

**Critic.** A 414-value privileged input (true velocity, contacts, terrain scan, payload) is used in training only.

### 2.3 Training objectives over time

**Phases 2–3 (2–14 Nov): reward design and curricula.**
- Speed curriculum: the command cap is raised only when the at-cap tracking error is small, after Margolis et al. RSS 2022.
- Terrain promotion by the fraction of commanded displacement achieved, after Rudin et al. CoRL 2021.
- A bounded energy reward of the form exp(−CoT/0.4) gated by tracking, adapted from AER (Liang et al., ICRA 2025). The energy term is switched off above 3.2 m/s.
- Contact-triggered stair-stepping rewards, after CTBC.
- A wheel feed-forward from Yang et al. (IROS 2025).
- A "sprint lane" that commands 3.5–6 m/s on part of the flat terrain and pays speed directly.

**Phase 4 (22–29 Nov): fine-tuning by distillation.**

PPO fine-tunes of the sprinting policy kept drifting slower even with nothing changed. In a control run, 150 PPO updates at learning rate 10⁻⁵ moved the 100 m time from 17.82 s to 18.50 s (L1). From then on, most changes were made by distillation in one of two forms:

- **Approach A: behaviour cloning with DAgger, no PPO.** A frozen teacher labels the states the student visits (Ross et al., AISTATS 2011). A per-episode coin with probability β decides who drives. β steps 1 → 0.5 → 0.25 → 0. Each update trains on the current rollout only, without an aggregated dataset.
- **Approach B: `TrackBCPPO`, PPO plus behaviour cloning in one loss.** L = L_PPO + λ·L_BC with λ = 100 (1000 for the last stages). Rows are classified from the newest command:
  - stand, straight sprint and "rest" rows are held to the frozen parent's own action means;
  - a chosen command band takes the labels of a teacher;
  - some rows are left to PPO alone.

  Before the actor is released, the critic is warmed up for 10 updates. The estimator is frozen, the learning rate is fixed at 2 × 10⁻⁵, and the action noise is frozen. In spirit this follows Kickstarting (Schmitt et al. 2018): RL plus a distillation pull toward a teacher.

### 2.4 Teachers: output wrappers around the policy itself

The teachers in Phase 4 are mostly **not separately trained policies**. Each is the student's own parent network with a small, stateless, observation-only transform on its output, packaged as a TorchScript wrapper and tested in the evaluator before any training. Examples:

- **W2A.** The forward command in every history frame is replaced by the inverse of the policy's measured command → speed curve.
- **W3A.** Hip-adduction and launch pitch-feedback layers.
- **p1 and p2.** Front-knee, thigh and hip offsets faded in by command band.
- **s3a–s3d.** A rear-knee fold applied only while the rear thigh swings forward faster than 2 rad/s ("phase-dependent"), plus constant knee and thigh trims, active between the 5 and 6 m/s commands.
- **m1.** A command-gated blend: out = p2 + g(cmd)·(donor − p2), where g rises from 0 at 5 m/s to 1 at 6 m/s.

A wrapper can only see what the policy sees. A wrapper that would need terrain knowledge (the s3 knee fold loses obstacle runs on rough tiles) was therefore given labels only on flat, unloaded, straight rows. All other rows of the same command band were held to the parent.

```
            ┌──────────────── frozen parent policy π_parent (360→16) ────────────────┐
obs (360) ──┤                                                                        ├──► a_parent
            └──► wrapper W(obs, a_parent): command/phase-gated offsets, blends  ─────────► a_teacher
                                                                                    │
student π_θ (same weights at update 0) ──► a_θ                                      │
                                                                                    ▼
L(θ) = L_PPO(θ) + λ Σ_rowsets w_j · ‖a_θ − target_j‖²,  target_j = a_teacher on the band rows,
                                                         a_parent on hold rows (stand, sprint, rest)
```
*Figure A. The wrapper-teacher distillation used from W2A to s3d. The student starts at the parent's weights, so at update 0 it already matches the teacher everywhere outside the corrected band.*

**Diagnostic.** The team measured a "copy fraction": the projection of (student − parent) onto (teacher − parent), per joint group. It shows how much of a correction the network absorbed, and how much leaked onto rows meant to keep the parent.

---

## 3. Training evolution

Iteration numbers below (e.g. "@2160") are cumulative PPO update counters along the lineage. They are **not** speeds or command caps. "cmd" is the commanded speed and "cap" the deploy or curriculum maximum command.

### 3.1 Timeline

| Date | Revision | Run → checkpoint (parent) | Hypothesis | Intervention | Evaluation | Outcome | Decision |
|---|---|---|---|---|---|---|---|
| 2–3 Nov | `9e8d313`, `acb50e1`, `a2559bc` | p2_run5 → **model_3500** (p2_run4) | The starter's speed cap never rises; the actor lacks a velocity estimate | Estimator, tracking-gated curricula, 70° fall rule, pushes, 30 s episodes | Sim2sim, L0, single run | 3.55 m/s mean at cmd 4.0 (cap 4.0 reached at iteration 2232, at-cap error 0.56 m/s); overshoots at 2 m/s (2.32); fails 8–10 cm stairs | Base of all later work |
| 3–4 Nov | `74b304e`, `9e5ce5d` | Stages 1–2 → **model_4299**, model_5800 | Overshoot and energy; PS envelope not covered | Progress cap 1.05·cmd, energy term, lateral wheel slip, PS payload/COM/push ranges, stairs column, self-collision in training | Same | 4299: cmd 3 → 2.95 m/s, no overshoot, stalls on stairs; 5800 hops up stairs | 4299 submitted (first TorchScript) |
| 4 Nov | `9e5ce5d`, `4f67679` | Stage 3 → **model_7299** (5800) | The hop is what the stage 2 rewards favour | Training-only riser flag (CTBC-style), lift/push/pair rewards | 20-step stairs, obstacle course | Climbs all four 20-step stairs (0 and 10 kg); drifts +0.09 rad/s; leaves the course after the 60 cm drop | **Submitted**; leaderboard 2nd at 3.7 m/s (team transcription) |
| 4–5 Nov | `2918df8`, `8de7874` | Stage 4 → model_7800 (7299) | Drift comes from the policy, not the motors | Yaw-moment randomisation (discarded); **mirror-equivariant actor** | 3 m/s straight, 12 s | Drift 14.6 → 0.4 m (post-hoc, same weights); 7800 drift ≤ 0.4 m | 7800 = Stage 5 parent; 7299 kept submitted (faster) |
| 5–6 Nov | `410a0d1`, `a282371`, `88d2367` | Stage 5 → Stage 5b → **model_9799** (7800) | Past 3.44–3.87 m/s the legs must propel | Cap 6 m/s, speed-gated stride penalties, clock-free bound reward; then a sprint lane (70 % of eligible flat/rough envs at 3.5–6 m/s) with direct speed pay | 100 m dash at cmd 5, sim2sim, L0, single run | Stage 5 never saw commands above 4.2 (rolled at 3.59 m/s); 9799 runs 100 m in 22.44 s at 4.55–4.65 m/s with wheel rims at ≈ 3.3 m/s: **first leg propulsion beyond the rolling limit** | Base for Stage 5c and later |
| 6 Nov | `3efa830` … `128cd85`, revert `922874e` | Stage 5c clock teacher, 3 runs (widened 9799) | A gait clock tells the policy when to lift; distil a clocked teacher into the stateless student | Trot/bound/gallop clock command, clock rewards, privileged teacher, mixed distillation runner | Phase lock (contact matches plan), speed probe | Phase lock 0.49–0.51 for all 3500 iterations of run 1 (random is 0.5); run 2 identical at 546; no student ever trained | **Reverted** the same evening |
| 7 Nov | (another working branch) | Stage 5d trajectory-generator teacher (9799) | Follow the gait-selection paper faithfully | Gait library → trajectory generator → inverse kinematics → residual RL | Probe at iteration 3250 | Locked to its clock (0.73–0.85) but slower: 4.16–4.36 m/s on the evaluator's contact vs 9799's 4.65 | Abandoned |
| 7 Nov | (in `733c293`) | EvalContact finding | The sim-to-sim gap is the wheel contact | Train on the evaluator's condim-6 rolling-friction wheel contact | Evaluator dash | 9799: 4.65 m/s as scored vs 5.79 m/s with training contact | Contact model kept for training |
| 7–9 Nov | `733c293` | Sprint → Sprint2 → Course2 → Turn (10600, 11800, 14799, 17000) | Wheels skid and brake; the policy must slow itself on hazards and turn | Wheel-brake cost, gate changes; per-tile adaptive terrain speed caps; turn-acceleration budget; 150–250 N side pushes | Evaluator dash (cmd 5, 5 headings, L0), 22-case suite, 18 stair probes, course | 100 m 22.50 → 19.44 s; no checkpoint passes the full gate; caps for stairs and obstacles never rose | Soup |
| 10–12 Nov | `733c293`, `e87fb74` | **3-checkpoint soup** (13500 + 14799 + 17000) | Averaging combines 13500's cruise and 14799's start | Equal-weight mean of actor and critic | As above | 18.25 ± 0.04 s (best member 19.44 s); suite 20/22; lost the corridor skill; 2/18 stair falls | **Submitted** with the cap lowered 6.0 → 5.0; organiser: **"Not ranked"** (fall + self-collision, max vx 6.07) |
| 13–14 Nov | `906aab4`, `9590496` | Phase4-Track → 3000/3999 (soup); Track2 → **5500**, 6998 | A plain velocity tracker on the PS terrain, cap raised only when earned | PS terrain only, no sprint rewards, self-contact termination; Track2: leaving the world = timeout, fore-aft wheel clearance | top_speed, 46-case battery, dash | Fast gait lost (100 m 21.7 s); cap stayed at 6.0 (at-cap error 1.3–1.7 m/s vs a 0.30 gate); no 70° falls (soup: 2) | Track2 @5500 becomes the root of Phase 4 |
| 15–22 Nov | — | (no record on this line) | | Imitation-relaxation step from Track2 5500 (100 m at cmd 5: 21.34 → 18.80 s), recorded on an earlier working branch | | | |
| 22–24 Nov | `bdef888`, `cbb5fd8` | FastV65 @200 → Stab2 @250 → arms 9–17 → **Arm20g @395** | Train on the measured motor law; stop fine-tunes drifting | Per-reset L0/L1 law mix, motor-operating-region penalty, stability stage, critic warm-up, masked anchors, wheel-spacing terms | Scenario evaluator, L1, noise, 3–12 seeds; `/93` battery | Stab2-250: 17.84 s (L1); Arm20g: 17.7 s at cap 5.5 but overshoots commands ≈ 20 %; reward-only fixes (gait, launch, cruise, template rewards) had no effect | Arm20g = 25 Nov candidate |
| 25 Nov | `bdef888` | **W2A @469** (Arm20g @395) | Fix the overshoot without RL | Approach A: teacher = Arm20g fed f⁻¹(command) | L1, cap 5.5, 3 seeds, mean of last 4 s | Held at cmd 4: 4.93 → 4.18 m/s; self-contact 4/54 → 0/54; 100 m 17.7 → 19.0 s | Kept |
| 26 Nov | `cbb5fd8` | **W3A @528**, W3B @587, **YS3 @620** | Fix launch dip and narrow rear track; teach turning on the spot | Approach A with posture and launch layers; scripted stepping-turn teacher | L1, cap 6, 3 seeds | W3A launch dip 10.9 → 6.5°, rear track 276 → 327 mm; YS3 yaw tracking 70 → 94 % | Lineage continues |
| 26 Nov | (CHANGES) | R3D0b @718 → **TQWA @750** (clone of a teammate's sprint policy) | A faster gait exists on another team line | Behaviour clone ×0.85 of the teammate's sprint actions on sprint rows; wheel-torque projection distilled | L1, 36 seeds | Peak 6.50 / 6.56 m/s (0/30 ms); battery 76/76/73; all-wheel flight 58 % | Not a candidate; later used as sprint donor |
| 27–28 Nov | `6f68300` | a1e @919 → b1d @1076 → d2g @1528 → e6 @2000 → p1 @2080 → **p2 @2160** | One problem per stage: knee near its stop, action delay, tracking/turning/braking, motor duty, sprint posture, mid/low-speed posture | Approach B with wrapper teachers on command bands | L1, noise, 12–36 seeds, `/93` × 3 seeds, 54-run obstacle group | p2: peak 6.049 m/s, battery 87/86/87, obstacles 105/108 (6 seeds) | **p2 = team's "final package"** (`runs/all_obj`), never in `submission/` |
| 28 Nov night | (plan) | p2 under L2 | Does the flipped-braking law matter? | Evaluator switch only | L1 vs L2 | Battery 87/86/87 → 77/80/77; obstacles 53 → 29 of 54 | Fix planned, not trained here |
| 29 Nov | `7d472c6` | s3a @2240, s3b @2260, s3c @2260, **s3d @2270** (p2; s3d from s3b) | A sprint-only knee fold copied into the network adds speed | Approach B, λ = 1000, flat-row labels | L1 36 seeds; L2 | s3d peak 6.139 (L1, 12 seeds) | s3d packaged |
| 29 Nov | `7d472c6` | **m1 @2340 / @2460** (p2) | Transfer the TQWA sprint into the generalist | Approach B with the command-gated hand-over wrapper (p2 + TQWA) | L1 36 seeds, battery, L2 | Peak 6.523 m/s but battery 83/83/85, fails top-speed side pushes; under L2 34/36 delayed dashes with self-contact | Not selected |
| 29 Nov | `b43c897`, `00abc4f`, `3511f68` | **s3d @2270 submitted** | — | Evaluator default switched to L2; model card re-measured | L2, 36 seeds | 6.19 / 6.09 m/s, 17.67 s; obstacles 22/54 | Final state of the branch |
| 29–30 Nov | follow-up branch | r1 … r4s (p2) | Train under L2 | L2 on all envs, gain scatter, self-contact termination | L2 gate, 6 seeds | Base-selection gate picked p2 over s3d; results only as plan text | Outside this revision |

*Shared history.* Commits from 2 to 4 Nov (`9e8d313` … `2918df8`) are also the start of a sibling team line. They are this line's own work and are described here once.

![Figure 1](figures/fig1_dash_progress.png)

*Figure 1. Reported 100 m time from a standing start across the line, coloured by motor law. The protocols are not identical:*
- *6–14 Nov (blue):* the xTerra MuJoCo driver at cmd 5, mean of five start headings, L0.
- *23–26 Nov:* the scenario evaluator under L1 (orange) at caps 5.5–6.0. Arm20g and W2A are at cap 5.5; FastV65 is also shown under L0.
- *28–29 Nov:* L1 at cap 7.0 with 36 noise seeds (p2, m1), and L2 for the submitted s3d (green).

*Only points of the same colour and command are directly comparable. The shaded band marks 15–22 Nov, for which this line has no record.*

### 3.2 Turning points

**1. Legs, not wheels, carry the speed (5–6 Nov).** The first speed stage only raised the command cap to 6 m/s, and the curriculum exam never let commands above 4.2 m/s through. The policy simply rolled, peaking at 3.59 m/s. A sprint lane that bypasses the exam and pays speed directly produced model_9799. It runs 4.55–4.65 m/s while its wheel rims move at about 3.3 m/s, so the legs supply the difference. Everything after builds on this.

**2. The clock teacher failed and was reverted (6 Nov).** A teacher conditioned on a trot/bound/gallop clock was meant to learn timed lifts and then be distilled into the stateless student. Over 3500 iterations its contacts matched the planned clock exactly as often as chance (phase lock 0.49–0.51).

The branch's post-mortem names three causes, each matching the logs:
- the match reward gave no gradient (a wheel down half the time scores 0.5 under any clock);
- the gait table planned no flight phase;
- the critic could not see the clock.

Starting from a converged skating policy also likely anchored the gait; the literature trains clock gaits from scratch, and that was never tried. The speed probe was also mis-calibrated: its absolute 4.65 m/s gate was set in the evaluator's frame, but the training simulator reads ≈ 1.5 m/s faster for the same policy. The revert message adds a process reason: reward shaping had replaced the paper's method without an explicit decision. A paper-faithful trajectory-generator teacher the next day did lock to its clock (0.73–0.85) but ran slower than the skater. No student stage of either teacher ever ran.

**3. The biggest early gain was a contact model, not a reward (7 Nov).** The same 9799 policy ran 4.65 m/s on the evaluator but 5.79 m/s with the training wheel contact (condim 3 instead of the evaluator's condim-6 torsional and rolling friction). Training on the evaluator's contact, then three short reward revisions (wheel braking cost, sprint gate, per-tile terrain caps, turn budget), cut the evaluator dash from 22.50 to 19.44 s in two days (L0).

**4. Averaging weights is fast but fragile (10–13 Nov).** An equal-weight mean of three checkpoints from one lineage ran 18.25 s, 1.19 s (6.1 %) faster than its best member. The branch's reading was that 13500 had the cruise and 14799 the launch. But the soup only kept what its members shared: it lost one member's corridor skill and fell on 2 of 18 stair probes, where 14799 fell on none. It was submitted with a 5 m/s command limit. The organiser's next check returned "Not ranked" (a fall and a self-collision; maximum speed 6.07 m/s). The team's own retrospective records that the soup "was never trained or validated as one policy."

**5. The reset to a plain tracker lost the gait (13–14 Nov).** A clean velocity-tracking task on the competition terrain removed the sprint rewards. The fast gait disappeared within 1000 iterations (100 m 21.7 s). The commit title says "cap 6 → 9 m/s earned", but the checkpoints show the cap was never raised. What survived was a better-behaved base: no 70° falls in the custom battery, against two for the soup. Track2 @5500 became the root of all later work.

**6. Fine-tuning by PPO drifts; fine-tuning by distillation does not (23–25 Nov).** Moving to the measured motor law (L1) showed that every PPO fine-tune of the sprinter got slower, even a control with nothing changed (17.82 → 18.50 s over 150 updates). An actor/estimator swap test put the drift in the actor. Reward-only fixes for stride quality, launch dip, cruise speed and a half-bound template had no measurable effect. From then on each fix was written as a teacher and distilled while the parent's other behaviour was held.

**7. One fix per stage, held to the parent (25–28 Nov).** Each stage was evaluated on the same scenario battery and kept only if the battery held:
- W2A removed the ≈ 20 % speed overshoot.
- W3A fixed the launch dip.
- YS3 added turning on the spot.
- a1e and b1d protected the knee stop and added action-delay robustness.
- d2g fixed sprint-to-reverse falls.
- e6 added the motor-duty trims.
- p1 and p2 fixed sprint and mid-speed posture.

A repeated observation: the checkpoint about 70–80 actor updates into a stage kept the obstacle wheel distance, and the one at 160 had lost it. p1 and p2 were therefore taken at 70 updates, not at the end of their 150-update budgets.

**8. Braking law (28–29 Nov).** On 29 Nov the judges ruled that leg braking follows the flipped motoring curve, which gives no torque above a joint's no-load speed. Every network on this line had been trained with full braking torque. Under L2:
- the knees of a sprinting policy over-spin;
- the unloaded front legs extend at 13–21 rad/s with no torque to stop them;
- the front wheel can strike the rear wheel.

The same policies lost roughly half their obstacle runs (Figure 2). This line ends before any network was trained under L2.

---

## 4. Results and ablations

Gains are absolute (and relative where meaningful). Pass rates change in percentage points (pp). Unless noted, "peak" and "held" come from the 100 m dash at the deploy maximum command (7 m/s), with sensor noise and line-hold heading assistance on.

### 4.1 Phase 2–3 (L0, team evaluators, single training run per stage)

| Comparison | Baseline → candidate | Conditions | Change |
|---|---|---|---|
| Mirror actor, same weights | 7299 → 7299 + mirror wrapper | 3 m/s straight, 12 s, sim2sim, noise-free | Drift 14.6 → 0.4 m (−97 %); 10 kg 8.1 → 0.7 m |
| Leg propulsion | 7299 → 9799 | 100 m at cmd 5, sim2sim, single run | 28.90 → 22.44 s; drift 56 → 0.2 m |
| Contact model | 9799 on eval contact vs training contact | Evaluator dash, cmd 5 | 4.65 vs 5.79 m/s (same weights) |
| Sprint/course/turn stages | 9799 → Turn 17000 | Evaluator dash, cmd 5, 5 headings | 22.50 → 19.44 s (−3.06 s, −13.6 %) |
| Soup vs best member | Turn 17000 → soup | Same | 19.44 → 18.25 s (−1.19 s, −6.1 %); suite 19 → 20 of 22; stair falls 1 → 2 of 18; corridor skill lost |

Reported Phase 3 dash, suite and course numbers come from the branch's change log; their raw result files were not committed. The soup's composition was verified numerically: it equals the mean of the three members to within 2 × 10⁻⁶.

### 4.2 Phase 4 distillation stages (L1, scenario evaluator)

| Stage | Baseline → candidate | Metric(s) | Seeds | Change | Cost |
|---|---|---|---|---|---|
| W2A tracking | Arm20g @395 → W2A @469 | Held speed (last 4 s of 8 s) at cmd 2.5/3/3.5/4/4.5/5 | 3 | 2.87/3.48/4.32/4.93/5.52/5.92 → 2.49/2.98/3.49/4.18/4.64/5.07 m/s (within 1 % up to 3.75; +4.5 % at 4) | 100 m at cap 5.5: 17.7 → 19.0 s; battery mean 82.0 → 79.0 of 93 |
| | | Self-contact cases | 3 | 4/54 → 0/54 | Obstacle falls 15 → 18 of 180 paired runs (McNemar p 0.72); self-collisions 10 → 2 (p 0.04) |
| W3A posture | W2A @469 → W3A @528 | Launch dip mean/worst (6 dashes); rear track | 3 | 10.9/12.8° → 6.5/6.9°; 276 → 327 mm | Push group 14/14/14 → 12/12/14 of 23; self-contact 0 → 2/54; 100 m 18.03 → 18.21 s |
| YS3 turning | W3B @587 → YS3 @620 | Yaw-in-place tracked; 10 kg turn falls | 2 | 70 % → 94–95 %; 2/2 → 0/2 | 10 cm step 0/30 → 3/30 fails |
| Delay robustness | a1e @919 → b1d @1076 | Self-contact in 30 ms dashes | 12 | 6/6 → 0/12 | Mid-speed tracking: cmd 4.5 → 4.21 m/s |
| Sprint-to-reverse | b1d @1076 → d2g @1528 | Falls on sprint → reverse | 3 | 4/24 → 0/24 | Obstacle wheel gap 179.1 → 169.1 mm |
| Sprint posture | e6 @2000 → p1 @2080 | Sprint trunk pitch; front/rear track | 3–12 | −6.2° → −1.8°; 344/326 → 381/368 mm | Obstacle wheel gap 176.6 → 169.8 mm |

Most W2A–e6 results were transcribed from the branch's change log and package READMEs. Their raw outputs were kept off the repository. Two sources were recomputed and matched exactly: the p2 duty values from the committed torque-study CSV, and the L2 obstacle results from the committed result file.

### 4.3 Final candidates (29 Nov)

**Under L1** (measured motoring, full braking: the training law). Paired 36-seed dashes, recomputed from the per-seed result files:

| Model | Peak 0 / 30 ms (m/s) | Held 0 / 30 ms (m/s) | 100 m 0 / 30 ms (s) | Min. wheel gap 0 / 30 ms (mm) | Battery /93, seeds 0/1/2 | Obstacles /54 |
|---|---|---|---|---|---|---|
| p2 @2160 | 6.049 / 6.025 | 5.973 / 5.927 | 17.95 / 17.89 | 283.2 / 197.5 | 87 / 86 / 87 | 53 |
| s3a @2240 | 6.097 / 6.170 | 6.018 / 6.063 | 17.92 / 17.52 | 290.5 / 202.7 | 86 / 87 / 87 | 53 |
| s3b @2260 | 6.165 / 6.146 | 6.086 / 6.036 | 17.74 / 17.60 | 277.9 / 194.9 | 87 / 85 / 86 | 52 |
| s3c @2260 | 6.110 / 6.144 | 6.036 / 6.038 | 17.89 / 17.59 | 288.7 / 195.4 | not run | 52 |
| s3d @2270 (12 seeds) | 6.139 / 6.101 | — | — | 287.0 / 201.7 | 87 / 86 / 86 (card; no raw file) | 52 |
| m1 @2340 | 6.561 / 6.463 | 6.154 / 5.996 | 17.52 / 17.85 | 296.5 / 184.5 | 83 / 79 / 81 | 46 |
| m1 @2460 | 6.523 / 6.472 | 6.125 / 5.987 | 17.59 / 17.97 | 294.4 / 198.4 | 83 / 83 / 85 | 53 (seeds 3–5: 46) |
| TQWA @750 (donor) | 6.504 / 6.560 | 6.121 / 6.182 | — | 294.9 / 176.0 | 76 / 76 / 73 | — |

*Peak is the mean over seeds of each run's largest instantaneous speed sample. Held is the highest speed kept for 0.5 s. All runs finished, with no falls. Self-contacts appeared only in TQWA's 30 ms runs (2 of 36).*

**Sprint-posture students (s3a–s3d).** They add +0.05 to +0.12 m/s peak over p2 (+0.8 % to +1.9 %), with the battery unchanged within one case.

- The students absorbed only part of the teacher:
  - constant trims at a copy fraction of ≈ 0.87;
  - the swing-phase knee fold at ≈ 0.60–0.64;
  - 0.16–0.23 of the correction leaked onto rows meant to keep the parent.
- The branch's own explanation for the 0.6: the flat-only label mask is invisible to the actor, so the network settles near the share of teacher rows within its observable band.
- 3-seed obstacle scores of neighbouring checkpoints range from 40 to 54 of 54, so the obstacle group cannot rank these students.

**Why the fastest network, m1, was not chosen.** m1 @2460 raises peak speed by 0.474 m/s (+7.8 %) over p2. But:

- **Battery.** It loses 2–4 battery cases per seed (−4.3, −3.2, −2.2 pp), mostly 250 N side pushes at top speed.
- **Launch.** It dips 4.4° at launch (9.6° with 10 kg shifted forward), and reaches only 4.44 m/s at the top command with 10 kg aboard.
- **Thigh duty.** It spends 33–34 % of the dash at ≥ 95 % thigh torque, at the edge of the team's 35 % rule.
- **Held speed.** Its held speed exceeds s3d's by only ≈ 0.03–0.04 m/s. The extra peak is mostly speed ripple: its forward-speed standard deviation is 0.12 m/s, against 0.03 m/s for s3d.
- **L2.** Under the final law it collapses with delay (§4.4).

**Under L2** (flipped braking: the judges' final law). Trained under L1, evaluated under L2:

| Model | Peak 0 / 30 ms (m/s) | Held 0 / 30 ms (m/s) | 100 m 0 / 30 ms (s) | 30 ms dashes with wheel contact | Obstacles /54 | Battery /93 |
|---|---|---|---|---|---|---|
| p2 @2160 | 6.148 (0 ms) | — | — | 16 / 36 | 29 (8/12/9) | 77 / 80 / 77 |
| s3b @2260 | 6.218 / 6.099 | — | — | 15 / 36 | 29 | — |
| s3c @2260 | 6.157 / 6.124 | — | — | 11 / 36 | 26 | — |
| **s3d @2270 (submitted)** | **6.192 / 6.070** | **6.094 / 5.930** | **17.67 / 18.77** | **11 / 36** | **22 (9/7/6)** | not re-run |
| m1 @2460 | 6.518 / 6.114 | 6.120 / 5.617 | 17.60 / 20.18 | 34 / 36, 2 falls | 14 | — |
| TQWA @750 | 6.500 / 6.286 | 6.120 / 5.776 | — / 19.94 | 32 / 36, 4 falls | — | — |

**Changes from L1 to L2:**

| Model | Metric | L1 → L2 | Change |
|---|---|---|---|
| s3d | Obstacle pass rate | 96.3 % → 40.7 % | −55.6 pp |
| p2 | Obstacle pass rate | 98.1 % → 53.7 % | −44.4 pp |
| p2 | Battery | 93.5 / 92.5 / 93.5 % → 82.8 / 86.0 / 82.8 % | −10.8 / −6.5 / −10.8 pp |
| m1 @2460 | Obstacle pass rate | 98.1 % → 25.9 % | −72.2 pp |

**Flat dashes without delay are not hurt by L2:** peaks rise slightly, because leg braking torque disappears at speed.

**Provenance of the s3d L2 numbers.** The model card's L2 dash, obstacle and duty figures have no raw files on the branch. We re-ran the submitted file under L2 on 6 noise seeds with the teammate evaluator:
- **0 ms:** 6.187 / 6.094 m/s, 17.66 s.
- **30 ms:** 6.068 / 5.924 m/s, 18.78 s, with contacts on 2 of 6 seeds.

Both agree with the card within 0.006 m/s and 0.01 s. A follow-up branch's independent 6-seed gate gives 6.19 / 6.10 m/s and 17.66 s. The obstacle figure was not re-run. That gate's single-seed obstacle result for s3d was 8 of 18.

![Figure 2](figures/fig2_braking_law_obstacles.png)

*Figure 2. Top-speed runs over 10 cm obstacles passed (out of 54: 18 cases × 3 noise seeds), first under the braking law used in training (L1, orange), then under the judges' final flipped-braking law (L2, green), for the same networks. Labels give each model's L1 peak dash speed. The faster the policy, the more it loses. Almost every L2 failure is a leg or wheel self-collision on bars, blocks, the step or the mixed course. Sources: the committed obstacle result files; s3d's L2 value is from its model card.*

### 4.4 Motor compliance of the submitted policy

Under L2 at the 7 m/s command, the model card reports the following share of the dash at ≥ 95 % of the torque limit:

| Motor | Share at ≥ 95 % (L2) | Same under L1 (12 seeds) |
|---|---|---|
| Wheels | 18.8 % | 16.8 % |
| Knees | **51.0 %** | 26.9 % |
| Thighs | 11.5 % | 11.1 % |

- **Knee duty doubles under L2.** Requests against a zero limit count as saturated, and a sprinting knee spends much of its swing above the 12.17 rad/s no-load speed.
- **Rule breach.** The knee figure breaks the team's own 35 % rule. The card does not flag it.
- **p2 knee speed.** In p2's torque study the rear knee peaks at 18.1 rad/s under L2 (14.2 rad/s under L1).
- **Peak wheel speed** is 40.2 rad/s.
- **Strict envelope** (single runs, uncommitted analysis by another team line). Requiring no knee sample above 12.17 rad/s, no joint-stop violation and no fall, the fastest passing steady command for s3d is 5.3 m/s, which gives **5.18 m/s held**. No dash with 20–30 ms delay passes and no stop passes. This is a team reading; whether the organisers derate or penalise over-speed is not known.

### 4.5 Failed or regressive attempts

| Attempt | Evidence | Likely explanation (uncertainty) | Decision |
|---|---|---|---|
| Stage 2 per-terrain friction + wheel delay | Lost the 10 cm curb climb; top speed ≈ 3.0 m/s | Too much randomisation at once (untested in isolation) | Reverted |
| Linear energy penalty | Top speed 3.55 → 3.08 m/s (change log only) | A linear CoT penalty is minimised by going slower | Replaced by a bounded reward, off at speed |
| Stage 4 yaw-moment DR + symmetry reward | Drift sign flipped every 100 iterations; lost 10 kg stairs | The penalty never fell; asymmetry was structural | Replaced by the mirror actor |
| Stage 5 cap raise alone | Rolled at 3.59 m/s; never saw > 4.2 m/s commands | Exam gate starved the speed-gated rewards | Sprint lane |
| Stage 5c clock teacher (3 runs) | Phase lock 0.49–0.51; no student | No reward gradient, no flight in the gait table, clock-blind critic, warm start from a skater | Reverted |
| EvalContact fine-tune of 9799 | 22.37–24.34 s, no gain | Gait tuned to the wrong contact | Rewards re-weighted (Sprint) |
| Course Run 1 adaptive caps | Caps never moved; stair falls 0.07 → 0.37 | Four implementation defects (spawn-tile cap, NaN progress …) | Rewritten (Run 2) |
| Soup submission | Organiser "Not ranked" | Averaged, never-validated policy; lost unique skills | Plain tracker reset |
| Phase4-Track | Fast gait lost; cap never earned | Sprint rewards removed; exam tolerance too tight | Became a robust base only |
| Episode end on any limb contact | Policy stopped using legs (3.2 m/s roll) | Termination removes the only fast gait | Converted to a penalty |
| PPO fine-tunes under L1 (controls) | 17.82 → 18.50 s with nothing changed | Actor drift at LR 10⁻⁵ (swap test) | Distillation thereafter |
| Stride, launch, cruise, template rewards | No measurable change over 150–750 updates | Small terms against a converged policy (not isolated further) | Dropped |
| W3A | Push group −2 per seed; self-contact 0 → 2/54 | Posture layer narrows push margin | Accepted with W2A as fallback |
| RL stepping turns (Y0, Y1B, Y2C) | No 30 mm steps | Rewards never reached the stepping mode | Scripted teacher (YS3) |
| Speed PPO from YS3 (SX, S-RL) | Held ceiling ≈ 5.9–6.0 m/s; launch dip 5.7 → 8.3° | — | Sprint clone line |
| Sprint clone line (R3D0b, TQ*) | Battery 72–76/93, self-contact, 58–60 % all-wheel flight | Donor gait too aggressive for the battery | Dropped as candidate; kept as donor |
| d2f knee-stop margin | Sprint → reverse falls on 2 of 3 seeds | Margin term changed braking behaviour | Fixed in d2g |
| e2–e5 duty trims | Peak 5.93 m/s or obstacles 16/14/15 | Trims and wheel bound cost speed or clearance | e6 kept |
| p3 @2319 tracking teacher | Obstacle wheel gap 174.7 mm (< 180.9 for p2) | Copying a command remap moved non-target behaviour | Rejected |
| Command-correction wrapper on p2 | Built and gated | Treated as a rules risk (two-stage policy) | Dropped |
| m1 hand-over wrappers with state gates | Obstacles 39–45/54; push group 57–58/69 | Gaits stay mixed, or the switch comes after contact | Command-only gate |
| Every candidate under L2 | Obstacles 14–29/54; 11–34 of 36 delayed dashes with contact | Never trained without leg braking above no-load speed | Retrain planned on a follow-up branch |

### 4.6 Best checkpoint by criterion

| Criterion | Best observed | Protocol | Caveat |
|---|---|---|---|
| Flat peak speed | m1 @2340: 6.561 m/s (6.518 for m1 @2460 under L2) | L1, 36 seeds, cmd 7, 0 ms | Fails battery and L2-with-delay; not selected |
| Held speed / repeatable 100 m under the final law | **s3d @2270: 6.094 m/s held, 17.67 s** | L2, 36 seeds (card), re-run on 6 | 30 ms: 11/36 wheel contacts; knee duty 51 % |
| Held speed / 100 m under L1 | m1 @2340: 6.154 m/s, 17.52 s | L1, 36 seeds | As above |
| Robustness | **p2 @2160**: battery 87/86/87, obstacles 105/108 | L1 | Under L2: 77/80/77 and 29/54 |
| Deployment readiness | s3d @2270 is the committed submission. **No checkpoint on this line is fully qualified under L2**: obstacles, delayed-dash contacts and knee over-speed all remain open | — | No hardware evidence |

---

## 5. Contributions and limitations

### 5.1 What this line can defensibly claim

**1. Leg propulsion beyond the wheel rolling limit, in one blind policy** (empirical result).
- Under the judges' law, the submitted network holds 6.09 m/s on flat ground, 77 % above the 3.44 m/s rolling limit.
- The gait is a trot with wheels at their 40 rad/s limit and the legs adding the rest.
- In the team's literature search (5–9 Nov) the branch found no wheeled quadruped that exceeded its rolling limit by leg propulsion. This is a search result, not a priority claim.

**2. Wrapper-teacher distillation with parent holding** (engineering method).
- Each correction (command calibration, launch posture, hip spacing, knee-stop guard, sprint posture, phase-dependent knee fold) was written as a stateless output transform of the policy's own action. It was then validated in the competition-like evaluator and distilled back with PPO + BC, while every other command regime was held to the parent.
- **Inherited:** DAgger, policy distillation, Kickstarting, residual policy learning.
- **What differs here:**
  - the "expert" is the student's own network plus a hand-designed correction, which inverts the usual residual-learning direction;
  - hold sets are keyed on observable command bands;
  - a per-joint "copy fraction" measures absorption and leakage.
- **Measured findings:**
  - constant offsets copy at ≈ 0.9 and a phase-gated fold at ≈ 0.6;
  - labels keyed on unobservable conditions leak (0.16–0.23);
  - the checkpoint about 70–80 updates into a stage preserves untouched behaviour better than the one at 160.
- **Novelty status:** the team's own planning notes state "not from a single paper, and we do not claim it is new." We did not find this exact combination in prior work, but the search was not exhaustive.

**3. Command-relabelled self-distillation for tracking (W2A)** (engineering adaptation).
- A frozen policy, fed the inverse of its own measured command → speed curve, acts as a DAgger teacher for a copy of itself that sees the raw command. The calibration is folded into the weights without RL or a change of interface.
- This removed a ≈ 20 % overshoot (within 1 % up to 3.75 m/s), costing 1.3 s on the capped dash.
- **Relation to prior work:** goal relabelling (HER, GCSL) replaces the goal with the outcome achieved. W2A runs the other way: it feeds the teacher the pre-image of the desired outcome.
- W2A's tracking did not survive to the final policy: p2 under-tracks at mid speed (cmd 4 → 3.32 m/s).

**4. Sprint-specialist transfer into the generalist (m1)** (engineering adaptation).
- A teammate's sprint gait, cloned into this line's network family, was blended into p2 by a command-only gate and distilled with all other regimes held to p2.
- Peak speed rose by 0.47 m/s (L1). But robustness fell, and the result does not survive L2 with delay.
- Multi-expert distillation (Robot Parkour Learning, Barkour, Parkour in the Wild) is well established. The sprint source is credited to a teammate's line.

**5. Negative and diagnostic findings worth reporting:**
- **Evaluator contact model.** It was the largest single source of the early sim-to-sim gap: 4.65 vs 5.79 m/s for the same weights.
- **PPO fine-tune drift.** PPO fine-tunes of a converged sprinter drift slower with nothing changed, and the drift is in the actor.
- **Critic warm-up.** Raising the warm-up from 25 to 100 updates made no difference (single seed).
- **Soups.** Weight soups combine shared skills only, and gave no significant robustness gain under paired tests (McNemar p 0.11–0.55).
- **Push-recovery tolerance.** max(0.2, 1.5 × pre-push error) favours policies that overshoot their command.

### 5.2 Why the braking revision mattered

All selection on this line from 23 to 29 Nov used L1, in which leg motors brake at full plateau torque at any speed. The judges' flipped-braking law removes that torque above a joint's no-load speed. For a knee that is ≈ 12.17 rad/s, and the sprinting knees of these policies run at 14–18 rad/s.

- **What survives L2.** Flat, delay-free speed survives, even slightly improved.
- **What fails.** Behaviours that rely on braking a fast-moving leg (swing retraction over obstacles, recovering from delayed actions) fail by self-collision.
- **Effect on selection.** The ranking by robustness inverts: the faster a policy, the more it lost.
- **Consequences:**
  1. The submitted s3d @2270 was selected under a law the judges no longer use.
  2. Its L2 obstacle and delay results are the weakest part of its record.
  3. A retraining under L2 was started on a follow-up branch. Its base-selection gate preferred p2 to s3d, but no trained result is committed.

### 5.3 Unresolved failure modes of the submitted policy (L2 unless noted)

| Failure mode | Measured result |
|---|---|
| Top-speed obstacles | 22 of 54 pass |
| Action delay of 30 ms | Wheel-to-wheel contact on 11 of 36 dashes |
| Knee over-speed and duty | 51 % knee duty; under a strict no-over-speed reading only ≈ 5.2 m/s is held |
| Lateral commands | Not tracked at all (±0.5 m/s gives 0.000) |
| Reverse and slow forward commands | Under-tracked (−1.0 → −0.40; +0.5 → +0.22) |
| Mid-range command | cmd 4 → 3.26 m/s |
| Turning at speed | Above 6 m/s, 0.20–0.25 of a commanded 0.5 rad/s |
| Launch with 10 kg shifted 7 cm forward | Nose dips 5.3–7.4° |
| Stacked worst cases (L1) | Fail on rough ground on every seed |
| Battery, posture, turning and braking tables | Still L1 measurements, with no raw files on the branch |

### 5.4 Limits of the evidence

- **Simulation only.** No policy from this line has run on the robot. There is no onboard timing measurement, and no organiser score exists for any policy after 13 Nov.
- **Single seeds.** Every training stage is one run (seed 42). Checkpoints were selected on the same team battery that reports them. Neighbouring-checkpoint obstacle scores swing by up to 14 of 54.
- **Heading assistance.** All dash results use line-hold heading assistance, which the hidden evaluation lacks. One assistance-off single run of s3d (L2, seed 0, no noise) gave 6.179 / 6.084 m/s and 17.78 s.
- **Missing raw files.** Raw outputs for most 22–28 Nov results and for s3d's L2 model card were kept off the repository. The evaluator that produced them is not on this branch.

---

## 6. Conclusion

Against the challenge's main objective, a fast and controllable blind 100 m sprint, this line moved from a 3.7 m/s stair climber (practice leaderboard, early November) to a single network that holds 6.09 m/s and runs 100 m in 17.7 s under the judges' final motor law in simulation.

It got there by:
- teaching the legs to propel past the wheels' 3.44 m/s rolling limit;
- training on the evaluator's wheel contact;
- making late corrections by wrapper-teacher distillation instead of further RL, so that each fix kept the rest of the policy.

The same record shows the cost of selecting under a motor law that changed on the last day: the submitted policy's obstacle and delay robustness falls sharply under flipped braking, and its knees over-spin. The most valuable next step is the one this line did not reach: retraining the robust parent p2 under the judges' law, then repeating the sprint-posture transfer.

---

## References

Verified against arXiv abstract pages or publisher records (titles, authors, year):

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
2. S. Zhou, S. Liu, R. Wang. "Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains." IEEE/RSJ IROS 2025, pp. 2376–2383. doi:10.1109/IROS60139.2025.11247698.
3. G. Ji, J. Mun, H. Kim, J. Hwangbo. "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion." IEEE RA-L 7(2), 2022. arXiv:2202.05481.
4. B. Liang, L. Sun, X. Zhu, B. Zhang, Z. Xiong, Y. Wang, C. Li, K. Sreenath, M. Tomizuka. "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion." IEEE ICRA 2025. arXiv:2403.20001.
5. Y.-H. Shin, T.-G. Song, G. Ji, H.-W. Park. "Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion" (HOUND). arXiv:2312.17507, 2023; magazine version in IEEE Robotics & Automation Magazine, 2025.
6. G. B. Margolis, G. Yang, K. Paigwar, T. Chen, P. Agrawal. "Rapid Locomotion via Reinforcement Learning." RSS 2022. arXiv:2205.02824.
7. N. Rudin, D. Hoeller, P. Reist, M. Hutter. "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning." CoRL 2021. arXiv:2109.11978.
8. M. Wortsman et al. "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time." ICML 2022. arXiv:2203.05482.
9. S. Ross, G. J. Gordon, J. A. Bagnell. "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning." AISTATS 2011. arXiv:1011.0686.
10. S. Schmitt et al. "Kickstarting Deep Reinforcement Learning." arXiv:1803.03835, 2018.
11. A. A. Rusu et al. "Policy Distillation." ICLR 2016. arXiv:1511.06295.
12. F. Abdolhosseini, H. Y. Ling, Z. Xie, X. B. Peng, M. van de Panne. "On Learning Symmetric Locomotion." ACM SIGGRAPH MIG 2019.
13. Z. Su et al. "Leveraging Symmetry in RL-based Legged Locomotion Control." IEEE/RSJ IROS 2024. arXiv:2403.17320.
14. X. Yang, W. Yang, K. He, B. Yang, Y. Sui, Y. Mo. "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection." IEEE/RSJ IROS 2025. arXiv:2601.10723.
15. R. Li et al. "CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning." arXiv:2509.02986, 2025.
16. D. Ghosh et al. "Learning to Reach Goals via Iterated Supervised Learning." arXiv:1912.06088.
17. M. Andrychowicz et al. "Hindsight Experience Replay." NeurIPS 2017. arXiv:1707.01495.
18. T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling. "Residual Policy Learning." arXiv:1812.06298, 2018.
19. Z. Zhuang et al. "Robot Parkour Learning." CoRL 2023. arXiv:2309.05665.
20. K. Caluwaerts et al. "Barkour: Benchmarking Animal-level Agility with Quadruped Robots." arXiv:2305.14654, 2023.
21. N. Rudin, J. He, J. Aurand, M. Hutter. "Parkour in the Wild: Learning a General and Extensible Agile Locomotion Policy Using Multi-expert Distillation and RL Fine-tuning." arXiv:2505.11164, 2025.
22. G. B. Margolis, P. Agrawal. "Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior." CoRL 2022. arXiv:2212.03238.
23. Q. McNemar. "Note on the sampling error of the difference between correlated proportions or percentages." Psychometrika 12, 1947. doi:10.1007/BF02295996.

The appendix (§7) lists every further paper the branch cites, with its verification status and whether it was used or only reviewed.

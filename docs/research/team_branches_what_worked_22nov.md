# What has worked so far: all team branches (22 Nov)

Nov 22, 2026 · @tashu

## Bottom line

Our Robust3 `model_1000` is the team's best result: **7.66 m/s on the official eval, no fall, no self-collision, 5th of 18**. It is also the only model past 6 m/s that passes official checks. The judges' 22 Nov verdict: no team's model is hardware-deployable yet, so stance, posture and leg placement now matter more than raw speed.

Source: remote-tracking refs in your local repo, last fetched 22 Nov at 23:24 IST. The `git fetch` from this session failed because the PC has no GitHub credentials, so anything pushed after that time is missing.

| Owner | Branch | Best model | Speed (m/s) | Robustness (MuJoCo) | Gait | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Us (rith) | `rith-run` | Robust3 `model_1000` | **7.66 official**, 7.51 held at 7.5 cmd, 7.75 at 8.5 | Sweep 81/93, 0 in-spec failures; 10 seeds 67/71 | Gallop, \~60 % of the time with no wheel down | Submitted, 5th |
| Arpit | `Arpit_MoE` | MoE `model_35900` | **5.54 official**, 5.53 top | Custom eval 72.4; 10 seeds 52/71, 17 brushes | Diagonal flying trot | Submitted; work since then has not beaten it |
| Manit | `manit` | `p13_3500` (22 Nov) | 5.80 flat dash | **Sweep 102/114** | Trot from a clock, mirrored | New on 22 Nov; not submitted |
| Manit | `manit` | `p8_4400_mirror` | 4.76 at 6.0 cmd | 0 falls in 70 sprints; sweep 98/114 | Trot | Steadiest model on the team |
| Deva | `deva-split-arch` | Phase 2 `model_1500` | 4.96 at 5.0 cmd | No falls at 5 m/s | Pendulum legs, duty 0.19-0.23 | Still tuning phases 1-2 |
| Deva | `deva` | wheel-FF Phase 3 `model_600` | \~4.9 | Falls under corner payload | Trot with wheel FF | Paused on 16 Nov |
| Soumil | `soumil_old` | 3-checkpoint soup | 6.07 top, 5.48 avg | **Officially failed** (fell and self-collided) | Bound | Stopped on 14 Nov |
| Umang | `umang-x-rith` | stab2 `model_2500` | 100 m in 17.84 s (\~5.6 avg) | Finishes the obstacle course at 2.5-4 m/s | Stroke trot | Last run implemented on 16 Nov, not trained |

## Official context (judge, leaderboard, motor curve)

The leaderboard is a stability gate, not the score. The final score is weighted 60 % hardware dash, 25 % hidden sim, 10 % report, 5 % presentation.

**Submission history**

| Date | Model | Result |
| --- | --- | --- |
| 12 Nov | Soumil's soup | Fell and self-collided; peak \~6.07 m/s; not ranked |
| 16 Nov | Arpit's MoE 35900 | Passed, 5.54 m/s |
| 17-21 Nov | Our Robust3 1000 | Passed, **7.66 m/s, 5th**. Top 3: 8.59 / 8.34 / 8.20; xTerra baseline 5.54 |

**Judge rulings that shape the work**

- Payload cap is **10 kg**, with the whole-robot COM moved ±7 cm in x / y and +14 cm in z.
- The hidden sim has **no heading controller**, so the policy must hold its own line.
- Any single fall or self-collision fails the whole submission. The online eval has 8 cases; the judge uses more than 150.
- Observations are fixed (`num_one_step_obs` 60). History length is free, up to about 50 frames. The policy should be stateless, run within 20 ms on a Raspberry Pi, and stay at or below \~1 M parameters.
- Kp / kd may change (40 / 1 is the tested pair) and default joints may change. Wheel kd must stay at or below 1.5.
- **22 Nov meeting:** no team is hardware-deployable. Next focus: stability, stance, posture, leg placement.

**Measured leg motor curve (21 Nov)**

- Hip / thigh: 38.7 N·m flat up to 9.9 rad/s, then down to 0 at 24.3 rad/s. The knee gets ×2 torque at ÷2 speed.
- At speed, the real motors are **2-4× stronger** than our linear sim model, which reaches 0 at 19.03 rad/s. Peak power is \~420 W against \~190 W in the model.
- Every torque margin we measured so far is pessimistic. We have no braking-side data yet.

## Ours: `rith-run` (HEAD `0dffd14`, 22 Nov)

The stroke-gait line took us from 4.88 m/s to **7.66 m/s official** in 10 days. Speed has been flat at \~7.7 m/s since Speed6. The open problems are steering under an off-centre payload and hardware margins.

**Lineage (each stage warm-starts the previous one)**

| Stage | Key change | Result |
| --- | --- | --- |
| `highspeed_run` | Trot / bound from scratch | ❌ Rolls at 3.4 m/s; trot pays 0 while rolling |
| `highspeed_stride` / `stride2` | `stance_stroke` reward + Hound motor-region penalty; looser exam | ✅ First running gait: 4.8 → 5.23 m/s. ❌ 180 self-contacts |
| `stride3` Phase A | `hip_tuck`, `self_collision`, `roll_lowpass`, touchdown rim-speed match | ✅ Self-collision and lopsided gait fixed (\~4.9 m/s) |
| `stride3_gait` mirror | Mirror-equivariant actor, swing clearance | ✅ First fast model to pass 23/23: 4.88 m/s, 0 self-contacts |
| Sim-gap fix | Evaluator wheel contact (condim 6, rolling resistance) | ✅ Explains the \~1.1 m/s train-vs-eval gap |
| `gait_sprint` → `sprint4` | Speed envelope, CaT | ✅ 5.79 → 6.50 m/s (100 m in 17.1 s) |
| `sprint5` → `sprint10` | Real calf stop + CaT, 12-frame history via weight surgery, payload heading | ✅ 6.68 m/s; S6 `model_1999` was the stable pick |
| Speed1-6 | Envelope by tracking ratio, rim-speed match, stance leg height | ✅ **Speed6 `model_1000`: 7.76 m/s held** |
| Robust7.7 (Q1) | Robustness lanes (payload / push / turn / grass), curbs, teacher anchor | ✅ Anchor is worth +0.20 m/s |
| Robust2 → **Robust3** | Relative lane gates, 10 cm rough, 10 kg whole-robot payload, `heading_hold` to π, `line_drift`, `launch_accel` 1.5 | ✅ **`model_1000`: sweep 81/93, 0 in-spec failures, 0 brushes → submitted** |
| Robust4 / Robust5 (E, Y, EY, EYS) | Full-severity payload lane, `yaw_rate_bias`, leg-to-leg termination | ❌ No gain; C circling persists |
| HW / HWStrong / HWScratch | `no_wheel_down`, weaker motors, any-contact termination | ⏸ Implemented, not trained |
| §54 estimator probe | Can the 12-frame inputs predict hidden state? | ✅ Mass R² 0.94, COM x 0.96, COM y 0.99; COM z 0.50 and ground terms fail |
| §55 payload head | Second estimator head (mass, COM x / y) feeding the actor | ⏸ Implemented, not trained |
| §56 measured leg curve | `--leg-curve measured` in every MuJoCo eval | ✅ Dash 6.98 (linear) → 7.36 m/s (measured); calf still past its stop |

**What worked**

- `stance_stroke` with Hound motor-region terms: the first gait that runs past the wheels' limit.
- A mirror-equivariant actor: it fixes asymmetry and self-contact without slowing the robot.
- Training on the evaluator's wheel contact model.
- CaT for the calf stop and tilt.
- The 12-frame history, made by exact weight surgery from 6 frames.
- A teacher anchor (KL to the warm-start policy) during robustness stages.
- Picking checkpoints from dense sweeps. Robust3 1000 had never been swept before it turned out to be the cleanest.
- Deva's sweep plus 10-seed A + E runs. Against Arpit's model at 10 seeds: 67/71 vs 52/71 and 1 brush vs 17.

**What failed**

- **C (off-centre 10 kg):** a steady \~0.2 rad/s yaw bias starts with the gallop (above \~3.4 m/s). Five fixes did not move it: `line_drift`, a full-severity lane, `yaw_rate_bias`, payload turn lanes, a line-holding driver.
- **Speed levers after Speed6:** thigh kd 0.5, knee kp 70, the tall pose and model soups all came out slower.
- **Hardware ladder** (motors ×0.85, 20-40 ms latency, joint derating): falls 1 / 4 / 1 / 1 at 5.5-7.0 m/s, all on 6 cm uneven ground. Calf goes past its stop; torque p95 is 1.00.
- **Gait:** a gallop with \~37 ms stances and no wheel down 60 % of the time. This is the judge's concern.
- Lowering the deploy limit does not remove failures; they move between limits.

## Arpit: `Arpit_MoE` (22 Nov) and `Arpit_RL`

Arpit's MoE `model_35900` passed officially at 5.54 m/s on 16 Nov. It came out of 21 warm-started stages. Every stage since then tops out at 5.5 m/s or below. His most reusable output is the trajectory-optimisation study and the reward / curriculum tools around it.

**Submitted model (35900)**

- Architecture: 2 experts \[512, 256, 128\] with dense routing through a gate \[128, 64\], a velocity estimator, and a 12-frame (720-input) actor.
- Training: `MoeRoutePPO` with mirror loss 0.3 and `project_std`.
- Speed: top 5.53 m/s, 100 m in 19.3 s. Custom eval 72.4. It plateaus at \~5.5 m/s whatever the command; the legs do \~50 % of the positive work.
- Weak spots: `turn_at_speed` 3, `hard_stop` 5, `steps_fast` 20, one `mixed_payload` fall. 98 % of steps saturate torque.
- Our 10-seed check: 1 fall, 1 stuck, 17 brushes. Hardware ladder at 5.5 m/s: self-contact in 24/24 runs.

**What worked (stage by stage)**

| Stage | Change | Effect |
| --- | --- | --- |
| Sprint lane (7500) | Sprint commands off the exam | Legs start propelling: 44 % leg share at 4.5 m/s |
| SprintTrot / Wide / Barrier (19000) | Diagonal trot, stance width | 5.29 m/s at a 6.0 command |
| SweepWide dense (33196) | Dense routing beats top-1 | 5.53 m/s; best custom total, 79.0 |
| Stride (34800) | Stroke, stride rate, 10-25 kg whole-body payload | Whole-body-payload falls gone; payload score 35 → 46 |
| **LegClear (35900)** | Quadratic `leg_pair_clearance` below 0.22 m | Self-collision 92 → 97; 5.16 → 5.53 m/s |

Reusable tools: Wilson-bound fall gating on cap raises; exams on mean-action envs; per-terrain speed caps; `track_bias_yaw` / `track_bias_y`; `leg_torque_soft_limit`; `calf_limit_overrun`.

**Trajectory-optimisation study** (CasADi, planar flying trot)

- 9.0 m/s is feasible at 0 kg and 8.0 m/s at 15 kg, on the linear curve with μ 0.8.
- The optimal gait has a long flight (\~0.16 s), duty 0.14-0.19 and a 0.45-0.58 s period. The calf is the binding joint.
- 22 Nov version: adds the hip-abduction torque bound at μ 0.6. It solves 4.0-7.0 m/s; 7.5 m/s does not solve.

**After the submission (19-22 Nov): none beat 35900**

- LegClearRobust / Calf / Gait / Speed / HwSafe: best 5.27 m/s. The Gait stage brought +31-46° heading drift.
- JointRef → RSI → RsiImit (models 39300, 43200): imitate the trajectory-optimisation flying trot, start resets mid-stride (DeepMimic), add trunk and hip references. In sim2sim with 10 kg, 43200 got *slower* on rough ground at higher commands and fell on 10 cm blocks.
- RowCaps / NearAsk: per-row-band caps. Flat at-cap error stuck at 0.77-0.84 m/s; the fleet cap fell 6.1 → 5.2.
- RefScratch (from scratch with the reference): reached 3.3 m/s with stds pinned at their caps; now being re-run with lower noise caps.
- Fixes found on the way: estimators were not synced across GPUs; a 12-frame phase estimator is as good as 30 frames.

**`Arpit_RL` (CPG, 6-7 Nov):** CPG-gated rewards (E0-E6). E5 collapsed at \~2450 iterations: cap 3.1 → 2.2 m/s, 0 % leg share. Lesson: don't charge a blind actor for a clock it cannot observe. E6 / E6c were never reported.

## Manit: `manit` (22 Nov)

Manit's new `p13_3500` is the most robust fast model on the team: **102/114 on the scenario sweep and 5.80 m/s on the flat dash**. That is 1.0-1.7 m/s faster than `p8_4400_mirror` on every terrain. Its weak spots are the 10 cm step (0/3) and a stateful clock inside the JIT.

**Lineage**

| Phase | What | Result |
| --- | --- | --- |
| 2-3 (Soumil's base) | Velocity estimator, stairs, wheel feed-forward | Stair climber `model_7299` |
| 4 | Teacher-student with symmetry augmentation | Student never beat the teacher; \~12 h per round |
| 5 | Speed past the rolling limit | `p5_student` \~4.05 m/s |
| 6 / 6b | Speed cap per (terrain × difficulty) cell with exams; rate-limited tracking target (3 m/s² up, 4 down) | Smooth tracking, no flat-out launch |
| 8 | Imitate a hand-designed trot for 1000 iterations, relax it by 2500; mirrored actor | **`p8_4400_mirror`: 0 falls in 70 sprints**, heading 0°, 4.76 m/s at a 6.0 cmd |
| 10 | Phase model | `p10_400`: 5.02 top, 3 falls |
| **13** | p8m warm start on the scored terrain with evaluator wheels | **`p13_3500`: 102/114, 5.80 m/s** |

**`p13_3500` sweep (114 runs, stick at 9.5 m/s)**

| Group | Passed | Held (m/s) |
| --- | --- | --- |
| A dash | 4/4 | flat 5.80, uneven 4.93 |
| B control | 11/11 | — |
| C payload 10-25 kg | 26/28 | 4.65 |
| D 250 N pushes | 23/23 | 5.13 |
| E terrain | 14/18 (step 0/3) | 4.65 |
| F friction | 10/10 | 5.67 |
| G sim-to-real | 11/11 | 5.84 |
| H stacked | 3/9 | 4.52 |

**What changed in Phase 13, and why it worked**

1. Terrain = what is scored: 8 types up to 10 cm, flat 55 %, no slopes or stairs.
2. Evaluator wheels: condim 6 with rolling resistance. Phase 8 read \~1 m/s too fast without it.
3. Loose speed exam: raise below 10 % falls, lower above 20 %.
4. Leg drive: signed `stance_stroke` +1.5 (taken from our branch), sprint reward ×2 on easy terrain.
5. Hardware thresholds: torque above 90 %, joint speed above 85 % of no-load, a flight-phase penalty, self-collision −5 plus termination.
6. CaT capped at 0.05. A larger cap made policies stall at 2-3.5 m/s.
7. Action noise kept inside its caps (the clamp gives no gradient when std sits above the cap).

**Open issues**

- Self-collision in 6 sweep runs (p8m: 3).
- Speed caps stopped rising at \~2500 iterations; entropy rose 4.4 → 8.8 with entropy coefficient 0.002.
- The JIT keeps its own trot phase and needs `reset()`. That hidden state may conflict with the judge's stateless / observation rules.
- No CPU latency check yet for the 1440-input, 24-frame model.

## Deva: `deva-split-arch` (22 Nov) and `deva`

Deva's biggest contributions are the **scenario sweep**, which the team adopted as its pre-submission gate and the only eval that has agreed with the official result, and the **wheel feed-forward / split-head actor**. His best policy reaches 4.96 m/s with no falls. Speed is now limited by the gait, not the wheels.

**`deva` (wheel-feed-forward VPIES ladder, 10-16 Nov)**

- Actor: VPIES dual-timescale encoder plus a skid-steer wheel feed-forward (v/R ± d·wz/R, with rolling, friction and turn-torque compensation). The wheel head starts at zero.
- Phase 3 `model_600`: \~4.9 m/s. Speed attempts on top of it (a 6 m/s ceiling, front-thigh power reward) did not beat it.
- Phase 4 switched to robustness: a 0-25 kg box placed to move the whole-robot COM. 600 had rolled over with the COM to one side in every fall (corner payload, payload + pushes, 8 cm uneven).
- Self-collision was made a termination (14 Nov).

**`deva-split-arch` (split-head VPIES, 16-22 Nov)**

- **Architecture:** the forward command is split into a wheel share (up to `split_cap`, 2.58 m/s) and a leg share (the rest). Two VPIES heads: the leg head never sees wheel inputs, so nothing jumps at unlock. 50-frame history, mirror bias gated off by leg motion, full JIT export.
- **Stage 1 (wheels locked), `model_4500`:** legs alone reach 2.9-3.4 m/s flat with pitch / roll \~5.5° / 2°; bars 1.46, blocks 1.19 m/s.
- **Stage 2 (wheels unlocked), `model_1500`:** 4.96 m/s at a 5 m/s command, no falls; flat cap 5.1, uneven 4.6.
- **Diagnosis at 5 m/s:** pendulum leg swings with duty 0.19-0.23 and no wheel down 42 % of the time. Rear calves run at 9.1-9.9 rad/s against a 9.52 no-load speed.
- **21-22 Nov restart (no results committed):** a soft wheel lock that ramps from 14 to 3 N·m over iterations 800-2800. Slip, heading and action-rate penalties ramp in the same window. Caps judged on relative error, 12 % of envs standing, obstacle ceilings raised.

**What worked**

- Std projection after each update. The rsl-rl clamp freezes std at its cap; Deva found this trap first.
- Gating gait rewards on the legs' share of the command, so nothing pays a trot while the wheels carry the robot.
- Wheel target soft limit (34 → 36 rad/s, algebraic): leaves wheel torque for the legs to push against.
- A stall rule that pays lifts at blocks; `axle_under_hip` and track width on 0.4 s averages.
- A small, motion-gated mirror bias. An exactly mirrored actor cannot leave a symmetric standstill.

**What failed**

- A friction floor down to μ 0.04: commands out of physical reach; the flat cap fell 5.3 → 4.1.
- Phase 1b (stronger heading hold) and a no-mirror Phase 1.
- Heading kick at start and yaw drift under payload: the actor has no heading sensor.
- The planned duty-floor phase (`stance_duty_floor` 0.4) is designed but was never run.

## Soumil: `soumil_old` (14 Nov), `tg-teacher-wip`, `soumil`

Soumil built most of the team's base code: velocity estimator, wheel feed-forward, mirror-symmetric actor, deploy tooling, and Phase 2-3 tasks that others warm-started from. His soup was the fastest model on 12 Nov (6.07 m/s top) but **failed officially**. His branches have no commits after 14 Nov.

**What worked**

| Stage | Change | Result |
| --- | --- | --- |
| Phase 2 | Concurrent velocity estimator, tracking-gated curricula | `p2_run5` base policy |
| Phase 3 S1-S3 | Energy, stairs, stair stepping, TorchScript export | Stair climber `model_7299` (submitted, later replaced) |
| S4 | Mirror-symmetric actor, yaw-moment DR | Method later used by Manit and us |
| S5 / 5b | Clock-free bound, sprint lane 3.5-6 m/s | Legs propel past 3.44 m/s |
| 5e / Sprint | Evaluator wheel contact, wheel-braking penalty | 100 m in \~19.4 s |
| Course / Turn / Robust runs | Per-tile target caps, slow-to-turn budget, 12-riser stairs, dash lane | Finishes the obstacle course at 1 / 3 / 5 m/s |
| **Checkpoint soup** | Mean of 13500 + 14799 + 17000 | **18.25 s (5.48 avg, 6.07 top)**; better than any parent (19.4-19.6 s) |

**What failed**

- **Official eval:** fell and self-collided. Falls came with 10 kg at a corner COM during a yaw reversal at 4 m/s; tiny thigh-trunk and wheel-wheel contacts counted.
- **Not real tracking:** it rolls up to 3 m/s, then runs \~5.9 m/s for any command ≥ 3.5. `sprint_speed` paid raw speed, and the 6 m/s ceiling was self-imposed.
- **TG teacher / clock teacher → student distillation (5c / 5d):** reverted.
- **Phase4-Track / Track2 (13-14 Nov):** a cap earned from 6 to 9 m/s. Found that "left the world" episodes were being counted as falls, and that same-side axles came within 0.12 m (self-contact). No result was committed.

`soumil` (5 Nov) holds only the shared Phase 2-3 building blocks: rewards, DR, stair-hills terrain.

## Umang: `umang-x-rith` (16 Nov), `umang-old`, `umang`

Umang's line is obstacle crossing. stab2 `model_2500` finishes the full mixed course at 2.5-4.0 m/s and runs 100 m in 17.84 s. His last stage was implemented on 16 Nov and never trained.

- **`umang-old` (V2-Mid `model_1200`):** VPIES with a speed curriculum on curb rings and blocks of 2-14 cm. Kept as the reference checkpoint. Continuing training gave nothing; it got stuck on blocks with splayed hips.
- **`highspeed_stride_stability` → `stability2`:** face-contact lift (stall gate 0.5·|cmd|, max 1.5), stalled-body lift, blocks to 20 cm. **`model_2500` finishes the course at all four speeds, 100 m in 17.84 s at 6.5 m/s, 19.84 s at 6.0 with 10 kg.**
- **`stability3`:** obstacle cap 3.0 → 4.5 m/s gated on terrain level, impact-gated face lift. The cap rose while block / curb falls rose to 31-45 %: ❌ gating on level alone is not safe.
- **`highspeed_stride_robust` (16 Nov, not trained):** evaluator wheel contact, self-contact termination plus a predictive clearance loss, `thigh_stroke_share`, payload / push lanes, fall-gated curricula.
- **`umang`:** the scattered-blocks terrain generator, merged into `main` / `rith` (PR #8).

Lessons: reward terms gated on a stall bar trained at 1 m/s barely fire at 3 m/s (face lift \~0.001 per episode). Gate obstacle terms relative to the command.

## Across the team: proven vs dead ends

At least two branches agree on each of these. Techniques marked proven gave a measured gain; dead ends were tried at least twice and failed.

**Proven**

| Technique | Evidence |
| --- | --- |
| Evaluator wheel contact in training (condim 6, rolling resistance) | Ours, Manit (p13), Soumil, Arpit: closes a \~1 m/s train-vs-eval gap |
| Leg stroke reward (`stance_stroke`) for speed past 3.44 m/s | Ours (4.8 → 7.7), Manit p13 (+1 m/s) |
| Mirror-equivariant actor or mirror loss | Ours (first 23/23), Soumil, Manit p8m, Arpit (loss 0.3) |
| Velocity estimator inside the JIT | Every branch; vx R² 0.98 |
| 12-frame history is enough | Our probe (+0.05 at most for 50 frames); Arpit's phase estimator (12 = 30) |
| Std projection after each update (not the clamp) | Deva, Arpit, Manit p13 |
| Self-collision as termination + leg-pair clearance | Arpit LegClear (92 → 97), Deva, Manit p13 |
| CaT for joint stops and tilt, with a small cap (≤ 0.05) | Ours, Manit (larger CaT stalls at 2-3.5 m/s) |
| Per-terrain speed caps with fall-gated exams (Wilson bound, mean-action exams) | Arpit, Manit, Deva |
| Gait from a reference, then relaxed | Manit p8 (steadiest model, 0/70 falls) |
| Whole-robot payload model (±7 / ±7 / +14 cm) | Ours, Deva Phase 4, Arpit Stride |
| Teacher anchor during robustness stages | Ours (+0.20 m/s) |
| Select checkpoints by dense sweeps; Deva's sweep as the gate | Ours, Arpit, Manit; the only eval that matched the official result |

**Dead ends**

| Tried | Where | Outcome |
| --- | --- | --- |
| Teacher-student distillation | Manit P4, Soumil 5c / 5d | Student never beats the teacher; 3 stages per round |
| Clock / CPG rewards the blind actor cannot see | Arpit\_RL E5, Soumil TG | Collapse or reverted |
| Reward tweaks inside one gait basin | Ours (Robust4 / 5), Arpit post-35900 | \~8 runs, no gain |
| Raw-speed rewards (`sprint_speed`) | Soumil | No tracking: 5.9 m/s for any command ≥ 3.5 |
| Lowering the deploy limit to hide failures | Ours, Soumil | Failures move, they don't vanish |
| Very low friction floors (μ < 0.3) | Deva, ours | Commands out of reach; caps collapse |
| MoE over a single MLP | Arpit | Never shown to beat M0 / M0L |
| Model soups | Ours (no gain); Soumil (+1.2 s) | Mixed |

**Shared open problems**

- **Gait vs hardware:** fast policies all fly. Ours shows no wheel down 60 % of the time, Deva's 42 %, Arpit's trot 72 % above 4.2 m/s. The judge wants stance and posture; the trajectory optimisation says the optimum above 5.5 m/s has flight.
- **Steering under off-centre payload:** our C circling, Deva's corner-payload rollovers, Arpit's +31-46° drift.
- **Speed plateaus:** Arpit at 5.5, Deva and Manit at 5-5.8, ours at 7.7 m/s.
- **10 cm step / blocks at speed:** Manit p13 0/3 on the step, ours \~4 % falls on blocks, Arpit `steps_fast` 20.
- **Margins** were measured against a linear motor curve; the measured curve is 2-4× stronger at speed, so every margin needs re-measuring.

## Branch inventory

All 17 remote branches, newest first. Commits are counted ahead of `main` (6 Nov).

| Branch | Owner | Last commit | Ahead | Content |
| --- | --- | --- | --- | --- |
| `deva-split-arch` | Deva | 22 Nov | 62 | Split-head VPIES, scenario sweep scripts, architecture doc |
| `rith-run` | Us | 22 Nov | 65 | Stride3 line → Robust3 (submitted), estimator probe, payload head, measured curve |
| `manit` | Manit | 22 Nov | 17 | Phases 4-13, p8 / p10 / p13 model cards and checkpoints |
| `Arpit_MoE` | Arpit | 22 Nov | 45 | MoE 35900 (submitted), trajectory optimisation, RSI / imitation stages |
| `umang-x-rith` | Umang | 16 Nov | 14 | stride\_stability 1-3, stride\_robust |
| `deva` | Deva | 16 Nov | 42 | Wheel-feed-forward VPIES phases 1-4 |
| `soumil_old` | Soumil | 14 Nov | 27 | Phase 3 stages, soup submission, Phase4-Track |
| `tg-teacher-wip` | Soumil | 9 Nov | 55 | TG teacher, Course / Turn / Robust runs, research notes |
| `Arpit_RL` | Arpit | 7 Nov | 5 | CPG E0-E6 (results pending) |
| `umang-old` / `-backup` | Umang | 6 Nov | 9 / 15 | V2-Mid `model_1200` |
| `umang`, `rith`, `deva-combine-…` | — | 6 Nov | 0-2 | Terrain generator; small merges |
| `soumil` | Soumil | 5 Nov | 5 | Phase 2-3 building blocks |
| `main` | Deva | 6 Nov | 0 | Baseline + observation guard |

Sources: each branch's `CHANGES.md`, model cards (`submission/MODEL_CARD.md`, `runs/*/model_card.md`), `MOE_IMPLEMENTATION_REPORT.md`, `CPG_IMPLEMENTATION_REPORT.md`, `docs/split_vpies_architecture.md`, `SESSION_HANDOFF.md`, `docs/judge_discord.md`, `docs/doc.md` §60, and commit messages.

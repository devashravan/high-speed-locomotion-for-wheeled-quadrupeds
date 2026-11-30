# Phase 7 plan: stability first, then speed, then cost of transport

## 0. What happened on the leaderboard (fix this before anything else)

The last submission scored **0.53 m/s** (we dropped from 2nd to 16th) because its `deploy.yaml` had
`twist_command.lin_vel_x: [-0.5, 0.5]`.

- **Root cause:** `xterra_loco/deploy/mjlab_writer.py` writes the command box as it was at the *start*
  of training. Every Phase 5/6 run's `params/deploy.yaml` has `[-0.5, 0.5]`, including
  `p6b_student_ft/4.56m:s/deploy.yaml`. Phase 5's `submission/deploy.yaml` was patched to `[-1, 4]` by hand
  (see `submission/MODEL_CARD.md`), and that patch was not repeated.
- **What it tells us:** the evaluator commands the **top of `lin_vel_x`** as full stick. So whatever we
  put there is what the robot gets on *every* terrain, obstacles included.
- **Fixes (done):**
  1. `mjlab_writer._trained_lin_vel_x` writes the curriculum's configured ceiling (`x_max`, or the largest of
     `x_max_by_terrain`), not the starting box. `XT_DEPLOY_VX_MAX=<v>` overrides it.
  2. `scripts/make_submission.py --ckpt <run>/model_N.pt --vx-max <v>` builds `submission/`. `--vx-max` is
     required, and the script prints the cap the curriculum had earned at that checkpoint.
  3. `scripts/check_submission.py [folder] [--expect-vx v] [--ref-deploy run/params/deploy.yaml]` fails when
     `lin_vel_x[1]` < 1 m/s, when it differs from the intended value, when the descriptor comes from another run,
     or when `final.pt` does not load and run. **Run it before every upload.**
  4. Always run the full eval with the exact `submission/deploy.yaml` being uploaded, never with a `--vmax`
     override.

## 1. What the leaderboard tells us

- 23 teams, 10 above 5 m/s, but **only 5 qualified**, and only one of the >5 m/s teams (6.21 m/s) had zero falls.
- So qualification is a **stability gate** (no fall in any evaluation scene). Speed only ranks teams that pass it.
- We don't know whether "max velocity" is instantaneous or a distance average. Train and report for
  **distance-averaged speed over ~50-100 m**: it is the harder metric, and a policy that is good at it
  is also good at the instantaneous one.
- Our policy fell on a "sweep"-type scene. That is one of:
  (a) a command sweep (vx ramped 0→max→0, or wz/vy swept sinusoidally at speed);
  (b) a physical sweeper (a moving bar or lateral push).
  Our battery tests neither (only `slalom_fast` with square-wave wz), so we add both (section 6).

## 2. Diagnosis: why the current pipeline is fragile

| Current (Phase 4–6b) | Problem for a stability gate |
|---|---|
| Privileged teacher → DAgger student → PPO fine-tune | Three stages, each with a gap. The student always falls more than the teacher, and the fine-tune drifts (we needed fall-adaptive BC to hold it). |
| **Per-cell speed caps: hard terrain is commanded slower in training** | **The evaluator commands full stick everywhere.** The robot never trained on "5 m/s command on 10 cm blocks", so the eval is out of distribution exactly where it falls. |
| Exam raises a cap at < 6–8 % falls | 6 % falls per episode is far too many for "zero falls across the eval". The target should be < 1 %. |
| 6 terrain columns × 20 rows, one terrain type per tile | The eval course is probably mixed: transitions (flat→blocks at speed, slope→rough) are the hardest blind case, and we never train them. |
| Stability = many penalties (orientation, ang_vel, …) traded against speed rewards | Falls are a soft cost, so PPO will trade them for speed. |
| Battery weights: speed 25, stability 15 | It does not rank policies the way the leaderboard does (gate first). |

## 3. Framework: replace teacher–student with a single-stage estimator policy

**Recommended core: single-stage asymmetric PPO + history encoder with an explicit and an implicit
latent.** This combines DreamWaQ, HIM, SLR and the contrastive history-aware wheel-legged paper
from the team literature review. We already have half of it: Phase 2/3's `EstimatorMLPModel` (IROS
2025, the IROS 2025 paper), which was our best-placing lineage.

```
proprio history (H=24..50) ─► encoder (1D-conv/TCN or GRU, MUJICA) ─┬─► v̂ (vx,vy,vz)  explicit, MSE to sim truth
                                                                     ├─► ẑ_ext (force/payload)  cosine temporal-consistency loss
                                                                     └─► ẑ_terrain  contrastive (HIM/prototype) vs. next-state
actor( obs_t , v̂ , ẑ ) ──► 16 actions                     critic( obs_t + privileged: heights, friction, wrench, contacts )
```

Why: one stage, trained directly on the deployed observation. The actor itself experiences every
fall during PPO (no distillation gap), and the critic still gets privileged information.

- **Contrastive terrain latent (HIM / prototypical):** the target is the encoded *next* state, so the latent
  learns "what the ground is doing to me" (bump, slip, step edge) without a height map. This is what blind robots
  need to react at speed.
- **Velocity estimator:** keep it. Accurate v̂ is what lets the policy notice "I'm slowing because of an
  obstacle" against "I'm slipping".
- **Bootstrapping (DreamWaQ AdaBoot):** feed the actor a mix of true and estimated latents early on, and
  anneal to estimated-only, so the actor learns robustness to estimator error.

**Add-on A: CaT (constraints as terminations).** Turn the hard safety rules into stochastic termination
probabilities that cut future return, instead of penalties PPO can trade against:
base or thigh contact, |roll| > 0.6 rad, |pitch| > 0.6 rad, torque > the motor envelope, joint-limit violations,
base height < threshold. This is the most direct lever on the "no fall" gate, and it lets us remove
several hand-tuned penalties.

**Add-on B: sparse mixture-of-experts actor (Armaan's MoE paper, ATRos).** Use 3–4 experts with a top-k
gate on (v̂, ẑ): *roll* (efficient wheeling on flat ground), *step* (leg-assisted over obstacles/stairs),
*leg-push sprint* (> 4 m/s), and *recover* (after a perturbation). This gives the "adaptive gait mixture"
without a clock and removes the gradient conflict between "roll smoothly" and "step over things". Add it
after the core works; it is an architecture swap with the same env.

**Add-on C: motor operating region (Arpita 2025, actuator-constrained RL).** Clip torque to the real
torque–speed curve (the wheels top out at 45 rad/s ≈ 3.9 m/s), and penalise the policy for commanding outside it.
This protects sim2real and stops the policy from relying on torque it doesn't have at top speed.

Keep the teacher–student code. If the single-stage policy plateaus on terrain level, a teacher can still
provide a BC prior. But it should not be the default path.

## 4. Speed curriculum: "full stick means go as fast as is safe"

The central change: **decouple the command from the target speed.**

```
cmd_x  ~ sampled up to the GLOBAL deploy max on every terrain (incl. 25 % of episodes at exactly full stick)
v_safe = grid[terrain, difficulty]          # Phase 6 per-cell cap, now a reward target, not a command cap
v_tgt  = min(cmd_x, v_safe)
track  = exp(-(v_x - v_tgt)^2 / σ²)          # nothing for exceeding v_safe on hard cells
```

- The robot learns to brake itself on rough ground and in transitions, and to accelerate again after them,
  from proprioception alone (the critic knows `v_safe`; the actor has to infer it). This is the "speed adaptive to
  terrain" behaviour, and it matches how the evaluator drives the robot.
- **Adaptive command scheduling ("Extending the Speed Limit"):** raise `v_safe` per cell only when
  the cell's fall rate over 200 episodes is **< 1 %** and tracking error < abs_up. Drop it at once on > 3 % falls.
- **Gating the global cap:** the flat cap may rise only while **every** cell's fall rate is < 1 %. Stability
  leads and speed follows.
- **Acceleration lanes:** 15 % standing-start dashes (keep), 10 % "dash into obstacle" (full stick on flat, then a
  block field 10–30 m ahead), 10 % "stop from speed" (full stick → 0).
- **Command sweeps** (the scene we failed): 15 % of episodes get continuous sweeps: vx ramp 0→max→0 over 6–10 s,
  sinusoidal wz (0.2–0.8 Hz, amplitude up to wz_max) at speed, and vy sweeps at moderate vx.

## 5. Training environment: harder, more mixed, more rows

Increase from 20 rows to **30 rows** (rows 0–19 keep the current difficulty mapping, and rows 20–29 extend it
past 1.0), and add these columns:

| New column | Range (easy → hard) | Why |
|---|---|---|
| `mixed_course` | 24 m tile of 3–5 random segments: flat, rough, blocks, slope, step | Transitions at speed: most likely the eval's obstacle course |
| `obstacles_tall` | blocks 5 → 18 cm, density ×2 | The current 2–10 cm range is mild for "hard" evals |
| `step_up_down` | single steps 4 → 16 cm, up and down | A wheel hitting an edge at speed is the classic blind fall |
| `low_friction` | flat/rough patches μ 0.15 → 0.4 in a μ 0.8 tile | Slip at speed and patch transitions |
| `waves` / `rails` | sinusoidal 2 → 12 cm; lateral bars 3 → 10 cm | Pitch oscillation and the "sweep across ridges" type |
| `gaps` / `stepping` | gaps 5 → 30 cm | Forces leg use: the ATRos "legs when needed" behaviour |
| `stairs` | keep, 6 → 18 cm risers, 1 m/s | Keep |

**Disturbances ("sweeper" robustness):**
- Lateral and longitudinal pushes at speed: 0–300 N for 0.1–0.3 s, plus velocity kicks of ±1 m/s, applied mid-turn as well.
- A **moving sweeper bar**: a kinematic body crossing the lane at shin height, on 5 % of envs (if mjlab allows kinematic
  mocap bodies; otherwise approximate with an impulse at the contact).
- Payload 0–5 kg, COM shift ±5 cm, motor strength 0.8–1.2, Kp/Kd ±20 %, action latency 0–20 ms, friction 0.2–1.5,
  restitution, and observation noise as in deploy.yaml.

**Terrain promotion:** promote only on (distance ≥ 0.8 × v_tgt × T) **and no fall**. Demote on a fall. A robot
that survives by crawling does not move up, and one that is fast but falls does not either.

## 6. Rewards

| Group | Term | Notes |
|---|---|---|
| Task | `track_lin_vel(v_tgt)`, `track_ang_vel` | v_tgt from section 4 |
| Speed | `beyond_roll_speed_linear` (keep) | only on cells where `v_safe` > 3.2 m/s |
| Stability | CaT terminations (3A); `ang_vel_xy`, `flat_orientation` scaled with speed (keep B4) | |
| Stability | **lateral load-transfer ratio** LTR = (F_left − F_right)/ΣF, penalise above 0.7 | From "Racing a Wheeled Quadruped": predicts rollover in fast turns and sweeps |
| Stability | support-margin / base-height-variance, foot slip velocity at contact | |
| Efficiency | **CoT** = Σ|τ·q̇| / (m g |v_x|), on smoothly (gate at v > 0.3 m/s) | Our CoT score is 28/100: the weakest category |
| Efficiency | wheel-mode bonus on flat (all four wheels in contact, low leg joint velocity) | ATRos/energy-aware gait selection: roll when you can, step when you must |
| Gait | `adaptive_gait` (keep, timing-free) | let the MoE gate pick |
| Smoothness | action rate, joint acc, lateral hip deviation (wheel-legged paper) | lateral hip deviation keeps the stance wide at speed |

Remove or shrink terms that CaT now covers (orientation and height hard limits, base-contact penalty).

## 7. Evaluation: stability-first battery

Change `scripts/custom_eval_dhav1w.py` to rank the way the leaderboard does:

1. **Qualification gate:** 0 falls over every scenario × **10 seeds** with deploy-yaml noise and DR on.
   One fall means NOT QUALIFIED, printed at the top.
2. **Speed (qualified only):** report both max instantaneous speed (0.5 s window) and distance-average over 50 m and 100 m.
3. **CoT** at 1.5 m/s and at the cruise speed.

New scenarios (all at the deploy full stick unless stated):

| Scenario | Tests |
|---|---|
| `sweep_vx` | vx 0 → max → 0 → max ramps, 3 cycles |
| `sweep_wz_sine` | full stick + wz sine 0.25 / 0.5 / 1 Hz |
| `sweep_vy` | vx 0.5 max + vy sine |
| `sweeper_bar` / `push_at_speed` | lateral push of 150 / 250 / 350 N during a turn at max speed |
| `course_mixed_full_stick` | 100 m: flat → rough → blocks 10 cm → slope 15° → steps 10 cm → flat, never slowing the command |
| `step_hit_full_stick` | a single 8 / 12 / 15 cm step at full stick |
| `low_mu_patch` | μ 0.2 patch in a straight and in a turn |
| `stop_from_max` | full stick → 0, check no pitch-over |
| `latency_20ms`, `motor_0.8` | sim2real stress |
| `long_run_5min` | random command stream with mixed terrain, catching rare falls |

Pass criteria for submitting: **qualified on 10/10 seeds**. Only then compare speed.

## 8. Order of work (compute about 1 GPU-day per stage)

| Step | What | Done when |
|---|---|---|
| 7.0 | Deploy writer fix + `check_submission.py` + resubmit the best existing policy with a correct `lin_vel_x` (Phase 5 FT at 4.0, or 6b FT at its best `--vmax`), chosen by the new gate | back on the board with a non-zero speed |
| 7.1 | New eval battery (section 7); score Phase 3 / 5 / 6b on it | baseline table showing which scenes each one fails |
| 7.2 | New terrain columns + disturbances + promotion rule | test env builds; terrain level curves look sane |
| 7.3 | Single-stage estimator + contrastive latent + CaT, full-stick commands with `v_safe` targets | flat ≥ 4 m/s, gate passes on the new battery |
| 7.4 | Raise caps under the < 1 % fall rule; add CoT + wheel-mode terms | CoT score up, gate still passes |
| 7.5 | MoE actor (optional), fine-tune from 7.4 | > 5 m/s distance-average and still qualified |

Ablate one thing at a time against 7.1's baseline, always on the full battery with 10 seeds.

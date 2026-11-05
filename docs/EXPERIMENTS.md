# What we tried: master summary

Team record of every experiment on the xTerra DHAV-Hy high-speed task, as of
**5 Nov 2026**. Branch heads covered:

| Branch | Head |
|---|---|
| `main` | `d0e241a` |
| `soumil` | `410a0d1` |
| `umang` | `acb9346` |
| `manit` | `0cf2df6` |
| `rith` | this commit |

Each section links to the detailed doc; this page holds the results and lessons.

---

## 1. Where we stand

| | Top speed | Source |
|---|---|---|
| **Our submission**: Soumil `model_7299` (Phase 3, Stage 3) | **3.7 m/s, 2nd place** | xTerra public leaderboard |
| Leading team | 5.15 m/s | leaderboard |
| xTerra's own baseline | 5.54 m/s | leaderboard |

Our policy is at the wheel ceiling (≈ 3.3 m/s, see §7) plus ~0.5 m/s of leg
assist. The 5+ m/s policies **run on their legs**; Soumil's Stage 5 and the
Phase 4 work on `manit` are the current attempts at that.

**Submission rules changed (xTerra sync `d0e241a`, README §1):**

- `final.pt` must now be **TorchScript**, plus `final_weights.pt` (the raw
  checkpoint), `deploy.yaml`, `agent.yaml` and `MODEL_CARD.md`.
- Use `scripts/export_final.py <model_N.pt>`, then `--check`. It only rebuilds
  the stock MLP; non-MLP actors export their own TorchScript.
- `train.py` now exits if the policy rate isn't 50 Hz. `sim2sim` exits if
  `deploy.yaml` is missing.

## 2. Scoreboard: every checkpoint we evaluated

Unless marked, rows use `scripts/leaderboard_eval_dhav1w.py`: MuJoCo, xTerra's
loader and DC-motor model, and a 23-scenario stability gate. It read 3.80 m/s
for the model the leaderboard measured at 3.7, so it reads ~3% high.

| Checkpoint | Owner / idea | Top speed | 100 m | Stability gate | 10 kg dash | Self-contacts | Sim score |
|---|---|---|---|---|---|---|---|
| **`model_7299`** | Soumil, Phase 3 Stage 3 | **3.80** | **27.2 s** | **PASS 23/23** | ✅ 29.3 s | 0 | **82.4** |
| `model_7800`* | Soumil, Stage 4 (mirror actor) | 3.68 at a 4.0 cmd | n/a | n/a | n/a | n/a | n/a |
| `model_1200` (umang2), `--vmax 4` | Umang, VPIES v2 | 3.09 | 32.9 s | PASS 23/23 | ✅ 33.5 s | 0 | 69.5 |
| `model_1800` (umang) | Umang, VPIES v1 | 3.06 | 33.3 s | FAIL 22/23 | ❌ falls at 90 m | 34 | 0 (68.4 ungated) |
| `model_2499` (B, RPCUniform) | Rith, RPC uniform arm | 3.22 | 31.9 s | FAIL 18/23 | ❌ falls at 4 s | 923 | 0 (65.7) |
| `model_2400` (gait run) | Rith, energy-shaped gait | 3.19 | 33.4 s | n/a (speed suite only) | ✅ | 0 | n/a |
| `model_2999` (gait run) | Rith, energy-shaped gait | 2.86 | DNF | FAIL 17/23 | ✅ | 369,530 | 0 (56.3) |
| `submission/final.pt` (old) | xTerra starter example | 0.50 (capped) | 202 s | FAIL 20/22 | ✅ | 0 | 0 (43.9) |

Speeds are m/s, top speed is a 1 s average, and "100 m" is from standing. In the
Sim score column, the number in brackets is the score before the stability gate
zeroes it.

\* Soumil's own sim2sim measurement, not our eval. `model_7800` also has no yaw
drift, climbs 8/8 stairs and finishes the obstacle course.

Results: `analysis/leaderboard/<label>/scorecard.md` (gitignored, on Rith's machine).

---

## 3. Rith (branch `rith`)

### 3.1 Dual-history actor + speed curriculum (1–2 Nov)

Detail: [changes_rith.md](changes_rith.md)

| Exp | What | Result |
|---|---|---|
| 0 | xTerra's `final.pt` | ~0.98 m/s at a 1 m/s command, no falls; eval pipeline confirmed |
| 1 | Dual-history v1 + two-stage curriculum | ❌ fell at spawn: bump height 10× too high, and the estimator optimiser updated PPO's encoders. Both fixed |
| 2 | A (MLP) vs C1 (dual-history v2) vs C2 (+ obs normalisation) | A ≈ C1 (~1.0–1.1 m/s); C2 failed. **Found the speed cap stuck at 0.5 m/s**: promotion needs 12 m, an episode allows 7 m |
| 3 | Tracking-gated speed curriculum, MLP (`st_A`) | cap 0.5 → 2.2 m/s by iteration 2000; survival fell 93% → 79% at the end |
| 4 | Same curriculum with dual-history v2 (`st_C1`) | slightly ahead of A at iteration 800; final result not recorded |

### 3.2 Six single-change ablations (3 Nov)

Detail: [ablations.md](ablations.md)

The plan: A1 no motor curve, A2 estimator, A3 rolling penalties, A4 brief-sized
domain randomisation, A5 speed curriculum, A6 constraints as terminations. Each
was to change one item vs xTerra's baseline.

What actually ran:

- the baseline to 1300 iterations;
- A1 to 100 iterations;
- A5 to 2000 iterations. **It collapsed.** The cause was found later: the world-z
  `base_height` bug (§3.3).

The other ablations never ran, and no results table was filled in. **Code removed 5 Nov.**

### 3.3 Reward-predicted curriculum: AttnWalk A / B / C (4 Nov)

Detail: [reward_predicted_curriculum.md](reward_predicted_curriculum.md),
[rpc_curriculum_experiment_results.md](rpc_curriculum_experiment_results.md)

Three curricula, identical otherwise, each 2500 iterations from scratch:

- **A:** tracking-gated speed cap;
- **B:** uniform sampling over 5000 tasks;
- **C:** the AttnWalk GRU reward predictor choosing tasks.

| Finding | |
|---|---|
| ❌ AttnWalk did not beat the simple curricula | All three reach ~3.1–3.2 m/s; C learned to avoid hard yaw tasks |
| ✅ **`base_height` above terrain** (+ Umang's penalty caps) | Stopped every collapse |
| B steadiest | Later FAIL 18/23 in the leaderboard eval (standing push, curbs, blocks, 10 kg dash, self-collision) |

**Code removed 5 Nov.**

### 3.4 Energy-shaped gait, warm start from B (4–5 Nov)

Detail: [rpc_gait_experiment.md](rpc_gait_experiment.md)

The run added an energy penalty Σ|τq̇|, a survival bonus above 3.2 m/s,
relaxed wheel-air / joint penalties above 3.2 m/s, and 45% dash commands up to
4.2 m/s, for 3000 iterations.

**Result ❌:**

- TensorBoard `vx_p90` rose 3.38 → 3.64, but MuJoCo saturated at ~3.0 m/s.
  The wheels slowed (32 vs 38 rad/s) and the legs gave no thrust.
- `model_2999` pressed the FR thigh into the trunk. Self-collision is off in this
  training, so it cost nothing there. The contact gave a −0.2 rad/s yaw bias,
  and the robot circled off in the dash (DNF).

**Code removed 5 Nov.**

### 3.5 Tooling and analysis (kept)

- **`scripts/leaderboard_eval_dhav1w.py`** + `tests/leaderboard/` (26 tests): the
  proxy leaderboard. Detail: [leaderboard_eval.md](leaderboard_eval.md).
- **Theoretical speed limits:** [theoretical_speed_limit.md](theoretical_speed_limit.md); see §7.

---

## 4. Umang (branch `umang`)

Detail: [changes_umang.md](changes_umang.md) (commits up to `e8ea289`), plus
`SESSION_HANDOFF.md` on his branch (measured results).

### Code

| Commit | Change |
|---|---|
| `e7fa9bf` | **VPIES actor** (Ma et al., RA-L 2026): 50-frame history, short and long (Conv1d) encoders, velocity estimator, privileged scaffold latent with S-KL β; exported as TorchScript `model_N_jit.pt` |
| `c969747` | Tracking-gated speed cap on held at-cap dash episodes; terrain promotion on progress along the command; per-command reward width |
| `4877124` | **Shared Phase1 fixes**: `base_height` above terrain, penalty caps. The fix that ended the collapses for everyone |
| `03ec01e` | NaN observation guard; continuous course eval (`eval_course_dhav1w.py`) |
| `3d86794` | Batch A (`-V2`): progress clip 1.05×cmd, flat-only abs-error speed gate, terrain levels kept on resume, `fell_over` 70°, ramped linear yaw term |
| `e8ea289` | Batch B (`-V2-Hard`): curb-ring and scattered-block terrains, drop column removed, face-contact lift reward |
| `aff362b` | `-V2-Step`: 6–14 cm obstacles, lift 1.0, `body_lift_when_stalled`, hop metrics |
| `247de41` | `-V2-Mid`: mixed terrain (flat 0.35, 2–14 cm obstacles), lift 0.6, stricter body lift, hip deviation −0.25, cap starts at 2.0 |
| `4cfaee6` | Batch C (`-V2-Yaw`): heading-hold reward, balanced turn/straight lanes, ramped yaw, yaw curriculum per direction, vy ±0.3, cap 3.0 gated on heading-hold |
| `acb9346` | `-V2-Mid2`: hip abduction −0.5, off-direction −1.0, 240-episode speed exams, cap 3.0, `two_plus_airborne` metric |

### Measured (his handoff)

- **Ablation m2–m4:**
  - MLP + tracking curriculum: cap stuck at 0.5, overspeed exploit.
  - **VPIES + tracking curriculum: best, cap 2.0.**
  - VPIES + xTerra curriculum: cap ≤ 1.0.
- **Batch A vs control:** cap 2.25 vs 2.00, at-cap tracking 0.89 vs 0.77, at the
  same falls. **Batch A wins.**
- **Batch B:** cap 2.59, but the obstacles stayed ≤ ~8.5 cm (below the wheel
  radius), so stepping was never actually required. Hence V2-Step and V2-Mid.
- **Our eval:** `model_1800` 3.06 m/s (FAIL 22/23); `model_1200` 3.09 m/s (PASS 23/23).
  Both drive on the wheels only, with no sideways motion.

Open: his `deploy.yaml` speed caps were stale (3.0, then 2.0 m/s), costing up to
~17 s on the 100 m.

---

## 5. Soumil (branch `soumil`)

Detail: [changes_soumil.md](changes_soumil.md). The branch's `CHANGES.md` is
newer: it renumbers the Phase 3 stages and adds Stages 4–5.

### Phase 2: `model_3500` (`runs/p2_run5`)

- **Concurrent velocity estimator** (Zhou et al., IROS 2025): MLP 324→256→128→3
  on the actor history minus commands, detached into a 363-input actor.
  Std cap 0.6, entropy 0.005.
- **Tracking-gated speed cap** 0.5 → 4.0 m/s.
- **Terrain promotion** on commanded net displacement.
- `fell_over` 70°, 30 s episodes, lateral ±0.5, axis-only and probe lanes.
- `base_height` above terrain; cliffs replaced by 2–10 cm obstacles.
- Tooling fixes to xTerra's scripts (sim2sim crashes, Windows encoding,
  `deploy.yaml` range, curriculum resume).
- Result: ~3.55 m/s, 250 N push OK. No 8–10 cm steps, no sideways motion.

### Phase 3 (stages are cumulative, each resumed from the last)

| Stage | Run → model | Change | Result |
|---|---|---|---|
| 1 | `p3_s1d` → 4299 | Progress clip 1.05×cmd; mechanical-CoT penalty; sideways-only wheel scrub; torque-rate and joint-limit penalties; PS envelope (push, COM ±7 / +14 cm); friction per terrain; wheel delay; abs-error speed gate | A full-slip penalty killed the leg push (3.69 → 3.08 m/s), so scrub is sideways only |
| 2 | `p3_s2` → 5800 | **Stair-hill terrain** (1–11 cm risers); energy as a **bounded bonus** `K_track·exp(−CoT/0.4)` (a linear penalty is lowered by going slower); stepping rewards; **self-collision on**; PS push as a 150–250 N force; payload per episode | 12 steps of 8 cm, then stuck (a nose-up hop) |
| 3 | `p3_s3` → **7299** | **Riser flag** (training-only contact state): `riser_lift`, `riser_push`, `pair_double_lift`, `terrain_rise`, `heading_hold` | ✅ **Climbs 20 steps of 8 and 10 cm, with or without 10 kg**; obstacle course passes except the 60 cm drop; **submitted, 3.7 m/s**. Left yaw drift +0.086 rad/s in MuJoCo |
| 4 | `p3_s4m` → 7800 | **Mirror-symmetric actor**: μ(s) = ½[f(s) + M_a f(M_s s)], exactly left/right equivariant; ±1.5 N·m yaw-moment DR | ✅ Drift 14.6 m → ~0 m; 8/8 stairs; obstacle course finished; top 3.68 m/s, so 7299 stays submitted. A first attempt with a `stance_symmetry` penalty failed (drift flipped sign between checkpoints, lost stair climbing) |
| 5 | from 7800, **in progress** | **Speed stage**: cap 4 → 6 m/s; gait-blocking penalties scaled off by a command speed gate g (3.2 → 4.2 m/s); energy bonus off at speed; clock-free **`bound_gait`** reward (+0.5·g, flight free); `wheel_overspeed` penalty; `scripts/top_speed.py` probe | result not reported yet |
| 6–8 | not run | Sideways trot sync; wheel feed-forward (Yang et al. 2026, not to combine with stage 5); hardware polish | n/a |

**`runs/p3_s3/model_7299.pt` and its `params/` are now committed on `soumil`**,
so a proper warm start from 7299 is possible.

---

## 6. Manit (branch `manit`, `0cf2df6`, 5 Nov)

Detail: `docs/phase4_teacher_student.md` on his branch. **Phase 4: privileged
teacher → blind student**, on top of Soumil's Phase 3.

- **Teacher:** the Phase 3 head plus a 32-d latent z from privileged inputs:
  - the critic group (height scan, contacts);
  - payload / COM / inertia, wheel friction, external wrench.

  It warm-starts from 7299 with the z columns at zero, so at iteration 0 it is
  exactly 7299.
- **Student:** blind. ẑ comes from a temporal-conv encoder over 24 frames.
  It is stateless TorchScript, so the deploy contract holds (only `history`
  changes).
- **Training:**
  1. teacher PPO;
  2. student DAgger distillation (BC + latent regression, β 0.5 → 0);
  3. BC-regularised PPO fine-tune.
- **Left-right mirror augmentation** on every PPO minibatch.
- Status: code and offline tests only (`scripts/test_phase4_models.py`); no
  training results yet.

---

## 7. Physics limits

Detail: [theoretical_speed_limit.md](theoretical_speed_limit.md)

- **Wheels only:**
  - 40 rad/s free-spin spec → 3.44 m/s.
  - Under load in sim: 38.4 rad/s → 3.30 m/s hub, ~3.19 m/s body. B sits on this
    ceiling.
  - **Above 45 rad/s a grounded wheel is forced to brake** (Soumil, Stage 5):
    mjlab's DC-motor clip doesn't stop at zero torque, and the wheel target is
    clipped at ±45. So **skating on the wheels can't pass ~3.9 m/s**.
  - A free-rolling wheel transmits only τ/R of horizontal force, so legs can't
    push through it either.
- **Running:** the wheel is held in stance (full 14 N·m, up to ~163 N per
  wheel), the legs push, and flight phases reposition the swing pair. Estimated
  ~5.5–6.5 m/s, consistent with xTerra's 5.54.
- **Launch:** tip-back limits acceleration to ~7.7 m/s². Wheels-only 100 m ≈ 31.4 s.

---

## 8. What worked, what didn't

| ✅ Worked | ❌ Didn't |
|---|---|
| `base_height` above terrain + penalty caps (Umang `4877124`) | AttnWalk reward-predicted curriculum |
| Tracking-gated speed curriculum (everyone); Umang's Batch A gate | Terrain-level-driven speed cap (stuck at 0.5–1.0 m/s) |
| Progress capped at 1.05×cmd (overspeed exploit) | Energy penalty + relaxed gait penalties warm from B (Rith) |
| Velocity estimator (Soumil), VPIES (Umang) | Linear CoT penalty: lowered by going slower (Soumil Stage 1) |
| Energy as a bounded, tracking-gated bonus (Soumil Stage 2) | Full-slip wheel penalty: killed the leg push |
| **Self-collision on in training** (Soumil Stage 2) | `stance_symmetry` penalty for yaw drift (Soumil Stage 4, 1st try) |
| Riser flag + stair rewards (Soumil Stage 3): first stair climber | Observation normalisation (Rith C2) |
| **Mirror-symmetric actor** (Soumil Stage 4): yaw drift → 0 | Obstacles ≤ wheel radius: never forced stepping (Umang Batch B) |
| Replacing 2 m cliffs with 2–10 cm obstacles / curbs | Ablation programme (mostly never ran) |

## 9. Lessons

1. **Check the metric's units.** `base_height` in world z caused the collapses
   we blamed on PPO.
2. **The curriculum can be the bottleneck.** 12 m promotion vs 7 m reachable
   kept the speed cap at 0.5 m/s.
3. **Trap A: `deploy.yaml` is written at train start.** Fix its speed range
   before evaluating or submitting.
4. **TensorBoard ≠ MuJoCo.** Score every candidate with the leaderboard eval.
   Also note the MuJoCo-Warp vs MuJoCo difference: 7299 drifts in one and not
   the other.
5. **Self-collision must be on in training.** Without it, limbs park inside the
   trunk.
6. **Penalties that can be "paid" by slowing down will be.** Prefer bounded,
   tracking-multiplied bonuses.
7. **Build symmetry into the network rather than rewarding it**: the mirror
   actor worked where the penalty failed.
8. **Wheels cap at ~3.3 m/s and brake above 45 rad/s.** Everything faster is
   running on the legs.
9. **Warm starts refine, they don't change gait.** A new gait needs speed-gated
   rewards and exploration.
10. **A terrain only teaches a skill if it requires it.** Obstacles below the
    wheel radius never forced stepping.

## 10. Open directions

- **Running gait for 5+ m/s:** Soumil Stage 5 (bound gait, cap 6 m/s) is the
  live attempt. Score its checkpoints with `scripts/top_speed.py` and our
  leaderboard eval.
- **Phase 4 teacher–student (Manit):** first training run; check stairs, yaw
  and speed against 7299 and 7800.
- **Submission upkeep:** re-export with xTerra's new contract
  (`final.pt` TorchScript + `final_weights.pt`), and fix `deploy.yaml` ranges.
- **Ask xTerra:** how leaderboard "high speed" is measured (peak, 1 s or 100 m
  average), and the floor material / friction.

## 11. Where things are

| What | Where |
|---|---|
| Phase 2 / 3 code, runs `p2_run5`, `p3_s1d`, `p3_s3` (with `model_7299.pt`) | branch `soumil` |
| VPIES, Batch A/B/C, V2-Step/Mid/Mid2, course eval, `SESSION_HANDOFF.md` | branch `umang` |
| Phase 4 teacher–student | branch `manit` |
| xTerra syncs + Shravan's fixes (`export_final.py`, 50 Hz check) | `main` (also merged into `rith`) |
| Rith's removed experiment code (ablations, AttnWalk / RPC, gait) | `logs/_backup_experiments_2026-11-05/` (gitignored, Rith's machine) |
| Teammate checkpoints used in our evals | `logs/teammates/` (gitignored, Rith's machine) |
| Leaderboard eval script + tests | `scripts/leaderboard_eval_dhav1w.py`, `tests/leaderboard/` |
| Branch `Arpit_RL` | starter code only |

**Detailed docs in this folder:**

- [changes_rith.md](changes_rith.md): Rith 1–2 Nov experiments
- [ablations.md](ablations.md): ablation plan (code removed)
- [reward_predicted_curriculum.md](reward_predicted_curriculum.md): AttnWalk method (code removed)
- [rpc_curriculum_experiment_results.md](rpc_curriculum_experiment_results.md): A/B/C results
- [rpc_gait_experiment.md](rpc_gait_experiment.md): energy-shaped gait run (code removed)
- [changes_umang.md](changes_umang.md): Umang's branch up to Batch B
- [changes_soumil.md](changes_soumil.md): Soumil's branch, Phase 2 and early Phase 3
- [leaderboard_eval.md](leaderboard_eval.md): proxy leaderboard and all scorecards
- [theoretical_speed_limit.md](theoretical_speed_limit.md): physics limits
- [wheel_legged_rl_research.md](wheel_legged_rl_research.md): xTerra's reading list

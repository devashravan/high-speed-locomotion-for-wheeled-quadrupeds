# What we tried: master summary

Team record of every experiment on the xTerra DHAV-Hy high-speed task, as of
**5 Nov 2026**. Each section links to the detailed doc; this page holds the
results and lessons.

---

## 1. Where we stand

| | Top speed | Source |
|---|---|---|
| **Our submission**: Soumil `model_7299` (Phase 3, Stage 3) | **3.7 m/s** | xTerra public leaderboard |
| Leading team | 5.15 m/s | leaderboard |
| xTerra's own baseline | 5.54 m/s | leaderboard |

Our policy is near the wheel-only ceiling (≈ 3.3 m/s, see §6) plus ~0.5 m/s
from leg assist. The 5+ m/s policies use leg-driven gaits; that is the gap to
close.

## 2. Scoreboard: every checkpoint we evaluated

All rows use `scripts/leaderboard_eval_dhav1w.py`: MuJoCo, xTerra's loader and
DC-motor model, and a 23-scenario stability gate. It read 3.80 m/s for the
model the leaderboard measured at 3.7, so it reads ~3% high.

| Checkpoint | Owner / idea | Top speed | 100 m | Stability gate | 10 kg dash | Self-contacts | Sim score |
|---|---|---|---|---|---|---|---|
| **`model_7299`** | Soumil, Phase 3 (estimator + stairs + self-collision) | **3.80** | **27.2 s** | **PASS 23/23** | ✅ 29.3 s | 0 | **82.4** |
| `model_1200` (umang2), `--vmax 4` | Umang, VPIES v2 | 3.09 | 32.9 s | PASS 23/23 | ✅ 33.5 s | 0 | 69.5 |
| `model_1800` (umang) | Umang, VPIES v1 | 3.06 | 33.3 s | FAIL 22/23 | ❌ falls at 90 m | 34 | 0 (68.4 ungated) |
| `model_2499` (B, RPCUniform) | Rith, RPC uniform arm | 3.22 | 31.9 s | FAIL 18/23 | ❌ falls at 4 s | 923 | 0 (65.7) |
| `model_2400` (gait run) | Rith, energy-shaped gait | 3.19 | 33.4 s | n/a (speed suite only) | ✅ | 0 | n/a |
| `model_2999` (gait run) | Rith, energy-shaped gait | 2.86 | DNF | FAIL 17/23 | ✅ | 369,530 | 0 (56.3) |
| `submission/final.pt` | xTerra starter example | 0.50 (capped) | 202 s | FAIL 20/22 | ✅ | 0 | 0 (43.9) |

Speeds are m/s, top speed is a 1 s average, and "100 m" is from standing. In the
Sim score column, the number in brackets is the score before the stability gate
zeroes it.

Results: `analysis/leaderboard/<label>/scorecard.md` (gitignored, on Rith's machine).

---

## 3. Rith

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
- A5 to 2000 iterations. **It collapsed.** The cause was found later: `base_height`
  was measured in world z, so standing on raised terrain was penalised (§3.3).

The other ablations were never trained, and no results table was filled in.
**Code removed 5 Nov.**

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
| ✅ **Biggest win: the `base_height` bug** | Measuring height above the terrain (9-ray sensor, error cap 0.15 m), plus Umang's penalty caps, stopped every collapse |
| B steadiest | Later scored FAIL 18/23 in the leaderboard eval (standing push, curbs, blocks, 10 kg dash, self-collision) |
| Gaps in all arms | Yaw bias at speed, no 10 cm stairs, calf on its joint stop, wheels saturated |

**Code removed 5 Nov.**

### 3.4 Energy-shaped gait, warm start from B (4–5 Nov)

Detail: [rpc_gait_experiment.md](rpc_gait_experiment.md)

Following Fu et al. 2021 (gaits from an energy penalty), the run added:

- an energy penalty Σ|τq̇|;
- a survival bonus above 3.2 m/s;
- relaxed wheel-air / joint-position penalties above 3.2 m/s;
- 45% dash commands up to 4.2 m/s, for 3000 iterations.

**Result ❌:**

- TensorBoard `vx_p90` rose 3.38 → 3.64, but MuJoCo saturated at ~3.0 m/s
  (B: 3.20). The wheels slowed (32 vs 38 rad/s) and the legs moved without
  producing thrust.
- `model_2999` pressed the FR thigh into the trunk at speed. Self-collision is
  off in training, so this cost nothing there. The contact gave a −0.2 rad/s yaw
  bias, and the robot circled off in the dash (DNF).

**Code removed 5 Nov.**

### 3.5 Tooling and analysis (kept)

- **`scripts/leaderboard_eval_dhav1w.py`** + `tests/leaderboard/` (26 tests): the
  proxy leaderboard. Detail: [leaderboard_eval.md](leaderboard_eval.md).
- **Theoretical speed limits.** Detail: [theoretical_speed_limit.md](theoretical_speed_limit.md); see §6.

---

## 4. Umang (branch `umang`)

Detail: [changes_umang.md](changes_umang.md)

| Commit | Change | Outcome |
|---|---|---|
| `e7fa9bf` | **VPIES actor** (Ma et al., RA-L 2026): 50-frame history, short and long (Conv1d) encoders, velocity estimator, privileged scaffold latent with S-KL β schedule. Saved as TorchScript `model_N_jit.pt` | Works. `model_1800` 3.06 m/s, `model_1200` passes 23/23 |
| `c969747` | Tracking-gated speed cap on held at-cap dash episodes; terrain promotion on progress along the command; per-command reward width | Used by both of his evaluated runs |
| `4877124` | **Shared Phase1 fixes**: `base_height` above terrain (`base_height_scan`), penalty caps (`no_command_motion`, `soft_landing`, `lin_vel_z`, `ang_vel_xy`) | ✅ The fix that ended the collapses for everyone |
| `3d86794` | Batch A (`-V2`): progress capped at 1.05×cmd, flat-column-only speed decisions + abs-error gate, terrain levels saved on resume, `fell_over` 70°, linear yaw term | Overspeed exploit closed |
| `e8ea289` | Batch B (`-V2-Hard`): curb-ring and scattered-block terrains, drop column removed, lift-limb reward | Curbs and blocks pass in our eval |
| `03ec01e` | NaN observation guard; continuous course eval (`eval_course_dhav1w.py`) | Two VPIES runs had died from sensor NaNs |

Open: both of his `deploy.yaml` files cap `lin_vel_x` low (3.0, then 2.0 m/s),
which costs up to ~17 s on the 100 m. Speed saturates at ~3.07 m/s (wheels
only), and there is no sideways motion.

---

## 5. Soumil (branch `soumil`)

Detail: [changes_soumil.md](changes_soumil.md). The branch's `CHANGES.md` is
newer and includes Phase 3 Stages 2–5.

### Phase 2: `model_3500` (`runs/p2_run5`)

- **Concurrent velocity estimator** (Zhou et al., IROS 2025): MLP 324→256→128→3
  on the actor history minus commands, MSE to the true velocity, detached into a
  363-input actor. Own Adam, std cap 0.6, entropy 0.005.
- **Tracking-gated speed cap** 0.5 → 4.0 m/s (flat column, relative or absolute
  error and fall gates).
- **Terrain promotion** on the commanded net displacement (r ≥ 0.9).
- **Fixes and settings:**
  - `fell_over` at 70°;
  - 30 s episodes;
  - lateral ±0.5 m/s;
  - axis-only and probe lanes;
  - `base_height` above terrain;
  - drop cliffs replaced by 2–10 cm obstacles;
  - wheel friction from 0.25;
  - fewer pushes.
- **Tooling fixes:**
  - sim2sim crashes;
  - Windows encoding;
  - `deploy.yaml` speed range;
  - curriculum resume.
- Result: ~3.55 m/s, 250 N push OK, 10 cm bumps OK. Fails 8–10 cm steps, no
  sideways motion.

### Phase 3: `model_7299` (submitted, 3.7 m/s)

Stages are cumulative; 7299 = Stage 3, warm-started 3500 → 4299 → 5800 → 7299.

| Stage | Change |
|---|---|
| 1 | Progress capped at 1.05×cmd; **energy** = mechanical CoT Σmax(0, τq̇)/(m g v_cmd); sideways wheel-scrub penalty; torque-rate and joint-limit penalties; push ±1.1 m/s; COM ±7 cm, +14 cm; wheel friction per terrain; wheel delay 1–4 steps; abs-error speed gate |
| 2 | 1–11 cm step column; lift-limb-on-face-contact reward; stall relaxation of the wheel-air penalty; **self-collision on** |
| 3 | Lateral trot-sync reward; contact penalties relaxed under lateral commands; stair stepping. **First checkpoint that climbs stairs** |
| 4 | Wheel feed-forward from commands (Yang et al. 2026), α ramp 0 → 1 |
| 5 | Hardware polish: entropy 0.001, std cap 0.4, energy −0.2 |

**Why it is fast:**

- wheels at ~38 rad/s (the wheel ceiling);
- leg joints moving (std 0.068 rad), adding ~0.5 m/s;
- he found that a full-slip penalty killed this leg push (3.69 → 3.08 m/s), so
  scrub is penalised sideways only.

**Weak spots in our eval:**

- joint limits exceeded by 0.028 rad;
- left lateral at about half the command;
- yaw drift at speed 0.06 rad/s.

---

## 6. Physics limits

Detail: [theoretical_speed_limit.md](theoretical_speed_limit.md)

- **Wheels only:** 40 rad/s free-spin spec → 3.44 m/s. Under load in sim: 38.4
  rad/s → 3.30 m/s hub, ~3.19 m/s body. B sits exactly on this ceiling, so no
  wheel-only recipe can beat ~3.2 m/s.
- **Launch:** tip-back limits acceleration to ~7.7 m/s² (motors could give 28).
  Wheels-only 100 m ≈ 31.4 s in sim.
- **Legs:** body speed = wheel rolling + leg sweep.
  - Trot-skating (Soumil) gives +0.5 m/s.
  - Gaits with a short stance and a flight phase allow roughly **5.5–6.5 m/s**,
    matching xTerra's 5.54.
  - Our earlier "5.0 m/s hard bound" was wrong.

---

## 7. What worked, what didn't

| ✅ Worked | ❌ Didn't |
|---|---|
| `base_height` above terrain + penalty caps (Umang `4877124`) | AttnWalk reward-predicted curriculum (no gain over uniform or simple) |
| Tracking-gated speed curriculum (Rith st_A, Soumil, Umang) | Terrain-level-driven speed cap (stuck at 0.5–1.0 m/s) |
| Progress reward capped at 1.05×cmd (stops overspeed exploit) | Energy penalty + relaxed gait penalties warm from B (slower, self-collision) |
| Replacing 2 m cliffs with 2–10 cm obstacles / curbs | Observation normalisation (C2) |
| Velocity estimator in the actor (Soumil), VPIES (Umang) | Full-slip wheel penalty (killed the leg push, Soumil) |
| Self-collision on in training (Soumil Stage 2) | Ablation programme (mostly never ran) |
| Stair / step column + lift-limb reward (Soumil Stages 2–3) | |
| `fell_over` at 70° (matches hardware) | |

## 8. Lessons

1. **Check the metric's units.** `base_height` in world z silently made every
   raised tile a penalty. It caused the collapses we blamed on PPO.
2. **The curriculum can be the bottleneck.** 12 m promotion vs 7 m reachable kept
   the speed cap at 0.5 m/s for days.
3. **Trap A: `deploy.yaml` is written at train start.** Its speed range is the
   starting box. Fix it before evaluating or submitting. Umang's 2.0 cap cost 17 s.
4. **TensorBoard ≠ MuJoCo.** The gait run looked better in training while it got
   worse in sim2sim. Score every candidate with the leaderboard eval.
5. **Self-collision must be on in training.** Without it, policies park limbs
   inside the trunk.
6. **Wheels cap at ~3.2–3.3 m/s.** Everything faster comes from the legs.
7. **Warm starts refine, they don't change gait.** A new gait needs exploration
   or training from scratch.
8. **TorchScript `final.pt` is fine for non-MLP actors.** The `.zip` suffix is a
   transfer artefact: rename the file, don't unzip it.

## 9. Open directions

- **Leg-driven gait for 5+ m/s:**
  - commands up to ~6 m/s;
  - remove gait-blocking penalties above the wheel limit;
  - self-collision on;
  - from scratch, or warm from 7299 with the action std reset.
- **Polish 7299:** joint limits, left lateral, yaw drift at speed. Needs
  `runs/p3_s3/model_7299.pt` + `params/` from Soumil's PC; only the TorchScript
  export is shared.
- **Ask xTerra:** how leaderboard "high speed" is measured (peak, 1 s or 100 m
  average), and the payload or terrain for that run.

## 10. Where things are

| What | Where |
|---|---|
| Phase 2 / Phase 3 code | branch `soumil` (`phase2_env_cfg.py`, `phase3_env_cfg.py`, `rl/estimator.py`) |
| VPIES, Batch A/B, course eval | branch `umang` |
| Rith's removed experiment code (ablations, AttnWalk / RPC, gait) | `logs/_backup_experiments_2026-11-05/` (gitignored) |
| Teammate checkpoints (soumil, umang, umang2) | `logs/teammates/` |
| Leaderboard eval script + tests | `scripts/leaderboard_eval_dhav1w.py`, `tests/leaderboard/` |
| Branch `Arpit_RL` | starter code only, no changes |

**Detailed docs:**

- [changes_rith.md](changes_rith.md): Rith 1–2 Nov experiments
- [ablations.md](ablations.md): ablation plan (code removed)
- [reward_predicted_curriculum.md](reward_predicted_curriculum.md): AttnWalk method (code removed)
- [rpc_curriculum_experiment_results.md](rpc_curriculum_experiment_results.md): A/B/C results
- [rpc_gait_experiment.md](rpc_gait_experiment.md): energy-shaped gait run (code removed)
- [changes_umang.md](changes_umang.md): Umang's branch
- [changes_soumil.md](changes_soumil.md): Soumil's branch (Phase 2 and 3)
- [leaderboard_eval.md](leaderboard_eval.md): proxy leaderboard and all scorecards
- [theoretical_speed_limit.md](theoretical_speed_limit.md): physics limits
- [wheel_legged_rl_research.md](wheel_legged_rl_research.md): xTerra's reading list

# Phase 8: imitation-relaxation gait, terrain-local speed, straight-line hold

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase8` · launcher `scripts/train_phase8.sh` ·
checks `scripts/test_phase8.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase8/`

Single-stage adaptive PPO, no teacher at training time. Same deploy contract as every earlier
phase: blind 60 × 24 input, 16 actions, one TorchScript file.

## Why Phase 7b stalled (`model_9999`)

| Symptom | Cause found |
|---|---|
| Speed cap peaked at 5.0 m/s, fell back to 4.5 | Falls at the cap of 7–19 % on "flat". Tiles are 24 m, so at 5 m/s the robot is on a neighbouring tile (other terrain, other difficulty) within ~2.5 s; those falls were charged to the flat cell. |
| 21 of 36 speed cells stuck on the 0.5 m/s floor for 10,000 iterations | The full-stick lane showed the policy a 4–5 m/s stick while the reward target was the cell's cap. The exam scored `|target − v|`, about 100 % at a 0.5 m/s cap, so the cell could never be raised. |
| 6.5 °/s yaw drift on a straight dash at 5 m/s | 45 % of segments had a heading controller correcting the yaw command, so the policy never had to hold a line itself; top-speed straight running was rare. |
| Falls on the steps course and with payload at speed | Bound gait pitches the body; CaT was halved at speed. |
| Terrain level "stuck" at 19 | 19 is the top row. Robots that clear it are sent to a random row. |

## Framework

A mixture, each part from the literature review:

| Part | Source | Where |
|---|---|---|
| Imitation, then relaxation, of a manually designed reference gait | Jin et al., *High-speed quadrupedal locomotion by imitation-relaxation RL* (Nat. Mach. Intell. 2022) | `mdp/phase8.py` |
| Gait clock (CPG phase) in the policy input | SYNLOCO-VE, wheel-legged CPG coordinator | `rl/phase7b_model.py` |
| Extrinsics regression from the sensor history | RMA | `rl/phase7_adaptive.py` |
| Velocity estimator, asymmetric critic | DreamWaQ | Phase 4 onwards |
| Constraints as terminations | CaT | `mdp/phase7_rewards.py` |
| Left-right mirror augmentation | Mittal et al. 2024 | `rl/symmetry.py` |
| Per-terrain speed curriculum with exams | Phase 6 | `mdp/phase6_curriculums.py` |
| Cost-of-transport reward | ATRos, AER | `cot_efficiency`, `cot_excess` |

### 1. Imitation-relaxation gait

IRRL's result: with only the mimic reward the policy converges quickly to a clean periodic gait;
from there, relaxing the mimic weight lets the other objectives (speed, balance, torque) reshape
it to the robot's own dynamics. Phase 8 does both steps as one weight schedule.

Reference gait (computed from the gait phase and the command, as in the paper):

- **Trot**, diagonal pairs (FL+RR, FR+RL). It keeps two wheels down and the body level; the bound
  of Phase 7b pitched. `XT8_GAIT=bound` switches back.
- Stance feet sweep backwards at the speed the wheels cannot supply:
  `v_push = v − 3.0`, stride `L = v_push · duty / f`, at most 0.40 m; swing returns with a 5 cm lift.
- Clock `f = clip(1.6 + 0.40·|vx|, 2.0, 4.0)` Hz. At 5.5 m/s: 0.33 m stride at 3.8 Hz.
- At or below 3.0 m/s the reference is the nominal rolling pose, and the reward is gated off
  (0 below 3.0 m/s, full at 3.6): slow driving stays wheels-only.

Rewards: `gait_imitation` = IRRL's `r_m = 0.7·exp(−2‖q_R − q‖²) + 0.3·exp(−0.01‖q̇_R − q̇‖²)` over the
12 leg joints; `gait_clock_contact` = stance wheels loaded, swing wheels unloaded.

Schedule (`imitation_relaxation`, logged under `Curriculum/imitation_relaxation/*`):

| Weight | Imitation (iterations 0–1000) | Relaxed (from 2500) |
|---|---|---|
| `gait_imitation` | 3.0 | 0.75 |
| `gait_clock_contact` | 1.0 | 0.5 |
| `energy_eff` (CoT bonus) | 1.0 | 1.5 |
| `cot_excess` | −0.1 | −0.4 |

Mirror symmetry stays exact: a mirrored trot is the same trot half a cycle later, so the phase
input mirrors as `[sin, cos] → [−sin, −cos]`.

### 2. Speed target follows the ground under the robot

- Reward target `vx = min(command, cap of the tile the robot is on now)`; off the grid, the flat cap.
  The policy still observes the stick, so it has to feel the ground and slow down, which is what
  a full stick on every scene asks for.
- Exam error above the band = shortfall against that target. Overspeed is not an exam error;
  falls are. A cell whose robots overspeed without falling is raised; one where they fall is lowered.
- The terrain curriculum's expected distance integrates the target.
- Full-stick lane observes up to `XT8_STICK_MAX` (6.5 m/s).
- Fresh grid: flat 3.6 m/s, others 0.3–0.9 of it, falling 15 % per difficulty bin, floor 0.8 m/s,
  +0.15 m/s per passed exam (12,000 steps, 40 episodes). Fall bars unchanged: raise < 5 %, lower > 12 %.

### 3. Straight-line hold

- Straight lane: 30 % of forward segments are exactly `(vx, 0, 0)` for 6–12 s with no heading controller.
- `straight_line_hold` (+2.0): keep the start heading (σ 0.12 rad) and stay on the start line (σ 0.6 m).
- `straight_yaw_rate` (−2.0): yaw rate and side slip under a straight command, ×3 at 5 m/s.
- Heading-controller share 45 % → 25 %.

### 4. Terrain: 13 types (was 9)

New: `washboard` (16 short waves), `rubble` (coarse lumps to 18 cm), `side_slope` (cross slope to
15°, `terrains/profile_terrain.py`), `ridges` (speed bumps to 11 cm). Obstacles to 18 cm, smooth
bumps to 22 cm. Robots start spread over rows 0–10.

### 5. Stability and randomization

CaT back to full strength at speed; pushes at speed 0.5× → 0.8× of the 150–250 N impulse; leg
Kp ±20 %, Kd ±25 %, motor strength 0.8–1.1; velocity kicks every 6–12 s. Unchanged from Phase 7:
payload and centre-of-mass shift, wheel friction 0.25–1.5, encoder bias, 5–20 ms actuator delay,
±4 N·m yaw moment.

## Run

```bash
source /home/mars/venvs/dhav/bin/activate
tmux new -s p8
bash scripts/train_phase8.sh
```

Warm start, in order: the submitted Phase 5 student (`*_p5_student_ft/model_3999.pt`), the newest
Phase 6b student, the newest Phase 7b run. `WARM=/abs/model_N.pt` picks another; `WARM=none` starts
from scratch. Only the weights are taken: Phase 8 seeds its own speed grid and terrain levels.

## What to watch

| Tag | Healthy |
|---|---|
| `Episode_Reward/gait_imitation` | rises during the first 1000 iterations |
| `Episode_Reward/straight_line_hold` | rises; `straight_yaw_rate` moves toward 0 |
| `Curriculum/speed_levels/cap/flat/easy` | past 3.9 by ~1500, still rising at 3000 |
| `Curriculum/speed_levels/cap/*/hard` | leave their seed values upward (none pinned at 0.8) |
| `Curriculum/speed_levels/flat_easy/atcap_fall_frac` | under 0.05 most of the time |
| `Curriculum/terrain_levels/mean` | climbs from ~5 to 12+ |
| `Metrics/twist/off_tile_frac` | share of time off the spawn tile (expected to be large at speed) |
| `Metrics/twist/local_cap_gap_x` | how far the stick sits above the local target |

Check at 1500 and 3000 iterations on the battery (`scripts/custom_eval_dhav1w.py`), three seeds
per terrain scenario. Knobs if needed: no gait by 1500 → `XT8_IMIT_W=5`; drift still above 2 °/s →
`XT8_STRAIGHT_W=3`; falls at the cap → `XT8_RELAX_W=1.5` (keep more of the reference).

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0)

`scripts/test_phase8.py` PASS (31 checks) and `test_phase7b.py` PASS:
- IK/FK round trip; reference at zero stride = nominal pose; mirrored trot = trot half a cycle later;
  reference inside the soft joint limits at 5.5 and 7 m/s;
- 13 terrain columns built; robot on its spawn tile → spawn cell; one tile over → neighbouring cell;
  off the grid → flat cap; lowering a cell lowers the target of robots on it;
- straight lane commands exactly `(vx, 0, 0)`; exam error is the shortfall against the target;
- exported TorchScript with its own clock equals the model with the env clock (max |Δa| 2e-7);
- 3 training iterations from the Phase 7b checkpoint → export → MuJoCo dash, steps course and
  sweep turn with no fall.

Not verified: the warm start from the Phase 5 student (that checkpoint is only on mars), and
whether a stable trot above 5 m/s emerges. Both are known only from the GPU run.

# d1b @199: the plan that produced it

- **Checkpoint:** `logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_18-52-46_d1b/model_199.pt` (JIT `model_199_jit.pt`,
  deploy `deploy.yaml` next to it) on the server, `~/arpit-rl-ownfast`.
- **Plan:** plan 40, Stage 1, pilot B. Planned by Claude and Codex separately, agreed in one round
  (`plans/rl_ownfast/40_agreed.md`, `40_discussion_codex_r1.md`), launched on the owner's go-ahead on 4 Dec 2026.
- **Launcher:** `scripts/rl_ownfast/d1b_train.sh` (commit 45bc30b; run at f1c41fe).

## 1. Goal

One checkpoint that is fast at both 0 ms and 15-20 ms actuator delay on the organisers' wheel (free spin 33-35 rad/s,
down from 40), while staying robust in simulation and in sim-to-real.

On 4 Dec no checkpoint did both:

| | 0 ms, D33 | 20 ms, D33 |
|---|---|---|
| m36 @6797 (MoE line) | 18.0 s, best | 19.3 s |
| R33 @119 (r14d line on the new wheel) | 18.8 s | 18.1 s, best |

Plan 40 ran two reciprocal pilots, each teaching one policy the other's strength:
- **pilot A (d1a):** m36 learns R33's delayed sprint;
- **pilot B (d1b):** R33 learns m36's 0 ms sprint.

## 2. Lineage

The whole chain stays in this repo (`rl_ownfast`).

```
p2 (MoE-side start) → r1 / r2a2 / r3 / r5 / r6a2 (tracking, lateral, reverse, mid-speed teachers)
  → r7t2 (per-delay mid-speed teacher) → r9t (r4 sprint teacher)
  → r14d @89   per-delay top-speed teacher; the owner's candidate on 2 Dec
  → R33 @119   r14d on the 33-35 rad/s wheel, 120 updates (plan 39)
  → d1b @199   R33 + m36's 0 ms sprint labels, 200 updates (this plan)
```

What R33 / r14d already had, and d1b kept, all inherited from r14d's task and trainer:
- leg kp randomisation ×0.85-1.15 on half the robots;
- the flip braking law;
- per-robot actuator delay of 0 / 10 / 15 / 20 / 30 ms at 25 / 15 / 20 / 25 / 15 %;
- per-delay teachers;
- a copy hold on obstacle and loaded-stop rows;
- no sprint rule keyed to the observed wheel speed (unlike m22 / m36).

## 3. What d1b changed (the only new ingredient)

The r14 per-delay top-speed teacher was switched on **for 0 ms only**, with **m36 @6797** as that teacher.

| Setting | Value | Meaning |
|---|---|---|
| `XT_R14_JITS` | `0:runs/m36_6797/model_6797_jit.pt` | teacher for robots whose delay is 0 ms (lag 0); no teacher for other delays |
| `XT_R14_LO` / `XT_R14_FULL` | 6.0 / 6.5 | teacher rows from command 6.0, blended from the anchor label to the full teacher label by 6.5 |
| rows | clean, straight, settled, unloaded | as the r14 trainer defines them (`xterra_loco/mjlab/rl/r14_bc.py`) |
| `XT_R14_W` | 3.0 | row weight of the teacher rows (rows of delays without a teacher get the same weight on the anchor label) |
| `XT_R14_CAP` / `XT_R14_CAL` | 0.15 / none | no command calibration of the teacher |
| `XT_R14_HOLD_W` | 3.0 | weight-3 anchor hold on obstacle and loaded-stop rows (prevents the obstacle falls earlier arms picked up) |
| `XT_R5_W` | 0 | the mid band (2.75-6.0) carries no copy: PPO decides there, as in R33 |

Every delay other than 0 ms keeps R33's own label. The student sees the requested command and never the delay (the delay
is only a training-row selector).

## 4. Everything else (unchanged from R33)

| Item | Value |
|---|---|
| Task | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R33` (`phase4_r33_env_cfg.py`): r14d's task (`phase4_r9_env_cfg.r9_env_cfg`) plus `wheel_plant` at the endpoint |
| Wheel plant | free spin W ∈ [33, 35] rad/s per robot, split between extra damping and a weaker motor; 15 % of robots in (35, 40] |
| Trainer | R14 trainer (R7BCPPO + per-delay top teacher), `rl/r14_bc.py` via `scripts/rl_ownfast/r9t_train.sh` |
| Start | `--warm_start runs/r33_119/model_119.pt`: actor and critic weights; fresh optimizer and update counter |
| Anchor | R33 @119 (`XT_Y_ANCHOR`, `XT_R9_ANCHOR`), copy weight `XT_Y_BC` 100 |
| Learning rate | 2e-5, fixed (`XT_B_LR`, `XT_FORCE_LR_AFTER_LOAD=1`); action std frozen as loaded |
| Delay mix | lags 0 / 2 / 3 / 4 / 6 (× 5 ms) at 0.25 / 0.15 / 0.20 / 0.25 / 0.15 |
| kp randomisation | `XT_R1_KP_LO/HI` 0.85 / 1.15, nominal share 0.5 |
| Braking law | flip (`XT_R1_FLIP=1`) |
| Other teachers | r1b low-speed map, r5t lateral teacher, r6a2 mid-speed teacher JIT (band weight 0, so unused) |
| Rollout | 4096 envs × 48 steps per update, 200 updates, seed 42 |
| Network, actor observations, actions, deploy contract | unchanged (same deploy.yaml as R33 / m36) |

## 5. The run

- **When and where:** 4 Dec 2026, 18:52-19:25 IST, server GPU 1. About 9.8 s per update. `TRAIN_EXIT 0`.
- **Driver workaround:** `XT_NO_EXPANDABLE=1` (plain CUDA allocator), because the server's NVIDIA driver and library
  versions differed.
- **Smoke test first:** `bash scripts/rl_ownfast/d1b_train.sh d1b 200 cuda:0 smoke` (3 updates, 256 envs). Exit 0, r14
  teacher rows present.
- **Command:**

  ```bash
  XT_NO_EXPANDABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    bash scripts/rl_ownfast/d1b_train.sh d1b 200 cuda:0 > logs/d1b.log; echo TRAIN_EXIT $? >> logs/d1b.log
  ```

- **Settings dump:** `logs/d1b.settings`. Every `XT_*` value at launch.
- **Screens:** `scripts/rl_ownfast/d1_screen.sh` at updates 50 and 100 (four wheel plants, nominal gate), then the full
  battery on @199.

## 6. Stage 1 gates (plan 40) and where d1b @199 landed

2 seeds per cell; promotion needs 6.

| Gate | Bar | d1b @199 | Result |
|---|---|---|---|
| 0 ms, D33 / D35 / N33 / N35 | ≤ m36 + 0.1: 18.1 / 17.7 / 17.9 / 17.5 s | 18.2 / 17.5 / 17.8 / 17.2 | 3 / 4 (D33 0.1 s over) |
| 15 ms | ≤ R33 + 0.2: 18.1 / 17.4 / 17.6 / 17.1 | 17.7 / 17.1 / 17.3 / 16.9 | pass |
| 20 ms | ≤ R33 + 0.2: 18.3 / 17.4 / 17.6 / 17.2 | 17.9 / 17.3 / 17.5 / 17.0 | pass |
| Dash falls or self-contact | none | none | pass |
| Mid-speed rms error, 0 / 20 ms | ≤ 0.20 | 0.14 / 0.09 | pass |
| Held-speed error at command 5.5-6.5 | ≤ 0.25 m/s | ≤ 0.19 | pass |
| Grass self-contact runs | ≤ 8 / 96 | 17 / 96 (no falls) | fail |
| Obstacles (multi-seed) | ≥ 23 / 36 | 15 / 36 | fail (same as r14d: inherited) |

Pilot A (d1a, m36 base) passed 0 ms but missed 15 and 20 ms by 0.1-0.4 s. So d1b was the Stage 1 leader. The plan's
"+100 updates for the leader" was not launched.

## 7. What d1b turned out to be (full evaluation, 5 Dec)

Full side-by-side with m36b: `plans/rl_ownfast/41_m36b_vs_d1b.md`.

**Strengths:**
- Fastest policy we have at 5-30 ms delay. On the 33-35 wheel at 15-20 ms: held 6.0-6.3 m/s, peak 6.2-6.5, 100 m in
  16.9-17.9 s.
- 120 random hardware robots, unloaded: held 5.33 m/s median, against 4.95 for m36b.
- Best tracking (rms 0.09-0.14).
- Robust to low kp, low kd and robot-model mismatch.
- Pushes up to 450 N: no falls.
- In-range reverse braking: clean.

**Weaknesses:**
- **Front payload at sprint speed:** 12 / 62 falls on the loaded random robots. It doesn't slow down when loaded.
- Obstacles: 15 / 36; blocks and steps of 10-12 cm fall.
- Battery sag of 30 % falls.
- Light wheel-to-wheel contacts at 25-30 ms delay, with extra sensor delay, and on soft ground or grass.
- Slower slope climbing (20° at command 4: about 2.2 vs 2.7 m/s).

## 8. Reproduce

```bash
# on the server, in ~/arpit-rl-ownfast, after git pull (needs runs/r33_119/model_119.pt and runs/m36_6797/model_6797_jit.pt)
XT_NO_EXPANDABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 bash scripts/rl_ownfast/d1b_train.sh d1b 200 cuda:0
```

```bash
# evaluate
P=logs/him_rsl_rl/mjlab/dhav1w/highspeed/<TS>_d1b/model_199_jit.pt
python eval_critic/run_sim2real.py --policy $P --label d1b_199 --groups w_,wt_
python eval_critic/run_limits.py --policy $P --label d1b_199
```

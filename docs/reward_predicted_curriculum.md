# Reward-predicted task curriculum (AttnWalk Sec. III-C): experiment A / B / C

Source paper: Zhang et al., *AttnWalk: Attention-Enhanced Reinforcement Learning
With Reward-Predicted Curriculum for Wheel-Legged Robots*, IEEE TIE 2026.
Only the **curriculum** (Sec. III-C) is implemented. The paper's MHA policy
(Sec. III-B) is **not**: actor, critic, observations, actions, PPO,
`model_N.pt` and `params/deploy.yaml` keep xTerra's format.

Labels: **[paper]** stated in the paper · **[dhav]** from this repo's config ·
**[impl]** our choice (the paper does not specify it) · **[measured]** observed
in our runs.

## 0. The experiment

All three arms train **from scratch**, seed 42, 1536 envs, same iteration
budget, on one shared *fixed base* (below). Builders:
`xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py`
(`RPC_BUILDERS`, appended; the baseline builder above them is unchanged).

| arm | task id | command / terrain sampling |
|---|---|---|
| **A** | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-RPCBaseline-Phase1` | baseline lanes + tracking-gated speed cap 0.5 → 4.0 m/s (soumil's gate, as ablation A5) + terrain levels moved on progress along the command and on falls (`terrain_levels_progress`, umang) |
| **B** | `...-RPCUniform-Phase1` | task space below, **uniform** π, no predictor |
| **C** | `...-RPCAttnWalk-Phase1` | task space below, AttnWalk eqs. 9–12, easy-corner initial weights |

**Fixed base = baseline + 7 shared fixes** (identical in A, B, C):

| # | change | why |
|---|---|---|
| 1 | terrain column `drop2m` (2 m cliff, 0.20 share) → `obstacles`: `HfDiscreteObstaclesTerrainCfg`, 2–10 cm bumps/pits, width 0.3–1.0 m, 150 per tile, 3 m platform, same share and column slot (soumil's Phase2 column) | the A5 run collapsed around terrain level 3 on the cliff column [measured] |
| 2 | `track_lin_vel_x` std_max 0.4 → 1.6, `track_avg_lin_vel_xy` 0.27 → 1.08 (= baseline k × 4.0) | kernels must stay alive at 4 m/s (as A5) |
| 3 | `track_ang_vel_z` std fixed 0.5 (was clip(0.4\|ω\|, 0.1, 0.25)) + new `track_ang_vel_z_lin` (`rewards.track_ang_vel_z_lin_scaled`, weight 0.5) | the 0.25 kernel pays ~e⁻¹⁶ for ignoring a 1 rad/s turn: no gradient toward turning (no run turns) |
| 4 | `directional_progress` → `rewards.directional_progress_cmd_capped`: same term, payout ≤ 1.05·\|cmd_xy\|, rate cap 4.0 | the uncapped term pays more for out-running the command than for tracking it |
| 5 | `fell_over`: terminate beyond 70° tilt (`bad_orientation`) | hardware cutoff; falls end segments as failures |
| 6 | `base_height` measured **above the terrain** (`base_height_scan`: 9 rays under the base, terrain geoms only), \|error\| capped at 0.15 m; the pose command's height metric reads the same sensor (umang `4877124`) | the baseline uses world z with an unbounded square. A robot standing on a slope platform is "too high" by the platform height: measured per-step penalty at weight 1 (×5 in the reward) 0.77 at row 4, 8.2 at row 12, 20.8 at row 19 (`integration_terrain_smoke.py`). |
| 7 | penalty caps: `no_command_motion` (wheel 5 rad/s, lin 1 m/s, yaw 1 rad/s), `soft_landing` (400 N), `lin_vel_z` (1 m/s), `ang_vel_xy` (3 rad/s) (umang `4877124`) | same gradient below the cap, bounded spikes |

**Why 6 and 7 were added (first A run, stopped at it 1450).** A learned well to
it ~1100 (cap 2.3 m/s, 8% falls), then collapsed: as the mean terrain level
rose 0.9 → 2.4, `Episode_Reward/base_height` went −0.36 → −1.79, value loss
0.14 → 0.38, action std 0.59 → 0.80 (wheels 1.08 → 1.37), falls at the cap
8% → 57%, cap demoted to 1.7. The rising std is a symptom, not the cause:
umang's runs keep xTerra's PPO (entropy 0.01, no std cap) and do not collapse
with fixes 6/7. A5 collapsed the same way at terrain level 3–4; the 2 m cliff
made the world-z error larger but was not the root cause. mjlab's terrain rule
also promoted robots that fell after 12 m, so terrain kept rising while falls
rose; arm A now uses `terrain_levels_progress` (up: no fall and ≥ 80% of the
commanded distance covered along the command; down: fall or < 40%).

`tests/attnwalk/test_config_parity.py` checks: fixed base differs from the
baseline only in these entries; A = fixed base + `speed_levels`; B = fixed base
with the curriculum and twist lanes/ranges swapped; C = B except the
curriculum mode / initial weights; PPO identical everywhere.

## 1. Method

| | Equation | Source |
|---|---|---|
| task vector | b = (\|cmd_x\|, \|cmd_y\|, \|cmd_ω\|, d), uniform bins per dimension | [paper] |
| shared history state | h_t = f_RNN(h_{t-1}, [x_t, r_t]), one state for the fleet (eq. 9) | [paper] |
| predicted reward | r̂_t(b) = g_ψ(h_t, x_b) for every task b (eq. 10) | [paper] |
| loss | MSE(r̂_t(b_t), r_t) | [paper] |
| weight update | ω(b) ← clip(ω(b) + k·r̂(b), 0, 1), k = 0.2 (eq. 11) | [paper] |
| sampling | π(b) = (ω(b)+ε) / Σ(ω+ε) (eq. 12), ε = 0.01 | [paper]; ε [impl] |

The curriculum never acts; it only picks each env's command and terrain row.

## 2. Task space (`mdp/attnwalk/config.py`, values set in `rpc_attnwalk_cfg`)

| dim | paper | here |
|---|---|---|
| \|cmd_x\| | 15 bins, 0–3.0 m/s | **20 bins, 0–4.0 m/s** (0.2 m/s, same width). Not capped at 3.44 m/s (40 rad/s × 0.086 m): legs can add propulsion. [dhav] |
| \|cmd_y\| | 5 bins, 0–1.0 | 5 bins, 0–1.0 m/s (baseline ±1.0) [dhav] |
| \|cmd_ω\| | 5 bins, 0–1.5 | 5 bins, 0–1.0 rad/s (baseline ±1.0) [dhav] |
| d | 10 levels | 10 levels = 2 generator rows each (20 rows) |
| total | 3750 | **5000** |

Signs [paper]: y and ω random; x negative (p 0.5) only for bins inside 0–1 m/s.
Bins right-closed, out-of-range values clamp to the end bins.

**Terrain.** The grid is pre-built (20 rows × 5 families, 24 m tiles); mjlab
sets `difficulty = row/19`. Changing an env's level only moves its spawn origin
(`terrain_levels`, `env_origins`); the family keeps being chosen by the
proportions.

| family (share) | what d changes | paper Table II |
|---|---|---|
| flat (20%) | nothing | – |
| random_rough (30%) | **nothing** (0.5–10 cm, `scale_with_difficulty=False`) | rough 0–8 cm |
| slope up / down (15% + 15%) | 0 → 25° | platform 0.1–0.6 m |
| obstacles (20%) | 2 → 10 cm | 0–20 cm |
| stairs | not in this task | 5–20 cm |

So terrain difficulty is physically active for ~50% of envs. Not a full
reproduction of Table II.

## 3. Networks (`mdp/attnwalk/networks.py`) — all [impl]

GRU 1 layer, hidden 64, input = task embedding + target; predictor
MLP(ELU) 128 → 64 → 1 on (h, task embedding); task embedding of the predictor
zero-initialised, output layer N(0, 0.01). `predict_all(h)` scores all 5000
tasks in one pass.

## 4. Events, ordering, training (`mdp/attnwalk/manager.py`)

**Task unit = one 7 s command segment [impl, deviation]** (paper: one episode).
Episodes are 14 s = 2 segments. ≈ 1536 × 24 / 350 × 0.85 ≈ 90 events per PPO
iteration, ≈ 45 per task over 2500 iterations.

| segment ends by | event |
|---|---|
| scheduled command resample | success, target from its return |
| time-out **after the full 7 s** (every 2nd segment) | success |
| termination (trunk contact, fell_over, bad state) | failure, target −2 [impl] |
| time-out mid-segment (only after rsl-rl's random initial episode length) | dropped |
| standing segment (15% lane kept) | not a task |

"Full" allows 1.5 steps of slack: mjlab counts `time_left` down in float32
(7.0 − 350 × 0.02 ≈ 1e-7 > 0), so the resample step can slip by one.

* Return R = Δ of `reward_manager._episode_sums` over the segment (the episode
  reward rsl-rl logs).
* **Simultaneous events = one env step.** Falls are recorded by the reset
  hook and completions by the command hook, in that order. Before an event
  enters h, the events of each finished env step are re-ordered by ascending
  env id, and the current step is not folded until it is over. Without this
  the history had a fixed "falls, then completions" rhythm per step; the GRU
  learned it and every weight update (taken at the end of a step) predicted
  "a fall comes next" for all tasks [measured on the fake env].
* Each event stores the hidden state before it; replay 65,536 events; 4 Adam
  steps (lr 1e-3, clip 1) every 24 env steps; batch 32 × (16 burn-in + 64)
  events, truncated BPTT.
* rsl-rl runs `env.step` under `torch.inference_mode()`; the manager trains
  under `inference_mode(False)` + `enable_grad()`.

## 5. Target transform [impl]

Raw returns are positive for almost every task a policy survives, which drives
every weight to 1 (uniform) [measured, first AttnWalk run]. Used here:

    z₀ = (R/T − μ) / max(σ, 0.1), clipped to ±3;   failure → −2
    z  = z₀ − m                                    (target_center = "all_events")

μ, σ = running mean / std of reward rate over completed segments; m = running
mean of z₀ over **all** events, falls included. Running statistics are plain
averages until 4000 events, then EMAs with that horizon.

Why the centre m: z₀ alone averages −2 × (fall fraction) under π. From
scratch (falls ~40%) every prediction is negative, eq. 11 lowers every weight
to 0, and eq. 12 then gives uniform π: arm C becomes arm B.
`test_from_scratch_target_centre_prevents_uniform_collapse` reproduces this
on the fake env (all 80 weights at 0 after 40 iterations with
`target_center="successes"`; with `"all_events"` π stays on the better
tasks). Eq. 11 and 12 themselves are unchanged. To run the uncentred variant,
set `target_center="successes"` in `rpc_attnwalk_cfg`.

## 6. Weights and sampling

Eq. 11 for all tasks every 24 env steps; eq. 12 in float64 with guards.
C starts from `init_weights="easy"`: ω = 1 for \|vx\| ≤ 1.0 m/s and d ≤ 1
(250 tasks), 0 elsewhere → 84% of samples on the easy corner, 16% spread by ε.
At an episode reset the full π is sampled (moves the terrain row); the
mid-episode resample draws from π(· | the env's level).

## 7. Integration (file map)

| what | file |
|---|---|
| arms A/B/C, shared fixes, task-space values, base-height sensor | `config/dhav1w/phase1_highspeed_env_cfg.py` (appended) |
| terrain promotion on progress (A) + its two metrics | `mdp/curriculums.py` (`terrain_levels_progress`, `cmd_progress_step`, `cmd_distance_step`) |
| task registration | `config/dhav1w/__init__.py` (appended) |
| new reward terms | `mdp/rewards.py` (`track_ang_vel_z_lin_scaled`, `directional_progress_cmd_capped`) |
| curriculum term | `mdp/curriculums.py` (`attnwalk_task_curriculum`) |
| curriculum manager / networks / task space | `mdp/attnwalk/` (new package) |
| command hook | `mdp/commands.py` (`_resample_command`; inert unless the env has `_xt_attnwalk`) |
| curriculum checkpoint | `rl/runner.py` → **side files** `<run>/attnwalk/state_model_<N>.pt` + `snapshot_model_<N>.pt` |

**Not touched:** `deploy/mjlab_writer.py`, `scripts/sim2sim_mujoco_dhav1w.py`
(both byte-identical to xTerra `main`), observations, actions, actuators,
masses, PD gains, DR, PPO. `model_N.pt` has exactly the baseline's keys for B
and C; A additionally has `xt_curriculum`, written by xTerra's unmodified
runner code for any `_xt_speed*` curriculum. `params/deploy.yaml` has the
baseline's key tree; only the twist command range values differ (B/C
`lin_vel_x` −1..4). Checked by `tests/attnwalk/integration_runner_smoke.py`,
which also rebuilds every arm's policy with xTerra's sim2sim loader.

**Resume vs warm start.** A true resume (`--resume`) restores the curriculum
from the side file next to the loaded `model_N.pt` (keep the `attnwalk/`
folder with the checkpoints). `--warm_start` loads actor + critic only; the
curriculum starts fresh.

## 8. Deviations from the paper

1. Task = 7 s segment, not episode; falls scored −2.
2. Standardized reward-rate target, not raw return.
3. Task ranges sized to DHAV-1W; 5000 tasks.
4. Terrain: no stairs, rough not difficulty-scaled.
5. GRU / predictor sizes, ε, replay / TBPTT, intervals: [impl].
6. No MHA policy.

## 9. Known limitations

* The centred target favours what the policy currently does better than
  average (paper Fig. 7a behaviour). If reward rate FALLS with commanded
  speed, π settles on slow tasks and never pushes speed (seen in a fake-env
  model where harder tasks always pay less). In this task, tracked fast
  commands should pay more per second (`directional_progress` pays up to
  1.05·|cmd|), but this is unverified: if `Curriculum/attnwalk/expected_abs_cmd_x`
  is still below ~1 m/s after ~500 iterations, C is not pushing speed.
* One-hot tasks share nothing; a rarely sampled task's prediction comes mostly
  from h.
* Reward rate also depends on the command (tracking terms pay more at speed),
  so "higher predicted reward" is not purely "easier".
* B and C have no at-cap lane; time at 3–4 m/s depends on π.
* A and B/C differ in more than the sampler (A keeps heading / forward-only
  lanes and the terrain_levels curriculum). B isolates the effect of the
  predictor (C vs B); A is the "best hand-made curriculum" reference.

## 10. Commands (WSL, repo root)

```bash
python -m pytest tests/attnwalk tests/ablations -q
python tests/attnwalk/integration_env_smoke.py --device cuda:0
python tests/attnwalk/integration_runner_smoke.py --device cuda:0
python tests/attnwalk/integration_terrain_smoke.py --device cuda:0

for ARM in RPCBaseline RPCAttnWalk RPCUniform; do          # A, then C, then B
  FOREGROUND=1 TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-$ARM-Phase1 \
    NUM_ENVS=1536 MAX_ITER=2500 RUN_NAME=rpc_$ARM \
    bash scripts/train_hs_dhav1w.sh --seed 42 2>&1 | tee logs/console/rpc_$ARM.log
done

R=logs/him_rsl_rl/mjlab/highspeed/phase1
python scripts/attnwalk_heatmaps.py $R/*_rpc_RPCAttnWalk $R/*_rpc_RPCUniform
python -m tensorboard.main --logdir $R --port 6006 --load_fast=false
bash scripts/eval_hs_dhav1w.sh $R/*_rpc_RPCAttnWalk/model_2499.pt
```

TensorBoard: `Curriculum/attnwalk/*` (effective_tasks, expected_abs_cmd_x,
expected_terrain_level, weight_frac_at_min/max, pred_loss, window_success_rate),
`Curriculum/speed_levels/*` (A), `Episode_Reward/track_ang_vel_z_lin`,
`Episode_Termination/fell_over`, `Metrics/twist/error_vel_*`.

## 11. Verification

* `pytest tests/attnwalk`: task space, history/GRU, predictor, eqs. 11–12,
  parallel envs (incl. a segment ending exactly on the time-out step = success,
  a fall on the last step = failure, same-step events folded in env-id order,
  no collapse to uniform π from a from-scratch-like start), checkpoint round
  trip, config parity.
* `integration_env_smoke.py` (real mjlab, CPU): commands inside task bins, rows
  match levels, obstacle column present, slope grows with row, 0 dropped
  segments with 2-segment episodes, C trains and moves π, B stays uniform.
* `integration_runner_smoke.py` (real rsl-rl, CPU): A/B/C learn from scratch,
  save; checkpoint / deploy.yaml format vs baseline; xTerra sim2sim rebuild;
  resume restores the curriculum, warm start does not.

* `test_terrain_progress.py`: promotion/demotion rules. `integration_terrain_smoke.py`
  (real mjlab): base height above terrain ≈ stance on every slope row while
  world z grows with the row; capped penalty; progress metrics accumulate.

## 12. Results

See [rpc_curriculum_experiment_results.md](rpc_curriculum_experiment_results.md) (2026-11-04): training curves, the four evaluation stages, analysis and the submission decision.

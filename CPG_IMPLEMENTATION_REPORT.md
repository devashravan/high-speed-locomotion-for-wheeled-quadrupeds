# CPG-guided hybrid locomotion: implementation report

Status: **code and unit tests done; training and evaluation results PENDING.**
No number in this document comes from a training run unless it says so.

## 1. Goal

Measure how much a central pattern generator (CPG) changes the learned
wheel–leg coordination when the forward speed cap is raised from 4 m/s to
6 m/s. The approach follows *Learning Robust and Flexible Locomotion of
Wheel-Legged Quadruped Robots in Complex Terrains* (IROS 2025).

Rolling alone tops out at 45 rad/s × 0.086 m = **3.87 m/s** (about 3.44 m/s
unloaded), so any speed above that must come from leg propulsion or flight.
Whether 6 m/s is reachable with the unchanged actuators is an open result.

## 2. What was built

| Piece | File |
|---|---|
| CPG maths: eqs (1)–(2), Table I, gait sampling, speed-scheduled gait | `xterra_loco/mjlab/tasks/velocity/mdp/cpg.py` |
| Per-env CPG command term (critic input + reward gate) | `xterra_loco/mjlab/tasks/velocity/mdp/cpg_command.py` |
| CPG-gated reward kernels and env wrappers | `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` (end of file) |
| Optional `stages` for the existing speed curriculum | `xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py` (`speed_from_tracking`) |
| Critic widening warm start | `xterra_loco/mjlab/rl/runner.py` (`widen_appended_inputs`, `XTerraAppendedCriticRunner`) |
| E1–E5s env configs | `config/dhav1w/e1_hs6_env_cfg.py` … `e5_cpg_patch_slip_env_cfg.py` |
| RL config + runner | `config/dhav1w/cpg_rl_cfg.py` |
| Task registration | `config/dhav1w/__init__.py` |
| Hybrid-propulsion evaluation | `scripts/eval_hybrid_dhav1w.py` |
| Tests (CPU, no GPU) | `tests/test_cpg.py`, `tests/test_cpg_rewards.py`, `tests/test_cpg_critic.py`, `tests/test_cpg_configs.py` |

### 2.1 CPG (paper eqs 1–2, Table I)

- **Shared clock.** `g_t = mod(g_{t-1} + f·Δt, 1)` with Δt = policy dt = 0.02 s.
  Each leg's phase is `g_i = mod(g_t + φ_i, 1)`.
- **Smooth contact state (eq 2).**
  `C_i = Φ(g_i)(1−Φ(g_i−d_i)) + Φ(g_i−1)(1−Φ(g_i−d_i−1))`, where Φ is the normal CDF of width σ.
- **Table I gaits.** On every episode reset, each env draws a gait:
  - a family (trot / walk / drive, uniform by default)
  - one of that family's offset rows
  - a duty factor (shared by the 4 legs) and a frequency, both uniform within the family's ranges
  - a random initial clock

  Legs are ordered FL, FR, RL, RR, the same order as the `wheels_ground_contact` sensor.
- **Per-env state.** Clock, offsets, duty and frequency are stored per env. A reset redraws only that env's state (tested).

**Deviations from the paper and choices it leaves open**

1. **Eq (1).** Read literally (`g_{i,t} = mod(mod(g_{i,t-1}+fΔt,1)+φ_i,1)`
   applied recursively), it adds φ_i again at every step: a leg with φ = 0.5
   would jump half a cycle each step. I followed the formulation of the
   paper's ref [22]: one shared clock plus a fixed per-leg offset.
2. **σ is not given in the paper.** I used 0.07 (ref [22]), set as
   `CpgContactCommandCfg.sigma`.
3. **Drive (d = 1).** Eq (2) dips to about 0.5 at the phase wrap, by
   construction. It is kept as defined, and a test documents it.
4. **Duty is shared by the four legs.** The paper allows a duty per leg;
   Table I gives one range per gait.

### 2.2 Critic-only integration (E2+)

- **Critic.** The `cpg` command's 4 values are appended LAST to the critic
  group (414 → 418, columns 414:418, clip ±100).
- **Unchanged:** the actor group, actions, `clip_actions`, actuators and
  deploy.yaml. The deploy writer reads only the actor group, and it skips the
  `cpg` command because the command has no `ranges` attribute.
- **Transition alignment.** mjlab steps in this order: rewards → resets →
  `command_manager.compute` (the CPG clock advances here) → observations.
  The critic's `s_t` and the reward of `(s_t, a_t)` therefore see the same
  `C_t`. A reset env gets a new gait before its first observation.
- **Warm start.** `Dhav1wCpgRunner` accepts a donor whose critic is exactly
  4 inputs narrower:
  - the critic's first layer is copied into columns `[:, :414]`, and `[:, 414:]` is **zeroed**
  - so the widened critic outputs exactly the donor's values whatever the CPG input (tested)
  - every other tensor must match exactly
  - the actor is loaded strictly
  - any other mismatch exits with an error

  `--resume` is unchanged.

### 2.3 CPG-gated rewards (E3, E4, E5)

All three are costs (≥ 0) with negative weights. None of the existing reward
weights or parameters change (tested).

| Term | Formula | Weight | Added in |
|---|---|---|---|
| `cpg_swing_clearance` | Σ (1−C_i)·relu(z_des − z_i)², z_des = 0.06 m; z_i = axle clearance (highest terrain hit in the axle's 3×3 patch) − R | −20 | E3 |
| `cpg_swing_contact_force` | Σ (1−C_i)·(‖F_i‖/F_ref)², F_ref = 22.9·9.81/4 N | −0.2 | E4 |
| `cpg_stance_patch_slip` | Σ C_i·found_i·‖v_patch,xy‖², v_patch = v_axle + ω_wheel × (−R ẑ) | −0.1 | E5 |

- **Patch velocity.** `cpg_stance_patch_slip` uses the true contact-patch
  velocity:
  - the axle-site velocity, plus
  - the wheel **body's** world angular velocity (spin plus leg/body rotation)

  It does not use the wheel-centre velocity or ω alone.
- **Leg sweep is not slip.** A leg that sweeps the axle backward while the
  wheel rolls has zero patch slip (tested). So the term does not penalise
  leg-assisted propulsion, which the existing longitudinal `wheel_slip`
  docstring warns against.
- **Weights are an untuned starting point.** I chose them so a typical
  violation costs a few percent of the tracking reward; they are not tuned.
  Check `Episode_Reward/cpg_*` in the first runs.

### 2.4 Speed curriculum to 6 m/s (E1+)

There is still one curriculum: `speed_from_tracking`. It gains an optional
`stages` argument; when it is off (the default), behaviour is unchanged
for every existing task. E1 sets `x_max` 6.0 and these stages:

| Stage | Cap | Overrides (else E0's values) |
|---|---|---|
| A | < 3.4 | none (rolling regime) |
| B | 3.4–4.0 | abs err up 0.40 / down 0.60 |
| C | 4.0–5.0 | abs err up 0.50 / down 0.75 |
| D | 5.0–6.0 | rel err promote 0.25 / demote 0.45, abs err up 0.60 / down 0.90 |

Also in E1:
- tracking std_max scaled to the new ceiling (0.4·6 = 2.4 for x, 0.27·6 = 1.62 for xy)
- `directional_progress` cap 6.0 at 1.05 × |cmd|, so overspeed does not pay
- play range x up to 6

`bad_root_state` (12 m/s) stays above the cap. TensorBoard:
`Curriculum/speed_levels/speed_stage`.

## 3. Ablation tasks

All tasks use the experiment name `mjlab/dhav1w_cpg_hybrid` and the same
PPO / network settings as the phase1 runner config.

| ID | Task | Change | Critic |
|---|---|---|---|
| E0 | `xTerra-Mjlab-Velocity-HighSpeedCpgE0-Dhav1w-Phase1` | `new_env_cfg` as is (4.0 m/s) | 414 |
| E1 | `…CpgE1…` | E0 + 6 m/s staged curriculum | 414 |
| E2 | `…CpgE2…` | E1 + CPG contact states in the critic | 418 |
| E3 | `…CpgE3…` | E2 + swing clearance | 418 |
| E4 | `…CpgE4…` | E3 + swing contact force | 418 |
| E5 | `…CpgE5…` | E4 + stance contact-patch slip | 418 |
| E5s | `…CpgE5s…` | E5, gait scheduled from the command (drive < 3 m/s, trot above) | 418 |

E0 has no new config file: it registers the existing `new_env_cfg`, so the
baseline is left untouched.

## 4. Commands (GPU machine, from the repo root, env `dhav`)

Smoke test first (a few minutes):

```bash
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedCpgE5-Dhav1w-Phase1 --experiment_name mjlab/dhav1w_cpg_hybrid --run_name smoke --num_envs 64 --max_iterations 10 --logger tensorboard
```

Check:
- `Episode_Reward/cpg_*` are finite
- `Curriculum/speed_levels/speed_stage` is logged
- `params/deploy.yaml` is identical to an E0 run's

Full runs: one per E and seed. For a fair comparison, start every run the
same way, either all from scratch or all from the same donor via
`--warm_start <donor.pt>`. A 414-critic donor also works for E2+, through
the widening loader.

```bash
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedCpgE<k>-Dhav1w-Phase1 --experiment_name mjlab/dhav1w_cpg_hybrid --run_name e<k>_s<seed> --seed <seed> --logger tensorboard [--warm_start <donor.pt>]
```

Logs go to
`logs/him_rsl_rl/mjlab/dhav1w/cpg_hybrid/phase1/<TS>_e<k>_s<seed>/`.

Evaluation (CPU, MuJoCo sim2sim):

```bash
python scripts/eval_hybrid_dhav1w.py --policy logs/him_rsl_rl/mjlab/dhav1w/cpg_hybrid/phase1/<run>/model_<N>.pt --out analysis/hybrid/<run>
```

The default speeds are 3.0, 3.3, 3.44, 3.6, 3.8, 4.0, 5.0 and 6.0 m/s. For
each speed it reports:
- tracking and falls
- wheel vs leg positive and absolute mechanical work, and the leg share of positive work
- wheel-speed saturation
- per-wheel normal impulse and stance duty
- airborne fraction
- **mechanical** CoT
- best CPG-to-contact agreement

## 5. Results

| ID | Seed | Run folder | Final speed cap | Top tracked speed | Falls | Leg share of + work @ 4 m/s | Mech CoT @ 3.44 m/s | CPG agreement |
|---|---|---|---|---|---|---|---|---|
| E0 | 42 | pending | pending | pending | pending | pending | pending | pending |
| E0 | 43 | pending | pending | pending | pending | pending | pending | pending |
| E1 | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |
| E2 | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |
| E3 | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |
| E4 | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |
| E5 | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |
| E5s | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |
| E6 | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |
| E6c | 42 / 43 | pending | pending | pending | pending | pending | pending | pending |

### 5.1 E5 seed 42: observed (run `2026-11-06_05-13-54_e5_s42_resume`, stopped at ~2800 iterations)

- **Speed cap:** peaked at about 3.1 m/s, then fell to 2.2.
  - At the cap, `atcap_abs_err` was about 0.22–0.25 and `atcap_rel_err` well under 0.20, so tracking was not the blocking gate.
  - `atcap_fall_frac` was about 0.10, above `max_fall_frac_up` = 0.08, and that is what blocked the raise.
- **Policy noise:** `Policy/mean_std` rose from 0.6 to 1.2, the wheel std (`dim_03`) to about 2.0, and entropy from 14 to 25. Value loss spiked from about 1500 iterations onward.
- **Collapse at ~2450 iterations:** `fell_over` rose sharply, `time_out` dropped to 0 and fall fraction reached about 1.
- **sim2sim eval of `model_2300`:** 3.0 → 3.01 m/s and 3.6 → 3.15 m/s commanded vs reached, leg share of positive work 0.00 at every speed. `model_2600` is worse.
  - The `wheel sat.` column reads 0.00 at every speed. That is implausible at the ceiling, and the metric has not been verified.
- **Interpretation:** the swing terms charge a blind actor for not following a random clock it cannot observe. Nothing the actor does reliably avoids them, so they act as return noise.
- **No-CPG comparison:** a run without CPG reached higher speed and better wheel–leg coordination, as reported by the user. That run's numbers are not tabulated here yet.

## 5.2 E6 / E6c (built after 5.1)

- **E6** builds on the E5 rewards with the same weights, and changes:
  - Gait comes from the command: drive below 3.4 m/s, trot above.
  - Phase lock: the trot clock moves 30% of the way toward each wheel touchdown or liftoff (`cpg.phase_lock`).
  - Speed gate: the swing clearance and swing-force terms are scaled by a ramp on commanded |vx|, from 0 at 3.4 to 1 at 3.7 m/s.
  - Stance slip is measured at the real contact point, using the new `wheels_contact_point` sensor (pos and normal). Only the component tangent to the contact surface counts.
- **E6c** is the control: E1 plus the same command changes, no CPG.
- **Shared by both:**
  - Probe lane widened: 20% of envs, reaching min(1.3 × cap, cap + 0.8), forward probes always positive. Before this, half of the forward probes were reverse commands at the forward cap's magnitude.
  - RL config `cpg_stable_rl_cfg`: std capped at 1.5, `entropy_coef` 0.005.
  - Curriculum gates unchanged.
- **Comparisons:**
  - E6 vs E6c isolates the CPG.
  - E6c vs E1 isolates the probe lane and std changes.
- **Verified on CPU:**
  - Unit tests: `tests/test_cpg_e6.py`.
  - Stepping the env:
    - Envs commanded 2 m/s: swing terms 0, CPG contact 1.
    - Envs commanded 4.5 m/s: trot at 1.19 Hz, 90–169 lock events in 3 s.
    - The contact-point sensor agrees with `wheels_ground_contact` on contact, and its normal is vertical on flat ground.
  - A 2-iteration training smoke run.

## 6. Verification done so far

- **Unit tests, CPU:** `pytest tests/test_cpg.py tests/test_cpg_rewards.py tests/test_cpg_critic.py tests/test_cpg_configs.py tests/test_vpies.py -q`. 67 passed on the dev PC (2026-11-06).
- **CPU smoke train of E5** (`--device cpu --num_envs 4 --max_iterations 2`):
  - the env builds
  - the critic is `(418,)` with `cpg_contact` as its last term
  - the three `cpg_*` rewards are active
  - 2 PPO iterations complete with finite losses
- **deploy.yaml:** the files written by the E5 and E0 CPU builds are byte-identical.
- **Eval script check:** `scripts/eval_hybrid_dhav1w.py` ran end to end on the pre-existing `runs/p3_s3/model_7299_jit.pt`. That checkpoint is not an E run; this only checks the tool.
- **Not done here:** GPU training, the 64-env smoke test, and evaluation of E runs.

Windows note for the eval script: `sim2sim_mujoco_dhav1w.py` sets
`MUJOCO_GL=egl` when DISPLAY is unset, which fails on Windows. The script
therefore passes `MUJOCO_GL=glfw` to its child process on Windows.

## 7. Before submitting a CPG checkpoint

- **`deploy.yaml` velocity limits.** The file is written at startup, so it
  records the starting range (forward 0.5 m/s), not the cap the curriculum
  reached. Set them to the final cap before submitting.
- **Same run.** `final.pt`, `agent.yaml` and `deploy.yaml` must all come
  from that one run.
- **Critic-only change.** The actor is a plain MLP with 360 inputs, so the
  export path is unchanged. The CPG never reaches the robot.

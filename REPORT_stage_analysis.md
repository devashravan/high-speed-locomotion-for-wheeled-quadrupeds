# DHAV-Hy blind high-speed locomotion: results of the stage ablations from `model_4400`

Date of the data: 2026-11-25 / 26. Branch `Arpit_MoE`. Every number in this document is a value read from a log, a TensorBoard run, a sweep `metrics.json`, a time series or a config file. Statements marked **[hypothesis]** are possible explanations that were not tested; they are listed only to connect a change to an observed value. Nothing else is an inference.

## 1. Scope, data sources and limits of the data

### 1.1 What was done

Starting from one checkpoint (`model_4400` of the run `2026-11-24_19-11-42_tile40_lat12_abscaps_settle`, called the *baseline* below), four training stages were run, each for 2500 iterations (iterations 4403 to 6899), each changing one thing on top of that run's task. Each stage's checkpoints (every 200 iterations plus the last) were evaluated with a 114-case scenario sweep on the CPU MuJoCo evaluator, later reduced to 93 cases (payload cases above 10 kg removed, because the judge's payload cap is 10 kg).

### 1.2 Data sources

| Source | Content | Used for |
|---|---|---|
| TensorBoard (`localhost:5127`) | Scalars of the baseline run (iterations 3204 to 7199) and of the four stage runs (4403 to 6899) | Section 11 |
| `analysis/scenario_sweep_dhav1w/stages_v6p0/<stage>_<iteration>/` | `metrics.json` of 93 runs per checkpoint (20 checkpoints) | Sections 4 to 10 |
| same folders, `timeseries.npz` | Per-step time series (joint position / velocity / torque, base pose, velocity, ground-reaction force, contact counts) for 8 checkpoints | Sections 6 to 9 |
| `analysis/scenario_dhav1w/lowcaps_cands/model_4400_jit/drift_*` | Single-case local runs of `model_4400` at commanded speeds 1.5 to 5.5 m/s without heading hold | Section 12 |
| `analysis/stack_abl_local/` | Local one-factor-out runs of the stacked-bars case | Section 12 |
| Repository code and `MOE_IMPLEMENTATION_REPORT.md` | Exact definitions of the changes | Section 3 |

### 1.3 Limits of the data (facts about what was recorded)

- Every sweep case is **one deterministic run** per case and seed; seeds change results only for cases with noise, random friction or random commands. Three seeds of a deterministic case gave identical results (drift runs).
- The sweeps use the **DC motor model** from `deploy.yaml`. Training and the judge use the **measured leg motor curve** (Section 7). The sweep therefore evaluates the legs on a weaker speed envelope than the one trained on.
- The sweep limits are the file `deploy_vx6p0.yaml` (vx [-1.0, 6.0], vy +-1.2, wz +-1.5). Earlier sweeps of this line (Section 12.1) used vx 5.5, vy +-0.5, wz +-1.0 and 114 cases; they are not comparable with the 93-case sweeps.
- The yaw range used in training is +-1.1 rad/s; the sweep allows +-1.5.
- Each `metrics.json` records the five most frequent self-contact geom pairs with step counts (`contacts.self_pairs`), the pair of minimum clearance and the geoms in body contact (`contacts.body_geoms`); they are analysed in section 6.6. The time series record only the number of contacts per tick.
- Per-wheel contact timing is **not** in the sweep time series; stance and duty factor come from six flat-dash re-runs with added contact logging (section 8.5). The robust checkpoints were not re-run (their model files are not available locally).
- `robust_6899` is not in the evaluation tables: its sweep had 14 of 93 runs when copied.
- The `all` stage (all changes of stages 2, 3, 4 and the wheel-mean penalty together) was still training (iteration 4644 at the last TensorBoard read) and has no results.

## 2. The robot, the task and the fixed contract

- Task: Inter IIT Tech Meet 15.0, xTerra Robotics. Train a **blind** RL policy (joint states and IMU only) that drives the DHAV-Hy wheeled quadruped (DHAV-1W) as fast as possible without falling, while following velocity commands.
- Robot: 12 position-controlled leg joints and 4 velocity-controlled wheels (radius 0.086 m). Joint / action order `[hip, thigh, calf, wheel] x [FL, FR, RL, RR]`. Mass 22.91 kg without payload.
- Actuators (`dhav1w_constants.py`): hip and thigh 40 N.m effort, 19.0315 rad/s no-load (DC model), PD kp 40, kd 1; calf (2:1 reduction) 80 N.m, 9.5157 rad/s no-load, kp 40, kd 1; wheel 14 N.m stall, 45 rad/s no-load, `WHEEL_MAX_SPEED` 40 rad/s (README: rolling tops out at 40 x 0.086 = 3.44 m/s), wheel joint damping 0.0339 derived from the two speeds.
- Measured leg curve (xTerra dyno, 21 Nov): motor side `tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)` N.m for 0 <= w <= 24.3 rad/s; knee joint side `2 tau(2 w)`, zero torque at 12.15 rad/s. Training used it for hip, thigh and calf with per-episode scatter (torque x 0.92 to 1.08, speed x 0.95 to 1.03) and actuator latency.
- Action scales hip 0.125, thigh 0.25, calf 0.25 (rad per unit), wheel 5.0 rad/s per unit; wheel target clip +-45 rad/s (= +-9 action units); raw action clip 100; policy rate 50 Hz.
- Actor observations: command (twist and body-pose), IMU angular velocity, projected gravity, joint positions, joint velocities, last action, 12-frame history. Critic may use privileged data.
- Frozen by the submission contract (`deploy.yaml`): PD gains, effort / saturation / velocity limits, armature, action scales and clips, the XML, policy rate, actor observation layout. Free: rewards, curricula, commands, events, critic, history length, PPO settings, network (new architecture = train from scratch).
- Judge rules reported by the team (not in the README): any fall or self-collision fails a case; payload cap 10 kg with whole-robot COM shift +-7 / +-7 / +14 cm; the hidden simulation has no heading controller; pushes of 250 N for 0.1 s; hardware stops at 70 degrees pitch or roll; score 60 % hardware dash, 25 % hidden sim.
- Unknown: whether the judge fails a wheel speed above 40 or 45 rad/s; the payload cap (10 kg in the team notes, 10 to 25 kg in an earlier reading of the problem statement).

## 3. The baseline run and the stage definitions

### 3.1 Policy and training setup common to all runs

- Actor: Mixture-of-Experts (2 experts, dense routing, gate with speed-based routing supervision, route coefficient 0.5), hidden layers (512, 256, 128), ELU, 12-frame history, velocity estimator head; critic MLP (512, 256, 128) with privileged inputs (payload, friction, push wrench, terrain) and observation normalisation. PPO: 24 steps per environment, 4096 environments, 5 epochs, 8 minibatches, gamma 0.99, lambda 0.95, desired KL 0.01, clip 0.2, symmetry (mirror) loss coefficient 0.3.
- Action std schedule (`MoeStdSchedulePPO`): stages with (start iteration, wheel std cap, leg std cap, entropy coefficient) = (3200, 2.5, 0.80, 0.006), (3800, 1.5, 0.60, 0.004), (4400, 1.0, 0.50, 0.003), (5000, 0.5, 0.40, 0.002); each ramps over 300 updates. All runs here were in std stage 2 at 4400 and reached stage 3 (wheel 0.5, leg 0.4) at about iteration 5000.
- Terrain: 40 m tiles, rows = difficulty levels (20 rows); sub-terrains flat 30 %, blocks 15 %, obstacles 15 %, drop 10 %, random_rough 15 %, uneven 15 %. Per-terrain command speed caps rise by 0.25 m/s per exam window that passes (tracking error under 0.12 relative or 0.25 m/s absolute, and a one-sided 95 % Wilson bound on the fall share under 0.10) and fall when the error exceeds 0.20 relative or the bound exceeds 0.15. Fleet (flat) forward speed cap: exam on 10 % of environments; raised by 0.1 m/s when at-cap absolute error is under `max(0.35, 0.10 x cap)`, lowered when over 1.0 m/s; ceiling `x_max` 7.5 m/s.
- Events: payload 10 to 15 kg with whole-robot COM shift (x +-7 cm, y +-7 cm, z 0 to 14 cm), 25 % of episodes without payload; pushes 200 to 300 N for 0.1 to 0.2 s with cooldown 5 to 10 s (scaled with terrain row); wheel friction 0.25 to 1.5; actuator latency 1 to 3 steps; motor scatter; encoder bias +-0.015 rad; yaw moment.
- Rewards of the baseline line include (weights): `self_collision` -20 (contact count, no termination), `leg_pair_clearance_xz` -2 (same-side axles closer than 0.19 m in the base x-z plane), `diagonal_swing` +2, `non_diagonal_lift` -2, `sprint_pitch` -10, `zero_command_speed` -2, `calf_over_no_load` -15 (joint speed beyond the actuator's no-load speed, 12.15 rad/s for the calf on the measured curve), `wheel_over_no_load` -15, plus tracking, smoothness (`action_rate`, `smoothness`, `joint_torque_rate`), flight penalty, stance width, stroke length and stride-frequency terms.
- Commands: lateral up to +-1.2 m/s (ceiling growing with the terrain row from 0.5), yaw +-1.1 rad/s, sprint lane 3.5 to 7.5 m/s above the cap; `directional_progress` saturates at 7.5 m/s; `bad_root_state` ends an episode above 12 m/s.

### 3.2 The baseline run (`2026-11-24_19-11-42_tile40_lat12_abscaps_settle`)

Resumed from `model_3200` of a previous run at iteration 3200 and trained to iteration 7199 (read at 6962 to 7199). Its learning rate was **frozen**: the std-schedule algorithm stored its schedule object on the attribute that holds PPO's `"adaptive"` learning-rate string, which switched off the adaptive learning rate and its KL logging in every run of that algorithm. Evidence: TensorBoard `Loss/learning_rate` = 1.0e-3 for iterations 3204 to 6962 (the cached config value), no `Loss/moe/kl_all` tag in the run, while the optimizer learning rate in `model_3200`, `model_4400`, `model_4800` and `model_5400` is the same 1.1390625e-4. The attribute was renamed in the repository (commit 934bd78) before the four stage runs, which therefore have an adaptive learning rate.

### 3.3 Settings common to the four stage runs

- Resume from `model_4400` (`--resume true`, std schedule state and curricula restored, terrain levels restored), `--learning_rate 1e-5`, `--max_iterations 2500`, run folders `..._wheel_mean`, `..._clear`, `..._success`, `..._robust`. Checkpoints every 200 iterations plus the last (6899).
- Adaptive learning rate working: logged values 2.3e-5 to 7.1e-5, `kl_all` 0.012 to 0.014.
- Same network, same observation layout, same deploy contract.
- Stages 2 to 4 (`clear`, `success`, `robust`) are built on an environment in which every per-terrain command-cap ceiling is raised by 0.5 m/s (`Ceil`): random_rough, obstacles, uneven 5.5 -> 6.0; blocks, drop 5.0 -> 5.5. Starts, steps and bars are unchanged. The `wheel_mean` stage was already training and keeps the old ceilings. There is no run with the ceiling change alone.

### 3.4 The four stages: exact changes

| Stage | Task name suffix (after `...Tile40PrivLat12AbsCaps`) | Change on top of its base | Exact parameters |
|---|---|---|---|
| wheel_mean | `WheelMean` | Penalty on the Gaussian mean of the four wheel actions beyond the executable range | loss = coef x mean(relu(abs(mu_wheel) - 9)^2) on the minibatch's own PPO pass, added to the actor loss; coef 0.05; coefficient warm-up linear from 0 over the first 100 updates of the run (restarts on resume); 9 = 45 rad/s clip / 5 rad/s per action unit |
| clear | `Clear` (on `Ceil`) | Self-collision termination | termination `self_collision`: any force above 1.0 N on the `self_contact` sensor ends the episode (failure, not time-out). The `self_collision` reward (-20) and clearance terms stay |
| success | `Success` (on `Ceil`) | Collision-aware cap exams and a raise ceiling for the fleet cap | in `terrain_speed_caps` and `speed_levels`: an exam episode with any self-contact (episode sum of the `self_collision` reward non-zero) counts as a fall; `speed_levels.raise_ceiling` 6.5 m/s (the cap cannot be raised above it); no termination on self-contact |
| robust | `Robust` (on `Ceil`) | More frequent disturbance combinations and a per-axis standstill penalty | payload-free share 0.25 -> 0.10; push cooldown (5, 10) s -> (3, 6) s; `zero_command_speed` replaced by `axis_gated_zero_command` weight -2 (penalises vx only while commanded vx is zero, vy only while commanded vy is, yaw rate only while commanded yaw is, wheel rim speed only while the whole twist is zero; each beyond a 0.03 m/s (rad/s) dead zone, clamped at 1) |
| all | `All` | stages 2, 3, 4 and the wheel-mean penalty together | still training, no results |

Dead zone source: in the `model_4400` sweep, commanded-zero axes had mean |v| of 0.006 to 0.040 m/s and mean |wz| of 0.008 to 0.058 rad/s (cases B/lateral, B/spin, D/stand).

## 4. Evaluation results (scenario sweeps)

Sweep set: `analysis/scenario_sweep_dhav1w/stages_v6p0/`. Limits in `deploy_vx6p0.yaml`: vx [-1.0, 6.0], vy +-1.2, wz +-1.5. Actuator model of the sweeps: DC model from `deploy.yaml` (hip/thigh 40 N.m, no-load 19.03 rad/s; calf 80 N.m, no-load 9.52 rad/s; wheel 14 N.m, no-load 45 rad/s). Cases: groups A-H, payload group C limited to 10 kg (7 cases), 93 runs per sweep. A run passes when it did not fall, finished, and had no self-collision. Time series (`timeseries.npz`) exist locally for: baseline model_4400 (Settle run), clear model_6800, clear model_6000, success model_6600, wheel_mean model_6400, success model_4800, robust model_5400, robust model_6600. Incomplete sweeps left out: robust_6899.

### 4.1 All checkpoints (sorted by the selection rule: self-collision runs, falls, knee-speed runs, hard-group passes, flat dash)

| checkpoint | runs | passes | self-collision runs | falls / unfinished | runs with leg joint > 12.15 rad/s-equiv. | passes in E+H | flat dash s | flat vx held | runs wheel peak > 45 | > 48 | runs with body contact | time series |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clear model_6800 | 93 | 85 | 5 | 6 | 8 | 19 | 19.36 | 5.32 | 38 | 23 | 10 | yes |
| clear model_6000 | 93 | 87 | 6 | 4 | 21 | 21 | 20.46 | 5.00 | 36 | 19 | 7 | yes |
| baseline model_4400 (Settle run) | 93 | 84 | 8 | 6 | 11 | 18 | 19.96 | 5.15 | 42 | 13 | 10 | yes |
| clear model_6899 | 93 | 83 | 9 | 5 | 13 | 18 | 19.67 | 5.22 | 38 | 19 | 7 | no |
| success model_6600 | 93 | 82 | 11 | 2 | 12 | 17 | 19.25 | 5.35 | 36 | 19 | 12 | yes |
| clear model_4800 | 93 | 78 | 12 | 6 | 6 | 12 | 20.43 | 5.00 | 36 | 22 | 9 | no |
| clear model_5400 | 93 | 79 | 13 | 5 | 10 | 14 | 19.95 | 5.15 | 39 | 12 | 7 | no |
| wheel_mean model_5400 | 93 | 75 | 14 | 7 | 9 | 9 | 19.51 | 5.26 | 33 | 21 | 7 | no |
| wheel_mean model_5800 | 93 | 74 | 15 | 5 | 6 | 10 | 19.28 | 5.34 | 42 | 24 | 9 | no |
| wheel_mean model_6400 | 93 | 75 | 15 | 6 | 2 | 11 | 19.39 | 5.31 | 27 | 10 | 9 | yes |
| success model_6899 | 93 | 78 | 15 | 6 | 11 | 12 | 19.41 | 5.30 | 41 | 21 | 11 | no |
| success model_5400 | 93 | 78 | 15 | 7 | 7 | 14 | 19.46 | 5.31 | 36 | 19 | 12 | no |
| success model_4800 | 93 | 72 | 15 | 12 | 9 | 7 | 18.86 | 5.47 | 44 | 21 | 16 | yes |
| wheel_mean model_4800 | 93 | 74 | 18 | 4 | 3 | 10 | 19.87 | 5.18 | 31 | 8 | 8 | no |
| robust model_5400 | 93 | 74 | 19 | 3 | 9 | 9 | 19.03 | 5.41 | 38 | 20 | 9 | yes |
| robust model_6000 | 93 | 74 | 19 | 4 | 10 | 8 | 19.39 | 5.33 | 36 | 19 | 8 | no |
| wheel_mean model_6899 | 93 | 72 | 20 | 4 | 6 | 9 | 19.44 | 5.28 | 37 | 29 | 9 | no |
| robust model_6600 | 93 | 71 | 22 | 4 | 2 | 6 | 19.52 | 5.29 | 35 | 19 | 9 | yes |
| robust model_5800 | 93 | 70 | 23 | 3 | 12 | 7 | 19.86 | 5.17 | 27 | 16 | 7 | no |
| success model_6000 | 93 | 70 | 23 | 4 | 18 | 7 | 19.98 | 5.16 | 38 | 22 | 8 | no |

### 4.2 Passes per group (cases per group: A 4, B 11, C 7, D 23, E 18, F 10, G 11, H 9)

| checkpoint | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| clear model_6800 | 4/4 | 11/11 | 7/7 | 23/23 | 16/18 | 10/10 | 11/11 | 3/9 |
| clear model_6000 | 4/4 | 11/11 | 7/7 | 23/23 | 17/18 | 10/10 | 11/11 | 4/9 |
| baseline model_4400 (Settle run) | 4/4 | 11/11 | 7/7 | 23/23 | 15/18 | 10/10 | 11/11 | 3/9 |
| clear model_6899 | 4/4 | 11/11 | 7/7 | 23/23 | 15/18 | 9/10 | 11/11 | 3/9 |
| success model_6600 | 3/4 | 11/11 | 7/7 | 23/23 | 13/18 | 10/10 | 11/11 | 4/9 |
| clear model_4800 | 4/4 | 11/11 | 7/7 | 23/23 | 8/18 | 10/10 | 11/11 | 4/9 |
| clear model_5400 | 3/4 | 11/11 | 7/7 | 23/23 | 11/18 | 10/10 | 11/11 | 3/9 |
| wheel_mean model_5400 | 4/4 | 11/11 | 7/7 | 23/23 | 6/18 | 10/10 | 11/11 | 3/9 |
| wheel_mean model_5800 | 3/4 | 11/11 | 7/7 | 23/23 | 7/18 | 10/10 | 10/11 | 3/9 |
| wheel_mean model_6400 | 3/4 | 11/11 | 7/7 | 23/23 | 8/18 | 10/10 | 10/11 | 3/9 |
| success model_6899 | 4/4 | 11/11 | 7/7 | 23/23 | 10/18 | 10/10 | 11/11 | 2/9 |
| success model_5400 | 2/4 | 11/11 | 7/7 | 23/23 | 11/18 | 10/10 | 11/11 | 3/9 |
| success model_4800 | 4/4 | 11/11 | 7/7 | 23/23 | 4/18 | 10/10 | 10/11 | 3/9 |
| wheel_mean model_4800 | 3/4 | 11/11 | 7/7 | 23/23 | 7/18 | 10/10 | 10/11 | 3/9 |
| robust model_5400 | 3/4 | 11/11 | 7/7 | 23/23 | 6/18 | 10/10 | 11/11 | 3/9 |
| robust model_6000 | 4/4 | 11/11 | 7/7 | 23/23 | 5/18 | 10/10 | 11/11 | 3/9 |
| wheel_mean model_6899 | 1/4 | 11/11 | 7/7 | 23/23 | 9/18 | 10/10 | 11/11 | 0/9 |
| robust model_6600 | 3/4 | 11/11 | 7/7 | 23/23 | 4/18 | 10/10 | 11/11 | 2/9 |
| robust model_5800 | 1/4 | 11/11 | 7/7 | 23/23 | 4/18 | 10/10 | 11/11 | 3/9 |
| success model_6000 | 1/4 | 11/11 | 7/7 | 23/23 | 4/18 | 10/10 | 11/11 | 3/9 |

### 4.3 Top 2 checkpoints per stage (by the selection rule)

| stage | checkpoint | passes /93 | self-collision runs | falls | knee runs | groups A E F G H | flat dash s / vx held | time series |
|---|---|---|---|---|---|---|---|---|
| baseline | baseline model_4400 (Settle run) | 84 | 8 | 6 | 11 | A 4/4 E 15/18 F 10/10 G 11/11 H 3/9 | 19.96 / 5.15 | yes |
| wheel_mean | wheel_mean model_5400 | 75 | 14 | 7 | 9 | A 4/4 E 6/18 F 10/10 G 11/11 H 3/9 | 19.51 / 5.26 | no |
| wheel_mean | wheel_mean model_5800 | 74 | 15 | 5 | 6 | A 3/4 E 7/18 F 10/10 G 10/11 H 3/9 | 19.28 / 5.34 | no |
| clear | clear model_6800 | 85 | 5 | 6 | 8 | A 4/4 E 16/18 F 10/10 G 11/11 H 3/9 | 19.36 / 5.32 | yes |
| clear | clear model_6000 | 87 | 6 | 4 | 21 | A 4/4 E 17/18 F 10/10 G 11/11 H 4/9 | 20.46 / 5.00 | yes |
| success | success model_6600 | 82 | 11 | 2 | 12 | A 3/4 E 13/18 F 10/10 G 11/11 H 4/9 | 19.25 / 5.35 | yes |
| success | success model_6899 | 78 | 15 | 6 | 11 | A 4/4 E 10/18 F 10/10 G 11/11 H 2/9 | 19.41 / 5.30 | no |
| robust | robust model_5400 | 74 | 19 | 3 | 9 | A 3/4 E 6/18 F 10/10 G 11/11 H 3/9 | 19.03 / 5.41 | yes |
| robust | robust model_6000 | 74 | 19 | 4 | 10 | A 4/4 E 5/18 F 10/10 G 11/11 H 3/9 | 19.39 / 5.33 | no |

### 4.4 Stage means over the checkpoints from iteration 5400 on (4 checkpoints per stage; baseline is a single checkpoint)

| stage | checkpoints | passes /93 | self-collision runs | falls | passes E+H | flat dash s | vx held | knee runs | wheel>45 runs |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 1 | 84.0 | 8.0 | 6.0 | 18.0 | 19.96 | 5.15 | 11.0 | 42.0 |
| wheel_mean | 4 | 74.0 | 16.0 | 5.5 | 9.8 | 19.40 | 5.30 | 5.8 | 34.8 |
| clear | 4 | 83.5 | 8.2 | 5.0 | 18.0 | 19.86 | 5.17 | 13.0 | 37.8 |
| success | 4 | 77.0 | 16.0 | 4.8 | 12.5 | 19.52 | 5.28 | 12.0 | 37.8 |
| robust | 4 | 72.2 | 20.8 | 3.5 | 7.5 | 19.45 | 5.30 | 8.2 | 34.0 |

### 4.5 Trend with iteration (passes / self-collision runs)

- wheel_mean: 4800: 74/18, 5400: 75/14, 5800: 74/15, 6400: 75/15, 6899: 72/20
- clear: 4800: 78/12, 5400: 79/13, 6000: 87/6, 6800: 85/5, 6899: 83/9
- success: 4800: 72/15, 5400: 78/15, 6000: 70/23, 6600: 82/11, 6899: 78/15
- robust: 5400: 74/19, 5800: 70/23, 6000: 74/19, 6600: 71/22

### 4.6 Pass rate by case family (fraction of runs passed; stage = all its checkpoints from 5400 on; only families with a failure anywhere)

| family | baseline | wheel_mean | clear | success | robust |
|---|---|---|---|---|---|
| A/dash_uneven | 1.00 | 0.58 | 0.92 | 0.50 | 0.58 |
| E/bars_10cm | 1.00 | 0.75 | 1.00 | 0.75 | 0.25 |
| E/blocks_10cm | 0.67 | 0.00 | 0.50 | 0.08 | 0.00 |
| E/mixed | 0.33 | 0.08 | 0.67 | 0.08 | 0.00 |
| E/step_10cm | 1.00 | 0.00 | 0.75 | 0.75 | 0.00 |
| E/uneven_4cm | 1.00 | 1.00 | 1.00 | 0.83 | 0.92 |
| E/uneven_8cm | 1.00 | 0.67 | 1.00 | 0.67 | 0.42 |
| F/drop_and_brake | 1.00 | 1.00 | 0.75 | 1.00 | 1.00 |
| G/latency_30ms | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| H/stack_bars | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| H/stack_flat | 1.00 | 0.75 | 1.00 | 0.92 | 0.92 |
| H/stack_uneven | 0.00 | 0.00 | 0.08 | 0.08 | 0.00 |

### 4.7 Speed in selected cases for the top-2 checkpoints (dash s / vx held m/s; `*` = case failed)

| checkpoint | dash_flat | dash_uneven | dash_uneven_s1 | dash_uneven_s2 | m10_none | m10_corner | max_three | latency_30ms | kp_1.2 | stack_flat | uneven_8cm | bars_10cm | step_10cm | blocks_10cm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 20.0/5.15 | 24.8/4.36 | 25.4/4.35 | 25.1/4.35 | 20.7/4.99 | 21.4/4.78 | 20.2/5.13 | 19.1/5.40 | 18.3/5.65 | 21.3/4.90 | 27.9/3.98 | 33.6/3.63 | 27.5/3.80 | 30.6/4.13* |
| wheel_mean model_5400 | 19.5/5.26 | 24.1/4.65 | 24.2/4.52 | 23.7/4.55 | 20.1/5.13 | 20.2/5.05 | 19.7/5.26 | 18.9/5.33 | 18.2/5.67 | 20.0/5.15 | 25.5/4.30 | 29.5/3.79* | --/4.02* | 29.5/4.54* |
| wheel_mean model_5800 | 19.3/5.34 | 24.7/4.40* | 24.7/4.38 | 23.9/4.52 | 20.0/5.17 | 20.2/5.07 | 19.5/5.32 | 18.6/5.51* | 18.1/5.72 | 20.0/5.14 | 26.6/4.26* | 30.3/3.69 | 26.9/3.99* | 29.6/4.70* |
| clear model_6800 | 19.4/5.32 | 23.6/4.50 | 23.7/4.55 | 23.8/4.47 | 20.0/5.19 | 20.4/5.01 | 19.5/5.30 | 18.9/5.40 | 18.5/5.60 | 20.4/5.10 | 25.9/4.44 | 31.0/3.78 | 27.7/4.16 | 28.6/4.30 |
| clear model_6000 | 20.5/5.00 | 24.6/4.39 | 24.9/4.36 | 24.9/4.42 | 21.1/4.87 | 21.6/4.72 | 20.9/4.96 | 19.4/5.29 | 19.0/5.43 | 21.5/4.78 | 26.3/4.19 | 33.2/3.78 | 28.0/3.84 | 29.0/4.44 |
| success model_6600 | 19.2/5.35 | 24.0/4.59* | 24.4/4.54 | 24.3/4.53 | 19.9/5.20 | 20.6/5.04 | 19.4/5.34 | 18.6/5.55 | 17.9/5.79 | 20.4/5.09 | 26.3/4.37 | 32.9/3.88 | 28.4/3.91 | 29.5/4.29* |
| success model_6899 | 19.4/5.30 | 24.3/4.66 | 25.0/4.45 | 24.3/4.50 | 19.8/5.21 | 20.3/5.05 | 19.6/5.28 | 18.7/5.51 | 18.2/5.67 | 20.2/5.13 | 27.1/4.23 | 31.6/3.75 | 28.6/3.84 | 29.6/4.72* |
| robust model_5400 | 19.0/5.41 | 23.7/4.75* | 24.2/4.58 | 23.8/4.58 | 19.6/5.32 | 20.2/5.09 | 19.3/5.34 | 18.3/5.62 | 17.8/5.81 | 20.1/5.18 | 26.6/4.38* | 31.1/3.78 | 28.1/3.89* | 29.4/4.18* |
| robust model_6000 | 19.4/5.33 | 23.9/4.66 | 24.2/4.52 | 24.0/4.55 | 20.1/5.16 | 20.6/5.01 | 19.7/5.30 | 18.5/5.60 | 18.0/5.76 | 20.4/5.14 | 26.8/4.43 | 31.9/3.66* | 29.1/3.87* | 31.6/4.32* |

### 4.8 Control, push and standing cases for the top-2 checkpoints

| checkpoint | turn_left vx/vy/wz held | spin_left wz held | lateral vy held | stop_from_max vx held | max_three push peak lateral m | max_three recover s | stand creep m | stand speed rms | stand joint dev rms | drift_no_hold heading deg | drift wz_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 3.00/0.24/1.25 | 1.41 | 1.12 | 5.14 | 0.51 | 0.02 | 0.192 | 0.120 | 0.050 | +43.0 | +0.0373 |
| wheel_mean model_5400 | 3.06/0.38/1.21 | 1.35 | 1.08 | 5.25 | 0.59 | 0.12 | 0.189 | 0.122 | 0.042 | -24.0 | -0.0204 |
| wheel_mean model_5800 | 3.36/0.29/1.21 | 1.36 | 1.11 | 5.34 | 0.60 | 0.48 | 0.188 | 0.121 | 0.046 | +0.7 | +0.0011 |
| clear model_6800 | 3.39/0.34/1.23 | 1.44 | 1.11 | 5.31 | 0.72 | 0.14 | 0.179 | 0.115 | 0.044 | -5.3 | -0.0059 |
| clear model_6000 | 3.13/0.38/1.27 | 1.36 | 1.07 | 4.99 | 0.98 | 0.04 | 0.175 | 0.117 | 0.055 | -34.1 | -0.0293 |
| success model_6600 | 3.03/0.29/1.24 | 1.41 | 1.08 | 5.35 | 0.56 | 0.14 | 0.187 | 0.117 | 0.064 | -3.0 | -0.0032 |
| success model_6899 | 3.18/0.32/1.24 | 1.36 | 1.06 | 5.31 | 0.87 | 0.06 | 0.177 | 0.117 | 0.052 | +7.6 | +0.0089 |
| robust model_5400 | 3.14/0.30/1.23 | 1.38 | 1.09 | 5.40 | 0.58 | 0.10 | 0.183 | 0.117 | 0.066 | -13.6 | -0.0137 |
| robust model_6000 | 2.71/0.31/1.32 | 1.38 | 1.09 | 5.33 | 0.77 | 1.00 | 0.179 | 0.119 | 0.076 | +24.7 | +0.0224 |

## 5. Error analysis of the top-2 checkpoints per stage (failing runs, from `metrics.json`)

Fields: fall cause / fall time s / fall distance m (when `fell`), self-collision total contact time s and first contact time s (since the start of the command), body-contact time s, minimum clearance m, peak tilt deg, vx held, distance reached.

### baseline model_4400 (Settle run) (time series available)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| E/blocks_10cm_s0 | no | - | 0.02 / 6.0 | 0.76 | -0.007 | 15.4 | 4.13 | 100.1 | distance |
| E/mixed_s0 | no | - | 0.06 / 3.8 | 0.52 | -0.016 | 54.6 | 4.37 | 100.1 | distance |
| E/mixed_s1 | no | - | 0.01 / 3.9 | 0.11 | -0.001 | 10.3 | 4.38 | 100.0 | distance |
| H/stack_bars_s0 | yes | pitch / 3.3 / 9.5 | - | - | 0.010 | 72.8 | 3.54 | 9.5 | fell |
| H/stack_bars_s1 | yes | roll / 2.5 / 6.3 | 0.28 / 1.6 | - | -0.017 | 74.1 | 3.30 | 6.3 | fell |
| H/stack_bars_s2 | yes | roll / 7.2 / 16.0 | 0.04 / 1.6 | 0.24 | -0.004 | 73.9 | 3.37 | 16.0 | fell |
| H/stack_uneven_s0 | yes | roll / 7.0 / 23.7 | 0.00 / 4.5 | 0.05 | 0.001 | 75.9 | 4.09 | 23.7 | fell |
| H/stack_uneven_s1 | yes | pitch / 2.8 / 7.9 | 0.02 / 2.5 | - | 0.007 | 72.7 | 3.69 | 7.9 | fell |
| H/stack_uneven_s2 | yes | roll / 11.4 / 40.3 | 0.01 / 10.7 | 0.03 | -0.003 | 72.7 | 4.20 | 40.3 | fell |

Failing runs: 9. By group: E 3, H 6.

### wheel_mean model_5400 (no time series)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| E/bars_10cm_s0 | no | - | 0.01 / 7.1 | - | -0.002 | 12.6 | 3.79 | 100.0 | distance |
| E/bars_10cm_s1 | no | - | 0.01 / 7.1 | - | -0.002 | 12.6 | 3.79 | 100.0 | distance |
| E/bars_10cm_s2 | no | - | 0.01 / 7.1 | - | -0.002 | 12.6 | 3.79 | 100.0 | distance |
| E/blocks_10cm_s0 | no | - | 0.05 / 1.7 | 0.48 | -0.015 | 22.8 | 4.54 | 100.1 | distance |
| E/blocks_10cm_s1 | no | - | 0.01 / 5.6 | 0.58 | -0.003 | 15.1 | 4.50 | 100.0 | distance |
| E/blocks_10cm_s2 | no | - | 0.04 / 2.0 | 0.40 | -0.011 | 13.2 | 4.31 | 100.0 | distance |
| E/mixed_s0 | no | - | 0.04 / 3.7 | 0.07 | -0.010 | 12.0 | 4.67 | 100.0 | distance |
| E/mixed_s1 | yes | pitch / 24.9 / 94.9 | 0.03 / 3.8 | - | -0.012 | 74.2 | 4.71 | 94.9 | fell |
| E/mixed_s2 | no | - | 0.05 / 3.7 | - | -0.011 | 11.7 | 4.65 | 100.0 | distance |
| E/step_10cm_s0 | yes | pitch / 18.8 / 68.4 | - | 0.03 | 0.006 | 75.3 | 4.02 | 68.4 | fell |
| E/step_10cm_s1 | yes | pitch / 18.8 / 68.4 | - | 0.03 | 0.006 | 75.3 | 4.02 | 68.4 | fell |
| E/step_10cm_s2 | yes | pitch / 18.8 / 68.4 | - | 0.03 | 0.006 | 75.3 | 4.02 | 68.4 | fell |
| H/stack_bars_s0 | yes | pitch / 15.5 / 45.1 | 0.06 / 8.0 | - | -0.020 | 73.4 | 3.78 | 45.1 | fell |
| H/stack_bars_s1 | yes | roll / 7.1 / 20.4 | 0.05 / 3.3 | - | -0.010 | 72.4 | 3.67 | 20.4 | fell |
| H/stack_bars_s2 | yes | pitch / 2.4 / 6.4 | - | - | 0.024 | 72.1 | 3.60 | 6.4 | fell |
| H/stack_uneven_s0 | no | - | 0.07 / 2.0 | - | -0.021 | 16.4 | 4.50 | 100.0 | distance |
| H/stack_uneven_s1 | no | - | 0.24 / 2.8 | - | -0.021 | 22.9 | 4.24 | 100.0 | distance |
| H/stack_uneven_s2 | no | - | 0.02 / 2.3 | - | -0.002 | 16.2 | 4.34 | 100.0 | distance |

Failing runs: 18. By group: E 12, H 6.

### wheel_mean model_5800 (no time series)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| A/dash_uneven_s0 | no | - | 0.01 / 8.7 | - | 0.001 | 10.9 | 4.40 | 100.0 | distance |
| E/blocks_10cm_s0 | no | - | 0.05 / 3.3 | 0.65 | -0.014 | 12.5 | 4.70 | 100.0 | distance |
| E/blocks_10cm_s1 | no | - | 0.03 / 10.6 | 0.54 | -0.017 | 19.1 | 4.11 | 100.0 | distance |
| E/blocks_10cm_s2 | no | - | 0.04 / 14.7 | 0.50 | -0.017 | 13.7 | 4.49 | 100.0 | distance |
| E/mixed_s0 | yes | pitch / 8.2 / 29.1 | - | 0.27 | 0.007 | 72.7 | 4.31 | 29.1 | fell |
| E/mixed_s1 | no | - | 0.05 / 3.9 | 0.02 | -0.010 | 13.6 | 4.57 | 100.0 | distance |
| E/mixed_s2 | no | - | 0.04 / 3.7 | 0.09 | -0.008 | 10.6 | 4.52 | 100.0 | distance |
| E/step_10cm_s0 | no | - | 0.01 / 5.6 | - | -0.008 | 16.0 | 3.99 | 100.0 | distance |
| E/step_10cm_s1 | no | - | 0.01 / 5.6 | - | -0.008 | 16.0 | 3.99 | 100.0 | distance |
| E/step_10cm_s2 | no | - | 0.01 / 5.6 | - | -0.008 | 16.0 | 3.99 | 100.0 | distance |
| E/uneven_8cm_s0 | no | - | 0.01 / 26.2 | 0.02 | -0.006 | 13.3 | 4.26 | 100.0 | distance |
| E/uneven_8cm_s1 | no | - | 0.03 / 24.5 | 0.02 | -0.015 | 17.1 | 4.43 | 100.0 | distance |
| G/latency_30ms_s0 | no | - | 0.06 / 4.0 | - | -0.002 | 7.5 | 5.51 | 100.0 | distance |
| H/stack_bars_s0 | yes | roll / 21.3 / 60.5 | 0.12 / 5.4 | - | -0.026 | 83.0 | 3.62 | 60.5 | fell |
| H/stack_bars_s1 | yes | pitch / 1.9 / 4.8 | - | - | 0.018 | 77.0 | 3.56 | 4.8 | fell |
| H/stack_bars_s2 | yes | pitch / 1.8 / 4.6 | - | 0.02 | 0.003 | 74.4 | 3.54 | 4.6 | fell |
| H/stack_uneven_s0 | no | - | 0.08 / 2.6 | - | -0.025 | 19.3 | 4.32 | 100.1 | distance |
| H/stack_uneven_s1 | yes | pitch / 2.9 / 8.8 | - | - | 0.023 | 71.0 | 3.96 | 8.8 | fell |
| H/stack_uneven_s2 | no | - | 0.09 / 10.6 | - | -0.022 | 15.1 | 4.44 | 100.0 | distance |

Failing runs: 19. By group: A 1, E 11, G 1, H 6.

### clear model_6800 (time series available)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| E/blocks_10cm_s1 | no | - | 0.00 / 16.6 | 0.44 | 0.000 | 28.1 | 4.55 | 100.0 | distance |
| E/blocks_10cm_s2 | yes | pitch / 16.2 / 59.4 | - | 0.28 | 0.017 | 70.3 | 4.51 | 59.4 | fell |
| H/stack_bars_s0 | yes | pitch / 2.1 / 5.6 | 0.02 / 1.6 | - | -0.010 | 70.2 | 3.52 | 5.6 | fell |
| H/stack_bars_s1 | yes | pitch / 2.1 / 5.5 | - | - | 0.017 | 70.7 | 3.51 | 5.5 | fell |
| H/stack_bars_s2 | yes | pitch / 1.9 / 4.8 | 0.02 / 1.7 | - | -0.006 | 70.6 | 3.43 | 4.8 | fell |
| H/stack_uneven_s0 | no | - | 0.04 / 5.9 | - | -0.011 | 18.0 | 4.26 | 100.0 | distance |
| H/stack_uneven_s1 | yes | base_contact / 16.9 / 62.8 | 0.01 / 12.5 | 0.03 | -0.007 | 27.9 | 4.32 | 62.8 | fell |
| H/stack_uneven_s2 | yes | roll / 7.4 / 24.5 | - | 0.05 | 0.014 | 71.9 | 3.85 | 24.5 | fell |

Failing runs: 8. By group: E 2, H 6.

### clear model_6000 (time series available)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| E/mixed_s2 | no | - | 0.01 / 15.0 | 0.18 | 0.000 | 15.2 | 4.36 | 100.1 | distance |
| H/stack_bars_s0 | yes | pitch / 2.2 / 5.9 | 0.01 / 1.6 | - | -0.009 | 71.9 | 3.48 | 5.9 | fell |
| H/stack_bars_s1 | yes | roll / 3.4 / 8.2 | 0.02 / 1.6 | - | -0.010 | 73.8 | 3.46 | 8.2 | fell |
| H/stack_bars_s2 | yes | roll / 2.3 / 5.9 | 0.02 / 1.6 | 0.06 | -0.014 | 83.3 | 3.44 | 5.9 | fell |
| H/stack_uneven_s0 | yes | pitch / 13.2 / 47.4 | 0.01 / 4.8 | - | 0.000 | 71.1 | 3.93 | 47.4 | fell |
| H/stack_uneven_s1 | no | - | 0.05 / 2.5 | - | -0.019 | 17.8 | 4.00 | 100.1 | distance |

Failing runs: 6. By group: E 1, H 5.

### success model_6600 (time series available)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| A/dash_uneven_s0 | no | - | 0.00 / 5.2 | - | 0.002 | 8.1 | 4.59 | 100.0 | distance |
| E/blocks_10cm_s0 | no | - | 0.07 / 1.5 | 0.32 | -0.016 | 21.7 | 4.29 | 100.0 | distance |
| E/blocks_10cm_s1 | no | - | 0.03 / 1.4 | 0.21 | -0.014 | 13.4 | 4.29 | 100.1 | distance |
| E/blocks_10cm_s2 | no | - | 0.01 / 15.8 | 0.24 | 0.001 | 13.1 | 4.47 | 100.0 | distance |
| E/mixed_s0 | no | - | 0.07 / 3.7 | 0.20 | -0.023 | 17.0 | 4.66 | 100.0 | distance |
| E/mixed_s2 | no | - | 0.03 / 14.4 | 0.02 | -0.009 | 22.7 | 4.51 | 100.0 | distance |
| H/stack_bars_s0 | no | - | 0.27 / 2.2 | 0.07 | -0.027 | 54.9 | 3.49 | 100.0 | distance |
| H/stack_bars_s1 | yes | roll / 9.0 / 23.6 | 0.09 / 2.2 | 0.04 | -0.010 | 70.5 | 3.45 | 23.6 | fell |
| H/stack_bars_s2 | no | - | 0.24 / 2.2 | 0.19 | -0.029 | 58.7 | 3.42 | 100.0 | distance |
| H/stack_uneven_s0 | no | - | 0.08 / 4.6 | 0.02 | -0.024 | 20.3 | 4.16 | 100.0 | distance |
| H/stack_uneven_s1 | yes | roll / 2.9 / 8.7 | 0.06 / 2.2 | 0.02 | -0.023 | 75.9 | 4.02 | 8.7 | fell |

Failing runs: 11. By group: A 1, E 5, H 5.

### success model_6899 (no time series)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| E/blocks_10cm_s0 | no | - | 0.01 / 1.3 | 0.61 | -0.001 | 11.0 | 4.72 | 100.0 | distance |
| E/blocks_10cm_s1 | no | - | 0.02 / 22.0 | 0.37 | -0.007 | 14.3 | 4.43 | 100.0 | distance |
| E/mixed_s0 | no | - | 0.03 / 14.9 | 0.06 | -0.019 | 30.0 | 4.62 | 100.0 | distance |
| E/mixed_s1 | no | - | 0.04 / 3.7 | 0.03 | -0.019 | 13.0 | 4.57 | 100.0 | distance |
| E/mixed_s2 | no | - | 0.02 / 26.3 | - | -0.013 | 26.9 | 4.50 | 100.0 | distance |
| E/uneven_4cm_s0 | no | - | 0.01 / 10.5 | - | -0.003 | 7.0 | 4.80 | 100.1 | distance |
| E/uneven_8cm_s1 | no | - | 0.01 / 23.1 | 0.01 | 0.001 | 14.0 | 4.36 | 100.0 | distance |
| E/uneven_8cm_s2 | no | - | 0.00 / 21.4 | - | 0.002 | 11.7 | 4.34 | 100.0 | distance |
| H/stack_bars_s0 | yes | roll / 2.2 / 5.9 | 0.03 / 1.6 | 0.09 | -0.016 | 71.5 | 3.53 | 5.9 | fell |
| H/stack_bars_s1 | yes | roll / 2.4 / 6.3 | 0.04 / 1.6 | 0.04 | -0.028 | 76.2 | 3.52 | 6.3 | fell |
| H/stack_bars_s2 | yes | pitch / 2.0 / 5.2 | 0.03 / 1.6 | 0.05 | -0.021 | 70.6 | 3.50 | 5.2 | fell |
| H/stack_flat_s1 | no | - | 0.01 / 5.3 | - | -0.000 | 8.1 | 5.16 | 100.1 | distance |
| H/stack_uneven_s0 | yes | roll / 10.6 / 38.6 | 0.02 / 2.6 | - | -0.002 | 70.5 | 4.25 | 38.6 | fell |
| H/stack_uneven_s1 | yes | roll / 20.4 / 71.5 | 0.12 / 2.4 | 0.05 | -0.030 | 71.9 | 4.33 | 71.5 | fell |
| H/stack_uneven_s2 | yes | pitch / 10.8 / 39.1 | 0.02 / 3.9 | 0.03 | -0.010 | 74.7 | 4.06 | 39.1 | fell |

Failing runs: 15. By group: E 8, H 7.

### robust model_5400 (time series available)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| A/dash_uneven_s0 | no | - | 0.02 / 5.8 | - | -0.012 | 9.2 | 4.75 | 100.0 | distance |
| E/blocks_10cm_s0 | no | - | 0.03 / 6.5 | 0.60 | -0.011 | 10.8 | 4.18 | 100.0 | distance |
| E/blocks_10cm_s1 | no | - | 0.04 / 1.3 | 0.11 | -0.015 | 10.7 | 4.44 | 100.0 | distance |
| E/blocks_10cm_s2 | no | - | 0.02 / 8.7 | 0.46 | -0.003 | 10.0 | 4.42 | 100.0 | distance |
| E/mixed_s0 | no | - | 0.14 / 3.6 | 0.19 | -0.033 | 25.4 | 4.61 | 100.0 | distance |
| E/mixed_s1 | no | - | 0.07 / 3.7 | - | -0.012 | 21.0 | 4.67 | 100.0 | distance |
| E/mixed_s2 | no | - | 0.01 / 20.2 | 0.13 | -0.002 | 15.2 | 4.61 | 100.1 | distance |
| E/step_10cm_s0 | no | - | 0.06 / 10.2 | - | -0.014 | 12.0 | 3.89 | 100.1 | distance |
| E/step_10cm_s1 | no | - | 0.06 / 10.2 | - | -0.014 | 12.0 | 3.89 | 100.1 | distance |
| E/step_10cm_s2 | no | - | 0.06 / 10.2 | - | -0.014 | 12.0 | 3.89 | 100.1 | distance |
| E/uneven_4cm_s1 | no | - | 0.02 / 8.8 | - | -0.011 | 6.4 | 4.85 | 100.1 | distance |
| E/uneven_8cm_s0 | no | - | 0.01 / 11.8 | 0.02 | -0.007 | 9.2 | 4.38 | 100.0 | distance |
| E/uneven_8cm_s1 | no | - | 0.01 / 18.5 | - | -0.004 | 12.0 | 4.28 | 100.0 | distance |
| H/stack_bars_s0 | yes | pitch / 2.2 / 5.3 | 0.06 / 1.6 | - | -0.034 | 70.7 | 3.17 | 5.3 | fell |
| H/stack_bars_s1 | yes | roll / 2.4 / 5.8 | 0.04 / 1.6 | 0.07 | -0.034 | 72.3 | 3.15 | 5.8 | fell |
| H/stack_bars_s2 | yes | pitch / 2.1 / 5.2 | 0.04 / 1.6 | 0.03 | -0.033 | 71.7 | 3.18 | 5.2 | fell |
| H/stack_uneven_s0 | no | - | 0.09 / 7.4 | - | -0.021 | 20.6 | 4.28 | 100.1 | distance |
| H/stack_uneven_s1 | no | - | 0.04 / 2.5 | 0.02 | -0.008 | 22.6 | 4.29 | 100.0 | distance |
| H/stack_uneven_s2 | no | - | 0.01 / 12.1 | - | -0.001 | 22.8 | 4.41 | 100.1 | distance |

Failing runs: 19. By group: A 1, E 12, H 6.

### robust model_6000 (no time series)

| case | fell | fall cause / time / dist | self-collision s / first s | body contact s | min clearance m | tilt peak deg | vx held | distance m | end |
|---|---|---|---|---|---|---|---|---|---|
| E/bars_10cm_s0 | no | - | 0.02 / 1.4 | - | -0.019 | 10.0 | 3.66 | 100.0 | distance |
| E/bars_10cm_s1 | no | - | 0.02 / 1.4 | - | -0.019 | 10.0 | 3.66 | 100.0 | distance |
| E/bars_10cm_s2 | no | - | 0.02 / 1.4 | - | -0.019 | 10.0 | 3.66 | 100.0 | distance |
| E/blocks_10cm_s0 | no | - | 0.03 / 9.5 | 0.49 | -0.012 | 33.9 | 4.32 | 100.0 | distance |
| E/blocks_10cm_s1 | no | - | 0.04 / 3.5 | 0.80 | -0.025 | 21.3 | 4.30 | 100.0 | distance |
| E/blocks_10cm_s2 | no | - | 0.04 / 20.5 | 0.32 | -0.017 | 25.3 | 4.32 | 100.0 | distance |
| E/mixed_s0 | no | - | 0.04 / 14.6 | 0.07 | -0.015 | 22.6 | 4.60 | 100.0 | distance |
| E/mixed_s1 | no | - | 0.06 / 3.8 | - | -0.023 | 19.7 | 4.60 | 100.0 | distance |
| E/mixed_s2 | no | - | 0.04 / 4.2 | 0.08 | -0.008 | 33.7 | 4.53 | 100.0 | distance |
| E/step_10cm_s0 | no | - | 0.02 / 1.4 | - | -0.015 | 12.8 | 3.87 | 100.0 | distance |
| E/step_10cm_s1 | no | - | 0.02 / 1.4 | - | -0.015 | 12.8 | 3.87 | 100.0 | distance |
| E/step_10cm_s2 | no | - | 0.02 / 1.4 | - | -0.015 | 12.8 | 3.87 | 100.0 | distance |
| E/uneven_8cm_s2 | no | - | 0.02 / 13.8 | - | -0.016 | 6.9 | 4.36 | 100.0 | distance |
| H/stack_bars_s0 | yes | roll / 2.3 / 5.8 | 0.04 / 1.6 | 0.04 | -0.036 | 78.4 | 3.18 | 5.8 | fell |
| H/stack_bars_s1 | yes | pitch / 22.8 / 60.2 | 0.21 / 1.6 | - | -0.030 | 72.4 | 3.17 | 60.2 | fell |
| H/stack_bars_s2 | yes | base_contact / 2.9 / 7.0 | 0.03 / 1.6 | 0.00 | -0.028 | 43.3 | 3.14 | 7.0 | fell |
| H/stack_uneven_s0 | no | - | 0.04 / 5.9 | - | -0.015 | 19.8 | 4.27 | 100.0 | distance |
| H/stack_uneven_s1 | yes | roll / 5.5 / 18.1 | 0.01 / 2.5 | 0.02 | 0.000 | 72.9 | 3.85 | 18.1 | fell |
| H/stack_uneven_s2 | no | - | 0.06 / 1.4 | - | -0.016 | 15.5 | 4.38 | 100.0 | distance |

Failing runs: 19. By group: E 13, H 6.

## 6. Self-collision analysis

### 6.1 Counts by group (runs with a self-collision) and contact durations, all checkpoints

| checkpoint | runs with self-collision | by group | median contact s | max contact s | median first contact s | min clearance over runs m | median min clearance m | of these also fell |
|---|---|---|---|---|---|---|---|---|
| clear model_6800 | 5 | E1 H4 | 0.015 | 0.04 | 5.9 | -0.011 | 0.059 | 3 |
| clear model_6000 | 6 | E1 H5 | 0.016 | 0.05 | 2.1 | -0.019 | 0.031 | 4 |
| baseline model_4400 (Settle run) | 8 | E3 H5 | 0.021 | 0.28 | 3.9 | -0.017 | 0.051 | 5 |
| clear model_6899 | 9 | E2 F1 H6 | 0.011 | 0.12 | 10.9 | -0.028 | 0.080 | 4 |
| success model_6600 | 11 | A1 E5 H5 | 0.070 | 0.27 | 2.2 | -0.029 | 0.079 | 2 |
| clear model_4800 | 12 | E9 H3 | 0.040 | 0.07 | 2.6 | -0.023 | 0.078 | 3 |
| clear model_5400 | 13 | A1 E7 H5 | 0.016 | 0.04 | 8.1 | -0.021 | 0.071 | 4 |
| wheel_mean model_5400 | 14 | E9 H5 | 0.038 | 0.24 | 3.7 | -0.021 | 0.069 | 3 |
| wheel_mean model_5800 | 15 | A1 E10 G1 H3 | 0.035 | 0.12 | 5.6 | -0.026 | 0.065 | 1 |
| wheel_mean model_6400 | 15 | A1 E10 G1 H3 | 0.035 | 0.09 | 3.9 | -0.033 | 0.059 | 3 |
| success model_6899 | 15 | E8 H7 | 0.019 | 0.12 | 3.9 | -0.030 | 0.075 | 6 |
| success model_5400 | 15 | A2 E7 H6 | 0.045 | 0.21 | 4.4 | -0.037 | 0.055 | 7 |
| success model_4800 | 15 | E12 G1 H2 | 0.028 | 0.27 | 1.9 | -0.027 | 0.043 | 6 |
| wheel_mean model_4800 | 18 | A1 E11 G1 H5 | 0.047 | 0.28 | 3.9 | -0.027 | 0.062 | 3 |
| robust model_5400 | 19 | A1 E12 H6 | 0.036 | 0.14 | 7.4 | -0.034 | 0.067 | 3 |
| robust model_6000 | 19 | E13 H6 | 0.034 | 0.21 | 1.6 | -0.036 | 0.068 | 4 |
| wheel_mean model_6899 | 20 | A3 E9 H8 | 0.017 | 0.18 | 5.2 | -0.020 | 0.053 | 3 |
| robust model_6600 | 22 | A1 E14 H7 | 0.018 | 0.31 | 1.8 | -0.045 | 0.065 | 4 |
| robust model_5800 | 23 | A3 E14 H6 | 0.050 | 0.19 | 3.8 | -0.036 | 0.072 | 3 |
| success model_6000 | 23 | A3 E14 H6 | 0.032 | 0.11 | 3.9 | -0.035 | 0.068 | 4 |

### 6.2 Which case families collide (runs with a self-collision / runs in family, per checkpoint). Families with any collision.

| family | cle6800 | cle6000 | base4400 | cle6899 | suc6600 | cle4800 | cle5400 | whe5400 | whe5800 | whe6400 | suc6899 | suc5400 | suc4800 | whe4800 | rob5400 | rob6000 | whe6899 | rob6600 | rob5800 | suc6000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A/dash_uneven | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | 0/3 | 1/3 | 0/3 | 1/3 | 1/3 | 0/3 | 2/3 | 0/3 | 1/3 | 1/3 | 0/3 | 3/3 | 1/3 | 3/3 | 3/3 |
| E/bars_10cm | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 3/3 | 0/3 | 3/3 | 3/3 | 3/3 |
| E/blocks_10cm | 1/3 | 0/3 | 1/3 | 1/3 | 3/3 | 2/3 | 2/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E/mixed | 0/3 | 1/3 | 2/3 | 1/3 | 2/3 | 2/3 | 2/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 |
| E/step_10cm | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E/uneven_4cm | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | 1/3 | 2/3 | 0/3 | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| E/uneven_8cm | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 2/3 | 0/3 | 0/3 | 2/3 | 1/3 | 2/3 | 0/3 | 0/3 | 2/3 | 2/3 | 1/3 | 1/3 | 2/3 | 2/3 | 2/3 |
| F/drop_and_brake | 0/1 | 0/1 | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| G/latency_30ms | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 | 0/1 | 0/1 | 1/1 | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| H/stack_bars | 2/3 | 3/3 | 2/3 | 3/3 | 3/3 | 2/3 | 2/3 | 2/3 | 1/3 | 0/3 | 3/3 | 3/3 | 1/3 | 2/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 |
| H/stack_flat | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 1/3 | 0/3 | 0/3 |
| H/stack_uneven | 2/3 | 2/3 | 3/3 | 3/3 | 2/3 | 1/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

### 6.3 Where along the track the self-contacts occur (checkpoints with time series; cases <= 10 kg in groups E, H and A uneven; policy steps with contact per 10 m bin; cases with contact)

| checkpoint | cases with contact | 0-10 m | 10-20 m | 20-30 m | 30-40 m | 40-50 m | 50-60 m | 60-70 m | 70-80 m | 80-90 m | 90-100 m | >=100 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 8/30 | 21 | 7 | 2 | 2 | 0 | 4 | 0 | 0 | 0 | 2 | 0 |
| clear model_6800 | 5/30 | 4 | 0 | 3 | 0 | 3 | 0 | 1 | 0 | 0 | 0 | 0 |
| clear model_6000 | 6/30 | 9 | 3 | 0 | 0 | 3 | 1 | 0 | 0 | 0 | 1 | 0 |
| success model_6600 | 11/30 | 25 | 15 | 14 | 7 | 10 | 6 | 8 | 3 | 9 | 6 | 0 |
| wheel_mean model_6400 | 14/30 | 7 | 7 | 3 | 10 | 5 | 22 | 6 | 2 | 4 | 5 | 0 |
| success model_4800 | 14/30 | 21 | 6 | 2 | 5 | 1 | 1 | 2 | 2 | 0 | 0 | 0 |
| robust model_5400 | 19/30 | 13 | 6 | 8 | 5 | 8 | 8 | 10 | 13 | 8 | 10 | 0 |
| robust model_6600 | 22/30 | 39 | 7 | 3 | 13 | 10 | 9 | 6 | 5 | 13 | 12 | 0 |

### 6.4 First self-contact (time s / x m / vx m/s) in the E, H and A-uneven cases, checkpoints with time series

| case | baseline model_4400 (Settle run) | clear model_6800 | clear model_6000 | success model_6600 | wheel_mean model_6400 | success model_4800 | robust model_5400 | robust model_6600 |
|---|---|---|---|---|---|---|---|---|
| A/dash_uneven_s0 | - | - | - | 6.2 / 20.1 / 4.4 | - | - | 6.8 / 24.0 / 4.6 | 2.8 / 5.7 / 4.3 |
| A/dash_uneven_s2 | - | - | - | - | 14.9 / 57.7 / 4.3 | - | - | - |
| E/bars_10cm_s0 | - | - | - | - | - | 2.4 / 3.9 / 3.9 | - | 2.4 / 3.8 / 4.0 |
| E/bars_10cm_s1 | - | - | - | - | - | 2.4 / 3.9 / 3.9 | - | 2.4 / 3.8 / 4.0 |
| E/bars_10cm_s2 | - | - | - | - | - | 2.4 / 3.9 / 3.9 | - | 2.4 / 3.8 / 4.0 |
| E/blocks_10cm_s0 | 7.0 / 20.3 / 3.7 | - | - | 2.5 / 4.2 / 4.2 | 2.3 / 3.5 / 4.3 | - | 7.5 / 22.2 / 3.2 | 9.7 / 31.4 / 4.7 |
| E/blocks_10cm_s1 | - | 17.6 / 60.8 / 4.3 | - | 2.3 / 3.6 / 4.1 | 4.5 / 11.1 / 4.1 | 18.9 / 60.7 / 4.5 | 2.3 / 3.6 / 4.1 | 18.4 / 57.2 / 3.6 |
| E/blocks_10cm_s2 | - | - | - | 16.8 / 54.9 / 3.7 | 2.9 / 6.3 / 4.7 | 2.9 / 6.2 / 4.7 | 9.6 / 29.8 / 3.8 | 2.7 / 5.2 / 4.5 |
| E/mixed_s0 | 4.8 / 13.9 / 3.9 | - | - | 4.7 / 13.8 / 4.2 | 5.1 / 15.9 / 3.7 | - | 4.6 / 13.9 / 4.5 | 2.8 / 5.7 / 4.3 |
| E/mixed_s1 | 4.9 / 13.9 / 4.0 | - | - | - | 10.7 / 34.0 / 4.0 | 4.7 / 13.9 / 4.4 | 4.7 / 13.9 / 4.0 | 4.8 / 13.9 / 4.1 |
| E/mixed_s2 | - | - | 16.0 / 53.8 / 3.9 | 15.4 / 50.8 / 4.4 | 6.3 / 19.8 / 3.3 | 4.6 / 13.8 / 4.6 | 21.2 / 70.7 / 4.1 | 5.1 / 15.9 / 3.6 |
| E/step_10cm_s0 | - | - | - | - | 3.4 / 7.9 / 3.3 | 2.4 / 3.9 / 4.0 | 11.2 / 35.9 / 4.0 | 2.4 / 3.9 / 4.0 |
| E/step_10cm_s1 | - | - | - | - | 3.4 / 7.9 / 3.3 | 2.4 / 3.9 / 4.0 | 11.2 / 35.9 / 4.0 | 2.4 / 3.9 / 4.0 |
| E/step_10cm_s2 | - | - | - | - | 3.4 / 7.9 / 3.3 | 2.4 / 3.9 / 4.0 | 11.2 / 35.9 / 4.0 | 2.4 / 3.9 / 4.0 |
| E/uneven_4cm_s0 | - | - | - | - | - | 8.6 / 33.7 / 5.0 | - | - |
| E/uneven_4cm_s1 | - | - | - | - | - | 9.6 / 37.3 / 4.8 | 9.8 / 37.2 / 4.8 | - |
| E/uneven_8cm_s0 | - | - | - | - | 13.9 / 50.1 / 3.9 | - | 12.8 / 44.6 / 4.8 | 2.8 / 5.8 / 4.2 |
| E/uneven_8cm_s1 | - | - | - | - | - | - | 19.5 / 69.0 / 3.9 | - |
| E/uneven_8cm_s2 | - | - | - | - | - | - | - | 22.5 / 81.8 / 4.2 |
| H/stack_bars_s0 | - | 2.6 / 4.0 / 3.5 | 2.6 / 4.0 / 3.4 | 3.2 / 6.0 / 3.1 | - | 2.5 / 3.9 / 3.5 | 2.6 / 3.8 / 3.6 | 2.6 / 3.8 / 3.7 |
| H/stack_bars_s1 | 2.6 / 3.8 / 3.7 | - | 2.6 / 3.9 / 3.6 | 3.2 / 6.0 / 3.5 | - | - | 2.6 / 3.8 / 3.8 | 2.6 / 3.9 / 3.6 |
| H/stack_bars_s2 | 2.6 / 3.9 / 3.9 | 2.6 / 4.0 / 3.3 | 2.6 / 3.9 / 3.6 | 3.2 / 5.8 / 3.4 | - | - | 2.6 / 3.8 / 3.6 | 2.6 / 3.8 / 3.6 |
| H/stack_flat_s0 | - | - | - | - | - | - | - | 9.1 / 35.4 / 5.3 |
| H/stack_uneven_s0 | 5.5 / 15.6 / 3.7 | 6.9 / 20.1 / 3.5 | 5.7 / 15.5 / 3.8 | 5.6 / 15.7 / 4.0 | 3.0 / 5.8 / 4.6 | - | 8.4 / 27.1 / 4.3 | 3.4 / 7.1 / 4.2 |
| H/stack_uneven_s1 | 3.5 / 7.1 / 2.2 | 13.5 / 45.8 / 3.1 | 3.5 / 7.2 / 3.6 | 3.2 / 6.2 / 4.2 | 11.3 / 37.0 / 3.7 | - | 3.5 / 7.3 / 4.1 | 3.2 / 6.2 / 4.0 |
| H/stack_uneven_s2 | 11.7 / 38.0 / 4.0 | - | - | - | 7.6 / 24.0 / 3.9 | 6.5 / 19.3 / 4.3 | 13.1 / 45.3 / 3.7 | 2.4 / 3.1 / 3.8 |

### 6.5 Speed at obstacle-field entry (E cases, seed 0; vx m/s at x = 3, 5, 8 m)

| case | checkpoint | vx at x=3 / 5 / 8 m |
|---|---|---|
| blocks_10cm_s0 | baseline model_4400 (Settle run) | 3.90 / 4.09 / 3.24 |
| blocks_10cm_s0 | clear model_6800 | 4.23 / 4.09 / 3.39 |
| blocks_10cm_s0 | clear model_6000 | 4.21 / 3.26 / 2.95 |
| blocks_10cm_s0 | success model_6600 | 4.26 / 3.37 / 2.88 |
| blocks_10cm_s0 | wheel_mean model_6400 | 4.27 / 3.65 / 3.70 |
| blocks_10cm_s0 | success model_4800 | 4.13 / 3.64 / 3.00 |
| blocks_10cm_s0 | robust model_5400 | 4.22 / 3.70 / 3.50 |
| blocks_10cm_s0 | robust model_6600 | 4.00 / 3.51 / 3.56 |
| bars_10cm_s0 | baseline model_4400 (Settle run) | 3.90 / 3.36 / 2.70 |
| bars_10cm_s0 | clear model_6800 | 4.23 / 3.80 / 2.66 |
| bars_10cm_s0 | clear model_6000 | 4.21 / 3.48 / 3.06 |
| bars_10cm_s0 | success model_6600 | 4.26 / 3.39 / 3.13 |
| bars_10cm_s0 | wheel_mean model_6400 | 4.27 / 3.63 / 3.17 |
| bars_10cm_s0 | success model_4800 | 4.13 / 3.12 / 2.79 |
| bars_10cm_s0 | robust model_5400 | 4.22 / 3.47 / 3.23 |
| bars_10cm_s0 | robust model_6600 | 4.00 / 3.29 / 3.03 |
| step_10cm_s0 | baseline model_4400 (Settle run) | 3.90 / 3.43 / 3.56 |
| step_10cm_s0 | clear model_6800 | 4.23 / 3.94 / 3.83 |
| step_10cm_s0 | clear model_6000 | 4.21 / 3.79 / 3.53 |
| step_10cm_s0 | success model_6600 | 4.26 / 3.66 / 3.72 |
| step_10cm_s0 | wheel_mean model_6400 | 4.27 / 3.54 / 2.85 |
| step_10cm_s0 | success model_4800 | 4.13 / 3.14 / 2.86 |
| step_10cm_s0 | robust model_5400 | 4.22 / 3.71 / 3.74 |
| step_10cm_s0 | robust model_6600 | 4.00 / 3.15 / 3.38 |
| uneven_8cm_s0 | baseline model_4400 (Settle run) | 3.87 / 4.18 / 3.72 |
| uneven_8cm_s0 | clear model_6800 | 4.21 / 4.36 / 3.93 |
| uneven_8cm_s0 | clear model_6000 | 4.20 / 4.44 / 3.83 |
| uneven_8cm_s0 | success model_6600 | 4.23 / 4.37 / 4.00 |
| uneven_8cm_s0 | wheel_mean model_6400 | 4.26 / 4.31 / 4.11 |
| uneven_8cm_s0 | success model_4800 | 4.10 / 4.68 / 4.42 |
| uneven_8cm_s0 | robust model_5400 | 4.20 / 4.53 / 3.95 |
| uneven_8cm_s0 | robust model_6600 | 3.97 / 4.33 / 3.80 |

### 6.6 Which body pairs collide (from the `contacts` block of every `metrics.json`: the five most frequent self-contact geom pairs of each run with a self-collision, with physics-step counts)

Physics step = 0.5 ms. A run is counted for a pair when the pair is among its five most frequent self-contact pairs. `X-Y` = wheel collision geoms of legs X and Y; `_calf3` = lower calf collision geom.

| stage (all its checkpoints) | runs with self-collision | pair: runs / physics steps |
|---|---|---|
| baseline | 8 | FL-RL: 5 / 340; FR-RR: 4 / 222; FL_thigh1-trunk_front_left: 1 / 1005; FL_calf3-FL_hip: 1 / 195 |
| wheel_mean | 82 | FL-RL: 67 / 3802; FR-RR: 64 / 4918; FL-RL_calf3: 6 / 331; FR-RR_calf3: 3 / 30; FL_calf3-FL_hip: 2 / 263; FL_thigh1-trunk_front_left: 1 / 559; FL_thigh2-trunk_front_left: 1 / 72; RL-RR: 1 / 23 |
| clear | 45 | FL-RL: 33 / 1589; FR-RR: 18 / 1261; FL-RL_calf3: 4 / 156; FR-RR_calf3: 2 / 124; FL_calf3-FL_hip: 1 / 90; FR_thigh2-trunk_front_right: 1 / 365; FR_thigh1-trunk_front_right: 1 / 358 |
| success | 79 | FL-RL: 66 / 5639; FR-RR: 46 / 3131; FL-RL_calf3: 7 / 349; FL_calf3-FR: 2 / 50; FR_thigh2-trunk_front_right: 1 / 484; FL_thigh1-trunk_front_left: 1 / 118; FL_thigh2-trunk_front_left: 1 / 2; RL_calf3-RL_hip: 1 / 80 |
| robust | 83 | FL-RL: 64 / 6003; FR-RR: 56 / 5357; FL-RL_calf3: 2 / 191; FR-RR_calf3: 2 / 124; FR_calf3-RR: 1 / 75; FL_thigh1-trunk_front_left: 1 / 60; FL_calf3-FL_hip: 1 / 54 |

Per checkpoint:

| checkpoint | runs with self-collision | FL-RL runs / steps | FR-RR runs / steps | other pairs (runs / steps) | `min_clearance_pair` of the colliding runs |
|---|---|---|---|---|---|
| baseline model_4400 | 8 | 5 / 340 | 4 / 222 | FL_thigh1-trunk_front_left: 1 / 1005; FL_calf3-FL_hip: 1 / 195 | FL-RL 5, FR-RR 2, FL_calf2-trunk_front_left 1 |
| clear model_4800 | 12 | 10 / 385 | 8 / 684 | FR-RR_calf3: 1 / 55 | FR-RR 7, FL-RL 5 |
| clear model_5400 | 13 | 11 / 600 | 3 / 114 | FL_calf3-FL_hip: 1 / 90 | FL-RL 11, FR-RR 2 |
| clear model_6000 | 6 | 4 / 150 | 2 / 77 | FL-RL_calf3: 3 / 96 | FL-RL 4, FR-RR 1, FL-RL_calf3 1 |
| clear model_6800 | 5 | 3 / 177 | 1 / 27 | FL-RL_calf3: 1 / 60 | FL-RL 3, FL-RL_calf3 1, FR-RR 1 |
| clear model_6899 | 9 | 5 / 277 | 4 / 359 | FR-RR_calf3: 1 / 69; FR_thigh2-trunk_front_right: 1 / 365; FR_thigh1-trunk_front_right: 1 / 358 | FL-RL 5, FR-RR 4 |
| robust model_5400 | 19 | 19 / 1448 | 11 / 913 | - | FL-RL 16, FR-RR 3 |
| robust model_5800 | 23 | 18 / 1907 | 19 / 1982 | FR_calf3-RR: 1 / 75; FL_thigh1-trunk_front_left: 1 / 60; FL-RL_calf3: 1 / 72; FR-RR_calf3: 1 / 51 | FR-RR 13, FL-RL 10 |
| robust model_6000 | 19 | 14 / 1432 | 10 / 900 | FR-RR_calf3: 1 / 73 | FL-RL 13, FR-RR 6 |
| robust model_6600 | 22 | 13 / 1216 | 16 / 1562 | FL-RL_calf3: 1 / 119; FL_calf3-FL_hip: 1 / 54 | FR-RR 14, FL-RL 8 |
| success model_4800 | 15 | 13 / 869 | 6 / 599 | - | FL-RL 10, FR-RR 5 |
| success model_5400 | 15 | 12 / 1117 | 9 / 559 | FL_calf3-FR: 2 / 50; FR_thigh2-trunk_front_right: 1 / 484; FL-RL_calf3: 1 / 15 | FL-RL 8, FR-RR 7 |
| success model_6000 | 23 | 20 / 1645 | 14 / 1052 | FL_thigh1-trunk_front_left: 1 / 118; FL_thigh2-trunk_front_left: 1 / 2 | FL-RL 14, FR-RR 9 |
| success model_6600 | 11 | 10 / 1602 | 9 / 480 | FL-RL_calf3: 2 / 180; RL_calf3-RL_hip: 1 / 80 | FL-RL 8, FR-RR 2, FL-RL_calf3 1 |
| success model_6899 | 15 | 11 / 406 | 8 / 441 | FL-RL_calf3: 4 / 154 | FL-RL 8, FR-RR 6, FL-RL_calf3 1 |
| wheel_mean model_4800 | 18 | 13 / 836 | 13 / 1623 | FL-RL_calf3: 2 / 105; FR-RR_calf3: 1 / 7 | FL-RL 9, FR-RR 9 |
| wheel_mean model_5400 | 14 | 13 / 589 | 12 / 744 | FL_calf3-FL_hip: 2 / 263; FL-RL_calf3: 2 / 41; FR-RR_calf3: 2 / 23; FL_thigh1-trunk_front_left: 1 / 559; FL_thigh2-trunk_front_left: 1 / 72 | FR-RR 8, FL-RL 6 |
| wheel_mean model_5800 | 15 | 13 / 771 | 10 / 660 | FL-RL_calf3: 2 / 185 | FL-RL 8, FR-RR 7 |
| wheel_mean model_6400 | 15 | 13 / 503 | 14 / 1135 | - | FR-RR 14, FL-RL 1 |
| wheel_mean model_6899 | 20 | 15 / 1103 | 15 / 756 | RL-RR: 1 / 23 | FR-RR 11, FL-RL 9 |

Geoms in contact with the ground in runs with body contact (number of runs in which the geom appears), by stage: baseline: FL_calf3 7, FR_calf3 6, RL_calf3 4, FL_hip 4, RR_calf3 3, FL_thigh2 1; wheel_mean: FR_calf3 24, RL_calf3 23, RR_calf3 23, FL_calf3 22, FL_hip 8, FR_hip 4; clear: FR_calf3 23, RL_calf3 22, FL_calf3 21, RR_calf3 17, FL_hip 8, FR_hip 6; success: FL_calf3 25, RL_calf3 23, FR_calf3 19, RR_calf3 19, FL_hip 17, FR_hip 8; robust: FL_calf3 18, FR_calf3 18, RR_calf3 18, RL_calf3 16, FL_hip 8, FR_hip 4.

## 7. Motor analysis (one checkpoint per stage, from time series)

Joint order [hip, thigh, calf, wheel] x [FL, FR, RL, RR]. Measured leg curve (training motor): motor-side tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2) N.m for 0 <= w <= 24.3 rad/s; knee joint-side = 2 tau(2 w), zero torque at 12.15 rad/s. The sweeps themselves used the DC model.

### 7.1 Flat dash (A/dash_flat_s0, t > 3 s, four legs pooled): torque p99 / max N.m and speed p99 / max rad/s

| checkpoint | hip tau ; speed | thigh tau ; speed | calf tau ; speed | wheel tau ; speed |
|---|---|---|---|---|
| baseline 4400 | 13.4 / 14.6 ; 1.9 / 2.1 | 26.1 / 26.5 ; 9.0 / 9.1 | 34.7 / 37.9 ; 8.7 / 8.7 | 3.8 / 4.5 ; 41.3 / 41.9 |
| wheel_mean 6400 | 15.8 / 16.8 ; 2.0 / 2.3 | 30.0 / 30.8 ; 8.4 / 8.7 | 34.9 / 38.1 ; 8.5 / 8.7 | 4.1 / 4.4 ; 40.7 / 41.4 |
| clear 6800 | 16.5 / 17.1 ; 2.5 / 2.9 | 31.0 / 31.7 ; 8.3 / 8.6 | 34.1 / 36.4 ; 8.8 / 9.5 | 3.8 / 4.1 ; 41.4 / 42.4 |
| success 6600 | 14.6 / 15.3 ; 2.0 / 2.3 | 30.1 / 31.1 ; 8.4 / 8.6 | 36.8 / 40.0 ; 8.9 / 9.5 | 4.4 / 5.0 ; 40.8 / 41.3 |
| robust 5400 | 16.6 / 17.6 ; 1.9 / 2.1 | 30.1 / 31.2 ; 8.9 / 9.0 | 39.3 / 42.1 ; 8.9 / 9.5 | 4.2 / 4.6 ; 41.3 / 41.8 |

### 7.2 Speed decomposition on the flat dash (t > 4 s): body speed = wheel rim speed (0.086 m x mean |wheel speed|) + remainder

| checkpoint | vx m/s | wheel rim m/s | remainder m/s | wheel speed mean / p99 rad/s | thigh speed p50 / p95 | calf speed p50 / p95 | thigh tau p50 / p99 N.m | calf tau p50 / p99 N.m |
|---|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 5.22 | 3.30 | 1.92 | 38.3 / 41.3 | 4.0 / 8.2 | 4.8 / 8.6 | 13.6 / 26.2 | 11.2 / 34.7 |
| clear model_6800 | 5.37 | 3.29 | 2.08 | 38.3 / 41.4 | 3.3 / 7.6 | 5.6 / 8.6 | 12.6 / 31.0 | 11.5 / 34.0 |
| clear model_6000 | 5.06 | 3.30 | 1.76 | 38.3 / 40.8 | 3.7 / 7.2 | 4.4 / 8.0 | 15.9 / 30.2 | 10.3 / 36.7 |
| success model_6600 | 5.42 | 3.29 | 2.12 | 38.3 / 40.8 | 3.9 / 7.8 | 4.8 / 8.3 | 17.4 / 30.0 | 11.4 / 36.7 |
| wheel_mean model_6400 | 5.37 | 3.22 | 2.14 | 37.5 / 40.8 | 3.9 / 7.8 | 5.2 / 8.3 | 16.1 / 30.0 | 11.3 / 34.9 |
| success model_4800 | 5.53 | 3.30 | 2.23 | 38.3 / 42.0 | 4.2 / 8.8 | 5.2 / 8.5 | 14.6 / 30.7 | 12.1 / 37.2 |
| robust model_5400 | 5.47 | 3.29 | 2.18 | 38.3 / 41.4 | 4.1 / 8.1 | 5.0 / 8.3 | 16.3 / 30.2 | 11.4 / 39.3 |
| robust model_6600 | 5.33 | 3.27 | 2.07 | 38.0 / 41.0 | 4.1 / 7.3 | 4.5 / 7.9 | 18.3 / 31.6 | 11.5 / 38.7 |

### 7.3 Mean positive mechanical power per joint group on the flat dash (W; sum over legs)

| checkpoint | thigh front | thigh rear | calf front | calf rear | hip | wheels | legs total |
|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 24 | 13 | 72 | 65 | 8 | 313 | 181 |
| clear model_6800 | 24 | 6 | 75 | 65 | 13 | 314 | 183 |
| clear model_6000 | 24 | 31 | 36 | 64 | 5 | 310 | 159 |
| success model_6600 | 26 | 28 | 65 | 72 | 8 | 312 | 199 |
| wheel_mean model_6400 | 30 | 18 | 61 | 72 | 11 | 306 | 192 |
| success model_4800 | 33 | 15 | 78 | 70 | 9 | 312 | 204 |
| robust model_5400 | 30 | 25 | 65 | 73 | 8 | 313 | 201 |
| robust model_6600 | 28 | 35 | 51 | 69 | 6 | 310 | 189 |

### 7.4 Use of the measured torque-speed envelope on the flat dash (driving quadrant only): tau / tau_max(speed) p50 / p90 / p99, and speed p95 / zero-torque speed

| checkpoint | thigh tau/tau_max p50/p90/p99 | thigh speed p95 / 24.3 | calf tau/tau_max p50/p90/p99 | calf speed p95 / 12.15 |
|---|---|---|---|---|
| baseline model_4400 (Settle run) | 0.23 / 0.50 / 0.62 | 0.34 | 0.17 / 0.38 / 0.58 | 0.70 |
| clear model_6800 | 0.23 / 0.40 / 0.55 | 0.31 | 0.17 / 0.36 / 0.54 | 0.71 |
| clear model_6000 | 0.32 / 0.55 / 0.64 | 0.30 | 0.14 / 0.33 / 0.47 | 0.66 |
| success model_6600 | 0.31 / 0.54 / 0.62 | 0.32 | 0.16 / 0.36 / 0.48 | 0.68 |
| wheel_mean model_6400 | 0.28 / 0.50 / 0.65 | 0.32 | 0.16 / 0.32 / 0.59 | 0.69 |
| success model_4800 | 0.27 / 0.49 / 0.70 | 0.36 | 0.18 / 0.37 / 0.56 | 0.70 |
| robust model_5400 | 0.28 / 0.55 / 0.71 | 0.33 | 0.16 / 0.35 / 0.61 | 0.69 |
| robust model_6600 | 0.33 / 0.61 / 0.69 | 0.30 | 0.16 / 0.34 / 0.59 | 0.65 |

### 7.5 Per-leg thigh and calf speed p95 (rad/s) and joint range p95-p5 (rad) on the flat dash; stride frequency of the thigh (FFT peak)

| checkpoint | thigh speed p95 FL FR RL RR | calf speed p95 FL FR RL RR | thigh range FL FR RL RR | calf range FL FR RL RR | thigh stride Hz |
|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 8.9 8.8 6.4 6.7 | 8.6 8.6 8.5 8.4 | 0.67 0.67 0.48 0.51 | 0.57 0.59 0.65 0.61 | 3.35 |
| clear model_6800 | 7.8 8.2 6.6 6.6 | 8.1 8.2 8.7 8.7 | 0.59 0.61 0.39 0.37 | 0.56 0.58 0.74 0.75 | 3.48 |
| clear model_6000 | 7.3 7.0 7.1 7.2 | 6.6 6.5 8.3 8.2 | 0.61 0.58 0.55 0.55 | 0.45 0.44 0.60 0.57 | 3.20 |
| success model_6600 | 8.4 8.1 7.5 7.2 | 7.9 8.0 8.7 8.5 | 0.65 0.62 0.53 0.53 | 0.52 0.51 0.61 0.62 | 3.44 |
| wheel_mean model_6400 | 8.0 8.3 7.0 6.8 | 7.9 8.0 8.5 8.4 | 0.62 0.64 0.52 0.51 | 0.51 0.52 0.66 0.63 | 3.35 |
| success model_4800 | 9.4 9.4 7.2 7.1 | 8.2 8.3 8.5 8.5 | 0.72 0.72 0.51 0.50 | 0.58 0.56 0.67 0.69 | 3.40 |
| robust model_5400 | 8.7 8.7 7.3 7.5 | 8.0 7.9 8.4 8.7 | 0.67 0.69 0.54 0.56 | 0.50 0.50 0.64 0.64 | 3.36 |
| robust model_6600 | 7.1 7.6 7.3 6.9 | 7.1 7.3 8.2 8.1 | 0.57 0.63 0.56 0.55 | 0.43 0.45 0.58 0.56 | 3.39 |

### 7.6 Limits per group (cases <= 10 kg, t > 2 s): max wheel speed rad/s | mean % of time a wheel > 45 | % time calf > 9.52 | calf > 12.15 | hip at 40 N.m | thigh at 40 | calf at 80 N.m

| group | checkpoint | max wheel speed | % time wheel>45 | % calf>9.52 | % calf>12.15 | % hip 40 | % thigh 40 | % calf 80 |
|---|---|---|---|---|---|---|---|---|
| A | baseline model_4400 (Settle run) | 47.7 | 1.12 | 1.2 | 0.00 | 0.00 | 0.06 | 0.00 |
| A | clear model_6800 | 49.7 | 1.69 | 2.6 | 0.00 | 0.00 | 0.02 | 0.00 |
| A | clear model_6000 | 49.5 | 1.51 | 1.5 | 0.00 | 0.00 | 0.50 | 0.00 |
| A | success model_6600 | 49.7 | 1.46 | 1.8 | 0.00 | 0.00 | 0.50 | 0.00 |
| A | wheel_mean model_6400 | 46.8 | 0.39 | 1.4 | 0.00 | 0.00 | 0.20 | 0.00 |
| A | success model_4800 | 50.0 | 1.94 | 2.6 | 0.00 | 0.00 | 0.16 | 0.00 |
| A | robust model_5400 | 48.8 | 2.08 | 1.8 | 0.00 | 0.00 | 0.54 | 0.00 |
| A | robust model_6600 | 49.7 | 1.20 | 1.2 | 0.00 | 0.00 | 0.38 | 0.00 |
| B | baseline model_4400 (Settle run) | 46.5 | 0.03 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| B | clear model_6800 | 47.2 | 0.02 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| B | clear model_6000 | 44.1 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| B | success model_6600 | 43.1 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| B | wheel_mean model_6400 | 42.2 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| B | success model_4800 | 46.5 | 0.01 | 0.0 | 0.00 | 0.00 | 0.01 | 0.00 |
| B | robust model_5400 | 44.1 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| B | robust model_6600 | 42.6 | 0.00 | 0.0 | 0.00 | 0.00 | 0.01 | 0.00 |
| C | baseline model_4400 (Settle run) | 47.4 | 1.44 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | clear model_6800 | 45.5 | 0.22 | 0.2 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | clear model_6000 | 44.5 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | success model_6600 | 44.3 | 0.00 | 0.5 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | wheel_mean model_6400 | 42.7 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | success model_4800 | 46.6 | 1.10 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | robust model_5400 | 45.3 | 0.19 | 0.2 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | robust model_6600 | 42.6 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | baseline model_4400 (Settle run) | 46.7 | 0.03 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | clear model_6800 | 47.6 | 0.04 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | clear model_6000 | 47.9 | 0.04 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | success model_6600 | 46.6 | 0.01 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | wheel_mean model_6400 | 45.4 | 0.01 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | success model_4800 | 48.0 | 0.04 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | robust model_5400 | 47.5 | 0.08 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | robust model_6600 | 47.2 | 0.04 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| E | baseline model_4400 (Settle run) | 49.6 | 0.66 | 4.3 | 0.00 | 0.00 | 0.65 | 0.00 |
| E | clear model_6800 | 51.4 | 1.21 | 3.9 | 0.02 | 0.00 | 2.13 | 0.00 |
| E | clear model_6000 | 49.1 | 0.94 | 3.6 | 0.04 | 0.00 | 1.59 | 0.00 |
| E | success model_6600 | 49.9 | 1.17 | 3.2 | 0.06 | 0.00 | 2.03 | 0.00 |
| E | wheel_mean model_6400 | 48.7 | 0.33 | 2.5 | 0.00 | 0.00 | 1.45 | 0.00 |
| E | success model_4800 | 51.1 | 1.51 | 3.9 | 0.01 | 0.00 | 1.13 | 0.00 |
| E | robust model_5400 | 50.8 | 1.01 | 3.2 | 0.01 | 0.00 | 1.20 | 0.00 |
| E | robust model_6600 | 49.4 | 1.05 | 2.4 | 0.00 | 0.00 | 1.22 | 0.00 |
| F | baseline model_4400 (Settle run) | 42.1 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| F | clear model_6800 | 42.6 | 0.00 | 1.3 | 0.00 | 0.00 | 0.00 | 0.00 |
| F | clear model_6000 | 42.2 | 0.00 | 2.1 | 0.00 | 0.00 | 0.00 | 0.00 |
| F | success model_6600 | 41.5 | 0.00 | 2.7 | 0.00 | 0.00 | 0.00 | 0.00 |
| F | wheel_mean model_6400 | 41.7 | 0.00 | 0.3 | 0.00 | 0.00 | 0.00 | 0.00 |
| F | success model_4800 | 43.8 | 0.00 | 0.6 | 0.00 | 0.00 | 0.00 | 0.00 |
| F | robust model_5400 | 42.2 | 0.00 | 1.7 | 0.00 | 0.00 | 0.00 | 0.00 |
| F | robust model_6600 | 41.6 | 0.00 | 0.1 | 0.00 | 0.00 | 0.00 | 0.00 |
| G | baseline model_4400 (Settle run) | 43.3 | 0.00 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| G | clear model_6800 | 43.8 | 0.00 | 2.3 | 0.00 | 0.00 | 0.16 | 0.00 |
| G | clear model_6000 | 41.7 | 0.00 | 0.4 | 0.00 | 0.00 | 0.00 | 0.00 |
| G | success model_6600 | 43.0 | 0.00 | 2.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| G | wheel_mean model_6400 | 42.8 | 0.00 | 0.4 | 0.00 | 0.00 | 0.00 | 0.00 |
| G | success model_4800 | 44.8 | 0.00 | 1.4 | 0.00 | 0.00 | 0.01 | 0.00 |
| G | robust model_5400 | 43.6 | 0.00 | 1.5 | 0.00 | 0.00 | 0.00 | 0.00 |
| G | robust model_6600 | 43.0 | 0.00 | 0.0 | 0.00 | 0.00 | 0.04 | 0.00 |
| H | baseline model_4400 (Settle run) | 47.9 | 1.93 | 4.4 | 0.06 | 1.53 | 3.42 | 0.33 |
| H | clear model_6800 | 49.6 | 1.58 | 6.1 | 0.01 | 0.95 | 5.95 | 0.08 |
| H | clear model_6000 | 51.5 | 1.12 | 5.3 | 0.13 | 1.51 | 4.55 | 0.36 |
| H | success model_6600 | 52.2 | 1.04 | 4.4 | 0.03 | 2.25 | 3.81 | 0.39 |
| H | wheel_mean model_6400 | 50.6 | 0.36 | 4.0 | 0.00 | 0.49 | 5.46 | 0.04 |
| H | success model_4800 | 50.0 | 1.04 | 6.3 | 0.25 | 1.36 | 2.73 | 0.05 |
| H | robust model_5400 | 50.4 | 0.82 | 5.2 | 0.21 | 2.01 | 2.85 | 0.07 |
| H | robust model_6600 | 51.0 | 0.69 | 3.1 | 0.00 | 1.63 | 4.37 | 0.95 |

## 8. Posture and stance analysis

### 8.1 Posture on the flat dash from `metrics.json` (top-2 checkpoints per stage)

| checkpoint | height mean / min / max m | pitch mean deg | pitch peak | roll peak | tilt peak | height err rms m | pitch err rms deg | roll err rms deg |
|---|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 0.416 / 0.408 / 0.451 | -4.1 | -5.1 | -1.5 | 5.1 | 0.025 | 4.12 | 0.62 |
| wheel_mean model_5400 | 0.446 / 0.425 / 0.459 | -3.4 | -4.9 | -1.4 | 4.9 | 0.007 | 3.46 | 0.27 |
| wheel_mean model_5800 | 0.453 / 0.437 / 0.465 | -4.2 | -4.8 | 1.4 | 4.8 | 0.013 | 4.18 | 0.38 |
| clear model_6800 | 0.441 / 0.431 / 0.457 | -3.9 | -4.8 | 2.8 | 4.8 | 0.004 | 3.96 | 1.24 |
| clear model_6000 | 0.463 / 0.438 / 0.469 | -3.7 | -4.6 | 1.2 | 4.6 | 0.022 | 3.66 | 0.37 |
| success model_6600 | 0.460 / 0.438 / 0.469 | -2.7 | -3.5 | 1.5 | 3.5 | 0.020 | 2.76 | 0.47 |
| success model_6899 | 0.458 / 0.434 / 0.465 | -2.9 | -3.8 | -1.8 | 3.8 | 0.018 | 2.97 | 0.33 |
| robust model_5400 | 0.456 / 0.438 / 0.478 | -4.4 | -5.7 | -1.5 | 5.7 | 0.016 | 4.39 | 0.35 |
| robust model_6000 | 0.473 / 0.426 / 0.481 | -1.9 | -4.1 | 1.2 | 4.1 | 0.032 | 1.96 | 0.56 |

### 8.2 Posture and ground load on the flat dash from time series (t > 4 s)

| checkpoint | height mean / sd m | pitch mean / sd deg | roll mean / sd deg | total GRF mean / sd N | max single-foot GRF median N | max single-foot GRF peak N | wz mean rad/s |
|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 0.415 / 0.003 | -4.14 / 0.30 | -0.25 / 0.57 | 224 / 151 | 260 | 464 | -0.000 |
| clear model_6800 | 0.441 / 0.004 | -3.93 / 0.42 | +0.89 / 0.85 | 224 / 165 | 275 | 491 | -0.000 |
| clear model_6000 | 0.463 / 0.004 | -3.66 / 0.16 | -0.06 / 0.37 | 224 / 149 | 265 | 449 | 0.001 |
| success model_6600 | 0.460 / 0.004 | -2.75 / 0.27 | -0.01 / 0.47 | 224 / 169 | 285 | 488 | 0.000 |
| wheel_mean model_6400 | 0.459 / 0.003 | -3.19 / 0.34 | +0.56 / 0.63 | 224 / 159 | 257 | 489 | -0.001 |
| success model_4800 | 0.423 / 0.003 | -3.92 / 0.33 | -0.01 / 0.36 | 224 / 163 | 255 | 490 | 0.002 |
| robust model_5400 | 0.456 / 0.003 | -4.40 / 0.26 | -0.03 / 0.35 | 223 / 173 | 267 | 492 | -0.001 |
| robust model_6600 | 0.464 / 0.003 | -2.59 / 0.22 | +0.22 / 0.64 | 224 / 150 | 264 | 467 | 0.000 |

### 8.3 Posture on selected terrain cases (tilt peak deg / height min m / pitch peak deg / roll peak deg from `metrics.json`)

| checkpoint | E/uneven_8cm_s0 | E/bars_10cm_s0 | E/step_10cm_s0 | E/blocks_10cm_s0 | E/mixed_s0 | C/m10_corner_s0 | H/stack_flat_s0 |
|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 9 / 0.33 / 9.1 / 9.3 | 10 / 0.33 / -9.9 / -9.8 | 8 / 0.34 / -7.3 / 8.4 | 15 / 0.29 / 10.6 / 15.4 | 55 / 0.19 / 54.6 / 13.9 | 5 / 0.39 / -5.3 / -4.9 | 11 / 0.37 / -9.0 / -11.2 |
| wheel_mean model_5400 | 11 / 0.31 / 11.4 / -11.2 | 13 / 0.32 / 12.6 / -9.7 | 75 / 0.22 / 75.3 / -49.8 | 23 / 0.29 / 19.8 / -22.8 | 12 / 0.33 / 12.0 / 11.8 | 6 / 0.44 / -5.7 / -4.8 | 10 / 0.42 / -7.5 / 10.2 |
| wheel_mean model_5800 | 13 / 0.33 / 10.1 / 13.3 | 11 / 0.34 / 11.3 / 9.2 | 16 / 0.29 / 8.9 / 16.0 | 12 / 0.29 / 12.5 / -11.4 | 73 / 0.20 / 72.7 / 34.1 | 5 / 0.44 / -5.4 / -5.0 | 9 / 0.43 / -8.6 / 8.6 |
| clear model_6800 | 23 / 0.30 / 10.8 / 22.9 | 18 / 0.31 / 17.5 / 13.6 | 17 / 0.27 / 10.2 / 17.3 | 18 / 0.25 / 18.3 / -11.2 | 13 / 0.31 / 13.1 / 12.1 | 6 / 0.43 / -5.7 / 5.4 | 11 / 0.42 / -8.0 / 10.6 |
| clear model_6000 | 9 / 0.35 / -9.5 / -6.8 | 10 / 0.34 / -9.1 / 10.4 | 12 / 0.34 / -8.6 / 12.3 | 9 / 0.31 / 8.8 / 8.0 | 12 / 0.30 / 11.9 / -10.6 | 6 / 0.44 / -5.7 / -4.8 | 9 / 0.43 / -8.7 / -7.5 |
| success model_6600 | 24 / 0.31 / 14.2 / 24.1 | 8 / 0.35 / 8.4 / 6.4 | 13 / 0.29 / 9.7 / -13.4 | 22 / 0.30 / 17.8 / 21.7 | 17 / 0.30 / 17.0 / 11.2 | 5 / 0.44 / -3.7 / -5.4 | 7 / 0.43 / -6.7 / -6.5 |
| success model_6899 | 15 / 0.32 / 12.6 / -15.1 | 10 / 0.37 / 9.5 / 6.9 | 27 / 0.24 / 24.5 / -27.2 | 11 / 0.32 / 11.0 / 10.8 | 30 / 0.28 / 30.0 / -11.0 | 5 / 0.44 / -4.6 / -4.7 | 7 / 0.43 / -6.7 / 6.9 |
| robust model_5400 | 9 / 0.34 / 9.2 / -8.0 | 11 / 0.35 / -11.4 / -8.2 | 12 / 0.29 / -9.8 / -12.0 | 11 / 0.32 / 10.8 / -9.3 | 25 / 0.31 / 25.4 / -15.5 | 5 / 0.44 / -5.0 / 4.0 | 10 / 0.43 / -7.9 / 9.6 |
| robust model_6000 | 14 / 0.32 / 11.5 / 14.5 | 10 / 0.37 / -10.0 / -7.7 | 13 / 0.30 / 7.9 / 12.8 | 34 / 0.26 / 33.9 / 29.0 | 23 / 0.35 / 22.6 / 9.4 | 5 / 0.44 / -5.1 / 4.2 | 8 / 0.44 / -6.4 / 8.0 |

### 8.4 Stance (leg posture) on the flat dash: mean joint angle per leg, rad (hip abduction / thigh / calf), time series, t > 4 s

| checkpoint | FL | FR | RL | RR |
|---|---|---|---|---|
| baseline model_4400 (Settle run) | -0.009 +0.770 -1.594 | +0.015 +0.790 -1.602 | -0.038 +1.100 -1.610 | +0.051 +1.118 -1.604 |
| clear model_6800 | +0.009 +0.766 -1.361 | -0.005 +0.783 -1.371 | -0.181 +1.147 -1.421 | +0.168 +1.169 -1.489 |
| clear model_6000 | -0.042 +0.516 -1.294 | +0.039 +0.489 -1.296 | -0.067 +0.873 -1.390 | +0.069 +0.867 -1.383 |
| success model_6600 | -0.007 +0.606 -1.331 | +0.006 +0.590 -1.337 | -0.101 +0.907 -1.391 | +0.097 +0.898 -1.392 |
| wheel_mean model_6400 | -0.030 +0.663 -1.295 | +0.030 +0.691 -1.282 | -0.085 +0.928 -1.378 | +0.089 +0.941 -1.411 |
| success model_4800 | -0.026 +0.813 -1.493 | +0.032 +0.806 -1.522 | -0.037 +1.081 -1.526 | +0.030 +1.083 -1.525 |
| robust model_5400 | -0.028 +0.653 -1.300 | +0.029 +0.647 -1.312 | -0.127 +0.992 -1.448 | +0.126 +0.990 -1.443 |
| robust model_6600 | -0.026 +0.619 -1.273 | +0.029 +0.616 -1.297 | -0.104 +0.859 -1.365 | +0.107 +0.868 -1.361 |

Stance duration and duty factor from logged wheel contacts are in section 8.5. Standing behaviour (creep, speed rms, joint deviation under 250 N pushes) is in table 4.8.

### 8.5 Stance and duty factor from per-wheel contact logs (flat dash, t > 4 s)

The sweep time series do not contain per-wheel contact, so the six checkpoints below were re-run on the flat dash (`A/dash_flat`, same command and deploy file as the sweep) with a logging addition to `scripts/eval_scenario_dhav1w.py`: per policy tick (20 ms) the share of the 40 physics steps in which each wheel has a normal contact force above 1 N (`wheel_contact`) and the mean normal force (`wheel_force`). The re-runs reproduce the sweep's flat dash (baseline 19.96 s, vx held 5.15; clear_6800 19.36 s, 5.32). Duty factor = mean of `wheel_contact` (share of physics time). A wheel counts as in stance in a tick when its `wheel_contact` > 0.5; stance and swing durations are runs of such ticks (resolution 0.02 s; stances shorter than half a tick are not counted).

| checkpoint | vx m/s | duty FL FR RL RR | duty mean | stance mean s front / rear | stance median s front / rear | swing mean s front / rear | touchdown period s front / rear | wheels in contact (mean) | share of ticks with 0 / 1 / 2 / 3 / 4 wheels in contact | share of ticks with no wheel in contact | contact correlation FL-RR / FR-RL / FL-FR / FL-RL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline model_4400 | 5.22 | 0.24 0.21 0.27 0.29 | 0.25 | 0.043 / 0.085 | 0.040 / 0.080 | 0.158 / 0.189 | 0.200 / 0.274 | 1.04 | 0.37 / 0.22 / 0.41 / 0.00 / 0.00 | 0.033 | 0.75 / 0.72 / -0.27 / -0.35 |
| clear model_6800 | 5.37 | 0.23 0.24 0.24 0.23 | 0.24 | 0.048 / 0.045 | 0.040 / 0.040 | 0.147 / 0.155 | 0.195 / 0.200 | 0.94 | 0.41 / 0.24 / 0.35 / 0.00 / 0.00 | 0.050 | 0.66 / 0.67 / -0.32 / -0.31 |
| clear model_6000 | 5.06 | 0.22 0.21 0.28 0.28 | 0.25 | 0.037 / 0.100 | 0.040 / 0.100 | 0.148 / 0.214 | 0.185 / 0.313 | 1.04 | 0.36 / 0.24 / 0.40 / 0.00 / 0.00 | 0.086 | 0.72 / 0.73 / -0.25 / -0.34 |
| success model_6600 | 5.42 | 0.20 0.20 0.26 0.26 | 0.23 | 0.035 / 0.083 | 0.040 / 0.080 | 0.158 / 0.195 | 0.193 / 0.278 | 0.96 | 0.39 / 0.25 / 0.35 / 0.00 / 0.00 | 0.117 | 0.68 / 0.70 / -0.22 / -0.30 |
| success model_4800 | 5.53 | 0.23 0.22 0.27 0.26 | 0.24 | 0.041 / 0.072 | 0.040 / 0.080 | 0.152 / 0.186 | 0.194 / 0.257 | 0.98 | 0.41 / 0.19 / 0.40 / 0.00 / 0.00 | 0.068 | 0.78 / 0.74 / -0.27 / -0.33 |
| wheel_mean model_6400 | 5.37 | 0.22 0.23 0.26 0.27 | 0.24 | 0.040 / 0.075 | 0.040 / 0.080 | 0.136 / 0.192 | 0.176 / 0.267 | 1.01 | 0.39 / 0.20 / 0.41 / 0.00 / 0.00 | 0.063 | 0.74 / 0.74 / -0.29 / -0.34 |

Kinematic cross-check (axle height from forward kinematics and the logged joint angles; contact = axle within a threshold of the ground): the standing check passes (axle height minus 0.086 m within +-1.5 mm for all four wheels), but on the dash the duty factor depends strongly on the threshold (clear_6800: 0.28 at 3 mm, 0.47 at 5 mm, 0.58 at 10 mm, 0.77 at 30 mm). The logged-contact values above are the ones to use.

## 9. Top speeds and speed ceilings

### 9.1 Top speeds (m/s) from time series

| checkpoint | vx held (dash) | steady vx t>6 s +- sd | vx peak | best 1 s mean speed on dash | time / distance to 5 m/s | best 1 s mean speed in any case (case) |
|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 5.15 | 5.22 +- 0.06 | 5.32 | 5.24 | 3.64 s / 9.5 m | 5.75 (G/kp_1.2_s0) |
| clear model_6800 | 5.32 | 5.37 +- 0.05 | 5.46 | 5.38 | 2.84 s / 6.0 m | 5.67 (G/kp_1.2_s0) |
| clear model_6000 | 5.00 | 5.06 +- 0.06 | 5.16 | 5.08 | 3.62 s / 9.6 m | 5.51 (G/kp_1.2_s0) |
| success model_6600 | 5.35 | 5.42 +- 0.06 | 5.50 | 5.43 | 2.94 s / 6.4 m | 5.87 (G/kp_1.2_s0) |
| wheel_mean model_6400 | 5.31 | 5.37 +- 0.05 | 5.47 | 5.38 | 2.94 s / 6.4 m | 5.82 (G/kp_1.2_s0) |
| success model_4800 | 5.47 | 5.53 +- 0.06 | 5.65 | 5.55 | 2.86 s / 6.1 m | 6.00 (G/kp_1.2_s0) |
| robust model_5400 | 5.41 | 5.48 +- 0.06 | 5.57 | 5.49 | 2.94 s / 6.5 m | 5.89 (G/kp_1.2_s0) |
| robust model_6600 | 5.29 | 5.34 +- 0.05 | 5.43 | 5.35 | 3.14 s / 7.4 m | 5.81 (G/kp_1.2_s0) |

### 9.2 vx held (m/s) in full-speed cases, checkpoints with time series

| checkpoint | D/max_left | D/max_back | D/max_three | G/kp_0.8 | G/kp_1.2 | G/latency_10ms | G/latency_20ms | G/latency_30ms | G/torque_0.8 | F/mu_0.3 | F/mu_1.2 | A/dash_uneven | B/stop_from_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline model_4400 (Settle run) | 5.14 | 5.15 | 5.13 | 4.55 | 5.65 | 5.26 | 5.37 | 5.40 | 5.05 | 4.99 | 5.17 | 4.36 | 5.14 |
| clear model_6800 | 5.32 | 5.32 | 5.30 | 4.96 | 5.60 | 5.40 | 5.50 | 5.40 | 5.20 | 5.19 | 5.33 | 4.50 | 5.31 |
| clear model_6000 | 5.00 | 5.00 | 4.96 | 4.51 | 5.43 | 5.10 | 5.22 | 5.29 | 4.91 | 4.91 | 5.00 | 4.39 | 4.99 |
| success model_6600 | 5.34 | 5.34 | 5.34 | 4.84 | 5.79 | 5.43 | 5.54 | 5.55 | 5.23 | 5.25 | 5.35 | 4.59* | 5.35 |
| wheel_mean model_6400 | 5.30 | 5.30 | 5.29 | 4.84 | 5.75 | 5.38 | 5.48 | 5.52* | 5.25 | 5.21 | 5.32 | 4.59 | 5.30 |
| success model_4800 | 5.47 | 5.47 | 5.43 | 4.94 | 5.91 | 5.58 | 5.69 | 5.66* | 5.39 | 5.31 | 5.49 | 4.76 | 5.48 |
| robust model_5400 | 5.40 | 5.41 | 5.34 | 4.94 | 5.81 | 5.50 | 5.59 | 5.62 | 5.31 | 5.27 | 5.43 | 4.75* | 5.40 |
| robust model_6600 | 5.27 | 5.28 | 5.26 | 4.74 | 5.73 | 5.34 | 5.46 | 5.49 | 5.17 | 5.17 | 5.30 | 4.54* | 5.28 |

## 10. Wheel and knee limits over whole sweeps (metrics, 93 runs)

| checkpoint | runs wheel>45 | >48 | >50 | max wheel peak rad/s | median target_clip_frac | median leg_sat_frac | runs leg speed > DC no-load | runs > 12.15-equiv. | max leg_speed_peak_frac |
|---|---|---|---|---|---|---|---|---|---|
| clear model_6800 | 38 | 23 | 6 | 51.4 | 0.99 | 0.58 | 62 | 8 | 1.41 |
| clear model_6000 | 36 | 19 | 2 | 51.5 | 0.98 | 0.21 | 43 | 21 | 1.47 |
| baseline model_4400 (Settle run) | 42 | 13 | 1 | 50.6 | 0.99 | 0.46 | 35 | 11 | 1.48 |
| clear model_6899 | 38 | 19 | 6 | 51.6 | 0.98 | 0.49 | 55 | 13 | 1.49 |
| success model_6600 | 36 | 19 | 4 | 52.2 | 0.98 | 0.43 | 66 | 12 | 1.55 |
| clear model_4800 | 36 | 22 | 3 | 51.9 | 0.99 | 0.23 | 47 | 6 | 1.33 |
| clear model_5400 | 39 | 12 | 2 | 50.2 | 0.99 | 0.37 | 40 | 10 | 1.49 |
| wheel_mean model_5400 | 33 | 21 | 5 | 51.5 | 0.60 | 0.39 | 40 | 9 | 1.45 |
| wheel_mean model_5800 | 42 | 24 | 3 | 51.0 | 0.72 | 0.36 | 52 | 6 | 1.58 |
| wheel_mean model_6400 | 27 | 10 | 1 | 51.3 | 0.00 | 0.39 | 44 | 2 | 1.32 |
| success model_6899 | 41 | 21 | 8 | 50.6 | 0.99 | 0.44 | 73 | 11 | 1.47 |
| success model_5400 | 36 | 19 | 5 | 51.1 | 0.99 | 0.49 | 45 | 7 | 1.57 |
| success model_4800 | 44 | 21 | 11 | 52.7 | 0.99 | 0.50 | 50 | 9 | 1.47 |
| wheel_mean model_4800 | 31 | 8 | 3 | 50.6 | 0.00 | 0.24 | 43 | 3 | 1.36 |
| robust model_5400 | 38 | 20 | 9 | 51.3 | 0.97 | 0.37 | 52 | 9 | 1.51 |
| robust model_6000 | 36 | 19 | 5 | 51.4 | 0.85 | 0.38 | 59 | 10 | 1.47 |
| wheel_mean model_6899 | 37 | 29 | 11 | 51.6 | 0.54 | 0.26 | 46 | 6 | 1.36 |
| robust model_6600 | 35 | 19 | 4 | 51.0 | 0.58 | 0.26 | 38 | 2 | 1.42 |
| robust model_5800 | 27 | 16 | 5 | 50.6 | 0.77 | 0.30 | 51 | 12 | 1.64 |
| success model_6000 | 38 | 22 | 8 | 52.4 | 0.99 | 0.21 | 45 | 18 | 1.56 |

## 11. Training curves (TensorBoard)

Values are 100-iteration averages centred on iteration 5400 and on iteration 6850 ("@5400 / @6850"). The baseline run is the frozen-learning-rate run (its `logged learning rate` is the cached config value; the optimizer value is 1.139e-4, Section 3.2). `n/a` = the tag does not exist in that run.

| metric | Settle baseline run @5400 / @6850 | wheel_mean @5400 / @6850 | clear @5400 / @6850 | success @5400 / @6850 | robust @5400 / @6850 |
|---|---|---|---|---|---|
| mean reward | 73.7 / 71.7 | 82.1 / 82.3 | 78.9 / 80.9 | 80.2 / 81.0 | 69.7 / 73.6 |
| mean episode length | 964 / 962 | 954 / 958 | 920 / 930 | 963 / 967 | 960 / 959 |
| fell_over (termination) | 0.338 / 0.389 | 0.445 / 0.420 | 0.120 / 0.108 | 0.381 / 0.325 | 0.392 / 0.404 |
| self_collision termination | n/a / n/a | n/a / n/a | 0.674 / 0.598 | n/a / n/a | n/a / n/a |
| base_contact (termination) | 2.2e-3 / 3.5e-3 | 5.2e-3 / 3.8e-3 | 0.0e+0 / 2.5e-3 | 3.2e-3 / 1.3e-3 | 0.0e+0 / 7.7e-3 |
| fleet speed cap | 6.10 / 5.90 | 6.20 / 6.30 | 6.30 / 6.20 | 6.40 / 6.30 | 6.30 / 6.30 |
| at-cap abs error | 0.770 / 0.617 | 0.702 / 0.796 | 0.760 / 0.662 | 0.878 / 0.881 | 0.800 / 0.865 |
| at-cap fall frac | 1.9e-3 / 1.3e-3 | 5.5e-3 / 0.0e+0 | 5.6e-3 / 6.0e-3 | 4.1e-3 / 3.8e-3 | 7.6e-3 / 4.2e-3 |
| terrain level mean | 13.2 / 13.8 | 13.2 / 13.7 | 13.0 / 13.4 | 13.5 / 13.4 | 13.2 / 13.6 |
| cap blocks | 2.75 / 2.75 | 2.73 / 3.25 | 2.25 / 2.50 | 2.50 / 3.00 | 3.00 / 3.25 |
| cap drop | 5.00 / 5.00 | 5.00 / 5.00 | 5.50 / 5.50 | 5.50 / 5.50 | 5.50 / 5.50 |
| cap obstacles | 4.50 / 3.91 | 4.50 / 4.50 | 4.25 / 4.50 | 4.25 / 4.25 | 4.50 / 4.25 |
| cap random_rough | 4.50 / 4.25 | 4.75 / 4.75 | 4.75 / 4.75 | 4.75 / 4.75 | 4.50 / 4.50 |
| cap uneven | 5.50 / 5.16 | 5.50 / 5.50 | 5.50 / 5.50 | 5.50 / 5.50 | 5.50 / 5.25 |
| terrain fall frac flat | 0.030 / 0.028 | 0.052 / 0.028 | 0.102 / 0.082 | 0.039 / 0.041 | 0.055 / 0.048 |
| terrain fall frac blocks | 0.103 / 0.127 | 0.118 / 0.157 | 0.110 / 0.135 | 0.073 / 0.072 | 0.115 / 0.118 |
| terrain fall frac obstacles | 0.154 / 0.247 | 0.210 / 0.232 | 0.352 / 0.337 | 0.176 / 0.160 | 0.163 / 0.192 |
| terrain fall frac random_rough | 0.088 / 0.065 | 0.084 / 0.060 | 0.213 / 0.154 | 0.078 / 0.052 | 0.060 / 0.092 |
| terrain fall frac uneven | 0.032 / 0.035 | 0.067 / 0.032 | 0.127 / 0.089 | 0.080 / 0.075 | 0.039 / 0.079 |
| terrain fall frac drop | 0.135 / 0.101 | 0.154 / 0.103 | 0.250 / 0.248 | 0.155 / 0.095 | 0.137 / 0.091 |
| reward self_collision | -0.010 / -0.013 | -0.014 / -0.014 | -4.1e-3 / -3.8e-3 | -0.014 / -9.1e-3 | -0.013 / -0.019 |
| reward leg_pair_clearance_xz | -1.5e-3 / -1.3e-3 | -2.0e-3 / -1.6e-3 | -4.2e-4 / -3.4e-4 | -1.5e-3 / -1.1e-3 | -1.6e-3 / -2.5e-3 |
| reward zero_command_speed | -0.070 / -0.066 | -0.067 / -0.066 | -0.063 / -0.065 | -0.064 / -0.067 | n/a / n/a |
| reward axis_zero_command | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a | -0.240 / -0.233 |
| reward stand_still | -0.019 / -0.022 | -0.019 / -0.019 | -0.019 / -0.019 | -0.019 / -0.023 | -0.023 / -0.026 |
| reward no_command_motion | -0.051 / -0.046 | -0.044 / -0.043 | -0.067 / -0.063 | -0.068 / -0.059 | -0.056 / -0.052 |
| reward push_recovery_lateral | -0.012 / -0.012 | -0.011 / -0.011 | -0.010 / -0.011 | -0.012 / -0.011 | -0.019 / -0.018 |
| reward track_lin_vel_x | 1.38 / 1.34 | 1.43 / 1.44 | 1.39 / 1.39 | 1.48 / 1.44 | 1.41 / 1.41 |
| reward sprint_speed | 0.436 / 0.389 | 0.514 / 0.483 | 0.461 / 0.481 | 0.505 / 0.461 | 0.448 / 0.435 |
| reward stride_stroke_length | 0.225 / 0.216 | 0.293 / 0.256 | 0.175 / 0.188 | 0.203 / 0.191 | 0.231 / 0.296 |
| reward stride_frequency | 0.030 / 0.052 | 0.054 / 0.041 | 0.035 / 0.041 | 0.035 / 0.038 | 0.036 / 0.064 |
| reward fall_penalty | -0.016 / -0.018 | -0.022 / -0.019 | -0.037 / -0.032 | -0.018 / -0.015 | -0.017 / -0.019 |
| reward roll_attitude | -0.100 / -0.083 | -0.084 / -0.076 | -0.067 / -0.072 | -0.088 / -0.074 | -0.095 / -0.080 |
| reward calf_over_no_load | -0.238 / -0.179 | -0.243 / -0.193 | -0.145 / -0.180 | -0.198 / -0.183 | -0.219 / -0.242 |
| reward wheel_over_no_load | -0.028 / -0.022 | -0.027 / -0.021 | -0.030 / -0.027 | -0.039 / -0.030 | -0.032 / -0.029 |
| reward smoothness | -0.275 / -0.280 | -0.277 / -0.271 | -0.260 / -0.251 | -0.274 / -0.264 | -0.277 / -0.274 |
| reward action_rate | -0.373 / -0.396 | -0.397 / -0.400 | -0.360 / -0.370 | -0.383 / -0.375 | -0.407 / -0.421 |
| reward flight_penalty | -0.192 / -0.205 | -0.189 / -0.199 | -0.174 / -0.181 | -0.186 / -0.197 | -0.187 / -0.190 |
| logged learning rate | 1.0e-3 / 1.0e-3 | 4.9e-5 / 4.7e-5 | 2.3e-5 / 2.6e-5 | 2.4e-5 / 3.1e-5 | 4.1e-5 / 4.1e-5 |
| kl_all | n/a / n/a | 0.014 / 0.013 | 0.012 / 0.013 | 0.013 / 0.013 | 0.013 / 0.014 |
| fast-expert mean abs wheel action | 10.9 / 8.11 | 8.54 / 8.37 | 32.4 / 24.4 | 33.5 / 17.9 | 12.7 / 8.79 |
| fast-expert route share | 0.184 / 0.141 | 0.238 / 0.216 | 0.204 / 0.212 | 0.207 / 0.206 | 0.198 / 0.184 |
| mean std | 0.424 / 0.422 | 0.423 / 0.420 | 0.422 / 0.412 | 0.423 / 0.414 | 0.423 / 0.418 |
| entropy | 8.90 / 8.82 | 8.86 / 8.74 | 8.82 / 8.37 | 8.87 / 8.49 | 8.85 / 8.65 |
| value loss | 2.43 / 2.13 | 2.74 / 2.45 | 1.91 / 2.00 | 2.36 / 2.22 | 2.50 / 2.82 |
| error_vel_xy | 2.96 / 2.82 | 2.73 / 3.00 | 2.71 / 2.73 | 2.91 / 2.99 | 3.12 / 3.07 |

Additional TensorBoard values:

- Mean reward over the last 300 iterations (mean +- per-iteration sd): baseline 72.77 +- 4.9, wheel_mean 82.03 +- 4.8, clear 81.98 +- 3.8, success 82.27 +- 4.7.
- Fleet speed cap, last 300 iterations: baseline 5.905, wheel_mean 6.300, clear 6.200, success 6.300.
- Fleet speed cap at iteration 4900: wheel_mean 6.02, clear 6.10, success 6.40, robust 6.10 (baseline 6.10). The success run's at-cap absolute error was 0.607 at iteration 4450.
- wheel_mean run (own metrics): wheel_mean_coef 0.025 / 0.050 at iteration 4450 / 4900 onwards; `wheel_mean_excess` 0.794 at 4450, 9.6e-3 at 4900, 1.8e-2 at 5400, 4.4e-2 at 5900, 5.3e-3 at 6400, 1.0e-2 at 6850; `wheel_mean_over_frac` 0.258 at 4450, 0.044, 0.086, 0.192, 0.029, 0.055 at 6850; `wheel_mean_grad_norm` 71.1 at 4450, 0.354, 0.621, 1.64, 0.202, 0.391 at 6850; mean abs wheel mean 6.31 at 4450, 5.54 at 6850.
- Robust run: `axis_zero_command` -0.277 at 4600, -0.260 at 4800, -0.232 at 6000, -0.231 at 6800, -0.232 at 6899 (the baseline's `zero_command_speed` is about -0.065 to -0.080).
- Training throughput: 14.0k to 17.4k frames/s for all runs; the success run's last window 8.7k.

Checkpoint-level training values (100-iteration windows ending at the checkpoint; reward / fell_over / self_collision reward / fleet cap / at-cap abs err):

| iteration | wheel_mean | clear | success | robust |
|---|---|---|---|---|
| 4800 | 66.3 / 0.490 / -0.017 / 6.00 / 0.632 | 64.4 / 0.190 / -4e-3 / 6.10 / 0.782 | 63.9 / 0.495 / -0.015 / 6.33 / 0.557 | 52.0 / 0.464 / -0.012 / 6.10 / 0.789 |
| 5400 | 82.3 / 0.453 / -0.013 / 6.20 / 0.723 | 77.5 / 0.143 / -4e-3 / 6.30 / 0.694 | 79.5 / 0.413 / -0.015 / 6.40 / 0.878 | 69.5 / 0.380 / -0.011 / 6.30 / 0.750 |
| 5800 | 84.1 / 0.360 / -0.014 / 6.20 / 0.669 | 79.2 / 0.116 / -4e-3 / 6.20 / 0.902 | 80.3 / 0.413 / -0.015 / 6.40 / 0.914 | 70.1 / 0.362 / -0.013 / 6.30 / 0.863 |
| 6000 | 79.5 / 0.459 / -0.016 / 6.20 / 0.648 | 81.2 / 0.112 / -3e-3 / 6.20 / 0.844 | 81.4 / 0.387 / -0.011 / 6.40 / 0.853 | 73.9 / 0.381 / -0.012 / 6.30 / 0.882 |
| 6400 | 83.0 / 0.484 / -0.016 / 6.30 / 0.687 | 81.6 / 0.100 / -4e-3 / 6.20 / 0.751 | 82.5 / 0.290 / -0.012 / 6.40 / 0.884 | 71.4 / 0.411 / -0.015 / 6.30 / 0.811 |
| 6600 | 82.0 / 0.474 / -0.014 / 6.30 / 0.733 | 81.6 / 0.142 / -4e-3 / 6.20 / 0.658 | 83.2 / 0.273 / -9e-3 / 6.30 / 0.883 | 74.4 / 0.354 / -0.017 / 6.30 / 0.986 |
| 6800 | 81.1 / 0.446 / -0.015 / 6.30 / 0.760 | 83.0 / 0.117 / -3e-3 / 6.20 / 0.688 | 82.4 / 0.306 / -1e-2 / 6.30 / 0.800 | 73.8 / 0.391 / -0.016 / 6.30 / 0.861 |
| 6899 | 82.6 / 0.419 / -0.014 / 6.30 / 0.801 | 80.9 / 0.114 / -4e-3 / 6.20 / 0.662 | 82.3 / 0.321 / -9e-3 / 6.30 / 0.887 | 73.3 / 0.418 / -0.020 / 6.30 / 0.865 |

For the clear run, the self_collision termination per iteration at the same iterations: 4800 0.762, 5400 0.671, 5800 0.652, 6000 0.544, 6400 0.660, 6600 0.728, 6800 0.584, 6899 0.598.

## 12. Earlier and local experiments (values)

### 12.1 The Settle line before the stage runs (old sweep: 114 cases including payloads of 15, 20, 25 kg; limits vx 5.5, vy +-0.5, wz +-1.0; DC actuator model)

| | model_4400 @5.5 | model_4800 @5.5 | model_5400 @5.5 | model_5400 @6.0 |
|---|---|---|---|---|
| passes | 103/114 | 87/114 | 97/114 | 94/114 |
| group A / E / G / H | 4/4, 12/18, 11/11, 4/9 | 1/4, 1/18, 10/11, 3/9 | 3/4, 8/18, 11/11, 3/9 | 3/4, 5/18, 11/11, 3/9 |
| runs with self-collision | 9 | 25 | 16 | 19 |
| runs with fall / unfinished | 5 | 7 | 6 | 6 |
| runs with body contact | 11 | - | 10 | 8 |
| flat dash (100 m) | 19.90 s, held 5.16 | 19.99 s, 5.13 | 19.63 s, 5.19 | 19.62 s, 5.19 |
| uneven dash seed 0 | 24.60 s, 4.44 | fail | 24.02 s, 4.51 | 24.32 s, 4.58 |
| 25 kg no shift dash | 22.85 s, 4.52 | - | 23.73 s, 4.31 | 24.18 s, 4.23 |
| runs wheel peak > 45 / > 48 / > 50 | 60 / 19 / 4 | - | 49 / 24 / 9 | 48 / 27 / 12 |
| max wheel peak | 52.2 | - | 51.2 | 50.9 |
| runs with a leg joint > 12.15 rad/s-equivalent | 13 | 8 | 21 | 18 |

Training values of these three checkpoints (100-iteration windows): iteration 4400 reward 37.6, fell_over 0.467, `self_collision` reward -0.0120, std stage 1.5; 4800 reward 57.6, 0.425, -0.0267; 5400 reward 73.0, 0.388, -0.0110. Payload group C (old sweep, 25 kg cases included): share of time a wheel was above 45 rad/s 4.70 % (4400) and 2.49 % (5400); hip torque at its 40 N.m limit for 48 % of the time on FL and RL in `m25_y+7` of 4400 (mean |tau| 22.5 / 19.6 N.m on those hips against 8.7 / 9.0 on the others).

### 12.2 Single local runs of model_5400 (flat/terrain commands passed explicitly; local `deploy.yaml` carried vx +-0.5)

- `view_push` (flat, command 5 m/s, three 250 N x 0.1 s alternating pushes): 20.34 s, vx held 5.02, peak 5.32; acceleration to 90 % of command in 1.36 s over 3.71 m; roll peak -7.6 deg, pitch peak -5.6 deg; cost of transport 0.680, power 761 W mean / 1091 W peak; wheel peak 48.8 rad/s (per-wheel peaks 43.9 / 47.5 / 48.6 / 43.2), above 40 rad/s for 56.7 % of the time (by the evaluator's definition), about 0.1 % of wheel samples above 45; raw wheel action p50 13.17 (target 65.8 rad/s), clipped on 98.4 % of steps; legs torque-saturated 20.7 %, wheels 98.7 %; push excursions 0.40 / 0.53 / 0.44 m, roll 7.6 / 7.1 / 7.3 deg.
- `view_blocks` (blocks 10 cm, command 5.5, 58 m): mean vx 3.83, rms error 1.72, tilt peak 11.0 deg, height min 0.353 m, wheel peak 47.6, leg speed peak 1.49 x the DC no-load speed (calf up to 13.6 rad/s on FR), foot GRF peak 7.9 body weights, body contact 0.111 s at 8.2 s run time (x = 26.4 m): trunk height above terrain fell from 0.49 to 0.355 m in 0.25 s, vx fell 3.6 -> 3.0 m/s, pitch and roll within +-3 deg, all four calves at 6 to 8.7 rad/s. The touching geometry is not recorded.
- `view_uneven` (uneven 8 cm, command 5): 25.37 s, vx mean 4.01, tilt peak 20.0 deg, height min 0.317 m, self-collision 0.007 s, calf speed 1.39 x DC no-load, foot GRF peak 16.9 body weights.

### 12.3 Yaw drift without heading hold (flat, 25 s, explicit command)

Mean yaw rate (rad/s) of `model_4400` (single run per speed): command 1.5: -0.020; 2.5: +0.012; 3.0: +0.034; 3.4: +0.090 (108 deg in 21 s, 49.7 m lateral); 3.8: +0.039; 4.2: -0.006; 4.6: -0.007; 5.5: +0.035. Thigh joint position standard deviation at 3.0 m/s: 0.002 rad; at 3.4 m/s: 0.07 rad. For `model_5400`: 3.0: -0.050; 3.4: -0.009; 3.8: +0.003; 4.6: +0.041; 5.5: +0.029. Three seeds gave identical results for every checkpoint and speed. With the sweep's heading hold (`line`) the mean yaw rate of `model_4400` at 5.2 m/s is -0.0004 rad/s. In the 93-case sweep (`B/drift_no_hold`, command max), final heading error: see table 4.8.

### 12.4 Speed decomposition ladder for `model_4400` (commanded speed, flat, no heading hold, local runs)

| command | vx | wheel rim (0.086 x mean wheel speed) | remainder | thigh speed p95 | calf speed p95 |
|---|---|---|---|---|---|
| 3.0 | 3.04 | 3.29 | -0.25 | 0.0 | 0.1 |
| 3.4 | 3.42 | 3.30 | 0.12 | 2.0 | 2.0 |
| 3.8 | 3.84 | 3.30 | 0.54 | 3.2 | 3.7 |
| 4.2 | 4.30 | 3.30 | 1.00 | 4.6 | 5.5 |
| 4.6 | 4.78 | 3.30 | 1.48 | 6.4 | 7.6 |
| 5.5 | 5.23 | 3.30 | 1.93 | 8.3 | 8.6 |

### 12.5 Local one-factor-out re-run of the stacked-bars failure (bars 10 cm, seed 1, 7 s, 20 ms latency etc.; local DC actuator model; one run per variant)

Full stack = payload 10 kg with COM shift (+7, +7, +14 cm), three 250 N pushes (alternating), random friction 0.3 to 1.0, latency 20 ms, observation noise 1 and encoder bias 0.015.

| variant | clear model_6800 | baseline model_4400 |
|---|---|---|
| full | fell (roll) at 2.1 s, x 5.6 m | self-collision 0.04 s at 5.8 s, no fall in 7 s |
| no payload | self-collision 0.05 s at 2.6 s, no fall | self-collision 0.05 s at 2.0 s, no fall |
| no push | fell (pitch) at 2.2 s, x 5.8 m | fell (pitch) at 2.5 s, x 6.0 m |
| no friction randomisation | fell (roll) at 2.1 s, x 5.5 m | fell (pitch) at 4.5 s, x 12.7 m |
| no latency | fell (pitch) at 4.7 s, x 12.3 m | ok |
| no noise / bias | fell (pitch) at 1.9 s, x 4.9 m | fell (roll) at 3.3 s, x 8.3 m |
| terrain only | ok | ok |

In the 93-case sweeps all `stack_bars` cases of all 20 checkpoints fail; the early falls in the checkpoints with time series occur at x of about 5 to 6 m and t of about 2 s (Section 6.4 lists first contacts). A local run of `stack_uneven` (seed 0, `model_4400`) passed while the server run fell (roll).

### 12.6 WheelMean smoke runs (4400 -> 4419)

| | no warm-up | warm-up 100 updates |
|---|---|---|
| first-update `kl_all` | 1.08 | 0.012 |
| `kl_all` afterwards | 0.012 to 0.014 | 0.010 to 0.017 |
| learning rate | 1e-5 -> 1.5e-5 | 1e-5 -> 2.25e-5 |
| reward 4400 -> 4419 | -0.27 -> 16.0 | -0.27 -> 18.4 |
| `wheel_mean_grad_norm` first iteration | 146 | 147 |
| `wheel_mean_excess` | 0.80 -> about 0.05 | 1.10 -> 5.5 at iteration 4410 (coefficient 0.005) |

## 13. Mapping of each change to the results observed after it

Each row lists a change, the values observed in training and in the sweeps afterwards, and a candidate link. The "candidate link" column is **[hypothesis]** unless stated: the stages were not run in isolation from each other's confounds (Section 3.3), and no ablation separated them. Sweep numbers refer to Section 4 (checkpoints from iteration 5400 on, stage mean, 93 cases) unless stated.

| # | Change | Stage(s) | Observed in training | Observed in the sweeps | Candidate link [hypothesis] |
|---|---|---|---|---|---|
| 1 | Adaptive learning rate working (baseline had a frozen 1.139e-4); lr start 1e-5 | all four | learning rate 2.3e-5 to 7.1e-5, `kl_all` 0.012 to 0.014; reward at 6850: baseline 71.7, wheel_mean 82.3, clear 80.9, success 81.0, robust 73.6 | flat dash (stage mean): baseline 19.96 s, wheel_mean 19.40, clear 19.86, success 19.52, robust 19.45; vx held 5.15 / 5.30 / 5.17 / 5.28 / 5.30 | The speed and reward gains appear in all four stages; no stage run exists without this change, and training was also 2500 iterations longer, so the two cannot be separated |
| 2 | Wheel-mean hinge beyond +-9 (coefficient 0.05, warm-up 100) | wheel_mean | fast-expert mean abs wheel action 8.54 / 8.37 (@5400 / @6850) against 32.4 / 24.4 (clear), 33.5 / 17.9 (success), 10.9 / 8.11 (baseline), 12.7 / 8.79 (robust); `wheel_mean_excess` 0.010 at 6850 | stage mean runs with a leg joint beyond 12.15 rad/s-equivalent 5.8 (baseline 11, clear 13.0, success 12.0, robust 8.2); `wheel_mean_6400`: 27 runs with wheel peak > 45 (baseline 42); self-collision runs 16.0 (baseline 8); terrain families: blocks 0.00, step 0.00, mixed 0.08, bars 0.75, uneven_8cm 0.67, dash_uneven 0.58; `latency_30ms` 0.50; shifted payload cases above 10 kg failed in the 114-case sweep (not in the 93-case set) | A bounded wheel command may reduce back-driven wheel and knee speeds; the same bound may limit wheel compensation on terrain and under latency |
| 3 | Self-collision termination (any force > 1 N) | clear | `self_collision` termination 0.674 / 0.598 per iteration; `fell_over` 0.120 / 0.108 (others 0.32 to 0.45); `self_collision` reward -4.1e-3 / -3.8e-3 (others -9e-3 to -0.019); `leg_pair_clearance_xz` -4.2e-4 / -3.4e-4 (others -1.1e-3 to -2.5e-3); terrain fall fractions at 6850: flat 0.082, random_rough 0.154, drop 0.248, obstacles 0.337 (baseline 0.028, 0.065, 0.101, 0.247); mean episode length 930 | self-collision runs: 12 / 13 / 6 / 5 / 9 for iterations 4800 / 5400 / 6000 / 6800 / 6899 (baseline 8); stage mean 8.2; passes 78 / 79 / 87 / 85 / 83 (baseline 84); terrain families: bars 1.00, uneven_8cm 1.00, mixed 0.67, blocks 0.50, step 0.75; `drop_and_brake` 0.75 | The termination ended episodes at the contact and the penalty and clearance terms dropped; the sweep effect appears from iteration 6000 on, not at 4800 / 5400 |
| 4 | Collision-aware exams (self-contact counts as a fall) | success | `self_collision` reward -0.014 / -9.1e-3 (baseline -0.010 / -0.013); terrain fall fraction blocks 0.073 / 0.072 (lowest); cap blocks 2.50 / 3.00 | self-collision runs 15 / 15 / 23 / 11 / 15 for 4800 / 5400 / 6000 / 6600 / 6899 (stage mean 16.0); passes 72 / 78 / 70 / 82 / 78; blocks family 0.08, mixed 0.08, step 0.75 | The exam change does not act on the policy directly (no reward or termination changed); its training signal for the policy is the same as the baseline's |
| 5 | Fleet cap raise ceiling 6.5 | success | fleet cap 6.33 at 4800, 6.40 from 5000 to 6400, 6.30 from 6600 on; at-cap abs error 0.878 / 0.881 (raise bar at cap 6.4: max(0.35, 0.64) = 0.64) | `success_4800`: vx held 5.47, flat dash 18.86 s, 12 falls, terrain E 4/18 | The cap also reached 6.2 to 6.3 in wheel_mean and clear without this change; the success cap rose earlier (iteration 4900: success 6.40, wheel_mean 6.02, clear 6.10, robust 6.10) |
| 6 | Per-terrain ceilings +0.5 (`Ceil`) | clear, success, robust | cap drop 5.50 (reaches the new ceiling) in the three; baseline and wheel_mean 5.00. Other columns stayed at or below the old ceilings: uneven 5.25 to 5.50, random_rough 4.50 to 4.75, obstacles 4.25 to 4.50, blocks 2.50 to 3.25 | no isolated effect measurable | Only the drop column used the higher ceiling; the other columns' exams did not promote (relative error 0.13 to 0.17 against the 0.12 bar for uneven/rough; fall bound 0.15 to 0.19 for blocks and 0.10 to 0.16 for obstacles against the 0.10 bar, in the four non-robust runs at 6850) |
| 7 | Payload-free share 0.25 -> 0.10 and push cooldown 5-10 -> 3-6 s | robust | `push_recovery_lateral` -0.019 / -0.018 (others -0.010 to -0.012); `fell_over` 0.392 / 0.404; caps rough 4.50, uneven 5.50 -> 5.25, blocks 3.00 -> 3.25; reward 69.7 / 73.6 | terrain families: bars 0.25, blocks 0.00, step 0.00, mixed 0.00, uneven_8cm 0.42, dash_uneven 0.58; self-collision runs 19 / 23 / 19 / 22 (stage mean 20.8); falls stage mean 3.5 (lowest); `stack_bars` 0, `stack_uneven` 0 | More loaded and pushed episodes per unit of training time may leave fewer terrain episodes without disturbance; the stacked cases did not improve |
| 8 | Per-axis standstill penalty (replaces `zero_command_speed`) | robust | `axis_zero_command` -0.240 / -0.233 (does not fall during training); `stand_still` -0.023 / -0.026 (others -0.019 to -0.023); `no_command_motion` -0.056 / -0.052 | standing cases: see table 4.8 (stand creep, speed rms) | The term also charges sway and yaw rate above the dead zone while running forward, where the commanded vy and yaw are zero |
| 9 | Resume from `model_4400` with curricula restored | all | fleet cap and per-terrain caps start at the 4400 values (6.10; blocks 2.5, drop 5.0, obstacles 4.5, rough 4.5, uneven 5.5) | `settle_4400_4400` at the new limits: 84 passes /93, 8 self-collisions, terrain E 15/18 | Baseline at the new limits passes more terrain cases than the stage means (Section 4.4) |

## 14. Observations that conflict across stages (values only)

1. **Training metrics against sweeps.** Reward at 6850: wheel_mean 82.3, clear 80.9, success 81.0 (equal within the 4 to 5 per-iteration sd); passes in the sweep (stage mean) 74.0, 83.5, 77.0. Clear has the worst training terrain fall fractions (flat 0.082, obstacles 0.337, drop 0.248) and the lowest terrain level (13.4) yet the best terrain pass rates in the sweeps. Success has the lowest training blocks fall fraction (0.072) and a blocks pass rate of 0.08 in the sweeps (step 0.75).
2. **Speed against robustness.** Stage means: wheel_mean flat dash 19.40 s with 16.0 self-collision runs and 74.0 passes; clear 19.86 s with 8.2 and 83.5; success 19.52 s with 16.0 and 77.0; robust 19.45 s with 20.8 and 72.2; baseline 19.96 s with 8 and 84. `success_4800`: fastest checkpoint (18.86 s, 5.47 m/s) with 72 passes and 12 falls.
3. **Two collision-targeting changes.** Clear (termination) and success (exams that count collisions): self-collision runs 8.2 against 16.0 (stage means); `self_collision` reward at 6850 -3.8e-3 against -9.1e-3.
4. **Wheel-mean penalty and clear.** Fast-expert wheel action 8.37 (wheel_mean) against 24.4 (clear) and 17.9 (success); knee-speed runs 5.8 against 13.0 and 12.0; self-collision runs 16.0 against 8.2; `latency_30ms` pass rate 0.50 against 1.00.
5. **Fleet cap against its exam bar.** At-cap abs error at 6850: success 0.881 (cap 6.30), robust 0.865 (6.30), wheel_mean 0.796 (6.30), clear 0.662 (6.20), baseline 0.617 (5.90). The raise bar is `max(0.35, 0.10 x cap)` (0.63 at 6.3), the lowering bar 1.0 m/s.
6. **Robust frequency changes against curricula.** Robust caps rough 4.50 and uneven 5.25 at 6850 against 4.75 and 5.50 in wheel_mean, clear and success; blocks 3.25 (equal to wheel_mean, highest).
7. **Training length against sweep outcome.** Reward rose in every stage from 4800 to 6899, but sweep passes do not rise monotonically: wheel_mean 74, 75, 74, 75, 72 (4800 to 6899); success 72, 78, 70, 82, 78; robust 74 (5400), 70, 74, 71; clear 78, 79, 87, 85, 83. In the earlier line passes went 103 (4400), 87 (4800), 97 (5400).
8. **Stacked cases.** `stack_bars` 0 of 3 for every checkpoint of every stage including robust (which trained disturbances twice as often); `stack_uneven` passes 0 to 1 of 3 per checkpoint; `stack_flat` passes except wheel_mean 0.75 and robust / success 0.92.

## 15. Open problems stated as facts

1. Flat steady speed of all 20 evaluated checkpoints is 5.0 to 5.5 m/s; the best sustained value is 5.53 m/s (`success_4800`, t > 6 s) and the best one-second mean in any case is 6.00 m/s (`success_4800` in `G/kp_1.2`, PD gains x 1.2). Commanded 6.0 gives the same held speed as commanded 5.5 in the earlier sweeps (19.62 s against 19.63 s).
2. The wheel rim contributes 3.22 to 3.30 m/s in every checkpoint with a time series (mean wheel speed 37.5 to 38.3 rad/s); the remainder is 1.76 to 2.23 m/s (Section 7.2).
3. Stacked terrain cases (payload 10 kg with COM shift, pushes, random friction, 20 ms latency, noise, bias; bars and uneven) fail for every checkpoint; the failures in the checkpoints with time series occur at x about 5 to 6 m for bars.
4. Self-collisions on blocks, mixed and step terrain remain in every stage; the minimum number of runs with a self-collision in a sweep is 5 (`clear_6800`).
5. A wheel above 45 rad/s occurs in 27 to 44 of 93 runs per checkpoint (Section 10); in the 10 kg payload group the peak is 42.6 to 47.4 rad/s depending on the checkpoint.
6. Yaw drift without heading hold is checkpoint-dependent (final heading error from 0.7 to 47.9 degrees in 100 m, table 4.8 and Section 12.3).
7. Unknown: judge rule for wheel speed; stance and duty factor of the robust checkpoints and of the sweep checkpoints without a re-run; behaviour of the `all` stage; behaviour of `robust_6899`. Known from section 6.6: the colliding pair is the same-side front and rear wheel (FL-RL or FR-RR) in almost every stage and checkpoint.

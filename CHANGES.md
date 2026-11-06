# Changes from xTerra's starting code

Everything below is relative to xTerra's starting code (`7f3f6fb`) plus xTerra's own
sync (`091b9df`). Principle throughout: **new behaviour lives in new task IDs and opt-in
parameters**, so every earlier task (including xTerra's `…-Dhav1w-Phase1`) builds the same
way and old runs stay reproducible. The only exception is commit `4877124` (reward bug
fixes in the shared Phase1 config, made on purpose; see §4).

Branch: `umang` (pushed from local `umang-updated`). Latest: `e8ea289`.

## Task IDs (all `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-…`)

| Task suffix | Actor | Speed curriculum | Rewards / terrain | Added in |
|---|---|---|---|---|
| `Phase1` | MLP (xTerra) | xTerra: cap from terrain level, 0.5 → 1.0 m/s | xTerra + §4 fixes | xTerra |
| `VPIES`, `VPIES-Scan`, `VPIES-NoScaffold` | VPIES | xTerra's | as Phase1 | `e7fa9bf` |
| `Phase1-SpeedCurr[-Open]`, `VPIES-SpeedCurr[-Open]` | MLP / VPIES | tracking-gated (§2) | per-command reward width; `-Open` = open-ground terrain mix | `c969747` |
| `Phase1-SpeedCurr-V2`, `VPIES-SpeedCurr-V2` | MLP / VPIES | + flat-only, absolute-error gate | + Batch A (§6) | `3d86794` |
| `Phase1-SpeedCurr-V2-Hard`, `VPIES-SpeedCurr-V2-Hard` | MLP / VPIES | + 120-episode decisions | + Batch B terrain and rewards (§7) | `e8ea289` |
| `Phase1-SpeedCurr-V2-LegProp`, `VPIES-SpeedCurr-V2-LegProp` | MLP / VPIES | V2-Mid rules, cap set once to 3.0 then raised only by the exam | V2-Mid + log-only gait / thrust metrics (§8) | this commit |

All variants share the same observations, actions, robot, actuators, decimation and PPO
settings as their base (verified by building every config with real mjlab and diffing),
so a checkpoint warm-starts between any VPIES variants (and between MLP variants), and
`deploy.yaml` / `agent.yaml` describe the same contract.

---

## 1. VPIES architecture — `e7fa9bf`

Ma et al., *VPIES*, RA-L 2026 (Eqs. 5–14, 21; Tables I–II). Files: `xterra_loco/vpies/`
(`model.py`, `ppo.py`), `config/dhav1w/vpies_env_cfg.py`, additions to `rl_cfg.py`,
`rl/runner.py`, `rl/logging.py`, `config/dhav1w/__init__.py`; `tests/test_vpies.py`.

- **Actor** `VpiesActor` (rsl-rl `MLPModel` subclass): input is the term-major 50-frame
  history (60-d frame). Short encoder on the last 5 frames [128, 64]; long encoder on 50
  frames (per-frame MLP → 3 causal Conv1d, 32 ch, k [8, 5, 5], s [4, 1, 1] → 416 → 64);
  velocity estimator `f_V` [128, 64, 32] → 3 on `stopgrad(h_long)`; scaffold encoder on
  privileged `x_t` (height scan [+ wheel contact forces]) → μ, log σ (12-d latent z).
  Head input (Eq. 13): `[h_short, h_long, z, o_t, stopgrad(v̂)]` = 203 → MLP [512, 256, 128].
  At deploy z = 0 (Eq. 14).
- **PPO** `VpiesPPO`: stored reparameterisation noise ε (ratio exactly 1 on the first
  minibatch), `+β·KL(z)` in the loss, S-KL β schedule (Eqs. 6–10, Table II: η_J 1e-3,
  s 5e-2, η_KL 5e-4, τ0 5.5, κ 600, β ∈ [0.01, 0.5]); velocity loss `‖f_V(sg(h_long)) − v‖²`
  (Eq. 21) with its own Adam (lr 1e-3), excluded from PPO's optimizer and gradient clip;
  scaffold normaliser updated once per iteration after all minibatches; S-KL / estimator
  state saved and restored.
- **Env** (`vpies_env_cfg.py`): actor history 6 → 50; training-only groups `vel_target`
  (`root_link_lin_vel_b`) and `scaffold`. Neither reaches the actor or `deploy.yaml`.
- **Runner** `XTerraVpiesRunner`: startup check that env history / term widths match the
  model; writes `model_N_jit.pt` (TorchScript, Eq. 14) next to every checkpoint — the
  evaluator only rebuilds plain MLPs from state dicts, so VPIES is evaluated / deployed
  through the jit file.

## 2. Tracking-gated speed curriculum + command-relative terrain — `c969747`

Files: `xterra_loco/curriculum/tracking.py` (pure torch, CPU-tested),
`config/dhav1w/speed_curriculum_cfg.py`, `mdp/commands.py` (opt-in flags),
`mdp/curriculums.py` (re-export), `mdp/rewards.py` (per-command-width rewards),
`scripts/train_ablation_dhav1w.sh`, `tests/test_speed_curriculum.py`.

- **Speed cap** (`speed_from_tracking`): replaces xTerra's terrain-level-driven cap.
  Starts 0.5, ±0.25 m/s, range [0.5, 4.0]; reverse = −min(cap, 1.0). Only **held at-cap
  episodes** count (`hold_atcap_episode`: chosen at episode start, straight dash from
  standing, no heading change, for the whole episode). Each episode is tagged at its start
  with a cap **version** and start step; a finished episode is pooled only if its version is
  current. Pools go into start-time buckets that count only once every episode in them
  must have ended (no early-fall bias). Decisions only at fixed `common_step_counter`
  boundaries; raise if tracking ≥ 0.8 and falls ≤ 5 % over ≥ 200 episodes, lower if
  tracking < 0.6. State `_xt_speed_*` is saved and restored on `--resume`.
- **Terrain promotion** (`terrain_levels_progress`): replaces mjlab's fixed 12 m bar with
  progress **along the command** (per step, clipped at the commanded speed) vs commanded
  distance: up if no fall and ≥ 0.8, down if fall or < 0.4; envs told to stand don't move.
- **Per-command reward width**: `track_lin_vel_x` / `track_avg_lin_vel_xy` use
  `std_max = ratio × max(cap the current command was drawn under, 1.0)` (ratios 0.4 /
  0.27) — identical to the base task up to 1 m/s, widens above, never changes for a
  running command. `directional_progress.max_progress_rate = max(3.0, highest cap)`.
- `train_ablation_dhav1w.sh`: trains models 2–4 sequentially (smoke mode, summary file).

## 3. (part of `c969747`) task registrations

`-Phase1-SpeedCurr`, `-VPIES-SpeedCurr` and their `-Open` variants (open-ground mix:
flat 40 %, rough ≤ 12 cm 40 %, slopes ≤ 15° 20 %, no drop).

## 4. Reward fixes in the shared Phase1 config — `4877124`

`config/dhav1w/phase1_env_cfg.py` (affects every task built on Phase1, deliberately):

- `base_height` measured **above the terrain** (new `TerrainHeightSensor`
  `base_height_scan`: 9 vertical rays under the base, terrain group only) instead of world
  z; `max_error` 0.15 m. The pose command's height metric reads the same sensor.
- Penalty caps: `no_command_motion` (max_wheel_vel 5, max_lin_vel 1, max_ang_vel 1),
  `soft_landing` (max_force 400), `lin_vel_z` (max_vel 1.0), `ang_vel_xy` (max_rate 3.0).

To reproduce a run trained before this commit exactly, check out a commit before `4877124`.

## 5. NaN observation guard + continuous course eval — `03ec01e`

- `xterra_loco/mjlab/rl/obs_guard.py`, hooked in `rl/runner.py`: non-finite observation
  values are replaced (NaN → 0, ±inf → ±100) instead of rsl-rl aborting the run; the
  count is logged as `Metrics/nonfinite_obs_envs`, the offending term printed. Bit-identical
  when everything is finite. (Two VPIES runs had died from a critic-only sensor NaN.)
- `scripts/_course_builder.py`, `scripts/eval_course_dhav1w.py`, `scripts/eval_course_dhav1w.sh`:
  one continuous MuJoCo course — start → uneven → random 10–20 cm blocks → stairs → deck +
  drop → hurdles → lateral push → walled corridor with a 90° (or curved) left turn →
  finish — driven from standing once per speed, with a pure-pursuit "operator" command.
  Per-section CSVs, figures, optional video. Existing eval scripts untouched.

## 6. Batch A (`-V2` tasks) — `3d86794`

`config/dhav1w/v2_cfg.py` plus opt-in parameters:

| | Change | Why |
|---|---|---|
| A1 | `directional_progress` capped at 1.05 × \|cmd\| (`cmd_cap_factor`, `go2_parity_rewards.py`) | Overspeed paid more than tracking (model 2: 1.0 → 1.55 m/s, 1.5 → 2.44–3.05 m/s) |
| A2 | Speed decision counts only episodes **spawned in the flat column** (tagged at episode start); raising also needs mean \|cmd_x − v_x\| over the dash (after 1 s) < 0.35 m/s | Drop/obstacle falls blocked the cap; a relative score let the cap outrun real speed |
| A3 | Per-env terrain levels and columns saved in checkpoints and restored on `--resume` (`rl/runner.py`, all tasks; skipped if fleet size or grid changed; warm start never restores) | Resumes restarted terrain at level 0 |
| A4 | `fell_over`: mjlab `bad_orientation` at 70° total tilt | README: 70° = fall |
| A5 | `track_ang_vel_z` std 0.5; new `track_ang_vel_z_lin_scaled` (weight 0.5): `min(1,\|ω_c\|/0.3)·clamp(1 − \|e\|/max(\|ω_c\|, 0.3), 0, 1)` | std 0.25 gave no gradient for turning; the ramp makes it continuous and pays ≤ 0.25 for not turning |
| — | V2 cap starts at 1.0 (for warm starts) | |

## 7. Batch B (`-V2-Hard` tasks) — `e8ea289`

- `xterra_loco/mjlab/terrains/obstacle_terrains.py`:
  - `BoxCurbRingsTerrainCfg`: concentric square curbs around a clear 3 m spawn platform,
    2 → 12 cm with difficulty, first ring at half height, 1.2–2.0 m between rings, ~30 % wide
    step-up rings. Every heading crosses every ring.
  - `BoxScatteredBlocksTerrainCfg`: separated blocks / small platforms, ≥ 1 m apart and
    clear of the spawn platform, 2 → 12 cm, count rising with difficulty.
- `config/dhav1w/hard_terrain_cfg.py`: mix flat 0.20, random_rough 0.25, slopes
  0.125 + 0.125, curb_rings 0.175, blocks 0.125 (drop column removed);
  `wheel_air_dwell` stall relax 0.8 (held 0.5 s); `lift_limb_on_face_contact` +0.3;
  per-column terrain stats (`Curriculum/terrain_levels/{level,fall,progress}/<column>`);
  speed decisions at ≥ 120 episodes.
- `tests/test_obstacle_terrains.py` (geometry: clear spawn, spacing, every heading crosses
  every ring, block gaps, height ramp, compiles).

## 8. Leg-propulsion study, run 0 (`-V2-LegProp` tasks): baseline + logging

Every evaluated model tops out at ~3.0 m/s in sim2sim with the wheel motors saturated and no
leg use (1200 3.06, Mid2 2299 3.03, the reverted V2-Fast 2.97–3.10). Run 0 measures how the
robot moves at high commands before any propulsion reward is added (runs 1 and 2 add the
reward and diagonal sync, from the same start).

- `config/dhav1w/legprop_cfg.py` (`apply_legprop`, on top of **V2-Mid**, not Mid2):
  `off_direction` kept at V2-Mid's −0.5 (a run at −1.0 lost terrain levels on every column,
  mean 12.50 → 11.74, blocks −1.2 in 460 its, action noise 0.68 → 0.73, and its 1400 / 1699
  checkpoints fell on the 3.0 m/s course where 1200 finishes; Mid2's hip −0.5 is not taken
  either), so with the cap at 3.0 this task is V2-Mid + logging and doubles as the V2-Mid
  control; speed cap set once to 3.0 m/s via the existing `cap_override` (V2-Mid lineages never applied
  one), then raised only by the unchanged exam; twist x range (−1, 3.0). A first try at 3.5
  raised action noise, eroded block levels (−1.1 in 250 its) and gave occasional
  non-finite physics states, so it was dropped. No other reward change. Play cfg
  unchanged.
- `mdp/gait_metrics.py`: log-only `MetricsTermCfg` funcs, each over all steps and over
  high-speed steps (forward command ≥ 2.8 m/s; `hs_command` logs the gate, read
  `<metric>_hs / hs_command` for the high-speed mean): loaded-wheel contact thrust along the
  heading (`thrust_pos` / `thrust_neg` / `thrust_net`, N), `wheel_power` (Σ τω, W), leg power
  with the wheel loaded (`leg_power_loaded_pos/neg`) and unloaded (`leg_power_unloaded_pos`),
  `body_minus_wheel` (v − mean |ω|R over loaded wheels, approximate under slip),
  `leg_stroke_loaded` (F_z-weighted backward axle speed relative to the base),
  `trot_pattern`, `diag_agree`, `contact_frac`, `touchdowns`, `swing_time_td`; plus
  `two_plus_airborne`. Loaded = in contact and F_z > 20 N; τ = `qfrc_actuator`.
- `tests/test_gait_metrics.py`: 13 tests (thrust split and heading projection, load
  threshold, power signs and load split, body-minus-wheel, stroke under load only, trot /
  diagonal patterns, swing time, forward-command gate incl. fast reverse).

Start: resume `model_1200` (`--num_envs 1536`, same log bucket, `--checkpoint model_1200.pt`).

## Not changed (by us)

Robot assets and `dhav1w_constants.py` (only xTerra's own sync `091b9df`), the deploy
writer (`xterra_loco/deploy/`), `eval_policy_dhav1w.py`, `eval_hs_dhav1w.sh`,
`sim2sim_mujoco_dhav1w.py`, `submission/`, PD gains, action scales, limits, decimation.

## Known issues (open)

- `deploy.yaml`'s `twist_command.lin_vel_x` records the curriculum's **starting** range
  (±0.5, or ±1.0 for V2), not the trained one. Fix before the final run (write the trained
  range at checkpoint time).
- `speed_levels/track_std_max` log shows 0.4 × cap; the real width is 0.4 × max(cap, 1).
- Course eval: default video size (960×544) exceeds MuJoCo's default offscreen buffer —
  use `--video-width 640 --video-height 480` (or add `offwidth` to the course XML).
- xTerra tooling bugs seen (not fixed by us): `sim2sim_mujoco_dhav1w.py` crashes without
  `--analyze`; `play.py` viser viewer crashes on zero y/yaw ranges.

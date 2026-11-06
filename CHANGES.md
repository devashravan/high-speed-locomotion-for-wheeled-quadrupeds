# Changes from xTerra's starting code

Everything below is relative to xTerra's starting code (`7f3f6fb`) plus xTerra's own
sync (`091b9df`). Principle throughout: **new behaviour lives in new task IDs and opt-in
parameters**, so every earlier task (including xTerra's `…-Dhav1w-Phase1`) builds the same
way and old runs stay reproducible. The only exception is commit `4877124` (reward bug
fixes in the shared Phase1 config, made on purpose; see §4).

Branch: `umang-old`, reset to `247de41` (the V2-Mid code that trained the kept checkpoint
`runs/v2M_1200`, §8). Everything tried after it is written up in §9 and §10; its code is kept
on the branch `umang-old-backup` (`2cb43c0`), not here.

## Task IDs (all `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-…`)

| Task suffix | Actor | Speed curriculum | Rewards / terrain | Added in |
|---|---|---|---|---|
| `Phase1` | MLP (xTerra) | xTerra: cap from terrain level, 0.5 → 1.0 m/s | xTerra + §4 fixes | xTerra |
| `VPIES`, `VPIES-Scan`, `VPIES-NoScaffold` | VPIES | xTerra's | as Phase1 | `e7fa9bf` |
| `Phase1-SpeedCurr[-Open]`, `VPIES-SpeedCurr[-Open]` | MLP / VPIES | tracking-gated (§2) | per-command reward width; `-Open` = open-ground terrain mix | `c969747` |
| `Phase1-SpeedCurr-V2`, `VPIES-SpeedCurr-V2` | MLP / VPIES | + flat-only, absolute-error gate | + Batch A (§6) | `3d86794` |
| `Phase1-SpeedCurr-V2-Hard`, `VPIES-SpeedCurr-V2-Hard` | MLP / VPIES | + 120-episode decisions | + Batch B terrain and rewards (§7) | `e8ea289` |
| `Phase1-SpeedCurr-V2-Step`, `VPIES-SpeedCurr-V2-Step` | MLP / VPIES | as V2-Hard | 70 % obstacles 6 → 14 cm, lift 1.0, `body_lift_when_stalled` 0.5, hop metrics (`stepping_cfg.py`) | `aff362b` |
| `Phase1-SpeedCurr-V2-Mid`, `VPIES-SpeedCurr-V2-Mid` | MLP / VPIES | cap starts at 2.0 | flat 0.35, rough 0.15, slopes 0.075 + 0.075, curb rings 0.20, blocks 0.15, obstacles 2 → 14 cm, lift 0.6, stricter body lift 0.25, hip deviation −0.25 (`mid_cfg.py`) | `247de41` |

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

## 8. Kept checkpoint: `runs/v2M_1200` (V2-Mid `model_1200`)

`model_1200.pt` (full training checkpoint: weights, optimizer, speed cap, terrain levels for
1536 envs), `model_1200_jit.pt` (VPIES TorchScript policy, scaffold removed, z = 0; use this
for eval / deploy) and `params/{agent,deploy,env}.yaml` of the same run.

- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Mid`, code `247de41`, run
  `2026-11-04_06-50-26_v2M_warm_v2S1999` (warm start from V2-Step `model_1999`), 1536 envs.
- Training state at 1200: speed cap 3.0 m/s (last exam: track 0.866, falls 6.3 %, |err|
  0.32 m/s); terrain levels (of 19) blocks 13.66, curb rings 11.92, flat 12.66, rough 11.51,
  slopes 12.47 / 12.95, mean 12.50; action std 0.683.
- Evaluation (sim2sim, push-free unless noted):
  - obstacle course (uneven, blocks 10–20 cm, 3 × 10 cm stairs, deck + drop, corridor;
    `--corridor-speed 1.0`): **finishes at 2.5 m/s (23.7 s) and 3.0 m/s (22.6 s)**, the only
    model tested that finishes both;
  - flat 50 m dash at a 3.25 m/s command: 17.94 s (~3.0 m/s average);
  - custom eval: top speed 3.06 m/s; the non-steered 100 m dash does **not** finish (84 m,
    heading drift, bias ≈ −0.066 rad/s); turn at speed 0.57, yaw in place 0.64, stand still 92;
  - most robust of its lineage to 40 ms latency and observation noise (scored 50 vs 26 for
    `model_1499`).
- Weak spots: straight-line heading drift; slow, slippy stairs (~1.25 m/s); hard landing off
  the drop at 3.0 m/s (pitch ~30°).

To continue from it: `--resume true --load_run 2026-11-04_06-50-26_v2M_warm_v2S1999
--checkpoint model_1200.pt --num_envs 1536` with the run folder placed under the same log
bucket (terrain levels restore only with the same env count and terrain grid).

## 9. Tried after `model_1200`, and why each failed (code on `umang-old-backup`)

| # | Attempt (commit) | What changed | Result | Why it failed / lesson |
|---|---|---|---|---|
| 1 | V2-Mid continued to `model_1499` (`247de41`) | nothing; longer training | cap 3.0 → 3.25 at 1255 on a lucky 125-episode exam, then unstable; custom eval 77.7 (finishes the dash, bias −0.017) | course videos: **stuck on blocks with splayed hips**; latency/noise robustness fell to 26. Longer V2-Mid training trades climbing for straight-line tracking |
| 2 | V2-Yaw / Batch C (`4cfaee6`) | heading-hold reward (std 0.08), turn / straight lanes, ramped yaw, per-direction yaw curriculum, cap 3.0 gated on heading hold, vy ±0.3 | pilots from 1200 (→ 1699) and from 1499 (→ 1800) both **worse** than their starts; dash drift worse (bias −0.082 rad/s) | push kicks (every 1–3 s, up to ±1 rad/s yaw) dominate the yaw statistics, so the yaw gates were never reachable; the narrow heading reward fought obstacle work |
| 3 | V2-Mid2 (`acb9346`) | hip deviation −0.5, `off_direction` −1.0, 240-episode exams, cap set to 3.0, `two_plus_airborne` metric | from 1200 (→ 1699): hips slightly better, blocks level 13.2 → 12.0; from 1800 (→ **2299**): best training stats (hips 0.39, fewer falls), finishes the dash (top 3.03 m/s), controllability 79 | **falls on the blocks at 2.5 m/s** in the course (twice, different evals). Stiffer hips + stronger sideways penalty cost obstacle crossing |
| 4 | V2-Fast (`162fc64`, reverted in `5615b23`) | ideas from the `soumil` branch: wheel friction 0.25–1.5, pushes every 5–10 s, 0.1 m/s cap steps, ≤ 8 % falls to raise, lower on > 20 % falls or \|err\| > 0.50 | training cap 3.0 → **3.8**, exam falls 5–8 %, terrain levels recovered | **no real speed gain**: evaluator top speed 2.97–3.10 m/s for every checkpoint; turn-at-speed tracking 0.55 → 0.31–0.34, more self-collision, action std rising 0.63 → 0.73, occasional non-finite physics above ~3.2 m/s. The cap ran ahead of what the wheels can do |
| 5a | Leg-propulsion run 0, cap 3.5 (`4ed1be5`) | V2-Mid + `off_direction` −1.0 + cap set once to 3.5 + log-only gait / thrust / power metrics | exam falls 6 % → 14 % at 3.5, blocks −1.1 levels in 250 iterations, action std rising, non-finite physics states | commands far above the ~3.0 m/s wheel limit destabilise the policy |
| 5b | Leg-propulsion run 0, cap 3.0 (`eac2f8f`) | same, cap 3.0 (exam raised it to 3.25) | **every terrain column lost levels** (mean 12.50 → 11.74, blocks −1.2 in 460 iterations), action std 0.68 → 0.73, reward 21 → 17; `model_1400` fell on the stairs (roll 50°) and `model_1699` at the drop (pitch 57°) in the 3.0 m/s course that 1200 finishes; 50 m dash unchanged (17.9–18.0 s) | the only reward change left was `off_direction` −1.0, which also charges the sideways motion needed on obstacles. A version with −0.5 (= V2-Mid + logging, the clean control) was committed (`2cb43c0`) but **not trained** |

## 10. Findings that hold across all of the above

- **The wheels cap the speed at ~3.0 m/s in the evaluator.** In the sim2sim 100 m dash the
  wheel actuators are saturated 100 % of the time at 37.7 rad/s; wheel surface speed 3.24 m/s
  vs body 2.96 m/s (~9 % slip); legs do nothing. Every checkpoint (1200, 1499, 2299, V2-Fast
  2900 / 3047, run-0 1400 / 1699) tops out at 2.97–3.10 m/s.
- **The training speed exam over-states speed.** At a 3.7 m/s cap the exam error was 0.30 m/s
  (≈ 3.4 m/s in training) against 2.97 m/s in sim2sim. A higher training cap is not a faster
  robot.
- **No leg propulsion at high speed** (run-0 metrics, forward commands ≥ 2.8 m/s): body speed
  0.15–0.4 m/s *below* wheel surface speed (slip), loaded legs absorb more power than they add
  (≈ +20 W / −22…−33 W), trot pattern ≈ 0.05, wheels briefly lose contact (~35 ms) 25–30 % of the
  time, flight ≈ 1 %. Going faster than ~3 m/s needs a leg-push gait; nothing tried so far
  produces one.
- **Fine-tuning past 1200 tends to erode climbing.** Seen in 1499, Mid2, and run 0. Untested
  explanations: `off_direction` −1.0 (present in Mid2 and run 0), or V2-Mid's own drift.
- **Course eval corridor artifact.** With the operator's 1 rad/s yaw cap, a 2.5–3 m/s robot
  turns on a 2.5–3 m radius in a 1.4 m corridor and hits the wall at ~29.8 m; every model
  "fell@corridor" there. Use `--corridor-speed 1.0`.
- **`wheels_ground_contact` force sign.** The sensor (wheel = primary, terrain = secondary,
  `reduce="netforce"`) reports the force of the wheel **on the terrain** (F_z ≈ −74 N per wheel
  standing). Flip it for the force on the robot.
- **Commands above ~3.2 m/s produce occasional non-finite physics states**, hidden in training
  by the NaN observation guard and `bad_root_state`; they show up as NaN in logged metrics.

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

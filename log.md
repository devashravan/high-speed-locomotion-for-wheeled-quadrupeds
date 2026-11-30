# Change log: branch `shravan-split-arch`

One entry per commit, headed by `<hash> <subject>` (the hash is added in the
next update, since it is only known after committing),
newest first: what changed, why, and what to check if
something breaks. The branch starts from `deva-split-arch` at `2fddbd5`.
Branch `vel-est-split-arch` (the split-head actor: leg estimator, leg head
and wheel head, no encoders) starts from `shravan-split-arch-new` at
`4e037a4`.

## Revert "Split head: Phase 5, robustness at the payload envelope's edges, on uneven ground and blocks"

**What:** reverts `89dbe95` in full, except its log entry below, which
stays as a record. Removed:
- the Phase 5 env config (`phase5_env_cfg_split_head.py`) and its task
  `xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase5`;
- `payload_on_top`'s edge lane (`edge_frac`, `edge_mass_range`,
  `edge_shift_frac`, `env._xt_payload_edge`);
- `column_speed_and_terrain_levels`' `fall_frac_by_column`, and the
  `payload_fall_split` logging term.

**Why:** the payload-edge and obstacle robustness work is put aside for
later. Phase 5 will push the top speed first, warm-started from Phase 4a
run 2026-11-30_21-11-26, `model_150.pt`. The edge-case evals of that model
(10 kg at the +-7 / +-7 / +14 cm corners: 12 falls in 20 runs on 10 cm
blocks) are in the entry below and in
`analysis/scenario_dhav1w/2026-11-30_21-11-26/model_150_jit/edge/`.

**Checked:** the code matches `dde5acc` (Phase 4a) everywhere but
`log.md`.

**If something breaks:** nothing trained on the reverted task. To bring it
back, `git revert` this commit.

## `89dbe95` Split head: Phase 5, robustness at the payload envelope's edges, on uneven ground and blocks

**What:**
- `mdp/domain_randomization.py`, `payload_on_top`: an edge lane
  (`edge_frac`, `edge_mass_range`, `edge_shift_frac`; default off, so
  Phases 1-4 are unchanged). Edge envs carry 10-15 kg with the whole robot's
  COM at 85-100 % of the envelope on every axis at once (x / y either sign, z
  up). Marks them in `env._xt_payload_edge`.
- `mdp/curriculums.py`:
  - `column_speed_and_terrain_levels`: `fall_frac_by_column`, a per-column
    `(raise below, lower above)` fall gate (default: the global one).
  - `payload_fall_split` (new, logging only): fall fraction per column for
    the edge envs and the rest, `Curriculum/payload_falls/{edge,other}/<column>`.
- `phase5_env_cfg_split_head.py` (new), on Phase 4:
  - payload: edge lane on 40 % of the envs, unloaded 20 -> 10 %, the other
    50 % as before;
  - blocks ceiling 4.5 -> 3.0 m/s (the obstacle hold's reference after a
    hit), over-cap share 0.5 -> 0.7;
  - blocks band 8 -> 14 m: clear square 28 -> 20 m (10 m run-up),
    placement out to 24 m, block count 100-240 -> 165-396 (Phase 4's
    density). Terrain boxes 3444 -> 5654;
  - fall gate on uneven and blocks 7 / 19 % -> 3 / 10 %, flat unchanged;
  - start caps from 4a model_150: flat 4.9, uneven 4.7, blocks 3.0.
- Task `xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase5`, RL cfg
  `dhav1w_split_head_unlocked_warm_ppo_runner_cfg` (Phase 4's). Warm start
  from Phase 4a run 2026-11-30_21-11-26, `model_150.pt`. No network or
  deploy change.

**Why:** plain-MuJoCo evals of 4a model_150 with 10 kg, the COM centred or
at the +-7 / +-7 / +14 cm corners, 2 seeds each:
- 10 cm blocks after a 30 m run-up: 12 falls in 20 runs, 9 / 10 at a 5 m/s
  command, 3 / 10 at 3 m/s (both +7 / +7 runs); unloaded 0 / 12. Pitch- or
  roll-overs 4-23 m into the blocks.
- Flat at 6 m/s and 10 cm uneven at 3 / 5 m/s: no falls; 10 kg holds 3.8-4.4
  m/s on flat (unloaded 5.3).
- Training put a >= 10 kg payload near the corner on all three axes in
  ~0.2 % of the envs (uniform, independent axes, 20 % unloaded); the README's
  real run carries >= 10 kg.
- Phase 4's obstacle hold asked for at most ~0.7 m/s of braking (from ~5.2 to
  the 4.5 ceiling, which the blocks cap reached by iteration 200).

**Checked (CPU):** the edge draw (40 % edge, 10 % unloaded, edge shifts
reach the full bounds unclamped at 10-15 kg, signs balanced); the fall
split on fake data; Phase 5 against Phase 4's config (only the listed
changes); the env build and runner startup checks at 64 envs, 150 steps.

**Watch:**
- `payload_falls` edge against other, per column.
- Uneven and blocks caps and `fall_frac` (the stricter gate will hold them
  down until the edge envs stop falling); the flat cap.
- `obst_v_frac` near 1, `obst_hits`; `self_collision`, `fell_over`.
- Iteration time (1.64x the terrain boxes).
- Then the same 50 edge-case evals, 15 cm blocks and 250 N pushes against
  model_150.

**If something breaks:** caps stuck at their floors means the edge lane is
too hard at once: lower `edge_frac` or start `edge_shift_frac` lower.

## `dde5acc` Split head: Phase 4a, pure copying of a 3-frame uniform yaw teacher

**What:**
- `rl/yaw_teacher.py`: `YawCommandCorrection(uniform=True)`. One correction
  for all 20 frames of the yaw command, from the gyro yaw rate averaged over
  the newest `window` frames and the newest command; gate on the newest
  command. The per-frame mode (default) is unchanged.
- `scripts/make_yaw_teacher_jit.py`: `--uniform`.
- `rl/yaw_bc_ppo.py`: `yaw_bc_uniform` (passed to the correction) and
  `bc_only`. With `bc_only` each update runs only the estimator pass and the
  BC pass, then projects the std into its range; no PPO step, so the critic
  and the action std stay the donor's. `learning_rate` is held at 0 (also
  after a load), so `Loss/learning_rate` shows PPO is off.
- `rl/config.py`: `YawBcSplitHeadPpoCfg.yaw_bc_uniform`, `bc_only`.
- `split_head_yaw_bc_rl_cfg.py` (edited in place): teacher uniform, window
  3, gain 2, cap 0.4 rad/s; `bc_only`; 150 iterations, saved every 25. BC
  rate 1e-4 and the 30-update blend as before.
- Docstring of `phase4a_env_cfg_split_head.py` and the `__init__.py` comment.
- No network or deploy change: warm start from Phase 4 run
  2026-11-30_15-51-57, `model_1000.pt`, again.

**Why:**
- Run 2026-11-30_19-08-12 (`ed09d1a`) never copied the teacher: `bc/mse` sat
  at `bc/gap` (0.021) from the end of the blend to iteration 243, mostly on
  the wheels (`mse_wheel` 0.050, legs 0.012). model_100 / model_150 drifted
  as model_1000 (mean 7.9 / 8.2 deg against 8.1), the drift only moved
  between commands (vy 1 18 -> 5 deg, vy -0.5 8.6 -> 17.7).
- Cause: the wheel feed-forward averages the yaw command over all 20 frames,
  the wheel head reads only the newest 3 (the leg head 5). The old teacher
  corrected each frame from its own 20-frame gyro mean, so it shifted the
  feed-forward by an amount set by gyro frames the student cannot see; with
  the training gyro noise (+-0.2 rad/s) ~75-85 % of its target was
  unpredictable from the heads' inputs. PPO (~5e-4 over 40 minibatches
  against BC's 1e-4) also swamped what was left; the team's p1 weighted
  copying 100 against PPO.
- The uniform 3-frame teacher depends only on inputs both heads see. Search
  on model_1000 (window 3, gain 1-10, cap 0.2-0.6): gain 2, cap 0.4 cut the
  drift (same 13 s battery) from 8.1 to 4.3 deg mean, worst 28 -> 16.4 (2.7 /
  8.0 without obs noise), top speed 5.20 m/s (model_1000 5.26; gain 6
  drifts 3.5 deg but holds 4.80: the noisy correction saturates the wheels),
  blocks after a run-up 10 cm 1/12 falls (2/12), 15 cm 16/36 (19/36, 9
  seeds), small yaw overshoot at 5 m/s 106-121 % (120-152 %).

**Checked (CPU, no env build):**
- Pure BC on synthetic data with per-frame gyro noise, 60 updates: the old
  teacher stalled at 0.73 of its gap, the new one reached 0.15 (wheels 0.11).
- Through the registered Phase 4a cfg with model_1000's weights: the teacher
  equals the jit teacher `u_k2_n3_c0.4`; the PPO rate is 0 after the warm
  start; 90 updates (estimator frozen for the synthetic labels) reach 0.16 of
  the gap at 30, 0.08 at 90; critic and std unchanged; a resume restores the
  teacher and keeps the rate at 0.

**Watch:**
- `Loss/bc/mse` should fall to ~0.2-0.3 of `Loss/bc/gap` within ~50
  iterations after the blend; `bc/mse_wheel` with it.
- No PPO: the curricula, falls and tracking show what the copy does to the
  donor; nothing pulls them back.
- Evaluate checkpoints on the drift battery, top speed and 15 cm blocks.

## `ed09d1a` Split head: Phase 4a, yaw drift fix by behaviour cloning toward a yaw-corrected teacher

**What:**
- `rl/yaw_teacher.py` (new): `YawCommandCorrection` edits the actor
  observation's yaw command, every history frame with its own value:
  `wz' = wz + gate * clamp(gain * (wz - w_bar), +-max_corr)`, `w_bar` the
  gyro yaw rate averaged over the newest `window` frames. The gate is 1 for
  |wz| <= 0.15 and 0 from 0.3 rad/s (turns untouched), 0 below 0.1 and 1 from
  0.2 m/s of commanded speed (standing untouched). `YawTeacher` wraps a policy
  with it.
- `scripts/make_yaw_teacher_jit.py` (new): wraps a `*_jit.pt` policy in the
  correction and saves a TorchScript file the eval scripts run unchanged
  (pass the run's `deploy.yaml` with `--deploy-cfg`).
- `rl/split_head_ppo.py`: `_extra_passes()` hook (no-op), called after the
  PPO epochs and the estimator pass, before the storage is cleared.
- `rl/yaw_bc_ppo.py` (new): `YawBcSplitHeadPPO`, Phase 4's PPO plus a BC
  pass (approach B of the team's teacher / student notes: the student drives,
  PPO keeps running).
  - Teacher: a frozen copy of the actor's mean network taken at the first
    update (the warm-start donor), fed the corrected observation.
  - Target: blended from the donor on the raw observation to the teacher over
    `bc_blend_updates`.
  - Loss: MSE of the student's action mean, on every rollout transition, with
    its own Adam (`bc_learning_rate`) over the mean network without the
    estimator and the std, one step per minibatch, gradient clipped.
  - Logged: `Loss/bc/mse`, `mse_leg`, `mse_wheel`, `gap`, `active_frac`,
    `corr_abs`, `alpha`.
  - Checkpoints carry the teacher; `--resume` restores it, `--warm_start`
    takes the warm-started actor.
- `rl/config.py`: `YawBcSplitHeadPpoCfg`.
- `config/dhav1w/split_head_yaw_bc_rl_cfg.py` (new): Phase 4's stage 2 warm
  cfg with the BC algorithm: gain 4, window 20, cap 0.2 rad/s, BC rate 1e-4,
  blend 30 updates, 300 iterations, saved every 25.
- `config/dhav1w/phase4a_env_cfg_split_head.py` (new): Phase 4's env with the
  speed caps starting at model_1000's (flat 4.8, uneven 4.4, blocks 4.2 m/s).
- `config/dhav1w/__init__.py`: task
  `xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase4a`.
- No network, actor observation or deploy change: warm start from Phase 4 run
  2026-11-30_15-51-57, `model_1000.pt`.

**Why** (plain-MuJoCo evals of model_1000, heading change over 13 s, no
heading hold):
- Drift on pure commands with encoder bias, obs noise, a 3 cm COM shift and
  0-20 ms latency: mean 8.1 deg, worst 28 deg; pure vy is worst and drifts
  6-8 deg even in a perfect sim (mirror symmetric: the gait turns the robot).
  1-2 deg/s is ~0.02-0.03 rad/s of yaw-rate error, which the yaw tracking
  reward barely sees.
- Teacher search on model_1000 (gain 1-8, window 5-20, cap 0.2-0.4, ~700
  runs): gain 4, window 20, cap 0.2 cut the mean to 3.9 deg (worst 10.5),
  2.2 deg without obs noise (worst 5.3). Gains above 4 wander. What is left
  under noise is a random walk a rate-only correction cannot remove.
- Same teacher, no loss: blocks after a 30 m run-up 2/12 falls on 10 cm,
  4/12 on 15 cm (model_1000: 2/12, 5/12); top speed 5.21 against 5.26 m/s;
  small yaw commands overshoot less (at 5 m/s 120-152 % -> 106-126 %).

**Checked (CPU, no env build):**
- Phase 4a cfgs load; Phase 4's are unchanged.
- The algorithm built from the Phase 4a cfg with model_1000's weights: its
  teacher on the corrected observation equals the jit teacher
  (`t_k4_n20_c0.2`).
- Updates on synthetic data: the teacher stays the donor, the estimator
  gradients are cleared after the pass, a resume restores the teacher and a
  warm start does not.
- With PPO and the estimator frozen, the BC pass alone closes 78 % of the
  student-teacher gap in 30 updates (held-out MSE 0.059 -> 0.013).

The env build was not run.

**Watch:**
- `Loss/bc/mse` against `Loss/bc/gap`: the student reaches the teacher when
  mse falls well below gap. If PPO undoes it (mse back up after the blend),
  raise `bc_learning_rate`.
- `bc/active_frac`: the share of samples the correction acts on.
- The usual Phase 4 metrics (caps, blocks falls, turn lane, self-collision)
  should hold.
- Evaluate with the drift battery (pure vx / vy, heading hold off, the four
  perturbations) and blocks after a run-up.

## `9e5b602` Split head: keep the donor's wheel std on stage 2 -> stage 2 warm starts (Phase 4)

**What:**
- `rl/config.py` (`SplitHeadActorCfg`) and `rl/split_head.py`:
  `unlock_wheel_std` may be None.
- `rl/runner.py` (`XTerraSplitVpiesRunner.warm_start`): with the wheels
  unlocked and `unlock_wheel_std` None, the donor's wheel std is kept (still
  projected into the std range). A float sets it, as before.
- `split_head_rl_cfg.py`: new `dhav1w_split_head_unlocked_warm_ppo_runner_cfg`,
  the stage 2 cfg with `unlock_wheel_std` None (no other field differs).
- `__init__.py`: Phase 4 registers it instead of the stage 2 cfg. Phase 3
  is unchanged (0.2).
- No network change: same parameter shapes, warm starts still load.

**Why:** the reset to 0.2 was written for the stage 1 -> 2 step, where the
donor's wheel std was frozen at its initial value. It also ran on Phase 3 ->
4: Phase 4 run 2026-11-30_15-51-57 started with wheel std 0.2 against
model_2700's 0.088-0.121 (`Policy/std/dim_03` 0.087 -> 0.20 at iteration
0), and with entropy 0 it comes down slowly. The extra wheel noise likely
adds to the top-speed error on flat and uneven, which sits between the
0.35 raise bar and the 0.5 drop bar, so the caps oscillate. The leg std was
not reset: half of model_2700's leg dims were already at the 0.35 cap.

**Checked (CPU):** both RL cfgs build and differ only in `unlock_wheel_std`
(Phase 4 None, Phase 3 0.2), the registry returns the same, and the runner's
warm-start hook on a stub actor sets 0.2 or keeps 0.088 as expected.

**Watch:** `Policy/std/dim_03/07/11/15` at iteration 0 of the next Phase 4
warm start should match the donor's; the log prints "donor's wheel action std
kept".

## `06d4725` Leg motors: braking follows the motoring curve flipped about the speed axis

**What:**
- `xterra_loco/mjlab/actuator/quadratic_dc_actuator.py`
  (`quadratic_dc_motor_clip`): the hip, thigh and calf torque is now
  clipped to |tau| <= drive(|w|) = clamp(c0 - c1 |w| - c2 w^2, 0, plateau)
  in both directions. Before, braking (torque against the motion) had the
  full plateau (38.71 N m, knee 77.42 N m) at any speed; only motoring
  followed the curve. Past the zero-torque speed (24.33 rad/s, knee
  12.17 rad/s) the motor can now neither drive nor brake.
- `scripts/_actuator.py` (the eval scripts' `quadratic` law): the same
  change, so the plain-MuJoCo evals match training.
- `dhav1w_constants.py` and CLAUDE.md: comments only.
- Not changed: the curve, the plateau, the zero-torque speed, the wheels
  (mjlab's linear `DcMotorActuator`), deploy.yaml (it has no braking
  field).
- This applies to every task that uses the dhav1w leg actuators, Phase 4
  included.

**Why:** xTerra asked for the braking curve to be the motoring curve flipped
about the speed axis.

**Checked (CPU):**
- The training clip (torch) and the eval bounds (numpy) give the same limits
  for hip, thigh and calf over -30..30 rad/s, and both are symmetric in
  torque and in speed.
- Braking limit, hip / thigh (calf at half the speed, twice the torque):
  38.71 N m up to 9.94 rad/s, then 34.4 at 12, 27.5 at 15, 19.6 at 18,
  13.8 at 20, 7.7 at 22, 0 at 24.33 rad/s.
- model_2700's scenario evals (old law, 50 Hz samples of the applied
  torque) braked past the new limit on 0 % of hip steps, 0-0.4 % of thigh
  steps (blocks only) and 0-1.5 % of calf steps, by 5-9 N m on average.
  The calf runs closest to its zero-torque speed (|dq| p99 9-12 rad/s
  against 12.17), so it loses the most: braking late in swing and on
  impacts.

**Watch:**
- The Phase 4 warm start from model_2700 meets the new law at once. Expect
  a short dip from calf swing braking and hard landings: blocks falls,
  `self_collision`, foot clearance.
- `--actuator-model trained` can't tell old checkpoints apart (deploy.yaml
  writes the same `dc_motor` fields), so it now replays runs trained with
  plateau braking under the flipped curve too. The evals under
  `analysis/` were made with the old law; rerun them before comparing.

## `5037d64` Split head: Phase 4 env cfg (turn speed limit, obstacle hold after a run-up, donor model_2700)

**What:**
- `mdp/commands.py` (all new fields off by default, so other tasks are
  unchanged):
  - `turn_speed_limit` (v0, k) and `turn_speed_min_wz`: once
    |wz| > `turn_speed_min_wz`, `reward_command` caps every env's forward
    at `max(v0 - k |wz|, 0)`, keeping its sign. Yaw is never changed.
  - `overcap_hold_s` with `obstacle_wheel_sensor`, `obstacle_leg_sensor`
    and `obstacle_force`: an over-cap env is scored at its column's cap
    only until `overcap_hold_s` after its last obstacle contact, and at the
    command otherwise. A contact is a wheel whose terrain force is above
    `obstacle_force` and more horizontal than vertical, or a hip / thigh /
    calf on the ground, at any substep. The timer (`obstacle_age`) is
    updated in `_update_command`, after the step's rewards, and reset with
    the episode.
  - The speed-cap judge's forward band (`band_x_*`) now reads
    `reward_command` instead of the command. For every existing task the
    two are equal on certifying envs, so their judges are unchanged.
  - Logged: `obst_hits`, `obst_v_frac_sum`, `obst_n`.
- `mdp/rewards.py`: `_wheel_stall_state` and `wheel_stall` take
  `use_reference` (default False): judge the stall against
  `reward_command`'s forward.
- `config/dhav1w/phase4_env_cfg_split_head.py` (new), on Phase 3:
  - `turn_speed_limit` (3.0, 1.0), `turn_speed_min_wz` 0.05 (play too).
  - `rel_turn_envs` 0.15 -> 0.30.
  - `overcap_terrains` blocks 0.5, `overcap_hold_s` 2.0.
  - Blocks `platform_size` 3 -> 28 m, `max_radius` 15 -> 22 m (play too).
  - `track_ang_vel_z`, `track_ang_vel_z_lin` 1 -> 2; `self_collision`
    -1 -> -3.
  - `use_reference` on `wheel_stall` and the swing terms' `stall_cfg`.
  - Start caps flat 5.6, uneven 4.8, blocks 3.4 m/s.
- `config/dhav1w/__init__.py`: task
  `xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase4` with Phase 3's
  RL cfg and runner.
- No network, actor observation, critic or deploy change: warm start from
  Phase 3 run 2026-11-30_01-37-29, `model_2700.pt`.

**Checked (CPU):**
- The Phase 3 and Phase 4 cfgs load (train and play). Phase 3 is
  unchanged: no `use_reference`, no turn limit, no over-cap lane, blocks
  platform 3 m.
- The blocks generator on the new settings places all 100 (row 0) and 240
  (top row) blocks, 14.8-21.8 m from the centre.
- A stub of the command class (no env build):
  - References: (5, 0, 0) -> 5; (5, 0, 0.3) -> 2.7; a lane env at
    (5, 0, 1) -> 2.0; (-1, 0, 1.5) -> -1; (2, 0.3, -1.5) -> (1.5, 0.3);
    (5, 0, 0.04) -> 5.
  - Obstacle hold: an over-cap env at 5.5 m/s stays at 5.5 until a wheel
    face hit, then 3.4 (its cap) for 2 s, then 5.5 again. A braking wheel
    (horizontal force under vertical) does not trigger it, and a leg
    contact on a non-lane env is ignored.

The env build and the metrics code were not run.

**Why** (plain-MuJoCo evals of model_2700 in
`analysis/scenario_dhav1w/2026-11-30_01-37-29/model_2700_jit/`):
- Yaw:
  - The wheels sit on their torque-speed curve from 3 m/s even straight
    (39 rad/s, 45 % of steps saturated at (3, 0, 0.3)), so skid-steer has
    no torque left to turn: 23-31 % of the yaw command at 4-5 m/s.
  - Below vx + |wz| ~ 3 nothing saturated, yet it reached only 57-73 % of
    yaw at (1.5-2, 0, 1.5) and overshot small yaw commands by 16-19 %.
  - The policy kept vx because the sampler's 3 m/s^2 limit lets (3, 0, 1)
    and (2, 0, 1.5) through and they were scored at full vx. The Phase 3
    turn lane (11-16 envs) sat at 36-45 % of its yaw command for 2000
    iterations: its 3 / |wz| reference was past what the wheels can do.
  - 3 - |wz| is the line below which the wheels never saturated. Applied
    from 0.05 rad/s: a turn at speed is tracked by slowing down rather than
    missed (controllability over top speed).
- Obstacles:
  - Phase 3 met blocks only from a standstill (the spawn sat in the
    30 x 30 m field) at commands up to the blocks cap.
  - After a 30 m run-up (30 % of the strip covered against ~8 % in
    training), falls were 0/6 entering at 3 m/s, 1/6 at 4.2, 3/6 at 5.0,
    5/6 at 5.4. Every fall came 4.6-21 m into the blocks after several
    hits, so the first hits at 5.4 m/s were survived; it slowed from ~5 to
    ~4 m/s and did not hold that.
  - The hold pays a blind policy to slow down once it feels a block, and
    nothing on the flat ground around it.

**Watch:**
- `Metrics/twist/turn_*` (both near 1) and the yaw band errors.
- `obst_v_frac_sum / obst_n` near 1, and `obst_hits`.
- Blocks fall_frac and cap: high-speed hits push falls up first, and a
  falling cap lowers the obstacle speed.
- Flat and uneven caps: yaw commands now score forward lower, so fewer
  samples sit in the high forward band.
- `wheel_stall` and `self_collision`.
- Not changed: the gait terms' `speed_gate` and
  `lift_limb_on_face_contact`'s stall bar read the command.

## `9e23a54` Split head: Phase 3 turn-priority lane (yaw over speed past the turn limit)

**What:**
- `mdp/commands.py`: new `XTerraVelocityCommandCfg.rel_turn_envs`
  (default 0, so other tasks are unchanged; needs `max_turn_accel`).
  - Lane draw: each resample, a moving env whose |vx| leaves room above the
    turn limit (`max_turn_accel / |vx|` below the yaw cap) joins the lane
    with this chance. Its yaw is drawn uniform from that limit to the yaw
    cap, with a random sign. vx and vy keep their draw.
  - Left out: standing, heading, world-frame, forward-only, launch and
    every other lane's envs.
  - `_apply_speed_coupling` leaves lane envs' yaw unclamped.
  - `reward_command` scores lane envs' forward at
    `sign(vx) min(|vx|, max_turn_accel / |wz|)`, from the current yaw
    command. Yaw is scored as commanded.
  - Lane envs never certify a speed cap.
  - Logged: `turn_wz_frac_sum`, `turn_vx_frac_sum`, `turn_n`.
- `config/dhav1w/phase3_env_cfg_split_head.py`: `rel_turn_envs` 0.15,
  training only.
- No network, actor observation or deploy change: warm start works.

**Checked (CPU):** the Phase 3 cfg (train and play) and the task registry
load. A stub of the command class (20,000 envs, no env build) showed:
- About 14 % of eligible envs in the lane, none of them heading envs.
- Every lane command above 3 m/s^2, every other command at or below it.
- The reference within 3 m/s^2: (5, 0, 1) and (6, 0, 1) scored as
  (3, 0, 1); (5, 0, 0.5) unchanged.
- `reward_command` equal to the command outside the lane.

The metrics code and the env build were not run.

**Why:**
- Phase 1's `max_turn_accel` 3 m/s^2 clamps every yaw command to 3 / |vx|
  (0.6 rad/s at 5 m/s, 0.5 at 6). A command like (5, 0, 1) was never
  trained, so the policy kept vx and under-turned.
- For deployment the operator needs yaw first, e.g. to steer around an
  obstacle at speed. The evaluator sends the commands, so the policy itself
  has to trade speed for yaw.
- The lane shows those commands and scores the speed the turn allows.
  - 3 m/s^2 is mu g at the lowest friction (0.3). The actor cannot see
    friction, so a fixed worst-floor limit is what it can track. It is also
    the limit on normal commands, so both map to the same target.
  - The standing robot tips sideways at about 5.5 m/s^2 (CoM 0.35 m up,
    wheels 0.198 m either side of the centreline).

**Watch:**
- `Metrics/twist/turn_wz_frac_sum / turn_n` and `turn_vx_frac_sum /
  turn_n`, both towards 1.
- Yaw tracking and speed on normal envs, which should not drop.
- Gait terms in lane envs: `speed_gate` still reads the raw vx, so the
  legs' share reads high (2.25 m/s at vx 5 against 0.25 for the 3 m/s
  reference).
- Phase 1's play cfg still sets `max_turn_accel`, so a play-mode command
  can still have its yaw clamped at speed.

## `0875d3d` Split head: Phase 3 blocks after run 2026-11-29_21-29-53 (fall gate for 15 s episodes, lift on face contact)

**What (`config/dhav1w/phase3_env_cfg_split_head.py`):**
- Fall gate on the speed caps: raise only below 7 % falls per episode,
  drop above 19 % (`max_fall_frac_up` / `min_fall_frac_down`; were Phase
  1's 0.12 / 0.30). Fall terms are unchanged (`fell_over`, `base_contact`,
  `self_collision`).
- New reward `lift_limb_on_face_contact` +1.5 (`go2_parity_rewards.py`).
  On a step where a wheel's terrain force is horizontal-dominant (> 10 N
  and larger than the vertical part), it pays that axle's upward speed
  relative to the trunk, up to 0.5 m/s.
  - Inputs: `wheels_ground_contact`, whose netforce is in the global frame;
    the axle sites in FL/FR/RL/RR order, matching the sensor's wheel rows.
  - Stall bar: frac 1.0, clip (0.1, 6.5) m/s, so the bar equals the command.
  - The riser set (`riser_lift`, `riser_push`, `pair_double_lift`,
    `terrain_rise`) is not added.
- The wobble penalties (`ang_vel_xy`, `lin_vel_z`, `flat_orientation`) are
  unchanged.
- No network change: warm start from a Phase 3 checkpoint works.

**Checked (CPU):** the Phase 3 cfg (train and play) loads with these
values; the new term's site order matches the sensor's wheel geoms. The env
build was not checked.

**Why (Phase 3 run 2026-11-29_21-29-53, iteration ~1438, side session's
TensorBoard read):**
- Blocks fell in ~21 % of episodes with the cap at 3.4-3.9 m/s.
  - Phase 1's 12 / 30 % gate was set for 25 s episodes. At the same falls
    per second, a fraction p over 25 s is 1 - (1 - p)^(15/25) over 15 s,
    which gives 7.4 / 19.3 %.
  - 21 % sat inside the old band, so the blocks cap neither rose nor
    dropped. Under the new gate it drops until falls come down.
- `leg_contact` -5 had no visible effect: `self_collision` 0.34 and
  `fell_over` 0.18 per iteration, mostly block roll-overs.
  - The actor is blind, so lifting a wheel when it meets a face is its only
    way over a block. `swing_clearance` pays at most 5 cm of lift, while
    blocks on rows 13-15 are about 7-13 cm.
  - The stall bar follows the command so the term pays during a 3-4 m/s
    hit, while the trunk is still moving. Both the default (0.15 m/s) and
    the wff VPIES bar (0.7 x cmd clipped at 1.5) open only once the robot
    is nearly stopped.
- The riser set was tuned for slow climbing: it pays every airborne step,
  which at speed would change the gait rather than react to a block.
- Wobble was not raised: a roll-over starts from a catch the policy cannot
  see coming, and stepping onto a block needs the pitch and vertical speed
  those terms charge.

**Watch:**
- `Episode_Reward/lift_limb_on_face_contact` (large on flat or uneven
  means farming); `Episode_Termination/self_collision`, `fell_over`.
- Blocks cap and `fall_frac` after the gate change. Flat and uneven caps
  also stop rising above 7 % falls.
- The term sees only wheel contacts. In the model_1000 sweep (stage-1
  wheels) roll-overs began with a hip, calf or trunk-corner catch. If
  block falls don't drop, rerun the sweep with stage 2 wheels to see what
  touches first.

## `a090238` Split head: Phase 3 retune after run 2026-11-29_18-50-13 (entropy 0, std cap 0.35, absolute speed bars, friction)

**What:**
- `config/dhav1w/split_head_rl_cfg.py`: the stage 2 runner cfg
  (`dhav1w_split_head_unlocked_ppo_runner_cfg`) passes entropy 0 (was
  0.002) and std cap 0.35 (was 0.5) to the split VPIES stage 2 cfg. The
  split VPIES stage 2 and the stage 1 cfgs are unchanged.
- `config/dhav1w/phase3_env_cfg_split_head.py`:
  - The base's absolute bars on the speed caps are back
    (`max_abs_err_up` 0.35, `max_abs_err_down` 0.50 m/s; Phase 1 set both
    to None).
  - Wheel friction 0.3-1.2 per episode (was 0.3-1.5). Play builds have no
    friction event.
- Same donor: Phase 2 run 2026-11-29_14-40-30 `model_1000.pt`; caps
  restart at 0.5 m/s.

**Checked (CPU):** the Phase 3 cfg (train and play), both RL cfgs and the
task registry load with these values (std_range upper 0.35, entropy 0;
split VPIES stage 2 still 0.002). The env build was not checked.

**Why (Phase 3 run 2026-11-29_18-50-13, to iteration ~1186; forked session's
analysis, checked against its TensorBoard dump and the code):**
- Action std rose on every dim from the start, not only the wheels: wheels
  0.22 -> 0.50 (at the cap from ~iteration 886), hips 0.36 -> 0.50 (front at
  the cap by ~1100), thighs and calves 0.25-0.31 -> 0.35-0.43; entropy
  2.8 -> 9.7. The learning rate stayed at 1e-3 (not the Phase 1 floor), so
  only the cap held the std. With it rose `wheel_contact_slip` (-0.35 ->
  -1.08, the largest penalty) and `self_collision`
  terminations (0.04 -> 0.53, ~5x `fell_over`).
- The flat cap reached 6.4 m/s while the robot ran ~5.4 (abs_err 0.97,
  rel_err 0.16): with only the relative test, 0.16 sits between the 0.12
  raise and 0.20 drop bars, and 12 % of 6 m/s is 0.72 m/s. The absolute
  bars would have dropped it.
- The estimator was left alone: the heads read it detached
  (`rl/split_head.py`), so its loss weight does not touch PPO, and freezing
  would only keep a wrong input steady. Its vx label, vx - R w_ground,
  includes wheel slip, and its inputs have no wheel column
  (`mse_vx_leg` 0.03 -> 0.52 as slip rose). A total-vx label would be
  less observable still; wheel speeds as estimator inputs would change the
  network (no warm start).

**Watch:**
- `Policy/std/dim_*` against the 0.35 cap (the donor's hips start at
  ~0.36-0.38, so they are clamped from the start); `Loss/entropy`.
- `Curriculum/speed_terrain_levels/abs_err/*` and the caps: drops when the
  error passes 0.5 m/s.
- `Episode_Reward/wheel_contact_slip`, `Loss/estimator/mse_vx_leg` with
  less noise: if `mse_vx_leg` stays ~0.5, the label needs the wheel speeds.
- `Episode_Termination/self_collision` vs `fell_over`; if it stays high,
  rerun the contact sweep with stage 2 wheels.

## `88dcf70` Split head: Phase 3 env cfg (wheels unlocked, donor model_1000, leg strikes on blocks)

**What:**
- `config/dhav1w/phase3_env_cfg_split_head.py` (new): stage 2 on the
  split-head Phase 2 (wheels unlocked: `wheel_lock` and `wheel_motor_off`
  removed; gait terms gated on the legs' share of the command, open from 0.1
  to 0.3 m/s past the 2.75 m/s split; the stall rule with `wheel_stall` -0.5;
  every cap restarts at 0.5 m/s; at-cap commands held to the episode end;
  flat and uneven ceiling 6.5 m/s), then:
  - Donor: Phase 2 run 2026-11-29_14-40-30 `model_1000.pt` (the old donors'
    numbers are gone from the docstring).
  - 15 s episodes (was 8 s, sized for 100 m tiles; tiles are 200 m, the
    edge is ~15 s out at 6.5 m/s), speed-cap cooldown 375 steps (half an
    episode; the base's 625 was longer than the 8 s episode).
  - Blocks ceiling 4.5 m/s (was 4.0).
  - `swing_clearance` keeps the 5 cm cap at every speed (the 3 cm cap from
    3 m/s is dropped).
  - Stall rule settled by the command's own growing settle (`settle_s`
    None; was a fixed 1 s).
  - `leg_contact` -5 (base -1).
  - The speed judge's settle lines are dropped: Phase 2 sets the same values.
- `mdp/rewards.py`: `_wheel_stall_state` / `wheel_stall` take
  `settle_s=None` for the command term's per-segment `settle_s`; the 1.0 s
  default is unchanged, so other tasks are not affected.
- `config/dhav1w/__init__.py`: registers
  `xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase3` (unlocked rl cfg).

**Checked (CPU):** the Phase 3 cfg (train and play) and the task registry
load with these values (column fracs flat / uneven 1.0, blocks 4.5 / 6.5;
cooldown 375). The env build and a running env were not checked.

**Why (Phase 2 run 2026-11-29_14-40-30):**
- Donor (side session eval, flat, stage-1 wheels): `model_1000` tracked
  0.95 / 1.84 / 2.85 m/s at 1 / 2 / 3 m/s, vx RMS error 0.05, no falls;
  later checkpoints lost speed (1500: 0.2 m/s at a 3.5 m/s command).
- Self-contact log, `model_1000`, plain MuJoCo, stage-1 wheels, 52 runs
  (flat 2-3.4 m/s with yaw +-1.5, 10 kg, pushes, encoder bias; lateral;
  mu 0.3; stop, reverse, 250 N pushes; uneven 10 cm; blocks 15 cm at
  1-2 m/s, 0 / 10 kg, 3 seeds): self-contact only on blocks (4 of 18
  runs, 6 of 18 fell), each time during or after a roll-over that began
  with a hip, a calf or the trunk's front corner catching a block (FR
  thigh on the trunk, a rear wheel on the other rear leg). Elsewhere none,
  closest 2.4 cm. In training `self_collision` ends the episode before the
  70 deg tilt, so these roll-overs count as self-collisions: its share
  rose 0.32 -> 0.56 after blocks reached row 19 (~iteration 1000). At -1,
  a calf on a block for 0.1 s cost ~-0.002.
- The swing lift is measured over the ground under the axle, so stepping
  onto a block reads as its height; a 3 cm cap from 3 m/s paid nothing
  past 3 cm on 5-15 cm blocks run up to 4.5 m/s, and changed ~0.05/s on
  flat.
- With a fixed 1 s settle, a launch to more than ~4.7 m/s at 1.4 m/s^2
  marked all four wheels stalled (axle under 30 % of the command), charged
  `wheel_stall` and paid any lift in full.
- Wheels roll out at 40 rad/s (`WHEEL_MAX_SPEED`, with losses) x 0.086 m
  = 3.44 m/s: above that the legs add the speed.

**Watch:**
- Flat cap past 3.44 m/s (the legs take over from the wheels) and past
  5 m/s; legs stepping below 2.75 m/s on flat.
- Blocks: `Episode_Termination/self_collision`, `fell_over`,
  `Episode_Reward/leg_contact`, `wheel_stall`; the blocks cap and fall_frac.
- `Metrics/twist/launch_*` once the wheels drive.
- `Policy/std` of the wheel dims after the wheel std reset.

## `d15b927` Split head: Phase 2 env cfg (launches from rest, stall penalty, donor model_2800)

**What:**
- `config/dhav1w/phase2_env_cfg_split_head.py` (new): a copy of
  `phase2_env_cfg_split_vpies.py` on the split-head Phase 1 (soft lock
  fixed at Phase 1's end range U(1.0, 2.5) N m, play 1.75; the wheel motor
  stays off; hurdle caps removed; Phase 1's reward ramps fixed at their end
  weights; `heading_hold` -4 with the reference kept across slow resamples;
  braking-only landing impulse; `hip_abduction_splay` -10; payload and
  pushes at full from iteration 0), then:
  - Donor: Phase 1 run 2026-11-29_03-38-33 `model_2800.pt`; start caps
    from its training window 2740-2800: flat 3.4, uneven 3.1, blocks 1.8
    m/s (were model_5999's of the old ladder).
  - Launch lane: `rel_launch_envs` 0.12, rest 2-4 s, step on 80-100 % of
    the cap.
  - Speed judge settle 0.5 s + speed step / 1.4 m/s^2, at most 3 s
    (Phase 3's; Phase 1 a fixed 1.0 s).
  - `command_stall` -2 per m/s (min command 0.5 m/s, ratio 0.5).
- `mdp/commands.py`: the launch lane (`rel_launch_envs`, `launch_rest_s`,
  `launch_band_frac`, `launch_score_s`), off by default. At a resample an
  env whose rest just ended gets the step (straight ahead, y = yaw = 0, a
  normal segment); of the others `rel_launch_envs` start a rest (zero
  command, a standing env). Both leave every other lane, heading and
  world-frame included; an episode reset clears the phase. Metrics
  `launch_frac_sum` / `launch_n` (mean v_x / cmd_x 3 s into a step) and
  `launch_stall` / `launch_n` (share below 30 %), only when the lane is on.
- `mdp/rewards.py`: `command_stall(env, command_name, min_cmd, min_ratio)`,
  the shortfall of the speed along a moving command below `min_ratio` of
  it, after the segment's settle, standing envs excluded.
- `config/dhav1w/__init__.py`: registers
  `xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase2` (softlock warm
  rl cfg, no leg std floor).

**Checked (CPU):** only that the Phase 2 cfg (train and play) loads with
these values. The env build, the runner startup checks and the launch
lane / `command_stall` in a running env were not checked (the check was
stopped before it finished).

**Why (Phase 1 run 2026-11-29_03-38-33, eval of its checkpoints):**
- From model_2900 on, a step to 2.5-3 m/s from a settled stance stalled
  (2900: 0.8 m/s) or froze (3000, 3500), while ramped commands still reached
  2.7-2.95 m/s; 2600 / 2800 launched to 2.68 / 2.79. It started right
  after the lock reached its end range (2800). The uniform draw rarely
  gives standing followed by a command near the cap, so the lane trains it.
- Freezing was cheap: a fall costs -4 once (-200 x 0.02 s) plus the rest of
  the 25 s episode; standing under a moving command cost only the ~1.4/s of
  tracking forgone, and nothing else charged it (`no_command_motion` and
  `stand_still` act below 0.1 m/s commands only). Frozen under a 3 m/s step
  `command_stall` adds 3/s.
- With Phase 1's fixed 1.0 s settle, a slow launch to 3 m/s was scored
  while still accelerating, so stepping up gently paid; the growing settle
  scores a 3 m/s launch from 2.6 s, so a stall is scored and a normal
  launch is not.

**Watch:**
- `Metrics/twist/launch_frac_sum` / `launch_n` and `launch_stall` /
  `launch_n` against the step-launch eval (vx 2.5 and 3 from rest) of the
  saved checkpoints.
- `Episode_Reward/command_stall` (on blocks a stuck wheel also pays it).
- Phase 3 inherits the lane and `command_stall` (it sets the same settle).
- Which bodies self-collide is still not logged.

## `5b973eb` Split head: Phase 1 fixes after run 2026-11-29_01-39-32 (falls, ramps, rows, estimator KL)

**What:**
- `config/dhav1w/phase1_env_cfg_split_head.py`:
  - Fall thresholds 0.06 / 0.15 -> 0.12 / 0.30 (`max_fall_frac_up`,
    `min_fall_frac_down`).
  - Push ramp 600 -> 1100 moved to 1200 -> 2000; payload held to 1200
    (was 600), then half -> full over 800 iterations (was 500), full at
    2000. The landing ramps, `heading_hold`, the leg std floor and the wheel
    lock keep their windows.
- `mdp/curriculums.py`: `column_speed_and_terrain_levels` gets
  `demote_below_row_bar` (default False, so the split VPIES tasks are
  unchanged): while a column's cap is below its row promotion bar, every
  env ending an episode there also moves down a row.
- `config/dhav1w/base_env_cfg_split_head.py`: `demote_below_row_bar=True`;
  the `self_contact` comment and docstring say what it counts.
- `rl/split_head_ppo.py`: the estimator's Adam steps run as their own pass
  after the PPO epochs (same epochs and minibatch count), not after every
  PPO minibatch. `estimator/*` losses are averaged over that pass.
- `config/dhav1w/phase2_env_cfg_split_head.py` (uncommitted): docstring's
  Phase 1 ramp iterations.

**Why (run 2026-11-29_01-39-32, iterations 0-1309):**
- The caps fell from about iteration 900 (flat 2.53 -> 2.0, uneven 2.49 ->
  1.9, blocks 1.4 -> 0.5 m/s) on falls alone: relative error stayed under
  0.10, and every drop had `fall_frac` above 0.15. Terminations per
  ~3.7 episode ends: self_collision 0.13 (iteration 500) -> 0.47 (1000),
  fell_over 0.12 -> 0.31 (1100); base_contact ~0.
- Fall thresholds: `fall_frac` is per episode, and 0.06 / 0.15 came from
  10 s episodes. At the same falls per second they are ~0.14 / 0.33 over
  25 s; 0.12 / 0.30 is a little stricter.
- Ramps: pushes, payload, the leg std floor release, both landing
  penalties and `heading_hold` all started at 600, and the falls peaked as
  push and payload reached full (1000-1100). Self-collisions were already
  rising at 500 with the caps, so pushes and payload now start once the
  floor is gone (1200).
- Rows: uneven and blocks rows promote from a cap of 2.0 / 1.2 m/s and
  came down only per env on a fall. Once falls on the hard rows put the
  cap below the bar, promotion stopped but the rows stayed: uneven
  level_mean rose 1 -> 7.5 while its cap fell, and blocks sat on rows 4-6
  with the cap on its 0.5 m/s floor, held there by the pooled fall
  fraction.
- Learning rate: from iteration ~1000 the adaptive rate sat on its 1e-5
  floor in ~60 % of updates (median 3.8e-4 before 600). The leg and wheel
  heads read the estimator's outputs, and its 1e-3 Adam stepped after
  every PPO minibatch, so the policy moved between minibatches by an
  amount the PPO rate does not control; the KL check charged it to PPO,
  and more so as the leg std fell 0.6 -> 0.4 (KL ~ 1/std^2). Likely, not
  measured: a 1e-5 PPO step alone should not exceed KL 0.02.
- Self contact: the sensor's secondary is the `base` subtree, which is the
  whole robot, so it already counts leg-to-leg contacts (and a wheel on
  its own thigh; MuJoCo skips only parent-child pairs). Plain MuJoCo with
  self-collisions on: front thighs touching and a front thigh against a
  rear calf both set `found` for both legs.

**Checked (CPU):**
- Synthetic SplitHeadPPO update (random obs, stage 1 and 2): update runs,
  estimator and leg head change, estimator alone lowers its loss, save /
  load round trip.
- Phase 1 (64 envs) builds in 135 s; runner checks pass; fall 0.12 / 0.30,
  payload hold 1200 + ramp 800, push 1200 -> 2000, `demote_below_row_bar`
  on. Every env on row 5 with each cap 0.1 below its bar: uneven and
  blocks step to row 4, flat stays (fixed); caps at the bar: all stay on 5.
  One env step runs.

**Watch:**
- `Loss/learning_rate` after the std floor release (600-1200): if it
  still hits 1e-5, the estimator was not the cause.
- `Episode_Termination/self_collision` (which bodies touch is not logged).
- `level_mean` on uneven / blocks stepping down when their caps dip below
  2.0 / 1.2 m/s, and the caps recovering.
- Launch with the config's 8 minibatches (the run used
  `--num_mini_batches 4`).

## `5dc918b` Split head: Phase 1 env cfg (per-env wheel lock, wheel motor off)

**What:**
- `config/dhav1w/phase1_env_cfg_split_head.py` (new): a copy of
  `phase1_env_cfg_split_vpies.py` (names `split_vpies` -> `split_head`) on
  the split-head base, then changed:
  - Wheel lock: still 14 N m to iteration 800, then the range moves to
    U(1.0, 2.5) N m per env by 2800 (was 3 N m for every env), one draw
    per env for its four wheels (`shared_random`). Play holds 1.75 N m.
  - `wheel_motor_off` (new, startup): the wheel velocity loop's kd
    0.5 -> 0 for the whole stage; run-time only, so `deploy.yaml` keeps 0.5.
  - Standing 0.12 -> 0.08 (as the base), axis-only 0.30 -> 0.16 (12 % of
    the non-standing envs; the base's command modes split the rest).
  - `hurdles` keys removed from `_OBSTACLE_SPEED_CAPS` and
    `_ROW_PROMOTE_CAPS`; docstrings updated.
  - Kept: wheel friction U(0.3, 1.5), fall thresholds 0.06 / 0.15, every
    ramp's iteration window, target 3.5 m/s, blocks 2.0 m/s.
- `mdp/domain_randomization.py`: `actuator_damping(env, env_ids, damping,
  asset_cfg)` sets kd of the actuators that drive the selected joints
  (`set_gains`; errors if an actuator also drives other joints or none
  matches). Not `dr.pd_gains`: it indexes `asset.actuators` (one per
  actuator cfg) with per-MuJoCo-actuator ids, so it cannot pick one group.

**Why:**
- With target 0 the wheel motor added 0.5 N m per rad/s on top of the
  lock whenever a stance wheel turned, so stage 1 resisted more than a
  stage 2 wheel can push with.
- A stage 2 stance wheel's push torque left after its motor curve
  (14 (1 - w/45)), joint losses (0.2 + 0.034 w) and rolling resistance
  (0.01 m x load) is ~2.2 N m at 32 rad/s, ~1.2 at 35, ~0.5 at 37 (all four
  wheels down); the end range covers 32 -> 37 rad/s. Drawn per env since
  the blind policy cannot know the budget. Braking stays ~14 N m in
  stage 2; the symmetric lock under-trains it (accepted).
- Low ground friction instead of the lock was rejected: it also cuts
  lateral grip and scales with load, unlike a motor torque.

**Checked (CPU), with all three tasks registered at the time:**
- Phase 1 (64 envs) builds in 132 s; runner contract, layout and label
  checks pass; wheel kd 0 at run time, legs kp 40 / kd 1, `deploy.yaml`
  wheel damping 0.5; wheel frictionloss 14 N m, equal on an env's four
  wheels; command modes ~46 / 28 / 17 / 8.5 %; one env step runs.
- Phase 2 (same lock event, range 1.0-2.5): 64 distinct per-env values in
  range, equal on the four wheels. Phase 1's ramp end itself is not
  reached at step 0 (the ramp rewrites 14 N m before each draw).

**Watch:**
- `Curriculum/wheel_lock_ramp/lo` and `/hi` from iteration 800; the flat
  cap and `wheel_contact_slip` while the lock ramps. If the flat cap
  stalls well below 3.5 m/s, raise the lower end to 1.5 N m.
- Stance wheel speed relative to the calf (a gait spinning its stance
  wheels at the limit every stroke).
- Fall thresholds are per episode: at 25 s the same per-second fall rate
  gives ~2.5x the per-episode fraction (0.06 / 0.15 kept by choice).
- `__init__.py` registers only `xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase1`
  so far; the Phase 2 / 3 env cfgs are not committed yet.

## `b93f466` Split head: base env cfg (labels, terrain, 25 s episodes, command modes)

**What:**
- `config/dhav1w/base_env_cfg_split_head.py` (new): a copy of
  `base_env_cfg_split_vpies.py` (names `split_vpies` -> `split_head`;
  history read from `dhav1w_split_head_softlock_ppo_runner_cfg().actor.history`),
  then changed:
  - Labels: `vel_target` and `leg_vel_target` replaced by the leg
    estimator's `leg_est_target` (vx - R x mean speed of the grounded
    wheels, vy, height above terrain - nominal, terrain-relative g_x, g_y)
    and `wheel_contact_target` (1 / 0 per wheel, FL FR RL RR), no noise.
  - Terrain: hurdles removed; columns flat / uneven / blocks at
    0.35 / 0.35 / 0.30 (was 0.30 / 0.30 / 0.20 / 0.20). Tiles 100 -> 200 m,
    border 20 -> 60 m. Blocks spread from 18 x 18 m (60 -> 140) to
    30 x 30 m (100 -> 240), 0.6x the density; ~3,400 terrain box geoms
    (was ~2,400 with the hurdle bars).
  - Episode 10 -> 25 s.
  - Twist: resample 4-5 -> 7.5-8.5 s; standing 0.15 -> 0.08; command modes
    (shares of the envs outside the axis-only lane): vx only 0.455,
    vx + yaw 0.284, vx + lateral 0.170, all three 0.091.
  - Speed curriculum: `cooldown_steps` one episode -> 625 steps (half a
    25 s episode, ~26 iterations).
  - Docstrings and comments updated (no encoders, no hurdles).
- `mdp/commands.py`: `XTerraVelocityCommandCfg.command_mode_shares`
  (`x`, `x_yaw`, `x_y`, `all`) and `_apply_command_modes`: each resample
  an env draws a mode and the unused axes are zeroed, right after vx is
  drawn from the column cap (at-cap and low-speed keep the mode, axis-only
  and sprint overwrite it, heading envs keep their yaw). Empty by default,
  so every other task is unchanged.

**Why:**
- The split-head estimator learns from these labels; the runner refuses
  to start without them.
- Longer episodes give longer runs at speed; 200 m tiles hold a straight
  run at Phase 1's 3.5 m/s cap. Larger tiles are cheap (heightfield rays
  and contacts touch only nearby cells) but the grid is centred on the
  origin and float32 positions on the far rows resolve to ~0.24 mm.
- Blocks: the broadphase checks every terrain box geom in every env, so
  the area grows faster than the count.
- Command modes: with vx, vy and wz drawn independently almost no env ran
  a pure forward command, so the speed judge certified the cap on runs
  that also turned and stepped sideways.
- Cooldown: at 25 s one episode is ~52 iterations per 0.1 m/s; Phase 1's
  flat cap would need >= 1,560 iterations to reach 3.5 m/s.

**Checked (CPU):**
- Before the terrain change: Phases 1-3 built from the copies equal the
  split VPIES cfgs (memory addresses masked), apart from the swapped label
  groups; the runner's contract, layout and label checks pass on a 4-env
  env.
- After the terrain change: Phases 1-3 build (132 s each on CPU, was
  30 s); every block row reaches its count; runner checks pass.
- Command modes on 200,000 fake commands: 45.5 / 28.3 / 17.0 / 9.1 %, vx
  untouched. The cooldown, resample and standing changes are not built
  yet (one check before the server run).

**Watch:**
- Phase 1 overrides standing (0.12) and axis-only (0.30); Phase 3 sets 8 s
  episodes (shorter than the 625-step cooldown). Both still to update.
- Steps/s on the GPU with 1.4x terrain geoms; startup time.
- About 2 % of Phase 3's fleet (held at-cap, yaw < 0.13 rad/s) runs past
  its tile into the next row.
- `fall_frac` pools every row of a column: once rows climb, hard rows can
  hold the cap down.

## `5f0ddfd` Split head: RL cfgs for the soft-lock ladder and the robot runner

**What:**
- `config/dhav1w/split_head_rl_cfg.py` (new): `Dhav1wSplitHeadRunner`
  (`_assert_dhav1w_deploy_contract`, then `XTerraSplitHeadRunner`) and
  three cfg functions, each on its split VPIES parent, swapped by
  `_to_split_head`:
  - `dhav1w_split_head_softlock_ppo_runner_cfg` (Phase 1, scratch): wheels
    locked, init std 0.6, cap 1.0, leg std floor (0.6, 600, 1200).
  - `dhav1w_split_head_softlock_warm_ppo_runner_cfg` (Phase 2): no floor.
  - `dhav1w_split_head_unlocked_ppo_runner_cfg` (Phase 3, stage 2): split
    cap 32, wheel limit 40 / 45, std 0.5 / cap 0.5, `leg_lr_scale` 0.3.
- The actor takes 22 named fields from the parent (`_FROM_PARENT`: the
  distribution, activation, mirror, stage flags, wheel limit and the
  feed-forward) and sets leg head (256, 128, 64), wheel head (64, 32),
  estimator (128, 64), histories 20 / 20 / 5 / 3. The PPO takes every
  parent field plus `contact_loss_coef` 1.0. Experiment
  `mjlab/dhav1w_split_head`.
- Not registered as tasks yet (no split-head env cfgs).

**Why:** building on the split VPIES functions keeps the ladder's PPO,
std, floor and feed-forward settings in one place (CLAUDE.md §4.2).

**Checked (CPU):**
- The three cfgs print as above (shared: lr 1e-3, entropy 0.002,
  estimator lr 1e-3, 5 epochs, 8 minibatches, 24 steps, 6000 iterations,
  mirror on, critic (512, 256, 128), `clip_actions` 100); each builds a
  227,145-parameter actor; `agent.yaml` written with mjlab's `dump_yaml`.
- Strict load Phase 1 -> 2 -> 3.
- `Dhav1wSplitHeadRunner` from the real cfg functions on the 4-env CPU env
  (labels added by a script): contract, layout and label checks pass;
  Phase 3 warm-started from a Phase 1 checkpoint has wheels unlocked, cap
  2.752 m/s, wheel std 0.2, PPO groups leg head 3e-4 / rest 1e-3; JIT vs
  eager 0 for both.

**Watch:**
- Phase 1 / 2 carry the parent's `split_cap` 34; unused while the wheels
  are locked (cap speed 0).
- A change to the split VPIES cfg constants changes the split head too.

## `c4d34ff` Split head: runner with label / scale startup checks; JIT carries frame_index

**What:**
- `rl/runner.py`: `XTerraSplitHeadRunner` on `XTerraSplitVpiesRunner`
  (layout check, `model_<N>_jit.pt` on every save, warm start with std
  projection and the wheel std reset on unlock, all unchanged). Startup
  also checks, exiting with a message:
  - label groups `leg_est_target` (5) and `wheel_contact_target` (4)
    exist, with no noise;
  - each label term's contact sensor lists the wheels FL FR RL RR and the
    grounded-roll term's wheel joints are in the wheel joints' order;
  - the actor's `joint_vel` scale equals `joint_vel_obs_scale` (0.05);
  - the actor's command term has no scale and no noise.
- `rl/split_head.py`: `_JitSplitHeadActor` has a top-level `frame_index`
  buffer, which `scripts/time_policy_dhav1w.py` reads the input width from.
- No robot runner, RL cfg or task yet.

**Why:** each check guards an assumption the actor or its PPO makes
silently; a missing label group would only fail at the first update.

**Checked (CPU, Phase 1 split VPIES env, 4 envs, labels added by a
script; runner construction and save only, no rollout or `learn()`):**
- `_assert_dhav1w_deploy_contract` then the runner: layout and label
  checks pass; each of missing group, noisy group, reordered wheel joints,
  `joint_vel` scale 0.1 and a scaled command stops startup with its
  message; restored, the checks pass. The sensor-order check passed on the
  real sensor but was not broken on purpose.
- `save()` writes `model_0.pt`, `model_0_jit.pt`, `params/`
  (`deploy.yaml` `history_size: 20`, term-major). JIT vs eager on env obs:
  max difference 0, stage 1 and 2.
- Warm start stage 1 -> stage 2: strict load, leg head carried over, wheel
  std 0.2, cap 2.752 m/s.
- `time_policy_dhav1w.py`, this machine's CPU, 1 thread, batch 1:
  split head 0.104 ms back-to-back (0.317 ms mean / 0.692 ms p99 paced at
  50 Hz) vs split VPIES `model_1700_jit.pt` 0.394 ms (0.632 / 1.084). Not a
  Pi number.

**Watch:** the actor's `joint_vel` noise (+-0.5 on the 0.05-scaled obs,
+-10 rad/s per wheel) makes the wheel head's delivered-speed input noisy
(~+-0.25 m/s from the 4-wheel mean).

## `be5069f` Split head: PPO with the leg estimator loss (standalone copy of the VPIES PPO)

**What:**
- `rl/split_head_ppo.py` (new): `SplitHeadPPO` on rsl-rl's `PPO`. `update()`,
  `save` and `load` copied from `VpiesPPO`; `leg_lr_scale` (leg head
  only), `leg_std_floor`, the std projection after each update and the
  update count from `SplitVpiesPPO`. Only `project_std_into_range` is
  imported from `split_vpies_ppo.py`; the VPIES PPO files are unchanged.
- Estimator step per minibatch, own Adam (`est_learning_rate`), outside the
  PPO optimizer and gradient clip: summed MSE of (vx_leg, vy, h, g_x, g_y)
  against `leg_est_target` + `contact_loss_coef` x BCE of the 4 contact
  logits against `wheel_contact_target`; with `mirror`, averaged with the
  loss on the mirrored history (labels permuted / signed by
  `mirror_est_idx` / `_sgn`). Logged: `estimator/loss`, `mse_vx_leg`,
  `mse_vy`, `mse_height`, `mse_gx`, `mse_gy`, `contact_bce`, `contact_acc`.
- Checkpoints carry `split_head_state`: adaptive LR, estimator Adam,
  update count, RNG.
- `rl/config.py`: `SplitHeadPpoCfg` (on `SplitVpiesPpoCfg`) with
  `contact_loss_coef` 1.0.

**Why:** the split head has one estimator with a regression and a contact
part; the user preferred a new file over refactoring the VPIES PPO.

**Checked (CPU, fake rollout 64 envs x 8 steps, random obs, synthetic
labels, PPO / critic from the committed split VPIES cfgs):**
- Stage 1: one PPO group (leg head, std, critic), no wheel head; the
  estimator only in its Adam. After `update()`: leg estimator and leg head
  changed, wheel std unchanged.
- Stage 2, `leg_lr_scale` 0.3: leg head at 3e-4, wheel head + std + critic
  at 1e-3. After `update()`: estimator and both heads changed.
- All 11 log keys present; 300 estimator steps on one batch: loss 6.5 ->
  0.003, contact accuracy 0.53 -> 1.00, every other parameter untouched.
- Save / load: LR, update count, estimator Adam state and actor restored.

**Watch:** the mirrored labels are not checked against env labels of a
mirrored state (the synthetic labels are not mirror-consistent).

## `fb34905` Split head: actor model (leg estimator, leg head, wheel head) and its cfg

**What:**
- `rl/split_head.py` (new): `SplitHeadPolicy` holds all the math,
  TorchScript-compatible: the command split on every frame, the leg
  estimator (newest 20 frames x 42 leg-path columns, MLP (128, 64) -> vx_leg,
  vy, h, g_x, g_y, 4 contact logits), the leg head (newest 5 frames x 48
  plus the 9 estimates, contacts as sigmoids, MLP (256, 128, 64) -> 12), the
  wheel head (newest 3 frames x 11: v_wheels, wz, yaw rate, 4 wheel speeds,
  4 wheel last actions, plus the 4 contact probabilities and the delivered
  speed R sum(p w) / max(sum(p), 1); MLP (64, 32), last layer 0 -> 4
  residuals) plus the skid-steer feed-forward, soft-limited, and the mirror
  average. Both heads read the estimates detached.
- `SplitHeadActor` (rsl-rl `MLPModel`) wraps it with the action
  distribution: stage 1 (`wheels_locked`) zeroes and freezes the wheels as
  the split VPIES does; `estimate(obs, mirrored)` for the estimator loss,
  with `mirror_est_idx` / `_sgn` (vy, g_y flip, contacts swap left / right);
  `set_wheel_std`; `history_long` and `term_dims` for the runner's layout
  check. `as_jit()` exports a copy of the same `SplitHeadPolicy`.
- `rl/config.py`: `SplitHeadActorCfg` (histories 20 / 5 / 3, the three
  hidden dims, `split_cap` 32, soft limit, `unlock_wheel_std`,
  `joint_vel_obs_scale` 0.05, label group names, mirror, feed-forward
  fields).
- `rl/wheel_ff_vpies.py`: the feed-forward buffers are built by
  `register_wheel_ff_buffers`, shared by `WheelFFVpiesActor` and the split
  head. Same buffers, same names, same order of values.
- No PPO, runner, RL cfg or task uses the actor yet.

**Why:** the split VPIES actor (540,846 parameters, two copies of the
encoders and estimators) is too heavy for the Raspberry Pi 4B. The split
head keeps the command split, the leg estimator and the feed-forward, drops
the encoders and shows each head only what it can learn from or act on.

**Checked (CPU, random actor vectors, no env):**
- `SplitVpiesActor` from the committed cfg, before vs after the
  feed-forward refactor: buffers, state and outputs identical (max
  difference 0), stage 1 and 2.
- Parameters: estimator 116,489 + leg head 105,932 + wheel head 4,708 +
  std 16 = 227,145.
- Mirror: max |f(M s) - M f(s)| = 0 in both stages.
- JIT vs eager after a save / load round trip: max difference 0, both stages.
- Stage 1: wheel columns exactly 0 (mean and sampled); no gradient on the
  wheel head; wheel std gradient exactly 0.
- Stage 2 at init: wheel output = the soft-limited feed-forward to 7e-7
  (mirror-average rounding).
- The heads' loss gives the estimator no gradient; the estimator's loss
  reaches only the estimator.
- Strict load stage 1 -> stage 2 works; stage 2 keeps its own cap.

**Watch:**
- The estimator's mirrored-label map is not checked against env labels
  yet (the PPO uses it, step 3).
- A single row differs from the same row in a batch by ~1e-7 (eager too).

## `43ebab6` Split head: estimator label terms; terrain-relative gravity in one helper

**What:**
- `mdp/observations.py`, four label terms for the split-head leg
  estimator (training only, true values, no noise):
  - `wheel_ground_contact`: 1 / 0 per wheel from a contact sensor's
    `found`, in the sensor's primary order.
  - `base_lin_vel_minus_grounded_wheel_roll`: `(vx - R w_ground, vy)`,
    `w_ground` the mean speed of the wheels on the ground, 0 when none is.
  - `base_clearance_deviation`: height above terrain (mean of a
    `TerrainHeightSensor`) minus the base-pose command's `default_height`.
  - `terrain_relative_gravity_xy`: x, y of gravity relative to the
    tilt-clamped terrain plane (sin pitch, -sin roll cos pitch).
- `terrain_relative_gravity_b` (new helper, same file) holds the
  terrain-normal math that was inline in
  `rewards.orientation_command_terrain_relative`; the reward now calls it.
- Nothing uses the label terms yet: no env config, task or model changed.

**Why:** the split-head leg estimator predicts the legs' share of vx, vy,
the height and the terrain-relative pitch / roll, and the 4 wheel
contacts. The split VPIES label `base_lin_vel_minus_wheel_roll` averages
all four wheels, so a wheel spinning in the air shifted the legs' share.
The orientation reward and the pitch / roll label now share one function,
so they can't drift apart.

**Checked (CPU):**
- Refactored reward vs the committed one on 4096 random attitudes and
  normals (normal slopes, beyond the 40 deg clamp, no normal,
  `pitch_up_scale` 0.3, no sensors): bit-identical, max difference 0.
- Phase 1 split VPIES, 4 envs on CPU, both label groups added by a script,
  5 s of zero actions: widths 5 and 4; `wheels_ground_contact` primaries
  FL, FR, RL, RR, the wheel joint order; vx_leg matches the hand value
  from the true velocity, wheel speeds and contacts; g_x, g_y equal the
  projected gravity on these tiles; 15 of 16 wheels down after 5 s (the
  one up on a non-flat tile).

**Watch:**
- At rest with zero actions the height label is ~-3 cm in every env, flat
  included: the base sits below `default_height`. Cause not checked.
- The velocity term assumes the contact sensor's primaries are in the
  wheel joints' order; true for `wheels_ground_contact` today.

## `4e037a4` Eval: rolling uneven terrain (heightfield crests and troughs) in the scenario track

**What:**
- `scripts/_track_builder.py`, `uneven`: the half-buried spheres and the
  pothole deck (rectangular drops) are replaced by one MuJoCo heightfield
  per segment (`_uneven_hfield`, 4 cm grid). Crests and troughs are
  elongated Gaussians at random points with random height (30-100 % of the
  crest height / trough depth), width (`uneven_width`, log-uniform
  0.12-0.5 m std across the narrow axis), length (1-2.5x the width) and
  direction, `uneven_density` 4 per m^2 (~0.5 m apart). Overlaps keep the
  larger feature. Under them a 3-8 m swell (`uneven_swell` 0.2 of the
  relief), over them a 2 mm ripple. The relief is rescaled so the highest
  crest is exactly `height` and the deepest trough exactly `trough_depth`.
- Slope cap `uneven_max_slope_deg` 20: a feature is never narrower than
  its height allows, and where a crest meets a trough the surface is
  smoothed until the cap holds. Measured max 16-18 deg, median ~3-4 deg.
- The ground plane cannot have holes, so the heightfield's mean level is
  `trough_depth` above it, faded in over a smoothstep at both ends and on
  shoulders just outside the track width (length
  `max(1, 3 (crest + trough) / tan(cap))` m); the full +-2 m track keeps
  the whole relief.
- Rendered with the floor's blue checker (`_UNEVEN_MATERIAL`, ~0.5 m
  squares) so the squares bend over the relief; a flat colour showed it
  only through shading, which the scene light washed out.
- `track.heights` (and `metrics.json` `terrain_heights`) adds `troughs` and
  `uneven_max_slope_deg`.
- `scripts/eval_scenario_dhav1w.py`: `--pothole-depth` -> `--trough-depth`
  (default: the crest height, 0 = crests only); new `--uneven-max-slope`,
  `--uneven-density`, `--uneven-width MIN MAX`. `eval_scenario_dhav1w.sh`:
  comment only, its cases run unchanged.

**Why:** spheres and rectangular potholes are not what outdoor uneven
ground looks like; the problem's terrain is rolling, like dunes.

**Checked (CPU, plain MuJoCo):** builds and loads alone and chained with
`bars`; crest / trough heights exact at 4-10 cm; the robot dropped on it
rests on the heightfield contacts (wheel cylinders collide fine); EGL
render from the eval's video camera. No policy rollout on it yet. No
training code changed.

**Watch:** `uneven` results before this commit are not comparable: the
default 6 cm is now +6 / -6 cm of continuous relief. Each 30 m segment
writes a ~1 MB scene XML (heights inline). `_course_builder.py` still has
its own sphere bumps.

## `b7efd9c` Split VPIES: Phase 3 settle at the measured 1.4 m/s^2; at-cap commands held to the episode's end

**What:**
- `atcap_hold` (new, `XTerraVelocityCommandCfg`, default off): an at-cap
  lane command keeps its `time_left` past the episode length, so it lasts
  until the reset resamples it. Every other lane resamples every 4-5 s as
  before. Phase 3 turns it on; Phase 1-2 and play leave it off.
- Phase 3 `band_settle_accel` 2.0 -> 1.4 m/s^2 (base 0.5 s and max 3 s
  unchanged): 1 m/s -> 1.2 s, 2 m/s -> 1.9 s, 3.5 m/s and up -> 3.0 s.

**Why:** launch curves of deleted run 2026-11-27_23-01-57 `model_500`
(clean MuJoCo, flat, from standing; scratch script, not in the repo):

| cmd m/s | rel err 1.0-4.5 s | 2.5-4.5 s | steady 5-9 s | t to 90 % |
|---|---|---|---|---|
| 1.0 | 0.071 | 0.059 | +0.058 | 0.88 s |
| 2.0 | 0.250 | 0.135 | +0.123 | 1.78 s |
| 3.5 | 0.171 | 0.043 | +0.016 | 2.12 s |
| 4.4 | 0.223 | 0.046 | -0.026 | 2.88 s |
| 5.0 | 0.269 | 0.101 | +0.015 | 3.38 s |

The robot speeds up at a near-constant 1.35-1.5 m/s^2, so 2.0 started the
judge before it got near the command. With 8 s episodes and 4-5 s commands
about half of all segments are launches from standing, and an at-cap
command had 1-2 s scored before the next one; held, it gets ~4.5-5 s of
steady running. In clean MuJoCo a lower cap gave a lower judged error (0.10
at 5.0 vs 0.05 at 4.4 with 2.5 s), while training stayed at ~0.17 at every
cap, so part of the training error comes from what the clean eval leaves
out (pushes every 1-3 s, payload, low friction, turns up to 3 m/s^2).
Also seen, not addressed here: 6-12 % overspeed at 1-2 m/s (wheel path
only), and at a 2 m/s command the base is at -0.32 m/s after 1 s.

**Checked (CPU):** Phase 3 settle 0.5 / 1.4 / 3.0, `atcap_hold` on,
at-cap lane 0.25 with band 0.1, resample 4-5 s, 8 s episodes. Phase 1-2:
settle 1.0 fixed, hold off. Play: hold off. Not run in a full env (no GPU
here): the hold is set after the base command draws `time_left` and before
any later lane, and no later lane picks at-cap envs.

**Watch:** `Curriculum/speed_terrain_levels/rel_err/flat` under 0.12 once
the cap passes ~3 m/s; if it still sits at 0.12-0.20 the cap can only
drain (promote < 0.12, demote > 0.20), and the disturbances are next.

## `c06415c` Split VPIES: stage 2 restart, Phase 3 on Phase 2 with wheel limit 40 / 45 and a speed-step settle

**What:**
- Phase 3 is stage 2 again (wheels unlocked), on Phase 2's env:
  `phase3_env_cfg_split_vpies.py` and `__init__.py` restored to `1229b5c`,
  `phase4_env_cfg_split_vpies.py` and its task deleted. So Phase 2's hip
  splay -10, `heading_hold` -4 with the kept reference, braking-only landing
  impulse and full payload / pushes carry over; obstacle ceilings 4.0 / 4.5,
  the swing-clearance cap at speed, 8 s episodes. Every speed cap starts at
  0.5 m/s. Warm start from Phase 2 run 2026-11-26_16-45-42 `model_1700.pt`.
- Stage 2 wheel target soft limit knee 38 -> 40, max 40 -> 45 rad/s
  (`split_vpies_rl_cfg.py`, as `5892e22`), without the
  `wheel_torque_saturation` penalty.
- Speed judge settle per segment (new `band_settle_accel`,
  `band_settle_max_s` in `XTerraVelocityCommandCfg`): at each resample,
  settle = `band_settle_s` + |cmd_xy - v_xy| / `band_settle_accel`, capped.
  v_xy is the base's body-frame speed, read from qpos / qvel (the derived
  velocities are the last episode's at a reset). Accel 0 keeps the fixed
  settle, so Phase 1-2 are unchanged. Phase 3: 0.5 s + step / 2 m/s^2, at
  most 3 s.
- The wheel path keeps v_wheels in column 0 (no raw vx).

**Why:** the deleted runs (`1229b5c` .. `8e0bf28`, above) showed raw vx
collapsed the flat cap and a fixed 2.5 s settle lifted it 5.4 -> 6.1, but a
fixed 2.5 s also waits 2.5 s after a 0.5 m/s step that settles in well under
a second. The settle now follows the step: 1 m/s -> 1.0 s, 3 m/s -> 2.0 s,
5 m/s -> 3.0 s. 2 m/s^2 is a little under `model_1800`'s ~2.1 m/s^2 from
standing to 90 % of 5 m/s, as the stage 1 donor will start slower. Caps
start at 0.5 because the donor is stage 1 (locked wheels). 40 / 45: 40 is
the wheels' free-spin speed, 45 the motor's zero-torque speed and the env
clip. The saturation penalty is left out: the run without it (Phase 3a)
behaved as the one with it.

**Checked (CPU):** tasks Phase 1-3 registered, no Phase 4. Phase 3: settle
0.5 / 2.0 / 3.0, no start caps, no `wheel_lock`, 8 s episodes, wheels
unlocked, limit 40 / 45, obstacle caps 4.0 / 4.5, hip splay, `heading_hold`
-4 with the kept reference, no saturation term, 40 rewards. Phase 2
unchanged (settle 1.0 fixed, its start caps, locked). Play builds (settle
0, lin_vel_x -1..6.5). `model_1700.pt` loads into the Phase 3 actor
strictly. `_set_settle` on a stub: standing -> 5.4 gives 3.0 s, 4.5 -> 5.4
0.95 s, standing -> 1.0 1.0 s, a yawed base at 5.0 commanded 5.0 0.5 s (the
qvel is rotated into the body frame). Not run in a full env (no GPU here).

**Watch:** the flat cap climbing from 0.5 past 2.75 m/s (wheel head first),
and past 5.4 by ~iteration 900-1500; flat at-cap rel_err about 0.10 or
lower; whether the cap still slides after it peaks (the last runs did, with
the wheel std at its 0.5 cap). Wheel targets near 45 rad/s in eval.

## Gone: `1229b5c` .. `8e0bf28`

**These commits are gone.** On 2026-11-28 the branch was hard reset to
`e49af29` (before stage 2) to start stage 2 fresh. Nine commits,
`1229b5c` .. `8e0bf28`, are no longer on the branch: the eight below, plus
`190713f`, which only edited this log. Their entries are kept for the record
only; none of their code is in the tree.

## `8e0bf28` Split VPIES: Phase 3 wheel std capped at 0.25; caps start at Phase 3 model_200's

**What** (no reward, network or deploy change):
- `wheel_std_cap` (new, `SplitVpiesPpoCfg` / `rl/split_vpies_ppo.py`): after
  every update the 4 wheel dims' action std is clamped to this, under the
  shared `std_range` cap; 0 = off. Stage 2 (`split_vpies_rl_cfg.py`) sets
  0.25 (1.25 rad/s); the legs keep 0.5. Stage 1 and Phase 2 have it off.
- Phase 3 `start_cap_by_column` at the caps of run 2026-11-27_22-01-34
  `model_200`: flat 6.1, uneven 5.6, blocks 4.0, hurdles 4.1 m/s. Warm start
  from that checkpoint (the warm start still sets the wheel std to 0.2).
  Settle stays 2.5 s.

**Why:** the settle-2.5 s run (`d8e6fa9`, 2026-11-27_22-01-34) climbed flat
5.4 -> 6.1 by iteration 150 (uneven 4.9 -> 5.7), held 6.1 to 400, then fell
back to 5.4 by 637, with flat falls at 0.5-3 %. Its flat at-cap rel_err rose
0.08 (iteration 0-50) -> 0.11 (100) -> 0.14 (150) -> 0.15 (300) -> 0.20
(450), as the wheel std went 0.21 -> 0.29 -> 0.34 -> 0.50 (the shared
cap, reached by 300 and held). The mid-speed rel_err stayed ~0.05 the whole
time, and the leg stds stayed 0.32-0.48. The judge scores the sampled
actions, and the clean eval error is 2-3 %. Near the wheel target limit
(knee 40 / max 45 rad/s) the noise can only take speed away. Not proven:
from 300 to 450 the error still rose at a fixed std and cap. The deva runs'
wheel std was at 0.5 too, but at lower caps. `model_200` is the newest
checkpoint before the slide with the cap at its peak (rel_err 0.16, wheel
std 0.41 there).

**Checked (CPU):** Phase 3 runner cfg has `wheel_std_cap` 0.25, `std_range`
(1e-6, 0.5); Phase 2's is 0. `SplitVpiesPPO` takes the field. Phase 3 env:
start caps as above, settle 2.5. `model_200.pt` loads into the Phase 3 actor
strictly; its wheel std resets to 0.2. On that actor, wheel stds
0.1 / 0.3 / 0.5 / 0.7 project to 0.1 / 0.25 / 0.25 / 0.25, and the legs
only to the shared 0.5.

**Watch:** `Policy/std/dim_03/07/11/15` at 0.2-0.25; flat rel_err at the
cap staying about 0.08-0.11 and the flat cap holding near 6.1 or climbing,
past iteration ~400. If rel_err still climbs to 0.16+, the wheel std is
ruled out; next is Phase 3 with `326ab8b`'s reward settings. If the cap
holds, eval at 6.0 / 6.5 m/s and check the nose-down pitch (the user's
5.5 m/s eval of the last run).

## `d8e6fa9` Split VPIES: Phase 3 speed judge settles 2.5 s; caps start at Phase 3 model_1800's

**What** (`phase3_env_cfg_split_vpies.py` only; no reward, network or
deploy change):
- `twist.band_settle_s` 1.0 -> 2.5 s: the speed curriculum's at-cap error
  counts only from 2.5 s after each new command (commands resample every
  4-5 s). Only the judge reads it; no reward does.
- `start_cap_by_column` back, at the caps of run 2026-11-27_20-02-51
  `model_1800`: flat 5.4, uneven 4.9, blocks 4.0, hurdles 3.8 m/s (they
  restarted at 0.5 since `1229b5c`).
- Warm start from that run's `model_1800.pt`, not from Phase 2
  `model_1700` (the warm start resets the wheel std to 0.2 and the
  optimizer).

**Why:** the v_wheels run (`d758526`) dipped (flat 5.40 at 1800 -> 5.00 at
2100) but then held 4.9-5.2 to iteration 2919 (uneven 4.9 -> 4.4), where the
first Phase 3 run (raw vx) kept sliding: 4.6 at 2700, 4.2 at 3000, 2.9 by
6000. So the raw-vx revert stopped the collapse; a slow drift with rel_err
0.15-0.17 remains, as in `deva-split-arch` run 2026-11-23_00-54-10. Its
`model_1800` is healthy in clean MuJoCo (4.08 / 5.12 m/s at 4 / 5, no
falls), while the training at-cap error sits at 0.16-0.17. From standing it
needs ~2.1 s to reach 90 % of 5 m/s, so a 1 s settle scores the launch.
`shravan_split_arch2` (A7/A8 -> A8b) had a frozen cap from the same 1 s
settle and fixed it with 2.5 s. Comparing with `deva-split-arch`: its runs
also had the wheel std on the 0.5 cap (so not the cause), and its run
2026-11-23_00-54-10 (`326ab8b`, our base) slid too, slower (5.3 -> 4.9 by
3000, rel_err 0.15-0.18). Caps start at the donor's level because a restart
at 0.5 spends ~900 iterations re-climbing through wheel-only speeds
(`shravan_split_arch2` A/A2/A3 lost leg speed that way).
Not settled: the deva runs with the same 1 s settle had rel_err 0.09-0.14,
so the settle is the main lead, not a proven cause.

**Checked (CPU):** Phase 3 builds; settle 2.5, start caps as above, all 41
reward terms unchanged. Phase 2 untouched (settle 1.0, its own start caps).
Play builds (settle 0, lin_vel_x -1..6.5).

**Watch:** flat rel_err in the first 100-300 iterations (expect about
0.10 or lower); the flat cap holding or climbing past 5.4, and past
iteration ~2000. If rel_err stays at 0.16, next is Phase 3 with
`326ab8b`'s reward settings. If the cap climbs, eval 5.5 / 6.0 m/s.

## `d758526` Split VPIES: wheel path back to v_wheels in column 0 (revert raw vx); Phase 3a removed

**What:**
- `rl/split_vpies.py` restored to `5892e22`: the wheel path's frames have
  column 0 = v_wheels = sign(vx) min(|vx|, 2.752) again (raw vx since
  `c360ef7`), in training and in the JIT export. The feed-forward is
  unchanged (it always took v_wheels).
- `phase3a_env_cfg_split_vpies.py` and its task `...-Phase3a` deleted.
- Phase 3's env and RL cfgs unchanged: every reward as in `1229b5c` /
  `5892e22`, saturation penalty included. Warm start from Phase 2
  run 2026-11-26_16-45-42 `model_1700.pt` again.
- The Phase 3 / 3a JIT files stay valid (each export carries its own
  forward pass); their `.pt` files would now export with v_wheels.

**Why:** Phase 3a (`a9cb097`, saturation penalty off, resumed from
`model_1900`) slid at the same rate as Phase 3 (flat cap 5.3 -> 5.0 by
2200), so the penalty was not the cause. The wheel targets at high
commands track the slide instead (front wheels, flat, noise-free eval):
4 m/s 38.2 (500), 39.5 (1900), 39.2 (2000), 37.0 (3500), -5.7 rad/s
(6000); at `model_3500` the target is 41.5 at 3 m/s but 37.0 at 4. A head
whose column 0 reads 2.75 for every command above the split cannot do
that; with raw vx it shaped a separate high-command wheel response that
drifted down until it drove the wheels backwards (`model_6000`). Which
reward pushes it down is not known. The payload eval ruled out payload as
the training floor: `model_1900` 5.04 / 4.85 m/s at 5 m/s without / with
15 kg, against ~16 % at-cap error in training.

**Checked (CPU):** Phase 1-3 registered (no 3a). Phase 2 `model_1700`
loads strictly into the Phase 3 actor. Wheel frames' column 0 =
clamp(vx, 2.752), leg frames' = vx - clamp; the wheel actions are
bit-identical at 3 and 6 m/s commands (same frames otherwise). JIT vs
eager 0.0; mirror 9e-7.

**Watch:** the flat cap past iteration ~2000 (where Phase 3 began to
slide) and its at-cap error; the wheel targets at 4-5 m/s in an eval of
checkpoints near 2000 and 3500. `Loss/estimator/wheel_vx_rmse_fast` may
rise: above 2.75 m/s the wheel estimator loses the command as a speed cue
and has only the joint states (wheel speeds, leg motion).

## `a9cb097` Split VPIES: Phase 3a, Phase 3 without the wheel torque saturation penalty

**What:**
- `phase3a_env_cfg_split_vpies.py` (new): Phase 3 with
  `wheel_torque_saturation` removed, nothing else.
- Task `xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase3a`
  (`__init__.py`), the same unlocked RL cfg as Phase 3. Logs go to
  `.../split_vpies/phase3a/`.
- Meant to be **resumed** from Phase 3 run 2026-11-27_03-10-04
  `model_1900.pt`, not warm-started: a resume restores the speed caps (flat
  5.3, uneven 4.8, blocks 3.3, hurdles 3.1 m/s, saved in `xt_curriculum`),
  the optimizer, the adaptive learning rate, the iteration count and the
  wheel action std (0.5; a warm start would reset it to 0.2).

**Why:** a one-change test of the Phase 3 speed-cap slide. The flat cap
held at 5.2-5.4 m/s from iteration ~830 to ~1950 (ups and downs balanced),
then slid to 2.9 by 6899 with the at-cap error stuck at 0.16-0.19, never
back to the 0.07 it had at the same caps early on. `wheel_torque_saturation`
fell from about -0.019 to -0.007 between 1600 and 2000, just before the
first sustained demotions; no other logged quantity changed there. Above
2.75 m/s the extra speed needs wheel targets of ~39-41 rad/s at
~34-35 rad/s, u ~0.7-0.9, over the 0.7 bar (`model_2000` at 3-4 m/s:
fronts at the torque limit ~50 % of the time; `model_3500` at 4 m/s:
targets 39.2 -> 37.0 rad/s, 4.22 -> 3.67 m/s). The bar was set from
cruising at the 32 rad/s cap on the feed-forward alone (u ~0.46). The late
trap at 2.9-3.1 m/s (`model_6000`: wheel targets -2 to -15 rad/s from 3 m/s
up, legs stepping in place) only appears after the cap fell to ~3.3; raw vx
(`c360ef7`) lets the head do that, and it is not changed here.

**Checked (CPU):** Phase 3 -> Phase 3a (train and play): only
`wheel_torque_saturation` is gone. Phase 3a registered; its RL cfg equals
Phase 3's. `model_1900.pt` loads strictly into an actor built from it; it
holds `xt_curriculum` with caps 5.3 / 4.8 / 3.3 / 3.1, iteration 1900,
wheel std 0.5 on all four wheels. `train.py` reads `phase3a` as the phase
folder (`phase\d+[a-z]?`).

**Watch:** the flat cap holding at 5.2-5.4 m/s well past iteration ~3000
(Phase 3 had slid to 4.2 by then). If it slides anyway, the penalty was not
the cause; next suspects: the wheel std at its 0.5 cap, the 0.12 / 0.2
error bars.

## `d9e8b36` Split VPIES: log each estimator's vx error

**What:** `rl/split_vpies_ppo.py` logs, per PPO update, the forward-speed
RMSE (m/s) of each estimator alone, over every minibatch of the update
(unmirrored, prediction before that minibatch's estimator step):
- `Loss/estimator/wheel_vx_rmse`: wheel-path estimator, body vx.
- `Loss/estimator/leg_vx_rmse`: leg-path estimator, its label's vx
  (vx - mean wheel speed x R).
- `Loss/estimator/wheel_vx_rmse_fast`: the wheel one on samples with
  true |vx| > 2 m/s (`_FAST_VX`), left out when there are none.
The estimator loss and training are unchanged; `estimator/vel_mse` stays
the sum over both estimators, x y z and the mirrored half.

**Why:** the speed-error wheel boost needs the wheel estimator's v_x, which
at Phase 2 `model_1700` reads ~0 with the wheels unlocked. This Phase 3 run
measures how it recovers (with raw vx in its frames, `c360ef7`); the boost
and its ramp (fixed schedule, or gated on this error under ~0.25 m/s) are
decided from the curve. If it never gets near ~0.2, revisit the frozen
wheel encoders or use the leg v_hat + R omega instead.

**Checked (CPU):** `SplitVpiesPPO` built from the Phase 3 RL cfg on fake
observations: one estimator step logs exactly the by-hand RMSE of the same
predictions (wheel 3.5395, leg 1.0586, fast 4.2239 on 22 of 32 samples);
a full `update()` on a fake rollout returns the three keys next to
`estimator/vel_mse`; with no |vx| > 2 samples the fast key is left out.

**Watch:** the wheel vx RMSE in the first few hundred iterations, and the
fast one, before planning the boost run.

## `c360ef7` Split VPIES: raw vx in the wheel path's frames

**What:**
- `rl/split_vpies.py`: `split_frames` returns the full frames with the raw
  command vx as the wheel sequence (was: column 0 = v_wheels); the leg
  sequence is unchanged (v_legs in column 0). The feed-forward still takes
  the wheels' share: `wheel_actions` splits column 0 per frame with
  `split_forward_command`, then takes the window mean, as before.
- Same in the JIT export (`_JitSplitVpiesActor._mean`): the wheel encoders,
  estimator and head read `seq` directly, the feed-forward the window mean
  of v_wheels.
- Module docstring updated.

**Why:** v_wheels is constant above 2.75 m/s (cap 32 rad/s x R), so the wheel
head could not tell a 3.5 from a 6.5 m/s command, and the wheel estimator,
which reads the same frames, could not learn speed from the command at all.
The wheel estimator at Phase 2 `model_1700` reads v_x ~ 0 with the wheels
unlocked; this run measures how it recovers before a speed-error boost is
added. Shapes are unchanged, so the strict warm start still works.

Stage 1 also sees this: its wheel encoders are frozen and its wheel outputs
are 0, but its wheel estimator now trains on raw-vx frames (before: column
0 = 0 with the cap at 0). Nothing the stage 1 robot does changes; a re-run
of Phase 1 or 2 would only give a different wheel estimator.

**Checked (CPU):** old (`5892e22`) vs new actor, same weights, random inputs
with vx in [-1, 6.5] and command steps inside the window: head residual 0
(the warm start) -> actions equal (max 1.9e-6, float order); with a nonzero
head, leg actions bit-identical, wheel actions differ (the head sees raw
vx). Wheel frames' column 0 = raw vx, leg frames' = vx - clamp(vx, 2.752).
JIT vs eager 0.0; mirror equivariance 1e-8 (eager and JIT); a fresh
Phase 2 (locked) actor loads strictly into the Phase 3 actor, stage 1 wheel
outputs 0.

**Watch:** the wheel estimator's vx error over the run (logging comes in the
next change), the wheel head at commands above 2.75 m/s.

## `5892e22` Split VPIES: wheel target limit 40 / 45 and a wheel torque saturation penalty

**What:**
- `split_vpies_rl_cfg.py`: stage 2 wheel target soft limit knee 38 -> 40,
  max 40 -> 45 rad/s (`_WHEEL_TARGET_KNEE`, `_WHEEL_TARGET_MAX`). Stage 1
  is unaffected (wheels locked, no wheel outputs).
- `wheel_torque_saturation` (`mdp/rewards.py`, new): per wheel,
  u = kd (target - omega) / min(14, 14 (1 - |omega| / 45)) clamped to
  [0, 1] on the motoring side, 0 when braking, 1 for a motoring request at
  |omega| >= 45. A 0.2 s EMA in real time (airborne too), reset on episode
  reset, kept on the env as `_xt_wheel_sat_mean`; the term is
  sum(max(mean_u - 0.7, 0)). Target = the joint velocity target after the
  +-45 action clip (the wheels have no actuator delay).
- `phase3_env_cfg_split_vpies.py`: adds it at weight -1, with the actuator
  constants from `dhav1w_constants.py` (`WHEEL_DAMPING`,
  `WHEEL_SATURATION_EFFORT`, `EFFORT_WHEEL`, `WHEEL_NO_LOAD_SPEED`).

**Why:** 40 rad/s is the wheel's free-spin speed, not a limit, and 45 is the
curve's zero-torque speed and the env clip. Knee 38 / max 40 kept the head
from adding torque at speed; at the 32 rad/s cap the stance wheels have only
~2.2 N m of thrust left. The soft limit stays so the mean never passes 45
without a gradient. Targets above what a wheel can reach were the failure of
run 2026-11-17_22-12-58 (cap 34, no limit: targets 40-43, wheels saturated,
nothing for the legs to push against), so the higher limit comes with a
price on sustained saturation. No speed-error boost in this run: at
`model_1700` with the wheels unlocked, the wheel estimator reads
v_x ~ 0 (it learned speed from the stepping legs); it is measured first.

**Checked (CPU):** u by hand against the curve on 8 (target, omega) pairs,
max error 2e-7: cruise at the cap (35.7 / 32) 0.457, 45 / 38 -> 1, a stall
start 40 / 0 -> 1, 4 / 0 -> 0.143, braking 20 / 30 -> 0, reverse
-40 / -38 -> 0.459, above 45 motoring -> 1, braking -> 0; the same pairs
through mjlab's `dc_motor_clip` saturate exactly where u = 1. EMA: 0.651
after 0.2 s of u = 1 from a reset (1 - 0.9^10). Phase 3 train and play
build with the term at -1; RL cfg knee 40 / max 45; Phase 1-2 still locked.
At init the targets are unchanged: the feed-forward tops out at ~35.7 rad/s
at the cap, under both knees.

**Watch:** `Episode_Reward/wheel_torque_saturation` (it should stay small;
large early means the head pushes targets past ~40), wheel targets above
40 rad/s, stance thrust at speed, the flat cap past 2.75 m/s.

## `1229b5c` Split VPIES: Phase 3 is stage 2 (wheels unlocked), Phase 4 removed

**What:**
- `phase3_env_cfg_split_vpies.py` rewritten: the old Phase 4 (stage 2,
  wheels unlocked) on top of Phase 2, replacing the locked-wheel top-speed
  fine-tune. Train with `dhav1w_split_vpies_unlocked_ppo_runner_cfg`
  (registration switched in `__init__.py`); donor Phase 2 run
  2026-11-26_16-45-42 `model_1700.pt`.
- Carried over from the old Phase 4: `wheel_lock` removed (play too), 8 s
  episodes, flat / uneven target 6.5 m/s, tracking k 0.3, gait terms gated on
  the legs' share (`gate_on="legs"`, split 2.752 m/s), stall terms
  (`stall_cfg`, `wheel_stall` -0.5).
- Kept from Phase 2 instead of the old Phase 4's values: `heading_hold` -4
  with `keep_ref_on_resample` and `max_err` 1.0 (old Phase 4: -2), hip splay,
  braking-only landing impulse, payload and pushes at full from iteration 0
  (old Phase 4: push re-ramp over 0-500).
- From the old Phase 3: `swing_clearance` cap 5 cm up to 2.5 m/s, 3 cm from
  3.0 m/s.
- Obstacle ceilings blocks 4.0, hurdles 4.5 m/s (were 2.0 / 2.5); row
  promotion still from 1.2 / 1.5.
- Every speed cap restarts at 0.5 m/s: Phase 2's `start_cap_by_column` is
  dropped.
- `phase4_env_cfg_split_vpies.py` deleted, with its task `...-Phase4`.

**Why:** Phase 2 `model_1700` at a 3.5 m/s command has the thigh on its joint
limit 22 % of the time and the calf on its speed limit 17 %, so a
locked-wheel top-speed phase would gain little; stage 2 comes next. The old
Phase 4 was written against Phase 1 and would have dropped Phase 2's fixes.
With locked wheels the obstacle columns already reached their 2.0 / 2.5
ceilings. The caps restart at 0.5 because below 2.75 m/s the legs are now
told 0, so the wheel head has to learn to roll first.

**Checked (CPU):** split tasks registered: Phase 1, 2, 3; Phase 3 train and
play build, its RL cfg is the unlocked one (cap 32, knee 38 / max 40, leg lr
x0.3, no std floor). Old Phase 4 -> new Phase 3: only the Phase 2 items
above, the swing cap, the obstacle ceilings and their column fractions
(0.62 / 0.69 of 6.5). Phase 2 -> new Phase 3: only the stage 2 changes
listed.

**Watch:** the wheel head learning to roll from 0.5 m/s (flat cap climb,
falls), legs stepping below 2.75 m/s, `wheel_stall` on blocks / hurdles,
yaw at cruise with `heading_hold` -4.

## End of gone commits

**The commits above are gone** (hard reset to `e49af29` on 2026-11-28).
Everything below is on the branch.

## `e49af29` Split VPIES: Phase 2b merged into Phase 2 (no leak); Phase 3 builds on Phase 2

**What:**
- `phase2_env_cfg_split_vpies.py`: speed caps start at the 20-frame Phase 1
  `model_5999`'s (`start_cap_by_column`: flat 3.1, uneven 2.9, hurdles 2.0,
  blocks 1.6 m/s, training iterations 5940-5999 rounded down); payload
  (`start` 1.0, no hold) and pushes (`start_step` = `end_step` = 0) at full
  from iteration 0, replacing the 500-iteration ramp from half. Donor in the
  docstring: run 2026-11-26_04-59-15 `model_5999.pt`.
- `phase2b_env_cfg_split_vpies.py` deleted, with its task
  `...-Phase2b` (`__init__.py`). The leaky heading reference (`ref_tau`)
  is not carried over; `heading_hold`'s `ref_tau` option stays in
  `rewards.py`, unused.
- `phase3_env_cfg_split_vpies.py` builds on Phase 2. Its `_START_CAPS`
  (flat 3.3, uneven 3.1, hurdles 2.0, blocks 1.4) are the 50-frame
  `model_1000`'s, flagged as a placeholder: set them from the 20-frame
  Phase 2 run before training Phase 3.

**Why:** the 20-frame Phase 1 `model_5999` drifts +2.9 / -2.6 deg per 10 s
on +-1 m/s lateral commands (flat), against +4.5 / -6.5 for the 50-frame
Phase 2b, so the critic's heading error (`20b4fdc`) does the job 2b's leak
was for; dropping 2b also settles the open `ref_tau` question. Phase 2
stays for its landing impulse and `heading_hold` -4 (the -8.1 deg per 10 s
drift at 3.5 m/s and the blocks / hurdles cases are unchecked). 2b's other
two changes suit Phase 2 too: the donor trained at full payload and pushes
(Phase 1's envelope and push scale reach 1.0 by iteration ~3000), and from
0.5 m/s the cap took ~800 iterations to climb back (50-frame Phase 2), all
of it on low speeds only. A high start cap still samples low speeds:
forward commands are uniform on [-min(1, cap), cap] per column
(`_resample_column_x`), plus the standing envs.

**Checked (CPU):** split tasks registered: Phase 1, 2, 3, 4 (no 2b); all
build, train and play. Phase 1 -> Phase 2 (train): Phase 2's existing
changes plus the start caps, payload start 1.0 / hold 0, push ramp 0 / 0;
`heading_hold` -4, `keep_ref_on_resample`, `max_err` 1.0, no `ref_tau`.
Phase 2 -> Phase 3: only Phase 3's own changes (tracking k 0.2, swing cap,
target 4.0 and its obstacle fractions, start caps); play also the 4 m/s
command range.

**Watch:** Phase 2's first iterations with the cap starting at 3.1 on flat
(falls, `Curriculum/speed_terrain_levels/cap/*` should hold, not drop);
lateral drift in eval against model_5999.

## `20b4fdc` Split VPIES: heading error in the critic

**What:**
- `heading_error` (`mdp/observations.py`): signed `wrap(ref - yaw)` in rad,
  clipped to +-`max_err`, shape (N, 1). `ref` is `env._xt_heading_ref`,
  the reference `heading_hold` writes; the reward is unchanged.
- `base_env_cfg_split_vpies.py`: appended as the last critic term in every
  split task, clip fixed at 1 rad (`_HEADING_ERR_CLIP`, the ladder's
  largest `max_err`, so the input means the same in every phase). No noise,
  no scale. Critic width +1; actor, `deploy.yaml` and the mirror maps
  unchanged.

**Why:** the heading reference is hidden state: from Phase 2 it is kept
across slow resamples, so the error can grow over a whole episode (up to
1 rad x -4 = -4/s). Neither network saw it, so the critic could not predict
that penalty and its advantages were noisy exactly where they should charge
drift. Sign included, so the critic can tell whether the current yaw rate
closes the error or grows it; no gate value, since the critic already sees
the command's wz. Not mirrored: the critic never is (mirroring is
actor-only, in the estimator step).

Timing (mjlab's step: physics, rewards, resets, command resample,
observations): the term reads the reference the reward just used, against
the same yaw, so it is not a step behind. It is 0 before the first reward
call, in envs reset this step (the reward restarts the reference at the
new yaw), and if `heading_hold` has weight 0 (mjlab skips those terms; no
phase does). A resample into a fast turn resets the reference one step
late (the command resamples after the reward).

Reading the reward's state was chosen over moving the reference into
`XTerraVelocityCommand`: that command is shared by every task, and
`keep_ref_on_resample` / `ref_tau` / `max_yaw_cmd` would have to move from
each phase's reward params into its command cfg.

**Architecture change:** the critic input changes, so no warm start from
any earlier checkpoint. Train from scratch together with `d9a32a1`.

**Checked (CPU):** Phase 1, 2, 2b, 3, 4 build, train and play: critic 14
terms, `heading_error` last, clip 1 rad, no noise; actor 7 terms, history
20. Fake env stepping in mjlab's order, with Phase 1's, Phase 2's and
Phase 2b's `heading_hold` params: the observation equals the reward's
signed error on every live env (max diff 0), and its magnitude equals the
reward wherever the reward's gate is on. Left drift (+2 deg/s) reads
negative, a lagging slow left turn positive; a reset reads 0 the same
step; a 20 deg/s drift saturates at 1 rad (Phase 1's reward clips at
0.5); a fast turn carries its raw error while the reward is gated off
and goes to 0 at the next straight resample; first observation 0.

**Watch:** `Episode_Reward/heading_hold` and the value loss over the first
few hundred iterations against the 50-frame runs; lateral yaw drift in eval.

## `d9a32a1` Split VPIES: actor history 50 -> 20 frames, wheel feed-forward window 25 -> 20

**What:** `split_vpies_rl_cfg.py`: `history_long` 20 (`_HISTORY_LONG`) and
`wheel_ff_window` 20 (`_WHEEL_FF_WINDOW`) for every split task, stage 1 and 2.
The env's actor history follows (`_ACTOR_HISTORY` in
`base_env_cfg_split_vpies.py` reads the RL cfg). The actor's terms, order and
per-frame size (60) are unchanged; its input is 60 x 20 = 1200 (was 3000).
Both long encoders' time axes go 20 -> 5 -> 5 -> 5 (was 50 -> 13); the
conv stack's receptive field (40 frames) covers the window. `history_short`
stays 5. Task and experiment names are unchanged (this branch only).

**Why:** the final eval runs the policy on a Raspberry Pi 4B. 20 frames
(0.4 s) still holds a full stride at 3.5 m/s (~0.28 s); the leg velocity
estimator reads only the long encoder, so the window must hold one stride.
The feed-forward window must be <= the history (the model refuses to build
otherwise); 20 (0.4 s) is the closest to the 0.5 s ramp stage 2 used.
A 10-frame (0.2 s) ramp was considered and rejected: a step to the 2.75 m/s
wheel share would ask ~14 m/s^2 of the feed-forward.

**Architecture change:** train from scratch (Phase 1 onward); no warm start
from any 50-frame checkpoint. Commit the checkpoint with this config.

**Checked (CPU):** Phase 1, 2, 2b, 3, 4 build, train and play: actor group
history 20, 7 terms; RL cfg history 20 / short 5 / window 20, Phase 1-3
locked, Phase 4 unlocked, experiment `mjlab/dhav1w_split_vpies`. The actor
model builds at width 1200 (540,774 params); its JIT matches the eager
model exactly (max diff 0) in stage 1 and stage 2 (wheel head given random
last-layer weights so the wheel path is exercised). `deploy.yaml` not
written (needs a live env); its history comes from the actor group's
`history_length`, 20.

**Watch:** v_hat noise at low speed (0.5-1 m/s, slower strides); check
`deploy.yaml`'s `history_size` is 20 in the first run's `params/`.

## `62d29fe` Timing script for exported policies (Raspberry Pi 4B)

**What:** new `scripts/time_policy_dhav1w.py`: times one or more `*_jit.pt`
policies at batch 1 (input width read from the `frame_index` buffer, or
`--width`). It reports mean / median / p99 / max per call, both back to back
and paced at `--rate` Hz (default 50) with a sleep per period like the robot
loop. It needs only torch, so it runs unchanged on the Pi. No training code
changed.

**Why:** this branch cuts the actor history 50 -> 20 frames for the Pi 4B
the final eval runs on, and the policy time there hasn't been measured.
There's no Pi at hand, so the laptop's low-power E-core stands in for now.

**Checked (CPU):** stage 2 policies, 1 thread, laptop (Core Ultra 9 285H):

| Model | P-core back to back | LP E-core (cpu 14) paced 50 Hz: mean / p99 / max |
|---|---|---|
| `model_200_jit.pt` (Umang, 50 frames) | 0.47 ms | 3.9 / 4.6 / 7.1 ms |
| current network, random weights, 50 frames | 0.45 ms | 3.7 / 4.4 / 5.8 ms |
| same at 20 frames, `wheel_ff_window` 20 | 0.40 ms | 3.4 / 4.3 / 8.2 ms |

The random-weight models are built from `dhav1w_split_vpies_unlocked_ppo_runner_cfg()`;
their JIT matches the eager model exactly. With an A72 about 1.5-2x slower
than the LP E-core, 20 frames should take ~5-7 ms on the Pi, inside the
20 ms step.

**Watch:** these are proxies. Time the real export on the Pi
(`--threads 1`, ideally with `taskset`) and check throttling without a heatsink.

## `edda53b` Eval: per-joint stats and transient / steady windows; ignore .vscode

**What:**
- `scripts/eval_policy_dhav1w.py`:
  - new `joint_stats/`: per leg and forward command, a figure per joint
    (hip / thigh / calf / wheel: speed and torque over time against the
    torque-speed limit, and the torque-speed plane with the motor envelope
    from the eval's actuator law), plus `joint_stats/summary.csv`
    (`JOINT_STATS_KEYS`: speed max / mean, torque max / rms, share of time
    on the effort limit overall and while driving, within
    `JOINT_ON_LIMIT_TOL` 2 % of the limit);
  - wheel and joint stats now come as two windows of `--wheel-stats-window`
    (4 s): the first (`*_transient.png`) and the last (`*_steady.png`);
    `summary.csv` and the steady figures use the last.
- `scripts/eval_hs_dhav1w.sh`: header documents the new outputs; the final
  listing names the `{wheel,joint}_stats/summary.csv` tables.
- `.gitignore`: `.vscode/`.

**Why:** to see which joint limits top speed (Phase 3's analysis came from
these: rear knees at 92-96 % of their zero-torque speed at 3-3.5 m/s), and
to separate the start-up transient from steady running.

**Checked:** the user's eval of Phase 2b model_1000 produced
`analysis/hs_dhav1w/2026-11-25_14-37-27/model_1000_jit/flat/joint_stats/`.
No training code changed.

## `23809b3` Phase 3: top-speed fine-tune from Phase 2b model_1000; unlocked phase becomes Phase 4

**What:**
- Renamed the unlocked (stage 2) phase: `phase3_env_cfg_split_vpies.py` →
  `phase4_env_cfg_split_vpies.py`, function `dhav1w_phase4_split_vpies_env_cfg`,
  task `...-Phase3` → `...-Phase4`. No behaviour change. Docs updated; old
  run folders say `phase2` or `phase3`.
- `swing_clearance` (`rewards.py`): new options `fast_max_height` (default
  None, so other phases are unchanged), `fast_v0`, `fast_v1`: the cap moves
  from `max_height` to `fast_max_height` as the rewarded |vx| goes from
  `fast_v0` to `fast_v1`.
- New task `...-Phase3` (`phase3_env_cfg_split_vpies.py`, on top of
  Phase 2b, same warm RL cfg), warm start from Phase 2b run
  2026-11-25_14-37-27 `model_1000.pt`:
  - `track_lin_vel_x` and `track_avg_lin_vel_xy` k 0.3 → 0.2 (std at a
    3.5 m/s command 1.05 → 0.7 m/s);
  - `swing_clearance` cap 5 cm up to 2.5 m/s, 3 cm from 3.0 m/s;
  - flat and uneven ceiling 3.5 → 4.0 m/s (obstacles stay 2.5 / 2.0);
  - speed caps start at model_1000's: flat 3.3, uneven 3.1, hurdles 2.0,
    blocks 1.4 m/s.

**Why:** model_1000's joint_stats (flat): at 3.0-3.5 m/s commands the rear
knees run at 11.2-11.7 rad/s (92-96 % of the 12.17 rad/s zero-torque
speed), on that limit 13-14 % of the time at 3.5: they fold at -11 in swing
and push off at +11-12 with ~0 torque. Stance is ~0.08 s of a ~0.28 s
stride. The rear thighs peak at 7.5 rad/s and 30 N m (full 38.7 N m to
9.94 rad/s) and move the wheel ~0.35 m/s per rad/s against the knee's
~0.19. The training flat cap stalled at 3.3 on ~16 % error, not at its 3.5
ceiling. The wheels top out at 3.44 m/s in stage 2, so 6.5 m/s needs
~3.2 m/s or more from the legs. A sharper kernel pays ~0.95/s instead of
~0.65/s for closing the last 0.4 m/s at 3.5; less paid lift at speed means
a smaller knee fold per stride. A higher stance was rejected: the knee rate
that keeps the wheel on the ground through stance scales with
1 / sin(knee angle), and the rear knee (79 deg) is already near 90 deg.

**Checked (CPU):** Phase 2b, 3 and 4 build; Phase 3 vs 2b differs only in
the k / std_max of the two kernels, the swing options, the ceiling (obstacle
fractions recomputed, ceilings still 2.5 / 2.0) and the start caps; play
range -1 to 4 m/s. Fake env, 8 cm swings: paid 5 / 5 / 4 / 3 / 3 cm at 1.0 /
2.5 / 2.75 / 3.0 / 3.5 m/s; without the option 5 cm at every speed.

**Watch:** rear knee time on limit (13 % at 3.5), rear thigh peak speed
(7.5 rad/s), stance fraction, falls, landing impulse. The lower cap only
stops paying for lift past 3 cm; nothing penalises a higher swing.

## `8190318` Phase 2b: leaky heading reference, fine-tune from Phase 2 model_1600

**What:**
- `heading_hold` (`rewards.py`): new option `ref_tau` (s, default None, so
  Phases 1-3 are unchanged): each step the reference is pulled toward the
  actual heading with this time constant, so a steady drift r settles at
  an error of ~r x `ref_tau`.
- New task `...-Phase2b` (`phase2b_env_cfg_split_vpies.py`, on top of
  Phase 2, same warm RL cfg): `ref_tau` 1 s (weight -4, 1 rad clip and
  `keep_ref_on_resample` as Phase 2); speed caps start at model_1600's
  (`start_cap_by_column`: flat 3.2, uneven 2.9, hurdles 1.4, blocks
  1.2 m/s); payload and pushes at full from iteration 0.

**Why:** run 2026-11-24_23-40-10 model_1600 matches or beats model_3000
(flat 2.86 m/s at 3.0, rear hips +-2.4 deg, braking -0.49 N s per
touchdown, forward drift +0.6 deg per 10 s) except pure lateral +-1 m/s:
+21 / -16 deg per 10 s (model_3000 +1.9 / +2.8). Neither actor nor critic
observes the heading reference; Phase 2's kept reference charged drift
built up over many seconds, past the actor's 1 s history, with a sign it
cannot see. The leak charges only the last ~1 s of drift, about Phase 1's
strength (~-0.06/s per deg/s of drift at -4, Phase 1 ~-0.08). Phase 2
spent ~800 iterations climbing the flat cap back from 0.5 m/s, most of a
500-1000 iteration fine-tune; the donor trained with full payload and
pushes. Phase 2 stays the record of model_1600.

**Checked (CPU):** fake env, 2.1 deg/s drift, resamples every 4.5 s:
error 1.8 / 2.0 / 2.1 deg at 2 / 5 / 10 s with the leak (4.1 / 10.4 /
20.9 without), -0.13/s at -4 (-0.73/s without); a 0.3 rad kick decays to
0.11 rad after 1 s, 0.005 after 4 s; an exactly tracked 0.3 rad/s slow turn
gives 0 error. Phase 2b builds (train and play) and is registered; reward
weights as Phase 2; Phase 2's config unchanged (no `ref_tau`, payload start
0.5, push ramp to iteration 500, no start caps).

**Watch:** lateral yaw drift in eval; terrain rows restart from row 0
(only the speed caps start high), so the obstacle columns spend the first
few hundred iterations on easy rows.

## `3947710` Phase 2: landing impulse -0.02 braking only, heading clip 1.0 rad

**What:** Phase 2 only.
- `wheel_landing_impulse`: Phase 1's end weight and window (-0.02 per N s,
  40 ms, now in `_FIXED_WEIGHTS`) with `8492ba2`'s `braking_only` kept
  (`8492ba2` had -0.1 and 20 ms).
- `heading_hold`: error clip `max_err` 0.5 -> 1.0 rad (weight -4 and
  `keep_ref_on_resample` as `20a9c76`).

**Why:** run 2026-11-24_16-42-07 (all of `755b058`..`8492ba2`) lost top
speed: 3 m/s command 2.14-2.81 m/s against model_3000's 2.94, 3.5 m/s
1.9-2.3 against 3.34. TensorBoard: the landing term sat at ~-0.55/s from
iteration 800 to 5000, the largest new cost; the policy halved its
touchdown braking with short, quick steps (260-300 touchdowns per 10 s
against ~165). Splay (~-0.04/s) and the Phase 2 setup (cap back to ~3 m/s by
iteration 1500) don't account for it. Sideways (+-1 m/s) drift grew to
~50 deg per 10 s: with the reference kept across resamples the error passes
the 0.5 rad clip, where the penalty stops growing. Braking only at -0.02
is ~-0.2/s on model_3000's gait at 3 m/s, below Phase 1's any-direction
~-0.55/s (which also charged the push-off from ~15 ms), so it is a weaker
landing penalty than the donor's. If speed comes back, the -0.1 weight was
the cause.

**Checked (CPU, config only):** Phase 2 builds (train and play):
landing weight -0.02, 40 ms, `braking_only`, no landing ramp; heading -4,
`max_err` 1.0, `keep_ref_on_resample`; only `push_ramp` left among the
ramps in training.

## `8492ba2` Phase 2: wheel_landing_impulse -0.1, braking only, 20 ms

**What:**
- `wheel_landing_impulse` (`rewards.py`): new option `braking_only`
  (default off, so Phases 1 and 3 are unchanged): per substep
  `max(F_xy . v_hat_xy, 0)`, the part of the wheel force opposing the
  trunk's horizontal motion, 0 below 0.1 m/s of trunk speed. The sensor
  reports the force on the ground (checked on CPU: standing z = -51 to
  -57 N per wheel; trunk given +1.5 m/s, sum Fx = +45 to +110 N), so this
  is the backward push on the robot.
- Phase 2: weight -0.02 -> -0.1 per N s, window 40 -> 20 ms, `braking_only`.

**Why:** model_3000 at 3 m/s (CPU probe, bounces < 15 ms merged): -67 to
-87 N in the first ~7 ms of each stance, push-off from ~15 ms; per stance
front -0.77 to -0.93 / +0.63 N s, rear -0.7 / +1.0 N s; front wheels
bounced in 10-23 of ~30 landings. No better than model_4700 (0.26-0.75 N s
per touchdown). The 40 ms window covered ~60 % of the ~70 ms stance and
charged push-off as braking. Expected ~-1.0/s at 3 m/s. Watch top speed
and front-wheel loading (the policy could land lighter on the front).

**Checked (CPU, fake env, 3 m/s along +x):** braking 80 N -> 80; push-off,
sideways, trunk under 0.1 m/s, contact time 30 ms, and a +x ground force
while moving -x -> 0 (without the option: 80, 30, 50, 80, 0, 80). Phase 2
builds (train and play) with -0.1, 20 ms and the option.

## `20a9c76` Phase 2: heading_hold -4, reference kept across slow resamples

**What:**
- `heading_hold` (`rewards.py`): new option `keep_ref_on_resample`
  (default off, so Phases 1 and 3 are unchanged). When on, a command
  resample keeps the heading reference if the previous and the new yaw
  command are both within `max_yaw_cmd` (0.35 rad/s); it still resets at
  episode start and on a resample into or out of a faster turn.
- Phase 2: `heading_hold` -2 -> -4 with the option on.

**Why:** model_3000 drifted 6-9 deg per 10 s at 1-3 m/s with encoder bias
and observation noise (0.4-1.4 without; one noise seed). The reference reset
every 4-5 s, so the error never passed ~3 deg (~-0.07/s at -2). The actor's
1 s history can see a drift this size in the gyro. Watch: corrective turns
after yaw-moment pushes (now not forgiven at the next resample; 0.5 rad
clip).

**Checked (CPU, fake env, 0.016 rad/s drift, resamples every 4.5 s, 10 s):**
straight and slow-turn commands end at 9.1 deg error with the option
(0.9 deg without), -0.32/s at -4 (-0.13/s at -4 without); a fast-turn
segment in between still resets the reference. Phase 2 builds (train and
play) with -4 and the option; `heading_hold_ramp` is not in its curricula.

## `c500005` Phase 2: hip_abduction_splay -10

**What:** new reward `hip_abduction_splay` (`rewards.py`, after
`axle_track_width`), added to Phase 2 only at -10 per rad:
- per pair (front, rear) the in/out part of the two hips,
  `d = ((q_L - q0_L) - (q_R - q0_R)) / 2`; all hip axes are +x, so d < 0 is
  both wheels in;
- 0.4 s moving average, reset to 0 on episode reset;
- `clamp(|mean d| - 2 deg, 0)`, summed over the two pairs.

The lean part `(q_L + q_R) / 2` (payload COM, turns) is free; steps and
lateral stepping average out, so no command gate.

**Why:** model_3000 (run 2026-11-23_22-34-19) on flat held the rear hips
9-10 deg in at 3-3.5 m/s (peaks 15 deg) and the front 3-4 deg out at
1-2 m/s, with and without sensor noise (CPU probe, 3 N m lock).
`axle_track_width` (-5) charged the ~13 cm rear narrowing only ~-0.5/s.
Raising `axle_track_width` to -20 instead was dropped: it measures the same
narrowing. Watch top speed: why the policy tucks is not known.

**Checked (CPU):** on a fake env the 3 m/s posture gives 0.124 rad past the
band, -1.24/s at -10; a common lean of 9 deg and a +-5 deg lateral swing
give 0; an episode reset restarts the average. Phase 2 builds (train and
play) with the term on the four hips in FL FR RL RR order.

## `755b058` New soft-lock Phase 2; the unlocked phase becomes Phase 3

**What:**
- `phase2_env_cfg_split_vpies.py` (stage 2, wheels unlocked) renamed to
  `phase3_env_cfg_split_vpies.py`, task `...-Phase2` → `...-Phase3`, function
  `dhav1w_phase3_split_vpies_env_cfg`. No behaviour change. Docs updated;
  run folders from before this commit still say `phase2`.
- New `phase2_env_cfg_split_vpies.py`: stage 1 (soft lock), built on
  Phase 1, for a warm start from Phase 1 (donor: run 2026-11-23_22-34-19,
  `model_3000.pt`). The warm start resets the step counter, so:
  - wheel lock fixed at 3 N m, `wheel_lock_ramp` removed;
  - Phase 1's reward ramps removed, weights fixed at their end values
    (`wheel_contact_slip` -2, `heading_hold` -2, `action_rate` -0.04,
    `wheel_landing_impulse` -0.02, `wheel_landing_approach_slip` -3);
  - payload and push ramps from iteration 0 over 500 (Phase 1: from 600).
- `split_vpies_rl_cfg.py`: new `dhav1w_split_vpies_softlock_warm_ppo_runner_cfg`,
  stage 1 PPO with the leg std floor off (it would push the donor's std,
  0.46 at iteration 3000, back up to 0.6).

**Why:** the posture, heading and touchdown fixes go into a soft-lock phase
warm-started from model_3000; the wheels unlock only once that phase is good.
Phase 3 still builds on Phase 1, not Phase 2 (decide when stage 2 starts).

**Checked (CPU):** Phases 1, 2, 3 build (train and play); Phase 2 has the
lock at 3 N m, only `push_ramp` left among the ramps, the fixed weights
above, payload hold 0, push 0-500; the warm RL cfg has floor (0, 0, 0).

## `290a42e` Measured leg torque-speed curve in training and eval

**What:** the leg motors now follow the curve xTerra measured (torque
sensor, all 12 units, P50 fit, motoring side), JOINT-side for hip and thigh:
`tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)`. Plateau 38.71 N m up
to 9.94 rad/s, zero torque at 24.33 rad/s. Knee = 2 tau(2 w): 77.42 N m up to
4.97 rad/s, zero at 12.17 rad/s. Wheels unchanged.
- New `QuadraticDcMotorActuator(Cfg)` in `xterra_loco/mjlab/actuator/`
  (subclass of mjlab's `DcMotorActuator`, only the torque limit changes).
  Braking (torque against the motion): full plateau at any speed, as in
  mjlab's law (no braking data yet). Past the zero-torque speed the motor
  can't drive (held at 0, not extrapolated).
- `dhav1w_constants.py`: hip/thigh/knee cfgs (plain and delayed) use it;
  `effort_limit` 40 → 38.71 (knee 80 → 77.42), `velocity_limit` 19.03 →
  24.33 (knee 9.52 → 12.17), new `LEG_TVS_COEFFS`, `LEG_TVS_PLATEAU`.
- `deploy.yaml`: same fields as before (no new keys, `kind` stays
  `dc_motor`, until xTerra confirms what their evaluator parses); only the
  values change: legs `effort_limit`/`saturation_effort` 38.71 (knee 77.42),
  `velocity_limit` 24.33 (knee 12.17). xTerra's POC said their eval will use
  the measured curve.
- Eval (`scripts/_actuator.py`): `--actuator-model` is now `measured`
  (default: measured leg curve for every checkpoint, old ones included),
  `trained` (the checkpoint's own law from deploy.yaml; a leg joint whose
  saturation_effort / velocity_limit equal the measured plateau / zero-torque
  speed gets the measured curve) or `ideal`.
  The old `auto`/`dcmotor` are gone. `_analytics.py` draws the envelope from
  the model; `eval_scenario_dhav1w.py --torque-scale` scales the curve too.

**Why:** xTerra sent the measured curve and asked us to use it. Against the
old linear law (40 N m at 0, zero at 19 rad/s) the legs have much more
torque at speed: 38.6 vs 19.0 N m at 10 rad/s, 13.8 vs 0 at 20 rad/s.

**Side effect:** `joint_velocity_reserve` reads `velocity_limit`, so its 0.85
threshold moves from 16.2 to 20.7 rad/s (knee 8.1 → 10.3), where ~30 % of
the torque is left (was ~15 %).

**Checked (CPU):** torch training law = numpy eval law = the given formula
on a speed × torque grid (max diff 6e-7 N m); Phase 1 and 2 (train and play)
build with the new class (hip/thigh/knee fused into one group, delay 1–4 as
before); a 2-env flat env steps and writes deploy.yaml, which eval reads
back; `model_4700_jit` (old law) on flat: trained vs measured law nearly the
same (2.5 m/s command: 2.31 vs 2.32 m/s).

**Not changed:** `eval_policy_dhav1w.py`'s figure reference lines still use
deploy.yaml's `effort_limit` (40 for old checkpoints); cosmetic only.

## `8ec2342` Back to the original obstacle fields: blocks ±9 m, hurdles ±12 m

**What:** `base_env_cfg_split_vpies.py` restored to its content before
`8954dc8` (byte-identical to `4bad61c`), as a new commit, not `git revert`
(that would also undo those commits' `log.md` entries):
- blocks: half-side **9 m**, `_BLOCK_COUNT` **(60, 140)**, `_BLOCKS_MAX_TRIES`
  **8000**;
- hurdles: outermost ring **12 m**;
- docstring and comments as they were.

This undoes `8954dc8` (±21 / ±26 m) and `6667ac7` (±15 / ±18 m). No other
commit on the branch touched this file or `xterra_loco/mjlab/terrains/`.

**Why:** even at ±15 / ±18 m (~6.3k boxes) iterations were too slow on the
shared GPU (iteration times old vs new: not recorded). The bigger fields
fixed a coverage problem that was only inferred (the robot leaves the field
after ~5 s at the cap), never shown to hurt obstacle skill, while slower
iterations delay testing every other change on the branch. The 0.65
row-promotion ratio and the obstacle caps were tuned on ±9 / ±12 m.

**Checked (CPU):** both phases build (train and play); obstacle boxes counted
from the real generators: 1,995 blocks + 348 hurdle bars = 2,343.

**Open again:** at the obstacle caps about half of each blocks / hurdles
episode is on flat ground, and row promotion is judged mostly there. A
possible later fix that costs no geoms: judge promotion only on the part of
the episode spent on the obstacle field.

## `6667ac7` Shrink the obstacle fields to blocks ±15 m, hurdles ±18 m (GPU out of memory)

**What:** `base_env_cfg_split_vpies.py` (Phase 1 and Phase 2), same density:
- blocks: half-side 21 → **15 m**, `_BLOCK_COUNT` (342, 798) → **(173, 403)**,
  `_BLOCKS_MAX_TRIES` 45600 → 23000;
- hurdles: outermost ring 26 → **18 m**.

**Why:** the first Phase 1 run with `8954dc8`'s fields crashed at env creation
with a Warp CUDA out-of-memory in `mjwarp.create_render_context`, allocating
606,437,376 bytes: the terrain-height sensors' BVH, sized envs × geoms
(4096 × ~12.3k × 12 bytes), with several arrays that size. The GPU is shared
(about 6 GB of 16 GB free).

**Result (counted on CPU from the real generators, both phases):** 5,736
block boxes (row 0: 173, row 19: 383) + 572 hurdle bars = **6,308** obstacle
boxes, against ~12.2k before and ~2.4k originally; each BVH array about
310 MB at 4096 envs. At the caps (blocks 2.0, hurdles 2.5 m/s) the robot
stays on the fields for ~7.5 s / ~7 s of a 10 s episode, against ~4.5–5 s
with the original ±9 / ±12 m.

**If it still doesn't fit:** `--num_envs 2048` on the command line.

**Watch:** that the run starts; collection time per iteration; blocks and
hurdles `level_mean`.

## `941c5af` More pure lateral / yaw commands; track_lin_vel_y 1 → 2

**What:** `phase1_env_cfg_split_vpies.py` (Phase 2 inherits both):
- axis-only lane `rel_axis_only_envs` 0.10 → **0.30**. The lane is drawn only
  from envs not already standing, forward-only or at the cap, so this is
  ~5 % → **~15 %** of the fleet (~7.5 % pure lateral, ~7.5 % pure yaw;
  Monte-Carlo estimate of the lane exclusions).
- `track_lin_vel_y` weight 1.0 → **2.0**, matching x's doubled kernel.

**Why:** run `2026-11-22_00-43-26`, rel_err from iteration 2000 on (flat):

| band | x | y | yaw |
|---|---|---|---|
| high (near the axis cap) | 0.13–0.16 | **0.18–0.20** | **0.28–0.31** |
| low (0.15–0.5) | — | 0.33–0.39 | **0.72–0.82** |

High-band steps per env-episode: x ~107, y ~22, yaw ~45. Tracking weights:
x 2 + 1 + 1 (kernel, linear, averaged xy) against y 1 + 1 and yaw 1 + 1.

**Not changed:** slow yaw (72 % off at 0.15–0.5 rad/s). The yaw kernel
(std 0.4·|cmd|, min 0.1) is flat at those errors and the actor's gyro noise
is ±0.2 rad/s, the size of the command; needs a CPU eval (wz 0.3 standing
and at 1–2 m/s, with / without gyro noise) before a change.

**Checked (CPU):** Phase 1 / Phase 2 train builds: axis-only 0.30,
`track_lin_vel_y` 2.0 (x 2.0); play builds have no lanes, y weight 2.0.

**Watch:** `Metrics/twist/band_y_*`, `band_yaw_*` rel_err and counts; x
tracking and the flat cap shouldn't drop (x lanes unchanged, but ~10 % more
of the fleet is off-x).

## `3e5322c` Remove the dead off_direction term; action_rate ends at −0.04

**What:**
- `phase1_env_cfg_split_vpies.py`: `off_direction` removed from the rewards.
  `action_rate` ramp end −0.08 → **−0.04** (start −0.01, window 1200–2800
  unchanged).
- `phase2_env_cfg_split_vpies.py`: fixed `action_rate` −0.08 → **−0.04**
  (Phase 1's end value, so the warm-started critic sees no jump).

**Why:**
- `off_direction_penalty` measures motion against the world direction that
  `directional_progress` stores on the env (`_xt_dirprog_dirw`). The split
  ladder has no `directional_progress`, so the term returned 0 on every step
  (`Episode_Reward/off_direction` 0.000 all through `2026-11-22_00-43-26`);
  raising its weight would have done nothing. Drift off a pure-axis command
  is already priced by the x / y kernels (`std_min` 0.1 m/s).
- `action_rate` at −0.08 was the largest penalty in that run (−0.57/s
  against +1.35/s of `track_lin_vel_x`). The flat tracking error rose
  0.10 → 0.16 when the cap jumped 1.6 → 3.0 m/s (iterations 1200–1600), not
  in step with the action_rate ramp, so there's no direct evidence it caused
  the slide. The reason for −0.04 is budget: the landing terms add about
  −0.6 to −1.1/s, and this keeps the total penalty about where it was.

**Checked (CPU):** Phase 1 / Phase 2, train and play builds: no
`off_direction`; Phase 1 `action_rate` −0.01 with ramp (−0.01 → −0.04,
1200–2800); Phase 2 −0.04 fixed.

**Watch:** `Episode_Reward/action_rate` (expect about −0.3/s at the end),
action smoothness on hardware-style evals (joint action jerk), flat cap and
`rel_err/flat`.

## `a42e84c` Landing terms: wheel_landing_impulse and wheel_landing_approach_slip

**What:**
- `mdp/rewards.py`, two new terms (use with negative weights):
  - `wheel_landing_impulse`: for each wheel in its first `landing_window`
    (0.04 s) of contact, the step-mean horizontal contact force |F_xy| over
    the sensor's physics substeps (world frame), clamped at 400 N; × step_dt
    it is the horizontal impulse [N·s] the ground gave the landing wheel.
  - `wheel_landing_approach_slip`: for each airborne wheel whose axle moves
    down, the would-be contact-point speed |v_axle + ω_wheel × (−R ẑ)|_xy
    (the `wheel_contact_slip` formula), clamped at 3 m/s, weighted
    `clamp(1 − lift / 0.03 m, 0, 1)` (lift from `foot_terrain_patch`).
- `phase1_env_cfg_split_vpies.py`: both added, ramped 0 → −0.02 (impulse)
  and 0 → −3.0 (approach) over iterations **600–1200**.
- `phase2_env_cfg_split_vpies.py`: both fixed at −0.02 / −3.0, their ramps
  removed with Phase 1's others.
- `wheel_contact_slip` and its 800–2800 ramp (−0.5 → −2) are unchanged for
  now; its end weight is to be revisited once these two have run.

**Why:** measured on `2026-11-22_00-43-26/model_4700_jit.pt` (plain
MuJoCo, flat, wheel frictionloss 3 N·m as at the end of Phase 1, encoder
bias ±0.015 + obs noise ×1), at touchdown (normal > 10 N):

| cmd vx | v_axle_x | R·ω_leg | true slip v_cp_x | backward impulse, first 40 ms | stance \|v_cp\| after 40 ms |
|---|---|---|---|---|---|
| 1.0 | 0.80 | 0.37 | 0.43 (p90 0.63) | 0.75 N·s (p90 1.65) | 0.01 |
| 2.0 | 0.60 | 0.53 | 0.07 (p90 0.47) | 0.26 N·s (p90 1.16) | 0.01 |
| 3.0 | 0.86 | 0.75 | 0.11 (p90 0.93) | 0.41 N·s (p90 0.92) | 0.02 |

v_axle overstates slip (the locked wheel rolls on its rim with the leg), but
the landing still slides and brakes the robot with ~10 N on average; stance
barely slides, so the load-weighted `wheel_contact_slip` (−0.43/s at the end
of that run) prices little of it. Raw rates of the new terms on those
rollouts: impulse 19–28 N·s/s, approach 0.10–0.15/s, so the chosen weights
cost about −0.3 to −0.55/s each on that gait.

**Ramp from 0, 600–1200:** a robot that never lands pays nothing, which is
the trap of `2026-11-21_19-13-19` (slip −4 from the start, stood still to
iteration 255); the ramp waits for the trot and ends with the std floor's
release. mjlab keeps zero-weight terms active (just not computed), so the
ramps switch them on.

**Checked (CPU):** hand-made batch gives the expected values (impulse:
100 / 25 / 400 N clamp, wheels outside the window ignored; approach: 1.0 +
0.5 for lift 0 / 1.5 cm, 0 for a wheel rolling at ground speed, grounded,
ascending, or with a missed ray); both phases build, weights and ramps
printed; `wheels_ground_contact` history 4 = decimation.

**Watch:** `Episode_Reward/wheel_landing_*` (expect ~−0.3 to −0.55/s at full
weight), `trot_gait` and the flat cap through 600–1200; re-measure landing
slip / impulse on the new run with the scratch script.

## `4568c3e` Ramp schedules: payload and pushes after the trot forms, per-term penalty windows

**What:** `config/dhav1w/phase1_env_cfg_split_vpies.py` (iterations, 24 env
steps each):

| Schedule | Before | Now |
|---|---|---|
| payload | none to 200, half → full 200–700 | none to **600**, half → full **600–1100** |
| pushes | 0 → full 300–800 | 0 → full **600–1100** |
| `heading_hold` −0.5 → −2 | 800–2800 | **600–1200** |
| `action_rate` −0.01 → −0.08 | 800–2800 | **1200–2800** |
| wheel lock 14 → 3 N·m | 800–2800 | unchanged |
| `wheel_contact_slip` −0.5 → −2 | 800–2800 | unchanged (revisit with the touchdown term) |

The shared `_PENALTY_RAMP_ITERS` is split into one window per reward ramp.

**Why:**
- Payload and pushes waited only for iteration 200 / 300, while the trot is
  still forming (target `trot_gait` > 0.3 by ~300). Now they start when the
  leg std floor's hold ends (600) and are full before the lock softens much.
- `action_rate` mostly prices action noise (∝ std²: about −0.65/s at std
  0.6 and −0.08). The policy can't lower that noise while the floor holds the
  std, so the ramp starts once the floor is gone (1200).
- `heading_hold` at full weight puts a weaving first gait at its 0.5 rad
  clip, which standing still avoids; it needs a trot, not the lock, so it
  ramps over the floor release. Evidence is thin: the only run with it heavy
  from the start (`2026-11-21_19-13-19`) also had slip −4.

**Phase 2** (`phase2_env_cfg_split_vpies.py`) would inherit the 600 hold,
which a warm-started walking policy doesn't need, so it sets its own: payload
half → full over **0–500**, pushes 0 → full over **0–500** (before this
change: payload from 200, pushes 300–800). Its heading / action_rate / slip
are fixed weights, unaffected.

**Checked (CPU):** built Phase 1 and Phase 2 env cfgs and printed every
schedule (P1 payload hold 600 + 500, pushes 600–1100; P2 payload hold 0 +
500, pushes 0–500); play builds have no curricula.

**Watch:** `Curriculum/*_ramp/*`, `Curriculum/payload/envelope`; whether the
trot forms by ~300 and holds through 600–1100 when payload and pushes arrive.

## `5de9024` Log forward tracking below the cap, per column (no gate)

**What:**
- `mdp/commands.py`: a third accumulator band, **mid**, for x, y and yaw:
  |cmd| ≥ `low_band_ceil` (0.5) and below the high band's threshold
  (`min(max(0.75·cap, 0.5), 0.9·cap)`); same exclusions as the other bands
  (probe / sprint / over-cap envs, the first `band_settle_s` after a resample).
  Logged as `Metrics/twist/mid_*`.
- `mdp/curriculums.py` (`column_speed_and_terrain_levels`): per column, over
  the same window as the cap test, logs `Curriculum/speed_terrain_levels/
  mid_rel_err/<column>` and `lo_rel_err/<column>` (low band 0.15–0.5 m/s),
  each Σ|cmd−v| / Σ|cmd| of the forward axis. **No effect on caps or rows.**
  State in `env._xt_speed_col_below_*` (checkpointed; older checkpoints
  without it still resume).

**Why:** handoff §4.4/§5.5. The cap test only scores the top ~25 % of the
cap. In `2026-11-22_00-43-26` the fleet-wide low band was 23–30 % off for
the whole run, and the middle range (0.5 m/s up to the band) was never
measured. Log first, pick a gate bar from real values later.

**Checked (CPU, fake env):** hand-made per-column sums give the expected
mid / lo rel_err (NaN for a column with no slow commands); resuming without
the new state works; task registry imports.

**Watch:** `mid_rel_err/*` vs `rel_err/*` per column, and `lo_rel_err/*`.

## `8954dc8` Bigger obstacle fields: blocks to +-21 m, hurdles to +-26 m

**What:** `config/dhav1w/base_env_cfg_split_vpies.py` (so Phase 1 and Phase 2):
- blocks: placement half-side 9 → 21 m, `count_range` (60, 140) → (342, 798)
  (same density, scaled by area), `max_tries` 8000 → 45600;
- hurdles: outermost ring 12 → 26 m (rings every 1.8–2.4 m, as before).
- Episode length and tile size unchanged (10 s, 100 m tiles).

**Why:** at the obstacle caps (2.0 / 2.5 m/s) the robot left the ±9 / ±12 m
fields after ~5 s of a 10 s episode, so about half of every obstacle episode
was on flat ground, and row promotion (≥ 90 % of commanded distance) was
judged mostly on that flat part. The new half-sides are cap × 10 s (+1 m for
blocks).

**Cost:** terrain boxes ~2.4k → ~12.2k (blocks 1,991 → 11,355; hurdles
352 → 876, counted on CPU from the real generators). Every terrain box is
checked in every env each physics step, so step time may rise; not measured
yet. Block generation 0.2 s → 2.6 s for 20 tiles.

**Temporary:** first timing run on GPU. If too slow, fall back to blocks
±15 m (~5.7k boxes) or a lower outer density; hurdles stay at ±26 m.

**Watch:** collection time per iteration vs `4bad61c`; contact overflow
warnings; `Curriculum/` caps and rows for blocks and hurdles (promotion
should get slower, since the run is now judged on obstacles).

## `4bad61c` Stage 1 leg std: cap 1.0, floor 0.6 held to 600

**What:** `config/dhav1w/split_vpies_rl_cfg.py`, stage 1 only (Phase 1 task):
- std cap (`std_range` upper) 0.6 → 1.0 (`_SOFTLOCK_STD_CAP`); init std stays 0.6.
- `leg_std_floor` (0.45, 1000, 1500) → (0.6, 600, 1200): legs held at ≥ 0.6
  up to iteration 600, floor falls linearly to 0 at 1200. Wheels excluded.
- Entropy stays 0.002. Phase 2 unchanged: cap 0.5 (the warm start projects
  the donor's std into it), floor off.

**Why:** handoff §4.1. Trot discovery followed early leg std across runs:
`15-46-19` (std ~0.6, frozen by the old clamp bug) hit `trot_gait` ≥ 0.5 by
~200 iterations; runs at 0.32–0.45 took ~1000–1100. Holding to 600 gives 2–3×
margin, and the release ends before the wheel lock loosens much (ramp
800 → 2800). With floor = cap = 0.6 the std would be frozen, so the cap is
raised to 1.0 as a safety net (≈ ±0.25 rad on thigh/calf); 4.0 (uncapped)
was rejected since entropy keeps pushing std up early.

**Not isolated:** `15-46-19` also had entropy 0.005, a fixed lock, other
terrains and rewards. This is a guess anchored on that run.

**Checked (CPU):** registered Phase 1 cfg has `std_range` (1e-6, 1.0), init
0.6, floor (0.6, 600, 1200); Phase 2 has (1e-6, 0.5), floor off. Floor
schedule: 0.6 to 600, 0.3 at 900, 0 at 1200. Actors build, JIT == eager.

**Watch in TB:** `Policy/std/dim_*` for the 12 leg dims. Sitting at 1.0 → the
cap binds, raise it. Success: `trot_gait` > 0.3 by ~300. No stable trot by
~500 → hold longer. Std stuck near 0.6 after release with noisy tracking →
hold was too long.

## `5fe6115` Remove the mirror symmetry breakers β and δ

**What:** deleted `mirror_bias` (β, gated output weighting) and
`diagonal_obs_offset` (δ, 0.005 rad on FL/RR thigh+calf `joint_pos`) from the
code entirely, not just set to 0. The mean is again exactly
`a(s) = ½[f(s) + M_a f(M_s s)]`.
- `rl/split_vpies.py`: actor and JIT export lose the β weight, its gate
  (`mirror_bias_gate_speed`, `mirror_bias_window`, `joint_vel_obs_scale`,
  `leg_jv_idx`), δ (`DIAGONAL_OFFSET_COLS`, `obs_offset`, `_actor_input`
  override). Same as pre-β `4147ca7` apart from the wheel soft limit.
- `rl/vpies.py`: `_actor_input` and `_mirror_combine` hooks removed; file is
  identical to `4147ca7`.
- `rl/config.py`: the five `SplitVpiesActorCfg` fields removed.
- `rl/runner.py`: the δ column/scale check and the β gate scale check removed.
- `config/dhav1w/split_vpies_rl_cfg.py`: `_MIRROR_BIAS`, `_DIAGONAL_OBS_OFFSET`
  and their kwargs removed.
- `scripts/set_mirror_bias_dhav1w.py` deleted (β-only tool).
- Docs: `docs/split_vpies_architecture.md` §2.5, Phase 2 docstring.

**Why:** handoff §4.2. The noise-free start-up bow is an eval artefact
(encoder bias ±0.015 makes the first wheel lift at 0.10 s instead of 0.40 s),
and the run with neither β nor δ found the trot fastest. β also hurt yaw.

**Network:** parameter shapes and state-dict keys unchanged (β/δ were
non-persistent), so old checkpoints still strict-load. The forward pass
differs from δ-trained checkpoints (`2026-11-21_*`, `2026-11-22_*`): don't
deploy those with this code; the from-scratch run gives a matching checkpoint.

**Checked (CPU, no env):** Phase 1 and Phase 2 actors build from their RL
cfgs, strict-load `2026-11-22_00-43-26/model_4700.pt`, JIT == eager (max diff
0), mirror equivariance error ~1e-6, Phase 1 wheel outputs exactly 0. Task
registry imports.

**If something breaks:** a stall from a noise-free stand or at a roll → trot
switch; evaluate with `NOISE=1` first. Fallback from the handoff: a
self-extinguishing kick on the exactly symmetric, wheels-still state
(shape-neutral, can be added with a warm start).

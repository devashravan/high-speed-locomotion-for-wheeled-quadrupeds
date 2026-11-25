# Split-head VPIES ladder for DHAV-1W (branch `deva-split-arch`)

Status as of 2026-11-18. This covers the architecture, the training strategy,
stage 1 (Phases 1-3) and stage 2 (Phase 4; it was Phase 2 until 2026-11-24 and Phase 3 until 2026-11-25, so older run folders say `phase2` or `phase3`), what each run taught us, and what is
still open. File paths are relative to the repo root.

## 1. The idea in one paragraph

DHAV-1W has two ways to move: wheels (fast, efficient, but capped at about
40 rad/s × 0.086 m ≈ 3.4 m/s and with little torque left near that speed) and
legs (can step over obstacles and add speed on top of the wheels). The
split-head actor gives each its own network head and **splits the forward
command between them**: the wheels take the forward command up to a fixed
split speed, and the legs take the rest. Training runs in two stages on the
**same network**. In stage 1 the wheels are locked and the legs learn to trot and
run on their own. In stage 2 the wheels are unlocked and the robot learns to
roll while the legs add speed on top.

## 2. Architecture (`xterra_loco/mjlab/rl/split_vpies.py`)

### 2.1 Inputs

The actor sees the deploy-contract actor observation, unchanged: 7 terms per
frame, 60 values (command vx/vy/wz, gyro, projected gravity, 16 joint
positions, 16 joint velocities, 16 last actions, 3 pose commands), and a
history of 50 frames (1 s). The command term is read **raw** (no noise, no
scale), because the split reads vx from every history frame.

### 2.2 The command split

On every history frame, with R = 0.086 m and the cap `split_cap` (rad/s):

    v_wheels = sign(vx) · min(|vx|, split_cap · R)
    v_legs   = vx − v_wheels

- Wheel path frames: the full 60-d frame with command vx replaced by v_wheels.
- Leg path frames: 48 columns only (command (v_legs, vy, wz), gyro, gravity,
  12 leg joint positions, 12 leg velocities, 12 leg last actions, pose
  command). The leg path never sees a wheel joint, wheel action or v_wheels,
  so its inputs do not jump when the wheels unlock.

### 2.3 Two heads, each VPIES-style

Each path has its own dual-timescale encoder and velocity estimator (VPIES,
Ma et al. RA-L 2026, without scaffold):

| Part | Wheel path | Leg path |
|---|---|---|
| Short encoder | MLP on the last 5 frames → 64 | MLP on the last 5 leg frames → 64 |
| Long encoder | per-frame MLP → 32 ch, causal 1-D convs (8/5/5, strides 4/1/1) → 64 | same on leg frames |
| Velocity estimator f_V | body velocity (vx, vy, vz), label group `vel_target` | (vx − mean wheel speed × R, vy, vz), label `leg_vel_target` |
| Head | MLP (256, 128, 64) on [h_short, h_long, current frame, v̂] → 4 wheel residuals | MLP (512, 256, 128) on [h_short, h_long, current leg frame, v̂] → 12 leg actions |

- The estimators are trained by a separate Adam step (supervised, lr 1e-3)
  on detached encoder features; PPO never trains them, and they are left out
  of the PPO gradient clip.
- The leg estimator's label, vx − R·ω̄, is the axle's sweep speed relative to
  rolling: the same quantity whether the wheels are locked or rolling.

### 2.4 Wheel feed-forward and limits

The wheel action is the head's residual **plus** a skid-steer feed-forward
(`wheel_ff_vpies.py`) on the mean of the newest 25 frames of (v_wheels, wz):
nominal speed v/R ± d·wz/R, plus torque compensation (rolling resistance,
joint friction and damping, and a turn torque), each divided by the wheel
velocity-loop gain. The wheel head's last layer starts at zero, so at unlock
the wheels run on the feed-forward alone.

Stage 2 adds a **soft limit** on the final wheel target (feed-forward + head):
identity up to `wheel_target_knee` (34 rad/s), then
knee + w·u/√(1+u²) toward `wheel_target_max` (36 rad/s). It is soft so the
head never loses gradient (a hard clamp would freeze any output pushed past
it). The algebraic form replaced tanh, whose float32 tail was flat.

### 2.5 Mirror

The mean action is left/right equivariant: a = ½[f(s) + M_a f(M_s s)], with
no symmetry breaker. An exactly equivariant policy maps a noise-free
symmetric stand to a symmetric action (it bows both front legs before a
wheel lifts), but action noise in training and encoder bias on the robot
break the symmetry: with ±0.015 rad encoder bias the first wheel lifts at
0.10 s instead of 0.40 s. Earlier runs tried a gated mirror bias β and a
diagonal joint_pos offset δ; neither was needed (β also yawed the running
gait), and both were removed from the code on branch `shravan-split-arch`. Evaluate starts with
sensor noise on (`NOISE=1`).

### 2.6 Stages as flags, not shapes

`wheels_locked` (stage 1) makes the wheel outputs exactly 0 (no head, no
feed-forward, no noise), freezes the wheel encoders and head, and zeroes the
wheel std's gradient. Parameter shapes are identical in both stages, so a
stage 1 checkpoint warm-starts stage 2 under the strict load.
`wheels_locked`, the cap and the limits are non-persistent buffers or
attributes, so a warm start never overwrites them with the donor's values.

### 2.7 Export

`as_jit()` exports the whole network (`_JitSplitVpiesActor`). Input: the flat
term-major actor vector exactly as `deploy.yaml` describes it; output: 16 raw
actions. Checked equal to the eager model after every change.

## 3. Algorithm (`split_vpies_ppo.py`, `vpies_ppo.py`)

- PPO (rsl-rl 5.4.0) plus the estimator step for both estimators each
  minibatch. Adaptive learning rate on KL (desired 0.01).
- **Std projection**: rsl-rl builds the action distribution from
  `std_param.clamp(*std_range)`, and the clamp passes no gradient outside the
  range. In the Phase 1 run started with init std = cap = 0.6, seven leg dims
  stepped to 0.601–0.607 at iteration ~4 and stayed frozen at the cap for
  5000 iterations. Now the std parameter is projected into range after every
  PPO update and on warm start.
- **Per-group learning rate**: `leg_lr_scale` puts the leg encoders and leg
  head in their own optimizer group at a fraction of the adaptive rate (the
  wheel path, std and critic stay at 1×). At 1 the optimizer keeps one group,
  so old checkpoints still resume.
- Critic: MLP (512, 256, 128) on privileged observations (true velocity,
  height scan, foot terrain history, payload); unchanged across stages.

## 4. Environment base (`base_env_cfg_split_vpies.py`)

Shared by every phase so warm starts see the same network contract.

- Simulation: 0.005 s × 4 = 50 Hz policy; 10 s episodes (Phase 4: 8 s).
- Contact: the evaluator's collision model (`EVAL_COLLISION`), self-collisions on.
- Terrain: 100 m tiles, 20 rows, four columns, in order:
  - `flat` 0.30;
  - `uneven` 0.30: random heights every 0.4 m interpolated to 0.2 m, 1 → 10 cm by row (spline overshoot up to ~16 cm);
  - `blocks` 0.20: 60 → 140 separate boxes, 5 → 15 cm, 0.3–0.8 m, 0.6 m apart;
  - `hurdles` 0.20: concentric square rings of 10 cm deep bars every 1.8–2.4 m, 4 → 12 cm.
- Terminations: `time_out`, `base_contact`, `bad_root_state` (12 m/s),
  `fell_over` (70°, the hardware stop), `self_collision` (> 10 N leg on
  trunk/leg). Real failures pay −200.
- Core rewards: per-command exp tracking kernels (std = k·|cmd|) plus linear
  tracking terms, `heading_hold`, body stability, smoothness, torque,
  standing terms, `joint_pos_limits`, `self_collision`, `leg_contact`.
- Curriculum `column_speed_and_terrain_levels`: one forward speed cap per
  column, ±0.1 m/s per episode on tracking error and fall rate; ceiling =
  target × column fraction (flat 1.0, uneven 0.8, obstacles fixed caps);
  rows promote once the column's cap reaches its ceiling (or a per-column
  row-promotion speed). `with_speed_target(cfg, target, k)` keeps target,
  kernel widths and obstacle fractions consistent.

## 5. Stage 1: Phase 1, wheels locked (`phase1_env_cfg_split_vpies.py`)

Goal: the legs learn a trot and run as fast as they can; where they stop
is what stage 2 needs from the wheels.

- RL: `wheels_locked=True`, init std 0.6, cap 0.6, entropy 0.002, lr 1e-3,
  mirror bias 0.05 gated at 4 rad/s. From scratch.
- Wheel lock: `frictionloss` 14 N·m (stall torque) on the wheel joints as a
  startup event (the robot XML stays at 0.2).
- Commands: forward cap up to target 3.5 m/s (uneven 2.8, blocks 1.2,
  hurdles 1.5); lateral ±0.8 fading to 30 % at 2.5 m/s; yaw ±1.5 rad/s with
  |vx·wz| ≤ 3 m/s²; lanes: 5 % standing, 25 % at the cap, 10 % axis-only,
  15 % probes above the cap, 20 % straight (forward only).
- Randomisation (ramped in): payload 0–15 kg on the trunk placed so the whole
  robot's COM moves ±7 cm x/y and +0–14 cm z (hold 200 iterations, then
  half → full over 500); pushes 50–250 N for 0.1–0.2 s (ramp iterations
  300 → 800); yaw moment ±1.5 N·m; wheel friction 0.04–1.5 (floor from 0.3
  over iterations 300–1300); encoder bias ±0.015 rad.
- Reward changes over the base: lower `action_rate`/`smoothness` (they had
  mostly priced the exploration noise); stronger forward pull and tracking
  (k 0.3); stronger torso terms; gait terms gated on any motion command
  (`trot_gait`, `wheel_air_time`, `swing_clearance`); stance shape
  (`axle_under_hip`, `axle_track_width` on 0.4 s averages, after a run drew
  the track in from 0.395 to 0.17–0.24 m); `wheel_contact_slip` (true
  contact-point slip, counting a locked wheel rocking on its rim as no slip);
  hardware terms (soft landing, ground force, knee speed reserve, torque rate).
- Iterations of Phase 1: several restarts fixed a stalled start (symmetric
  lock → mirror bias), narrowing stance (track width term), entropy, the std
  cap trap, and terrains (bumps that put each wheel at its own height,
  hurdle rings, denser blocks laid out for broadphase cost).
- **Result kept: run `phase1/2026-11-17_03-52-53`, `model_4500.pt`.** Flat
  ~2.9–3.4 m/s on legs alone, pitch/roll ~5.5°/2°, bars 1.46 m/s, blocks
  1.19, push recovery. Known weaknesses: a 0.5–1.6° heading kick at the start
  and a yaw-rate drift under noise and payload (the actor has no heading
  sensor, only 1 s of gyro history).
- Dropped experiments: Phase 1b (heading hold −3, 40 % straight lane, start
  caps): heading barely improved; a no-mirror Phase 1: did not work either.
  Both removed from the code.

## 6. Stage 2: Phase 4, wheels unlocked (`phase4_env_cfg_split_vpies.py`, `split_vpies_unlocked_rl_cfg.py`)

Warm start from `model_4500.pt`. The warm start resets optimizer, iteration
count and curriculum (every cap back to 0.5 m/s, so the wheel head learns to
roll before the legs rejoin).

### 6.1 RL config

- `wheels_locked=False`; the runner sets the wheel std to 0.2 (1 rad/s).
- `split_cap` 30 rad/s (2.58 m/s), wheel target soft limit 34 → 36 rad/s.
- `leg_lr_scale` 0.1, std cap 0.5 (init 0.5), mirror bias 0, entropy 0.002.

### 6.2 Env config (on top of Phase 1)

- Wheel lock removed; 8 s episodes (a 6.5 m/s run must stay on its 50 m half tile).
- Target 6.5 m/s (uneven 5.2), a ceiling for the curriculum, not an expected speed.
- Obstacle ceilings raised to blocks 2.0 / hurdles 2.5 m/s; their rows still
  promote from 1.2 / 1.5 so obstacle height climbs at the old pace.
- Wheel friction U(0.3, 1.5) the whole run (no floor schedule).
- Gait terms gated on the **legs' share** of the command,
  ‖(max(|vx| − 2.58, 0), vy)‖ (`gate_on="legs"`), so nothing pays a trot
  while the wheels carry the robot.
- **Stall rule**: a wheel is stalled once it is grounded for 0.1 s with its
  axle moving forward at under 30 % of a settled |vx| > 0.3 m/s. A swing that
  lifts off within 0.5 s of its wheel's stall is paid in full by
  `wheel_air_time` / `swing_clearance` whatever the gate, and `wheel_stall`
  charges −0.5 per stalled wheel per second (blocks, hurdles, and ice where
  all four spin).
- `heading_hold` −2 (the wheels can now steer); `wheel_action_rate` and
  `wheel_action_smoothness` become live.

### 6.3 Runs and findings

- **Run `phase2/2026-11-17_22-12-58`** (split 34, no limit, friction floor
  to 0.04): plateaued.
  - Below μ ≈ 0.3 the commands are physically out of reach; those envs held
    the flat error above the promotion bar and the flat cap fell 5.3 → 4.1
    m/s as the floor dropped.
  - The wheels were asked for 40–43 rad/s (feed-forward + loss compensation
    + unclamped head) and spun at 35–38 with saturated torque, so the legs
    had nothing to push against. → split 30, soft limit 36, friction 0.3–1.5.
- **Run `phase2/2026-11-18_13-34-29`** (current config), model_1500: flat
  cap 5.1, uneven 4.6, obstacles at their ceilings, no collapse; nominal flat
  eval 4.96 m/s at a 5 m/s command, no falls, wheels cruise at 30–31 rad/s.
  Speed is now limited by the gait, not the wheels (§7).

## 7. What limits speed now (eval of model_1500, plain MuJoCo, flat)

Measured per wheel (`analysis/hs_dhav1w/2026-11-18_13-34-29/model_1500_jit/wheel_kinematics/`):

- Body speed is rim speed + stance sweep + slip, at every stance instant:
  at 5 m/s, 2.57 + 2.09 + 0.29 = 4.95. The duty factor does not scale the
  wheel term; it enters through the sweep (sweep = stroke × stride rate / duty).
- The legs swing like pendulums (axle speed relative to the body is near a
  sine, ±2.2–2.8 m/s) and each wheel touches down only at the bottom, where
  the backward sweep is fastest. Duty is 0.19–0.23 at 5 m/s, and no wheel is
  on the ground 42 % of the time. Rear wheels are dragged +0.4 m/s.
- Rear calves run at 9.1–9.9 rad/s (no-load 9.52); thighs only 6–8 of 19.

## 8. Proposed next step (not written yet)

Shape duty factor in Phase 4 and restart from `model_4500.pt`:

- Remove the pay for flight: `wheel_air_time` capped at 0.10 s, `swing_clearance`
  at 4 cm, with stall swings keeping 0.25 s / 8 cm (new `stall_max_air`,
  `stall_max_height`).
- New `stance_duty_floor` (−2): per-leg contact fraction averaged over ~0.5 s,
  penalised below 0.4, gated on the legs' share.
- `trot_gait` 1.5 → 3; `wheel_contact_slip` −0.5 → −1 (pushes toward a
  flat-bottomed stroke rather than just longer contact); `leg_lr_scale` 0.1 → 0.3.

## 9. Training commands

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase1 \
        --experiment_name mjlab/dhav1w_split_vpies --logger tensorboard

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase4 \
        --experiment_name mjlab/dhav1w_split_vpies --logger tensorboard \
        --warm_start ~/Desktop/deva-split-arch/phase1/2026-11-17_03-52-53/model_4500.pt --max_iterations 3000

Before submitting a checkpoint: `deploy.yaml` is written at startup with the
starting velocity limits (±0.5 m/s), not the trained envelope; fix them.

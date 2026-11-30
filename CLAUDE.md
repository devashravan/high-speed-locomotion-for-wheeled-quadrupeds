# CLAUDE.md

## 1. Project

Inter IIT Tech Meet 15.0, xTerra Robotics problem: train a **blind** RL policy
that drives the DHAV-Hy wheeled quadruped (DHAV-1W in code) as fast as possible
without falling, while staying controllable from velocity commands. Only joint
states and IMU are available on the robot, so the actor gets no terrain scans.

- **Robot:** 12 position-controlled leg joints (hip / thigh / calf × 4) and 4
  velocity-controlled wheels (r = 0.086 m). Model: `xterra_loco/mjlab/assets/dhav1w/`.
- **Stack:** mjlab 1.5.3 (MuJoCo Warp) + rsl-rl-lib 5.4.0 (installed in conda env `dhav`).
- **Important Documents:** `xTerra Robotics.pdf` (problem statement) and `README.md`
  (submission rules, evaluation).

> **Comments and docstrings are stale in many places** (leftovers from older
> setups, numbers that no longer match). Don't trust them: the code is what
> matters. Check behaviour by reading the code path or running it.


### Submission contract (from README §1)

`submission/` holds `final.pt`, `deploy.yaml`, `agent.yaml` and `MODEL_CARD.md`.
The three run files must come from the **same run**, and the network that the
committed code builds must match `final.pt` at every commit. Any change to
layers, widths, activation, observation layout or history length is an
architecture change: commit it together with the checkpoint it produced.
Before every push, check `deploy.yaml`'s velocity limits, joint order, action
scales, PD gains and clips against what the policy was actually trained with.

## 2. Commands

Run everything from the repo root inside the conda env `dhav`.

### 2.1 Train

There is a launcher script, `scripts/train_hs_dhav1w.sh`, but **don't use it**:
its log paths are wrong. Its default run writes to one location while its stdout
file and printed `tensorboard --logdir` point at another location.

Call `train.py` directly:

**Naming convention** (the log folder is built from these, see below):
  - **Experiment name:** `<backend>/<robot>_<experiment>`, e.g. `mjlab/dhav1w_long_short_encoder_arch`
  - **Task name:** `xTerra-<backend>-<task_type>-<variant of that type>-<robot>-<phase/stage>`, e.g. `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`

```bash
python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 \
    --experiment_name mjlab/dhav1w_minimal_him_velocity \
    --logger tensorboard
```

Passing `--task` selects the argparse CLI below. Always use this form.

Runs are written to:

```
logs/him_rsl_rl/mjlab/dhav1w/minimal_him_velocity/phase1/<TS>_<run_name>/
    ├── model_<iter>.pt          checkpoint every save_interval iterations (agent_cfg)
    ├── events.out.tfevents.*    TensorBoard logs
    └── params/
        ├── deploy.yaml          deploy contract, written at startup
        ├── agent.yaml           runner / PPO config
        └── env.yaml             env config
```

The log folder is built as follows:
  - `logs/him_rsl_rl/` is hardcoded in `train.py`
  - `mjlab` is the backend name, taken from `--experiment_name` (part before the first `/`)
  - `dhav1w/minimal_him_velocity` is the robot and experiment name, taken from `--experiment_name` (part after the last `/`, split at its first `_` into `<robot>/<experiment>`)
  - `phase1` is the task phase, taken from `--task` (last `-` part if it is `PhaseN`, otherwise the 4th part, lowercased)
  - `<TS>` is the run start timestamp
  - `<run_name>` is `--run_name` (dropped, with its `_`, if not passed)

These CLI options override the task's env and agent configs:

| Option | Description | Default |
|---|---|---|
| `--task` | Task ID | required |
| `--num_envs` | Number of parallel environments | 4096 (set in `train.py`, not env_cfg) |
| `--seed` | Seed for env and PPO | agent_cfg's value |
| `--sim_dt` | Physics timestep (s) | env_cfg's value |
| `--decimation` | Physics steps per policy step | env_cfg's value |
| `--max_delay` | Action delay for every actuator group including wheels, as `U[0, N]` physics steps | env_cfg's value |
| `--base_contact_termination` | `true`/`false`: end the episode when the trunk touches the ground | env_cfg's value |
| `--max_iterations` | Total PPO iterations (extra iterations on resume) | agent_cfg's value |
| `--num_steps_per_env` | Rollout length per env per iteration | agent_cfg's value |
| `--num_learning_epochs` | PPO epochs per iteration | agent_cfg's value |
| `--num_mini_batches` | Minibatches per epoch | agent_cfg's value |
| `--learning_rate` | PPO initial learning rate (adaptive schedule) | agent_cfg's value |
| `--clip_param` | PPO ratio clip | agent_cfg's value |
| `--entropy_coef` | Entropy bonus | agent_cfg's value |
| `--gamma` | Discount | agent_cfg's value |
| `--lam` | GAE λ | agent_cfg's value |
| `--desired_kl` | Target KL for the adaptive LR | agent_cfg's value |
| `--max_grad_norm` | Gradient clip | agent_cfg's value |
| `--value_loss_coef` | Critic loss weight | agent_cfg's value |
| `--experiment_name` | Experiment name (sets log folder, see above); use the same one when resuming | agent_cfg's value |
| `--run_name` | Run name (run folder suffix, see above) | agent_cfg's value |
| `--resume` | `true`/`false`: continue a run (weights, optimizer, iteration count) | agent_cfg's value |
| `--load_run` | Name of the run folder to resume | newest run in the log folder |
| `--checkpoint` | Name of the checkpoint file in that run | latest checkpoint in that run |
| `--logger` | Logger to use (`wandb` or `tensorboard`) | agent_cfg's value |
| `--log_project_name` | wandb project name | agent_cfg's value |
| `--warm_start <ckpt.pt>` | Start a new run from another run's actor + critic weights (fresh optimizer and iteration count) | none |
| `--device` | Device to use (`cuda:N`, `cuda` or `cpu`) | `cuda:0` |
| `--distributed` | Multi-GPU training (torchrunx) | off |
| `--distributed_gpu_ids` | Comma-separated GPU ids for `--distributed` | all visible GPUs |

#### Resume vs warm start

Both start training from an existing checkpoint and both write to a **new** run
folder. They can't be combined.

| | `--resume true` | `--warm_start <ckpt.pt>` |
|---|---|---|
| Checkpoint chosen by | `--load_run` folder name + `--checkpoint` file name, inside this task's log folder | Path to the `.pt` file, any folder |
| Actor + critic weights (incl. action std) | restored | restored |
| Optimizer state (Adam moments) | restored | fresh |
| Adaptive learning rate | restarts from `learning_rate` (not saved) | restarts from `learning_rate` |
| Iteration counter | continues; runs `max_iterations` more | starts at 0 |
| Env step counter (step-based schedules) | restored | starts at 0 |
| Curriculum (terrain levels, speed cap) | **not restored**, restarts from row 0 and the starting cap | restarts |
| Shape check | rsl-rl load fails on mismatch | strict: exits with an error on any mismatch |

**Use `--resume`** to continue the same experiment: a run that stopped or
crashed, or one that needs more iterations with the same config. Always pass
`--load_run`, since the default picks the newest run in the folder, which may
be a different variant.

**Use `--warm_start`** to start a new stage from a trained policy after
changing the env: rewards, terrain, commands, curriculum or randomisation. The
fresh optimizer and iteration count suit the changed task. The donor can come
from any run or task.

**Use neither (train from scratch)** when the network no longer matches the
checkpoint: actor or critic observation sizes, action size, history length,
layer widths or activation. Both loads are strict, so even a critic-only
observation change blocks a warm start.


## 3. `xterra_loco/`

```
xterra_loco/
├── deploy/               # scripts to write deploy.yaml file
├── mjlab/                # xTerra's wrappers for mjlab
│   ├── assets/dhav1w/    # robot models of DHAV-Hy
│   ├── rl/               # the training runner
│   ├── tasks/            # configs for the xTerra tasks
│   └── terrains/         # custom terrain generators for the xTerra tasks
├── rl/                   # legacy (ignore)
└── tasks/                # legacy (ignore)
```

All configs for the defined tasks live in `xterra_loco/mjlab/tasks/`. Each
immediate child directory is a task type, the kind of problem the task is
trying to solve (the `<task_type>` in the task name). The whole project uses
one type, `velocity/` (track a commanded velocity), so every task lives under
`xterra_loco/mjlab/tasks/velocity/`.

The structure below is the starter code xTerra shipped with the repo. It will
change as we add tasks and phases.

```
xterra_loco/mjlab/tasks/velocity/
├── config/dhav1w/                    # all configs for the DHAV-Hy robot's velocity tasks
│   ├── __init__.py                   # registers tasks (different combinations of env and rl configs defined in this folder)
│   ├── env_cfgs.py                   # dhav1w base env_cfgs (rough, flat) on top of mjlab's make_velocity_env_cfg()
│   ├── phase1_env_cfg.py             # builds on top of the flat env_cfg in env_cfgs.py
│   ├── phase1_highspeed_env_cfg.py   # builds on top of phase1_env_cfg.py
│   └── rl_cfg.py                     # ppo and network configs, runner class that checks the deploy contract
└── mdp/                              # building blocks for configs defined above
```

```
xterra_loco/mjlab/rl/
├── runner.py     # XTerraOnPolicyRunner on top of mjlab's runner: writes deploy.yaml at startup, --warm_start loading, curriculum save/restore on resume (currently saves nothing)
└── logging.py    # OrganizedLogger: sectioned console output, per-dimension action std in TensorBoard (Policy/std/dim_XX)
```

**Rule:** `xterra_loco/mjlab/` mirrors the layout of the installed mjlab package (`site-packages/mjlab/`): `rl/` ↔ `mjlab/rl/`, `terrains/` ↔ `mjlab/terrains/`, `tasks/velocity/{config/<robot>/, mdp/}` ↔ `mjlab/tasks/velocity/{config <robot>/, mdp/}`. The one exception is `assets/`, which is `asset_zoo/` in mjlab. Anything new added to `xterra_loco/mjlab/` goes in the path matching where the equivalent code lives in mjlab.

## 4. How to Change Things

A **task** is a registered combination of configs, made with
`register_mjlab_task(...)` in `xterra_loco/mjlab/tasks/<task_type>/config/<robot>/__init__.py`:
  - **Env config**: the simulated problem.
    - **Scene:** terrain, sensors, number of envs.
    - **Simulation:** physics timestep, contact budget, and `decimation` (physics
      steps per policy step, i.e. the policy rate), episode length.
    - **Commands:** what the policy is asked to track (velocity, pose).
    - **Observations:** actor and critic groups, with noise, clipping and history.
    - **Actions:** how policy outputs become joint targets (scales, clips).
    - **Rewards, terminations, curriculum.**
    - **Events:** domain randomisation (friction, payload, encoder bias), resets
      and pushes. Domain randomisation is implemented as events.
  - **Play env config:** the same env config built with `play=True`, used by
    `play.py`.
  - **RL config**: how the policy is trained.
    - **Actor and critic networks:** layer widths, activation, initial action
      std, observation normalisation.
    - **`obs_groups`:** which observation groups feed the actor and the critic.
    - **Algorithm (PPO):** loss terms (clip, value loss, entropy), gradient
      updates (learning rate and schedule, epochs, minibatches, gradient clip),
      returns (γ, λ).
    - **Rollouts:** steps per env per iteration, max iterations, seed.
    - **Checkpoints:** save interval, resume settings.
    - **Logging:** logger, experiment and run names.

### 4.1 How to Change the Env Config

> **Don't change these in any env config.** They describe the real robot or
> the deploy interface, and are written to `deploy.yaml`, which the evaluator
> replays the policy with. README §5 calls them "characterisations, not
> hyperparameters": leave them alone and **ask xTerra** before changing any.
> Tune rewards, curriculum, commands, events and the critic instead.
>
> - **Actuators** (`xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`, used
>   by `get_dhav1w_robot_cfg()`): PD gains (stiffness, damping), effort and
>   saturation limits, velocity limits, armature, gear and knee reduction.
>   The leg torque-speed curve (`LEG_TVS_COEFFS`, `LEG_TVS_PLATEAU`) is
>   measured by xTerra (motoring side; braking is the same curve flipped about
>   the speed axis) and runs in
>   `QuadraticDcMotorActuator` (`xterra_loco/mjlab/actuator/`). The eval
>   scripts (`scripts/_actuator.py`) use it by default for every checkpoint;
>   `--actuator-model trained` replays the checkpoint's own law.
> - **Action scales and clips** (same file, used in `cfg.actions` in
>   `env_cfgs.py`): leg scales hip 0.125, thigh 0.25, calf 0.25; wheel scale
>   5.0; wheel clip ±45 rad/s (`WHEEL_NO_LOAD_SPEED`).
> - **Action structure:** the action terms, their order (`[3 leg position, 1
>   wheel velocity] × 4`, interleaved per leg) and the joint order. Checked at
>   startup by `_assert_dhav1w_deploy_contract` in `rl_cfg.py`.
> - **Robot model** (`assets/dhav1w/xmls/dhav1w.xml`): joint ranges, joint
>   damping, frictionloss and armature, motor ctrl ranges, masses and inertias,
>   wheel radius. The wheel joint damping is derived from the wheel speeds
>   (`WHEEL_JOINT_DAMPING` in the constants file) and must match the XML.
> - **Policy rate:** `timestep × decimation` = 0.02 s (50 Hz).
> - **Actor observations:** terms, order, sizes and per-term scales (see
>   4.1.5). Only the history length may change.
>
> Training-side settings that are free to change: observation noise, the ±100
> observation clip, critic observations and history length.

To change the env, create a new `*_env_cfg.py` in `config/dhav1w/` that builds
on an existing one: a function `(play: bool = False)` that calls the parent
config function with the same `play`, modifies `cfg` and returns it. Then
register it as a new task in `__init__.py`. Don't edit existing configs: every
task built on them changes too. Later stages and curricula can overwrite what
you set, so check the final values by loading the config.

#### 4.1.1 Change the sensors (for privileged information)

- Add new scene sensors (contact, ray-cast, terrain height) to
  `cfg.scene.sensors` in your `*_env_cfg.py`, on top of the ones already added
  along the chain.
- Observation, reward and termination terms use a sensor by its name
  (`sensor_name=...`).
- Sensor data is privileged: as an observation it may feed **only the critic**,
  never the actor (blind policy). Rewards and terminations may use it freely.
- Contact sensor `history_length` must be ≥ `decimation`, or brief impacts
  between policy steps are missed.
- A sensor nothing reads still slows the simulation. When removing one, also
  remove the terms that name it, or the env fails to build.

#### 4.1.2 Change the simulation settings

Set in the same config chain: `cfg.sim.mujoco.timestep`, `cfg.decimation`,
`cfg.episode_length_s`, solver settings (`cfg.sim.mujoco.*`) and the contact
budget (`cfg.sim.njmax`, `nconmax`, `contact_sensor_maxmatch`).

- `timestep × decimation` must stay 0.02 s (50 Hz policy, recorded in
  `deploy.yaml`).
- Contact sensor `history_length` must stay ≥ `decimation`.
- Episode length affects the terrain curriculum (distance travelled per
  episode) and how many command resamples an episode sees.
- The contact budget is sized for flat ground; after terrain changes, check the
  training log for contact overflow warnings.

#### 4.1.3 Change the terrain

Use built-in sub-terrains from mjlab (`mjlab/terrains/`) or add custom ones to
`xterra_loco/mjlab/terrains/` (a `SubTerrainCfg` subclass with
`function(difficulty, spec, rng)`, exported from `__init__.py`). Combine them in
a `TerrainGeneratorCfg` (`sub_terrains` with a `proportion` each) and set it as
`cfg.scene.terrain.terrain_generator` in your env config, along with
`max_init_terrain_level`.

- With `curriculum=True`, `num_cols` is ignored: one column per sub-terrain,
  `proportion` only sets how many envs spawn in it. Rows are difficulty levels.
- Check that each sub-terrain actually uses `difficulty`; e.g.
  `HfRandomUniformTerrainCfg` ignores it unless `scale_with_difficulty=True`.
- Tile `size` and episode length set the terrain curriculum: promotion needs
  more than half a tile travelled in one episode.
- Keep heightfield `horizontal_scale` ≥ 0.2 to avoid contact overflow.

#### 4.1.4 Change the commands

Two commands are active, both in `cfg.commands`, both from
`xterra_loco/mjlab/tasks/velocity/mdp/commands.py`:

| Name | Config class | What it asks for | Actor obs |
|---|---|---|---|
| `twist` | `XTerraVelocityCommandCfg` | forward, lateral and yaw velocity | 3 values |
| `base_pose` | `UniformBasePoseCommandCfg` | body height deviation, pitch, roll | 3 values |

**Free to change: how commands are sampled.** This is the training
distribution, and it is the main lever for speed. It doesn't change the
network, so `--warm_start` still works.
- `ranges.lin_vel_x`, `lin_vel_y`, `ang_vel_z` (and `ranges.heading` for
  heading envs).
- The mix of command types: `rel_standing_envs` (zero command),
  `rel_heading_envs` (yaw from a heading target), `rel_atcap_envs` with
  `atcap_band_frac` (forward command at or near the current cap),
  `rel_lowspeed_envs`, `rel_probe_envs`.
- `resampling_time_range`: how often a new command is drawn.
- For `base_pose`: `ranges.height/pitch/roll`, `rel_default_envs`,
  `rel_level_envs`.

**Not free: which commands exist.** Commands are part of the actor
observation, so adding, removing or reordering one changes the actor input:
`deploy.yaml`, `scripts/sim2sim_mujoco_dhav1w.py` and the hardware controller
all break, and no warm start is possible (see the note at the start of 4.1).
- Observation, reward and curriculum terms find a command by `command_name`
  (`"twist"`, `"base_pose"`); renaming one means updating all of them.

**Traps:**
- Curricula overwrite command ranges: `speed_levels` rewrites
  `twist.ranges.lin_vel_x` at every reset, so the value you set in the config
  is only the starting point (e.g. `phase1_highspeed_env_cfg.py` sets
  ±0.5 m/s, then the curriculum takes over).
- `deploy.yaml` is written at startup, so its velocity limits are the
  **starting** ranges (forward ±0.5 m/s), not where the curriculum ended. README
  §1 says to check these limits before submitting: fix them for the final
  checkpoint.
- If you raise the speed range or the curriculum's `x_max`, raise the
  `directional_progress` reward's `max_progress_rate` to match (see 4.1.9).

#### 4.1.5 Change the observations

Observations are two groups in the config chain, `cfg.observations["actor"]`
and `cfg.observations["critic"]`, each a dict of
`ObservationTermCfg(func, params, noise, clip, scale)`. Functions come from
mjlab (`mjlab/envs/mdp/observations.py`,
`mjlab/tasks/velocity/mdp/observations.py`) or
`xterra_loco/mjlab/tasks/velocity/mdp/observations.py`. A term reads its data
through `params`: `sensor_name`, `command_name` or `asset_cfg`.

- **Actor: don't change it** (see the note at the start of 4.1). It is the deploy contract: only signals the real
  robot has (IMU angular velocity, projected gravity, joint positions/velocities,
  last action, commands), and term order is the input order. `deploy.yaml`,
  `scripts/sim2sim_mujoco_dhav1w.py` (hardcoded term order and sizes) and the
  hardware controller all depend on it.
- **Critic** may use privileged data (true linear velocity, terrain scans,
  contacts, payload).
- Changing the critic changes its network input: no warm start (loading is
  strict).
- Actor history length is 6 frames (`XT_ACTOR_HISTORY_LEN`); noise is on for
  the actor only.

#### 4.1.6 Change the rewards

Reward functions come from mjlab (`mjlab/envs/mdp/rewards.py`,
`mjlab/tasks/velocity/mdp/rewards.py`) or `xterra_loco/mjlab/tasks/velocity/mdp/`
(`rewards.py`, `go2_parity_rewards.py`); add new ones to `rewards.py`. In your
env config, add, remove or reweight entries of `cfg.rewards`
(`RewardTermCfg(func, weight, params)`). `phase1_env_cfg.py` sets the full set
(`_phase1_rewards()`).

- Per step: sum of `weight × value × dt`, no clipping, NaN → 0. The sign of
  `weight` makes a term a reward or a penalty.
- Each term is logged as `Episode_Reward/<name>`; check them after a change.
- Rewards aren't part of the deploy contract or the network, so `--warm_start`
  still works.
- There is no termination penalty: if the per-step total is negative, falling
  early pays.

#### 4.1.7 Change the terminations

Termination functions come from mjlab (`mjlab/envs/mdp/terminations.py`,
`mjlab/tasks/velocity/mdp/terminations.py`) or
`xterra_loco/mjlab/tasks/velocity/mdp/terminations.py`. In your env config, add
or remove entries of `cfg.terminations`
(`TerminationTermCfg(func, params, time_out)`). Active today: `time_out`,
`base_contact` (trunk touches ground), `bad_root_state`.

- `time_out=True` marks a time limit, not a failure (the value is
  bootstrapped); keep it `False` for real failures.
- Keep `bad_root_state`: it catches simulator blow-ups. Its linear-velocity
  limit (12 m/s) must stay above the commanded top speed.
- Each term is logged as `Episode_Termination/<name>`.
- Terminations carry no penalty by themselves (see 4.1.6).

#### 4.1.8 Change the events (domain randomisation, resets, pushes)

Event functions come from mjlab (`mjlab/envs/mdp/events.py` for resets and
pushes, `mjlab/envs/mdp/dr/` for randomisation of geoms, bodies, joints and
actuators) or `xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py`.
In your env config, add, remove or change entries of `cfg.events`
(`EventTermCfg(func, mode, params)`).

Active today:

| Event | Mode | What it does |
|---|---|---|
| `reset_base` | reset | random start position (±0.5 m) and heading |
| `reset_robot_joints` | reset | joints to the default pose |
| `push_robot` | interval 1–3 s | sets a random base velocity (x/y ±0.6 m/s) |
| `foot_friction` | startup | wheel friction 0.04–1.5 |
| `encoder_bias` | startup | joint encoder offset ±0.015 rad |
| `base_inertia` | interval 4–6 s | payload mass and COM shift on the trunk |

- `mode` sets when it runs: `startup` once per env for the whole run, `reset`
  every episode, `interval` every N seconds. A `startup` value never changes
  during training; use `reset` for per-episode variety.
- `is_global_time=True` (used by `base_inertia`) fires the interval for all
  envs at once instead of per env.
- Match randomisation ranges to the problem statement (payload, COM shift,
  pushes, friction).
- Events don't change the network, so `--warm_start` still works.

#### 4.1.9 Change the curriculum

Curriculum functions come from mjlab (`mjlab/envs/mdp/curriculums.py`,
`mjlab/tasks/velocity/mdp/curriculums.py`) or
`xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py`. In your env config, add,
remove or change entries of `cfg.curriculum` (`CurriculumTermCfg(func, params)`).
Terms run when envs reset, before their new commands are drawn.

Active today:

| Term | Function | What it does |
|---|---|---|
| `terrain_levels` | mjlab `terrain_levels_vel` | per env: moves up a row if it travelled more than half a tile in the episode, down if it covered less than half its commanded distance |
| `speed_levels` | xterra `speed_from_terrain_level` | whole fleet: forward speed cap `x_min + (x_max − x_min) × mean level / (rows − 1)`, written to `twist.ranges.lin_vel_x` (0.5 → 1.0 m/s in the high-speed config) |

- The two are linked: the speed cap only rises as the whole fleet climbs
  terrain rows, so anything that slows promotion (tile size, episode length,
  terrain difficulty; see 4.1.2, 4.1.3) also holds the speed back.
- A curriculum overwrites the config values it controls; the value you set
  elsewhere is only the starting point.
- If you raise `x_max`, raise the `directional_progress` reward's
  `max_progress_rate` to match.
- Curriculum state is not saved in checkpoints: `--resume` and `--warm_start`
  both restart it.
- Each term is logged as `Curriculum/<name>`.

### 4.2 How to Change the RL Config

> **Don't change `clip_actions` = 100** (`rl_cfg.py`, recorded in
> `deploy.yaml` as `raw_action_clip`). Not a hardware value but a stability
> bound set so it never binds: target = `a × scale + offset`, and the real
> limits are already reached at |a| ≈ 2–9 (joint ranges; wheel 45 / 5 = 9).
> Lower it and it starts clamping in training (e.g. 8 × 5 = 40 rad/s on the
> wheels) while the robot's controller likely doesn't (see the warning in
> `train.py`); remove it and wheel actions run away to NaN.

An RL config is a set of dataclasses from mjlab (`mjlab/rl/config.py`), which
mjlab turns into the dict rsl-rl expects:

| Class | Holds |
|---|---|
| `RslRlOnPolicyRunnerCfg` | the top level: rollouts (`num_steps_per_env`, `max_iterations`, `seed`), `obs_groups`, `clip_actions`, checkpoints (`save_interval`, resume settings), logging (`logger`, `experiment_name`, `run_name`), plus the three below |
| `RslRlModelCfg` | one network, used twice (`actor`, `critic`): `class_name` (`MLPModel`, `RNNModel`, `CNNModel`), `hidden_dims`, `activation`, `obs_normalization`, RNN/CNN settings, and for the actor the action `distribution_cfg` (init std, std type and range) |
| `RslRlPpoAlgorithmCfg` | PPO: losses, learning rate and schedule, epochs, minibatches, γ, λ, gradient clip |

The **runner class** is code, not config: it runs the training loop and is
passed to `register_mjlab_task(runner_cls=...)` separately. The chain is
`Dhav1wVelocityRunner` (`rl_cfg.py`, checks the deploy contract) →
`XTerraOnPolicyRunner` (`xterra_loco/mjlab/rl/runner.py`: `deploy.yaml`, warm
start, checkpoint extras, logger) → mjlab's `MjlabOnPolicyRunner`
(`mjlab/rl/runner.py`) → rsl-rl's `OnPolicyRunner`. Change the runner only to
change how training runs (what is saved or loaded, what is logged); hyperparameters
and networks belong in the config.

To change the RL config, create a new `*_rl_cfg.py` in `config/dhav1w/` (e.g.
`long_short_encoder_arch_rl_cfg.py`, named after what it changes, usually the
architecture, matching the experiment name in 2.1) that builds on an
existing one: a function that calls the parent config function (e.g.
`dhav1w_phase1_ppo_runner_cfg()` from `rl_cfg.py`), modifies `cfg` and returns
it. Then register it as `rl_cfg=` of a new task in `__init__.py`. Keep new
configs in new files even when they would fit in `rl_cfg.py`, so each stage's
changes are easy to find later. Don't edit existing configs: every task built
on them changes too. For one-off
sweeps of a single hyperparameter, use the CLI overrides in 2.1 instead of a
new config. The full config of each run is saved as `params/agent.yaml`, which
ships with the submission (README §1).

#### 4.2.1 Change the existing architecture (MLP actor and critic)

These fields of the RL config in `rl_cfg.py` can be changed:

| Field | Current | Notes |
|---|---|---|
| `actor.hidden_dims` | `(512, 256, 128)` | **Architecture change**: train from scratch and commit with its checkpoint (README §1). `sim2sim` reads the widths from the weights. |
| `actor.activation` | `"elu"` | **Architecture change**, as above. `sim2sim` reads it from `agent.yaml`. Use `elu`, `selu`, `relu`, `lrelu`, `tanh`, `sigmoid` or `gelu`; not `crelu` (rsl-rl builds `CELU`, `sim2sim` builds `ReLU`). |
| `critic.hidden_dims`, `critic.activation` | `(512, 256, 128)`, `"elu"` | Training only, not deployed. Breaks `--warm_start` (loading is strict). |
| `num_steps_per_env` | 24 | Rollout length per env per iteration. Batch = `num_envs` × this; minibatch = batch ÷ `algorithm.num_mini_batches` (8). |
| `max_iterations` | 5000 | Total on a new or warm-started run, **extra** iterations on `--resume`. |
| `save_interval` | 100 | Saves `model_<it>.pt` whenever `it % save_interval == 0`, plus one at the end. |
| `experiment_name` | `"mjlab/dhav1w_minimal_him_velocity"` | Log folder; follow the naming in 2.1. |
| `seed` | 42 | Env and PPO seed. |

- `clip_actions` is not in this list: see the note at the start of 4.2.
- The base config shares one `critic` and one `algorithm` object (`_CRITIC_CFG`,
  `_PPO_CFG`) across every config built from it, so editing them in place
  changes all tasks. Deep-copy the config first.

#### 4.2.2 Add a new architecture

**The pieces.** Each class does the work; its config only holds settings and,
through `class_name`, the name of the class to build.

| Piece | Today | Defined in | Role |
|---|---|---|---|
| Model class | `MLPModel` | `rsl_rl/models/` | The network: observations → actions (actor) or value (critic); holds the action std, the obs normaliser and `as_jit()` export. Built twice, as actor and critic. |
| Model config | `RslRlModelCfg` | `mjlab/rl/config.py` | Settings for one network (`class_name`, `hidden_dims`, `activation`, …); two copies, `actor` and `critic`. |
| Algorithm class | `PPO` | `rsl_rl/algorithms/ppo.py` | The learning rule: returns and advantages, the PPO loss, optimiser steps. Also builds the actor, critic and rollout storage. |
| Algorithm config | `RslRlPpoAlgorithmCfg` | `mjlab/rl/config.py` | PPO settings (learning rate, clip, epochs, γ, λ, …) and `class_name`. |
| Runner class | `XTerraOnPolicyRunner` → `MjlabOnPolicyRunner` → `OnPolicyRunner` | `xterra_loco/mjlab/rl/runner.py`, `mjlab/rl/runner.py`, `rsl_rl/runners/` | The training loop: rollouts, calling PPO's update, logging, save/load, `deploy.yaml`, warm start. |
| Runner config | `RslRlOnPolicyRunnerCfg` | `mjlab/rl/config.py` | Top level: contains the actor, critic and algorithm configs, plus loop settings (steps, iterations, saving, logging, `obs_groups`, `clip_actions`). |
| Robot runner | `Dhav1wVelocityRunner` | `rl_cfg.py` | The runner registered for the task: runs the DHAV-1W deploy contract check, then hands over to the runner class. |
| Runner config function | `dhav1w_phase1_ppo_runner_cfg()` | `rl_cfg.py` | Builds and returns a filled-in runner config. One per training setup. |

**How they connect.** `register_mjlab_task` pairs a runner config function's
output (`rl_cfg=`) with a robot runner (`runner_cls=`). `train.py` turns the
config into a dict and builds the robot runner with it. The runner looks up
`algorithm.class_name` and calls `PPO.construct_algorithm`, which looks up
`actor.class_name` and `critic.class_name` and builds each model as
`ModelClass(obs, obs_groups, "actor"/"critic", output_dim, **model settings)`.
So model and algorithm classes are chosen **by name in the config**; the runner
class is chosen **by registration** (the runner config's own `class_name` is
ignored).

**What to add, when, where.** Build on top of an existing piece only when the
thing it owns changes:

| Add | When | Where (following mjlab's layout) |
|---|---|---|
| Model class (subclass `MLPModel`) | Always: it is the new network | `xterra_loco/mjlab/rl/<name>.py` (like `mjlab/rl/spatial_softmax.py`) |
| Model config (subclass `RslRlModelCfg`) | Only if the model's `__init__` takes arguments `RslRlModelCfg` doesn't have: every config field is passed to `__init__` as a keyword argument | `xterra_loco/mjlab/rl/config.py` |
| Algorithm class and config (subclass `PPO`, `RslRlPpoAlgorithmCfg`) | Only if learning changes (extra losses, e.g. an estimator). A new network alone trains with stock PPO. | `xterra_loco/mjlab/rl/` (mjlab has no algorithms folder) |
| Runner config (subclass `RslRlOnPolicyRunnerCfg`) | Only for new top-level fields; a model config subclass fits in `actor=` as is | `xterra_loco/mjlab/rl/config.py` |
| Runner class (subclass `XTerraOnPolicyRunner`) | For any non-MLP actor (JIT export, below), or if the loop, saving or loading changes | `xterra_loco/mjlab/rl/runner.py` |
| Robot runner (on top of the new runner class) | Whenever there is a new runner class; it must still run `_assert_dhav1w_deploy_contract` | `xterra_loco/mjlab/tasks/velocity/rl/runner.py` (like `mjlab/tasks/velocity/rl/runner.py`); today's `Dhav1wVelocityRunner` sits in `rl_cfg.py` instead |
| Runner config function | Always: sets `actor.class_name = "xterra_loco.mjlab.rl.<name>:<Class>"` and the settings | a new `*_rl_cfg.py` in `config/dhav1w/` (see 4.2) |

**Non-MLP actors must be saved as JIT.** The eval scripts (`sim2sim`,
`eval_policy_dhav1w.py`) can only recreate a plain MLP from a checkpoint; any
other actor they can only load from a JIT file. So when changing the actor's
architecture, the new runner class overrides `save()`: call `super().save()`,
then `self.export_policy_to_jit(<checkpoint dir>, "model_<N>_jit.pt")`. The
model class must override `as_jit()` so the export contains the whole network.
Evaluate and submit the `_jit.pt` file (`final.pt` may be a JIT file). The
runner can also check at startup that the model's expected input layout
(history length, per-term sizes) matches the env's actor observations.

## 5. Working Rules for Claude

- **Keep the code clean and consistent.** New code follows the structure,
  naming and style of the code already there: config functions build on a
  parent and modify `cfg`, MDP terms are plain functions taking `env` first,
  constants live with the robot asset, and so on.
- **Put things where section 4 says.** Create new files and functions according
  to its rules: a new `*_env_cfg.py` or `*_rl_cfg.py` that builds on an
  existing one instead of editing it, new MDP terms in the matching
  `mdp/` file, new terrains in `xterra_loco/mjlab/terrains/`, and anything new
  under `xterra_loco/mjlab/` at the path that mirrors mjlab (section 3).
- **Strictly follow the naming conventions** for task names and experiment
  names (section 2.1). The log folder is built from them, so consistent names
  keep runs easy to find and compare later.

## 6. Known Traps

Found in the current Phase1 task; check whether each still holds before
relying on it.

- **`base_height` measures world z, not height above terrain.**
  `height_sensor_name=None` (`phase1_env_cfg.py:215`, and the pose command at
  `:398`). On slope rows the penalty dwarfs tracking (about −26/s at row 10,
  −95/s at row 19, vs ~2.8/s of tracking reward). Fix: `"terrain_scan"`.
- **The curricula barely move.** 24 m tiles need > 12 m per episode to
  promote; a perfect tracker at the 0.5 m/s cap is promoted ~0.2% and demoted
  ~44% of episodes, so the fleet stays near row 0 and the speed cap near
  0.5 m/s.
- **Overspeed pays.** `max_progress_rate` is 3.0 while `x_max` is 1.0, so
  running at 3 m/s on a 1 m/s command earns more (≈3.18/s) than tracking it
  (≈2.80/s). Keep them equal, or cap progress at the command.
- **Settings with no effect.** `twist.ranges.lin_vel_x` (overwritten by the
  curriculum), the stance `default_height` in `phase1_highspeed_env_cfg.py`
  (already the default), `_HIP_ABDUCTION` and `_MIRROR_JOINTS` (unused).
- **Payload doesn't match the comments or the PDF.** The trunk is 8.079 kg
  (comments say 7.312), so the added mass is −1.1 to +11.05 kg. The no-payload
  group (`fixed_zero`, first 20% of envs) is exactly the flat-column robots.
  The COM shift is on the trunk only: ±1.4 cm x/y for the whole robot vs the
  PDF's ±7 cm.
- **No tilt termination.** `fell_over` is removed; only trunk contact ends an
  episode, but the hardware stops at 70° pitch/roll.
- **The std cap comment is stale.** `std_range` (1e-6, 4.0) in `rl_cfg.py`
  assumes a ±60 wheel clip; with ±45 the wheel action saturates at 9, i.e. a
  cap of 3.0. `Policy/mean_std` averages all 16 dims: check
  `Policy/std/dim_03/07/11/15` (wheels) separately.

# mjlab action pipeline, mapped for a `GaitTGAction` (trajectory-generator + IK teacher)

Date: 2026-11-07. Branch `soumil_old`. mjlab package read from
`.venv/Lib/site-packages/mjlab` (the version installed on the laptop; the mars
venv should be the same release -- re-check line numbers there if anything
below does not match).

Everything quoted here was read from the files named; everything marked
**(inferred)** is my reading of what follows from the code, not something the
code states. Two throwaway probes were run and live next to this file:

* `probe_dhav1w_kinematics.py` -- raw MJCF compile, FK/IK check (results in section 5).
* `probe_dhav1w_mjlab_entity.py` -- the asset built through `mjlab.entity.Entity`
  (joint/site order, actuator list, keyframe ctrl).

Short form of the result: an mjlab action term is three methods and two
properties; the policy vector is split by term in cfg-insertion order once per
control step; `process_actions` runs once per step with entity data and
commands exactly as the policy observed them; `apply_actions` runs once per
physics substep and only writes `joint_pos_target` / `joint_vel_target`; the
actuator turns those into torque with an ideal PD plus a DC torque-speed clip.
A `GaitTGAction` therefore fits with no change to mjlab. The two things that do
need care are (a) the actor group's `actions` term, which by default reads the
full raw policy vector and would silently widen the 360-d contract, and (b)
rsl_rl's `Distillation`, which builds the teacher with the *env's* action
dimension, so the TG+IK decode has to exist as a stateless torch module
callable from a teacher wrapper in a 16-d env, not only inside the action term.

---------------------------------------------------------------------------

## 1. The ActionTerm interface and the per-step call order

### 1.1 Base classes (`mjlab/managers/action_manager.py`, `mjlab/managers/manager_base.py`)

```python
# action_manager.py:18-37
@dataclass(kw_only=True)
class ActionTermCfg(abc.ABC):
  entity_name: str                              # :26
  clip: dict[str, tuple] | None = None          # :29  (only BaseAction consumes it)
  @abc.abstractmethod
  def build(self, env: ManagerBasedRlEnv) -> ActionTerm: ...   # :34-37

# action_manager.py:40-68
class ActionTerm(ManagerTermBase):
  def __init__(self, cfg: ActionTermCfg, env: ManagerBasedRlEnv):   # :47-50
    self.cfg = cfg
    super().__init__(env)                 # ManagerTermBase stores self._env (manager_base.py:65-66)
    self._entity = self._env.scene[self.cfg.entity_name]
  @property @abc.abstractmethod
  def action_dim(self) -> int: ...                                  # :52-55
  @abc.abstractmethod
  def process_actions(self, actions: torch.Tensor) -> None: ...     # :57-59
  @abc.abstractmethod
  def apply_actions(self) -> None: ...                              # :61-63
  @property @abc.abstractmethod
  def raw_action(self) -> torch.Tensor: ...                         # :65-68
```

Inherited from `ManagerTermBase` (manager_base.py:64-91): `num_envs` (:70-72),
`device` (:74-76, a *string* such as `"cuda:0"`), `name` (:78-80), and
`reset(self, env_ids: torch.Tensor | slice | None) -> Any` (:84-87), a no-op
by default. The manager calls `term.reset(env_ids=env_ids)` (action_manager.py:148-149),
so a term that keeps state must override it.

mjlab's own non-trivial term, `DifferentialIKAction`
(`mjlab/envs/mdp/actions/differential_ik.py:108-314`), is the precedent to copy
stylistically: buffers allocated in `__init__` (:131-134), `process_actions`
writes them in place (:175-194), `apply_actions` recomputes from the current
`joint_pos` every substep (:251-255), `reset` handles `env_ids=None` by
converting to `slice(None)` (:257-263), frames read from `self._env.sim.data`
(:287-303).

### 1.2 ActionManager contract (`action_manager.py:71-208`)

* Terms are built from `cfg.actions` (a dict) in **insertion order**
  (`_prepare_terms` :197-208, `term_cfg.build(self._env)` :206). `None` entries are skipped.
* `total_action_dim = sum(term.action_dim)` (:105-107); `action_term_dim` (:109-111).
  The gym action space is built from the same sum
  (`manager_based_rl_env.py:547-548`), and `RslRlVecEnvWrapper.num_actions`
  is `action_manager.total_action_dim` (`mjlab/rl/vecenv_wrapper.py:21`).
* Three history buffers of shape `(num_envs, total_action_dim)`:
  `action`, `prev_action`, `prev_prev_action` (:84-88, :113-129). They hold the
  **raw** policy output before any per-term scale/offset.
* `process_action(action)` (:152-175), called **once per control step**:
  shape check (:161-165), history shift `prev_prev <- prev <- action <- new`
  (:167-169), then the flat vector is split by `term.action_dim` in term order and
  each slice goes to `term.process_actions(slice)` (:171-175).
* `apply_action()` (:177-184), called **once per physics substep**: loops
  `term.apply_actions()`.
* `reset(env_ids)` (:140-150): zeroes the three history rows for `env_ids`
  (so the `actions` observation of a freshly reset env is zero), then calls
  every `term.reset(env_ids=env_ids)`. `env_ids` is a `torch.Tensor` when
  called from `_reset_idx`, `slice(None)` when called with `None`.
* `get_term(name)` (:137-138) and `get_active_iterable_terms` (:186-195, viewer only).

### 1.3 Where everything happens in one control step (`mjlab/envs/manager_based_rl_env.py`)

Time bases: `physics_dt = cfg.sim.mujoco.timestep` (:260-263), `step_dt =
timestep * cfg.decimation` (:265-268). For our tasks the velocity base cfg sets
`timestep=0.005` and `decimation=4` (`mjlab/tasks/velocity/velocity_env_cfg.py:449,454`),
so `step_dt = 0.02` (50 Hz) and `apply_actions` runs 4 times per step.
`scripts/mjlab/train.py:424-434` lets `--sim_dt/--decimation` override both and
warns if the product is not 0.02.

Manager construction order (`load_managers` :299-354): event -> command ->
**action (:320)** -> **observation (:322)** -> termination -> reward ->
curriculum -> metrics -> recorder. The observation manager calls every
observation function once at construction to size the terms
(`observation_manager.py:446`), so any buffer an observation reads from the
action term must already exist after `GaitTGAction.__init__`.

`step(action)` (:378-479), for control step k, given `obs_k` already in hand:

| # | line | what runs | notes for a TG term |
|---|------|-----------|---------------------|
| 0 | vecenv_wrapper.py:75-76 | `torch.clamp(actions, -clip, clip)` with `clip_actions=100.0` (rl_cfg.py:165) | raw residuals are bounded at +-100 before the env sees them |
| 1 | :419 | `action_manager.process_action(a_k)` -> `term.process_actions(a_k[:, i:j])` | entity data is as left by `sim.forward()` at :454 of step k-1 (post-reset for reset envs); command tensors are those computed at :456 of step k-1. **Exactly what `obs_k` was computed from.** |
| 2 | :421-427, x4 | `action_manager.apply_action()`; `scene.write_data_to_sim()`; `sim.step()`; `scene.update(physics_dt)`; `metrics_manager.compute_substep()` | `apply_actions` writes targets; `write_data_to_sim` turns targets into ctrl (section 2.3); `scene.update` steps actuator state + sensors (contact histories are per substep) |
| 3 | :430-431 | `episode_length_buf += 1`, `common_step_counter += 1` | |
| 4 | :436-438 | terminations | derived quantities (xpos, site_xpos, cvel) are stale by one substep here (docstring :387-401) |
| 5 | :440 | `reward_manager.compute(dt=step_dt)` | reward terms that read `action_manager.action` see the raw TG residual vector (section 8) |
| 6 | :444-449 | `_reset_idx(reset_env_ids)` for done envs, then `scene.write_data_to_sim()` | `_reset_idx` (:553-591): curriculum -> `sim.reset` -> `scene.reset` (entity targets zeroed, actuator delay buffers reset: entity.py:832-841) -> reset events -> **observation_manager.reset** (:566) -> **action_manager.reset** (:569) -> reward -> metrics -> curriculum -> **command_manager.reset** (:581, resamples) -> event -> termination; `episode_length_buf[env_ids]=0`. Note the action term is reset **before** the commands are resampled. |
| 7 | :454 | `sim.forward()` | makes xpos/xquat/site_xpos current for all envs |
| 8 | :456 | `command_manager.compute(dt=step_dt)` | each `CommandTerm.compute` (command_manager.py:109-115): `_update_metrics`, `time_left -= dt`, resample expired, `_update_command`. A gait clock advances its phase **here**, i.e. after physics, before the next observation. |
| 9 | :458-461 | step / interval events | pushes, yaw moment |
| 10 | :463-464 | `sim.sense()`; `observation_manager.compute(update_history=True)` -> `obs_{k+1}` | the actor `actions` term now reads whatever `last_action` points at (section 7) |

`reset()` (:356-376) does `_reset_idx(all)`, `write_data_to_sim`, `forward`,
`command_manager.compute(dt=0.0)`, `sense`, `observation_manager.compute(update_history=True)`.
`RslRlVecEnvWrapper.__init__` calls `env.reset()` once (vecenv_wrapper.py:25);
rsl_rl never calls reset again.

Consequence for the TG: at step k, `process_actions` sees phase `phi_k`, the
same phase the policy saw in `obs_k`; the targets it writes are held for the
4 substeps of [t_k, t_k + 0.02); the clock then advances to `phi_{k+1}`.

---------------------------------------------------------------------------

## 2. How a raw action becomes a joint target and a torque today

### 2.1 Our action terms (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py:168-191`)

```python
for leg in ("FL", "FR", "RL", "RR"):                       # :170
    cfg.actions[f"Pos_{leg}"] = JointPositionActionCfg(     # :171-180
        entity_name="robot",
        actuator_names=(f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"),
        scale=DHAV1W_ACTION_SCALE,          # {".*_hip_joint": 0.125, ".*_thigh_joint": 0.25, ".*_calf_joint": 0.25}  (dhav1w_constants.py:181-185)
        use_default_offset=True,
    )
    cfg.actions[f"Vel_{leg}"] = JointVelocityActionCfg(     # :181-191
        entity_name="robot",
        actuator_names=(f"{leg}_wheel_joint",),
        scale=DHAV1W_WHEEL_ACTION_SCALE,    # {".*_wheel_joint": 5.0}  (:187)
        use_default_offset=True,
        clip={".*_wheel_joint": (-DHAV1W_WHEEL_VEL_LIMIT, DHAV1W_WHEEL_VEL_LIMIT)},   # +-45 rad/s (:189, WHEEL_NO_LOAD_SPEED :49)
    )
```

Eight terms, dims `[3,1]*4`, flat order `FL_h, FL_t, FL_c, FL_w, FR_..., RL_..., RR_...`.
`rl_cfg._assert_dhav1w_deploy_contract` (rl_cfg.py:41-63) asserts the term
names, the dims, the flat joint order and `robot.joint_names` at runner start
(`Dhav1wVelocityRunner.__init__`, :67-72).

Entity-local joint ids (probe, `Entity.joint_names`, free joint excluded):
`FL_hip 0, FL_thigh 1, FL_calf 2, FL_wheel 3, FR 4-7, RL 8-11, RR 12-15`.
`find_joints_by_actuator_names` resolves in natural model order regardless of
pattern order (entity.py:527-548); `find_joints(..., preserve_order=True)`
(:517-525) keeps the order you pass.

### 2.2 `BaseAction` / `JointPositionAction` / `JointVelocityAction` (`mjlab/envs/mdp/actions/actions.py`)

Constructor (:49-98): resolves `target_ids` (:53-54), `action_dim = len(target_ids)`
(:58), allocates `_raw_actions` and `_processed_actions` `(num_envs, dim)` (:60-61),
turns a dict `scale`/`offset` into per-env tensors (:63-89), and a `clip` dict into
a `(num_envs, dim, 2)` tensor (:91-98).

```python
def process_actions(self, actions):                       # :154-163
    self._raw_actions[:] = actions
    self._processed_actions = self._raw_actions * self._scale + self._offset
    if self.cfg.clip is not None:
        self._processed_actions = torch.clamp(self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1])

def reset(self, env_ids=None):                            # :165-167
    self._raw_actions[env_ids] = 0.0
```

`JointPositionAction` (:212-224): with `use_default_offset=True` the offset is
`self._entity.data.default_joint_pos[:, self._target_ids].clone()` (:218-219), and

```python
def apply_actions(self):                                  # :221-224
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    target = self._processed_actions - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
```

So, per leg joint j with raw action `a_j`:

    q_target_j = q_default_j + scale_j * a_j - encoder_bias_j       (scale: hip 0.125, thigh 0.25, calf 0.25)

`encoder_bias` is a `(num_envs, 16)` zero tensor (entity.py:789-796); the only
writer is the DR event `mjlab.envs.mdp.dr.joint.encoder_bias` (`mjlab/envs/mdp/dr/joint.py:209-241`),
which **no xterra cfg registers** (the only mention is the comment at
env_cfgs.py:222). It is identically zero in our envs today.

`JointVelocityAction` (:260-272): offset is `default_joint_vel` (zeros, INIT_STATE
`joint_vel={".*": 0.0}` dhav1w_constants.py:138), apply is
`set_joint_velocity_target(self._processed_actions, joint_ids)` (:269-272). So

    w_target = clamp(5.0 * a_w, -45, +45)                             (rad/s)

Both setters only write entity buffers: `Entity.set_joint_position_target`
(entity.py:998-1015) -> `_data.joint_pos_target[env_ids, joint_ids] = position`;
`set_joint_velocity_target` (:1017-1034) -> `_data.joint_vel_target[...]`;
`set_joint_effort_target` (:1036-) -> `joint_effort_target`. The buffers are
`(num_envs, num_joints=16)` (entity.py:748-757) and are zeroed by
`EntityData.clear_state` on reset (data.py:216-225).

### 2.3 From target buffers to torque

`scene.write_data_to_sim()` (scene.py:202-204) -> `Entity.write_data_to_sim`
(entity.py:852-857) -> `_apply_actuator_controls()`. The DHAV-1W actuators are
all `DcMotorActuatorCfg` (dhav1w_constants.py:65-91, delayed leg variants :93-116),
which keep `IdealPdActuator.compute` and are therefore **fused**
(`mjlab/actuator/fused_group.py:59-70`): one gather + control law + `write_ctrl`
per (type, delay-config) group (`apply_controls` :197-223):

```python
pos_target = data.joint_pos_target[:, ids]; vel_target = data.joint_vel_target[:, ids]
effort_target = data.joint_effort_target[:, ids]; pos = data.joint_pos[:, ids]; vel = data.joint_vel[:, ids]
if group.delay_buffer is not None:                     # :210-213
    pos_target, vel_target, effort_target = delay_command(group.delay_buffer, pos_target, vel_target, effort_target)
torques = group.actuator_type.control_law(group.params, ActuatorCmd(...))   # :215-222
data.write_ctrl(torques, group.ctrl_ids)               # :223  -> data.ctrl[env, global_ctrl_ids]  (data.py:191-203)
```

Control law (`mjlab/actuator/pd_actuator.py:21-32`, `mjlab/actuator/dc_actuator.py:25-50,126-135`):

    tau_pd  = kp * (q_target - q) + kd * (w_target - w) + effort_target
    tau     = clamp(tau_pd, min_effort(w), max_effort(w))
    max_effort(w) = min(F,  S * (1 - clamp(w, +-w_lim*(1+F/S)) / w_lim))
    min_effort(w) = max(-F, S * (-1 - clamp(w, ...) / w_lim))

with per-group constants (dhav1w_constants.py):

| group | joints | kp | kd | F = effort_limit | S = saturation | w_lim (no-load) |
|---|---|---|---|---|---|---|
| hip/thigh (:65-73) | `.*_hip_joint`, `.*_thigh_joint` | 40 | 1 | 40 | 40 | 19.0315 |
| knee (:74-82) | `.*_calf_joint` | 40 | 1 | 80 | 80 | 9.51575 |
| wheel (:83-91) | `.*_wheel_joint` | 0 | 0.5 | 14 | 14 | 45 |

Leg path: nobody writes `joint_vel_target` or `joint_effort_target` for leg
joints, so `kd*(0 - w)` is pure damping and the torque is
`clip(40*(q_target - q) - 1*w)`. The actuator **would** accept a feed-forward
velocity/effort on the legs, but the 16-d student cannot emit one, so a TG
teacher must not use those channels either (the label would be unreproducible).

Wheel path: `tau = clip_dc(0.5 * (w_target - w), S=14, w_lim=45, F=14)`, i.e. a
velocity servo with a 0.5 N.m.s/rad gain whose ceiling is `14*(1 - w/45)`:
1.56 N.m left at 40 rad/s, zero at 45, **negative above 45** (forced braking; this
is the "wheels roll out at 3.44 m/s" fact in phase3_env_cfg.py:66-69). The
`<velocity>`-style `clip` on the action term is the only bound on `w_target`
(the fused `<motor>` has no ctrlrange). Passive wheel-joint parameters from the
MJCF class `wheel` (dhav1w.xml:47): `damping=0.03388889`, `armature=0.01`,
`frictionloss=0.2`, `actuatorfrcrange="-14 14"`.

Command delay (training only; `get_dhav1w_robot_cfg(delayed=not play)`,
env_cfgs.py:113): the delayed hip/thigh and knee cfgs have
`delay_min_lag=1, delay_max_lag=4, delay_update_period=0` physics steps
(dhav1w_constants.py:101-103, 113-115) -- leg position targets arrive 5-20 ms
late, resampled every substep; wheels are undelayed (:166). The DelayBuffer is
appended once per substep (`delay_command`, actuator.py:151-177), so the lag is
in substeps, not control steps.

Side finding (probe 2, **inferred** consequence): mjlab does not delete the
MJCF's own `<actuator>` block (dhav1w.xml:225-242). The built model has
`nu = 32`: the 16 XML `<motor>`s (`FL_hip`, ...) plus mjlab's 16 `<motor>`s named
after the joints (`FL_hip_joint`, ...). `write_ctrl` only targets mjlab's 16
(`Actuator.initialize` keeps `_global_ctrl_ids` of its own `_mjs_actuators`,
actuator.py:290-293). The `init_state` keyframe sets `ctrl` for **every** spec
actuator from the default joint angle (entity.py:352-358), so the XML motors'
keyframe ctrl is `[0, 0.65, -1.44, 0, ...]` N.m. Whether `data.ctrl[:, :16]` is
ever reset from the keyframe is not something I checked; if it is, every run
so far has carried a constant 0.65 N.m on the thighs and -1.44 N.m on the
calves. Not a TG-term concern, but worth one `print(env.sim.data.ctrl[0, :16])`
in the running env.

---------------------------------------------------------------------------

## 3. What an action term can read, and when it is current

`EntityData` (`mjlab/entity/data.py`), accessed as `self._entity.data`:

| what | property | line | shape | notes |
|---|---|---|---|---|
| joint angles | `joint_pos` | :363-366 | `(N, 16)` | `qpos[:, joint_q_adr]`, always current (integrated state) |
| joint velocities | `joint_vel` | :373-376 | `(N, 16)` | |
| biased angles | `joint_pos_biased` | :368-371 | | `joint_pos + encoder_bias` |
| default pose | `default_joint_pos` | field :50 | `(N, 16)` | per env (events may randomize it; `events.py:104,296` clone it) |
| soft limits | `soft_joint_pos_limits` | field :55 | `(N, 16, 2)` | factor 0.9 (dhav1w_constants.py:159) |
| root pose | `root_link_pos_w` / `root_link_quat_w` | :447-455 | `(N,3)`/`(N,4)` wxyz | from `xpos/xquat[:, root_body_id]`; needs `sim.forward()` to be current (class docstring :38-41) |
| gravity in base | `projected_gravity_b` | :583-586 | `(N,3)` | `quat_apply_inverse(root_link_quat_w, [0,0,-1])` |
| base lin/ang vel in base | `root_link_lin_vel_b`, `root_link_ang_vel_b` | :594-602 | `(N,3)` | from `cvel` |
| site world positions | `site_pos_w` | :560-563 | `(N, n_sites, 3)` | `site_xpos[:, indexing.site_ids]`; entity-local site order (probe): `base 0, head 1, imu 2, FL_axle 3, FL 4, FR_axle 5, FR 6, RL_axle 7, RL 8, RR_axle 9, RR 10` |
| body world positions | `body_link_pos_w` | :488-491 | `(N, n_bodies, 3)` | local body order: `base 0, FL_hip_link 1, FL_thigh_link 2, FL_calf_link 3, FL_wheel 4, FR_... 5-8, RL_... 9-12, RR_... 13-16` |
| targets | `joint_pos_target`, `joint_vel_target`, `joint_effort_target` | fields :64-66 | `(N,16)` | what `apply_actions` writes |
| encoder bias | `encoder_bias` | field :74 | `(N,16)` | zero in our envs |

Resolution helpers on the entity: `find_joints(names, preserve_order=...)`
(entity.py:517-525), `find_sites(...)` (:561-569), `find_bodies(...)` (:512-515),
all returning `(local_ids: list[int], names: list[str])`.

Currency inside `process_actions` (step k): everything derived (xpos, xquat,
site_xpos, cvel) was refreshed by `sim.forward()` at :454 of step k-1 and is
exact for the state the policy observed. Inside `apply_actions` on substep s>0,
`joint_pos`/`joint_vel` are current but derived quantities lag one substep
(mj_step runs forward before integration; docstring :387-401). Reading
`root_link_quat_w` or `site_pos_w` in `process_actions` is therefore the right
place; a closed-form IK does not need either in `apply_actions`.

Commands: `self._env.command_manager.get_command(name)` returns `term.command`
(command_manager.py:253-254); `get_term(name)` returns the term object (:256-257)
so a TG can read richer state than the published command tensor (e.g. the
clock's `phase`, `freq`, `duty`, `offsets` as in the reverted attempt's
`GaitClockCommand`, `git show stage5c-attempt1:xterra_loco/mjlab/tasks/velocity/mdp/commands.py`).
The twist command is `(N, 3) = [vx, vy, wz]` (`mdp.generated_commands`,
`mjlab/envs/mdp/observations.py:91-94`).

Sensors: `self._env.scene["wheels_ground_contact"].data` is a `ContactData`
(`mjlab/sensor/contact_sensor.py:184-210`) with `found`, `force` (`(N, 4, 3)`
net force per wheel, reduce="netforce", env_cfgs.py:132-144), and, because
`track_air_time=True`, `current_air_time`, `last_air_time`,
`current_contact_time`, `last_contact_time` (`(N, 4)`); histories are per
substep with `history_length=4`.

Math helpers (`mjlab/utils/lab_api/math.py`): `quat_apply` (:629),
`quat_apply_inverse` (:651), `quat_apply_yaw` (:673), `yaw_quat` (:566),
`quat_from_euler_xyz` (:277), `wrap_to_pi` (:104). Base-frame position of a
world point p: `quat_apply_inverse(root_link_quat_w, p - root_link_pos_w)`.

---------------------------------------------------------------------------

## 4. Training / export tooling and what it assumes about `action_dim`

* `RslRlVecEnvWrapper` (vecenv_wrapper.py): `num_actions = total_action_dim` (:21);
  `step` clamps to `+-clip_actions` (:75-76); obs dict forwarded as a
  `TensorDict` (:85). `mjlab/scripts/train.py:148` wraps with
  `clip_actions=cfg.agent.clip_actions` (100.0, rl_cfg.py:165).
* rsl_rl `OnPolicyRunner.__init__` (`rsl_rl/runners/on_policy_runner.py:26-56`)
  builds the algorithm from `env.get_observations()`; PPO builds actor and critic
  with `env.num_actions`. The rollout runs under `torch.inference_mode()`
  (:82) and calls `self.env.step(actions.to(self.env.device))` (:87).
* Obs sets: `RslRlBaseRunnerCfg.obs_groups` default
  `{"actor": ("actor",), "critic": ("critic",)}` (`mjlab/rl/config.py:92-94`);
  the reverted teacher cfg pointed them at `("teacher",)` / `("teacher_critic",)`
  (tag rl_cfg.py, `dhav1w_phase3_teacher_ppo_runner_cfg`).
* `XTerraOnPolicyRunner` (`xterra_loco/mjlab/rl/runner.py`): writes
  `params/deploy.yaml` at construction (:96-106, non-fatal try/except),
  `_num_one_step_obs` = actor group dim / `history_length` (:198-218, must divide),
  `_check_estimator_layout` only when the actor `class_name` contains
  "estimator" (:169-195), `save` also writes `model_<N>_jit.pt` via rsl_rl
  `export_policy_to_jit` (`on_policy_runner.py:168-179`, non-fatal :368-372).
* `dump_deploy_descriptor` (`xterra_loco/deploy/mjlab_writer.py:156-`): iterates
  `cfg.actions.items()` and **skips any term cfg without a `scale` attribute**
  (:200-203); each kept term contributes `kind` (from the cfg class name
  containing "Position"/"Velocity"), `joint_names`, per-joint `scale`,
  `use_default_offset`, `clip` (:205-226); `action_joint_order` is the
  concatenation (:290-293). A `GaitTGActionCfg` without `scale` yields an empty
  `actions` block: harmless for the teacher (never deployed), but the eval suite
  cannot run a teacher checkpoint, and nothing should try.
* `scripts/export_policy_jit.py:50-71`: rebuilds the actor through
  `sim2sim_mujoco_dhav1w._build_torch_policy` (plain MLP `actor_state_dict` or a
  TorchScript file), scripts `actor.mlp` (for ours, `_ExportEstimatorModel`,
  `xterra_loco/mjlab/rl/estimator.py:302-382`: input 360, output 16, estimator,
  mirror maps and wheel feed-forward folded in), checks jit vs eager on random
  input, prints "`<in_dim>`-d input -> 16 actions" (:88). The evaluator's
  `_resolve_action_layout` (`scripts/sim2sim_mujoco_dhav1w.py:432-470`) builds
  `per_joint_scale: float[16]`, `per_joint_kind`, target bounds and
  `action_to_joint: int[16]` from the deploy.yaml `actions` block. **Nothing in
  the student path changes** as long as the student env keeps the eight
  Pos/Vel terms and the 360-d actor group.
* rsl_rl `Distillation.construct_algorithm` (`rsl_rl/algorithms/distillation.py:240-259`)
  builds **both** `student_class(obs, obs_groups, "student", env.num_actions, ...)`
  and `teacher_class(obs, obs_groups, "teacher", env.num_actions, ...)`; the
  storage's `privileged_actions` has the env action shape
  (`rsl_rl/storage/rollout_storage.py:156`); `act` stores the student's
  stochastic action and the teacher's deterministic one (:94-101); `update`
  regresses `loss_fn(student(obs), batch.privileged_actions)` (:137-140);
  `load` with `{"teacher": True}` reads `actor_state_dict` of a PPO checkpoint
  into the teacher (:194-215). The reverted attempt's `MixedDistillation`
  (`git show stage5c-attempt1:xterra_loco/mjlab/rl/distill.py`) adds the
  DAgger beta mix and the estimator loss on top and is reusable as is.

---------------------------------------------------------------------------

## 5. Kinematic facts for the TG and IK (probe results)

From `probe_dhav1w_kinematics.py` (raw MJCF compile, `mj_kinematics`):

* Tree offsets (dhav1w.xml:106-212): hip link at `(+-0.2235, +-0.0535, 0)` from
  `base`; thigh link at `(0, +-0.09815, 0)` from the hip link; calf link at
  `(0, 0, -0.25)` from the thigh link; axle site at `(0, +-0.04596966, -0.22088353)`
  in the calf link (`*_axle` sites, non-spinning, env_cfgs.py:74-76). Joint axes:
  abduction `x` (class `abduction`, range `+-0.8378`, :35), thigh `y` (class `hip`,
  range `-1.7169..2.5758`, :39), calf `y` (class `knee`, range `-2.80..-0.86`, :43).
* Hence per leg: `L1 = 0.25`, `L2 = 0.22088353`, lateral offset from the
  abduction axis to the axle `DY = 0.09815 + 0.04596966 = 0.14411966` (constant,
  along the knee axis), max reach `L1 + L2 = 0.47088`.
* Default pose (INIT_STATE, dhav1w_constants.py:118-139: thigh 0.65 front /
  0.87 rear, calf -1.44 / -1.37528) gives axle positions in the base frame
  `FL (0.22911, 0.19762, -0.35449)`, `FR (0.22911, -0.19762, -0.35449)`,
  `RL (-0.30766, 0.19762, -0.35449)`, `RR (-0.30766, -0.19762, -0.35449)`,
  i.e. sagittal offset from the thigh joint `x = +0.0056` (front) / `-0.0842`
  (rear), `z = -0.3545`; stance height `0.3545 + 0.086 = 0.44049 m`, matching the
  comment at dhav1w_constants.py:123. The axle y of 0.19762 is the
  `half_track = 0.1976` used by the wheel feed-forward (rl_cfg.py:241,263).
* Closed-form FK/IK (base frame, hip offset `o_leg`, side `s = +1` left / `-1` right):

```python
# FK: axle position p from (q_h, q_t, q_c)
px = -L1*sin(q_t) - L2*sin(q_t + q_c)
pz = -L1*cos(q_t) - L2*cos(q_t + q_c)
py = s*DY
p  = o_leg + ( px,  py*cos(q_h) - pz*sin(q_h),  py*sin(q_h) + pz*cos(q_h) )

# IK: (q_h, q_t, q_c) from p, knee branch q_c < 0
x, y, z = p - o_leg
pz  = -sqrt(max(y*y + z*z - DY*DY, eps))          # sagittal drop
q_h = wrap(atan2(z, y) - atan2(pz, s*DY))
c   = clamp((x*x + pz*pz - L1*L1 - L2*L2) / (2*L1*L2), -1, 1)
q_c = -acos(c)
q_t = wrap(atan2(-x, -pz) - atan2(L2*sin(q_c), L1 + L2*cos(q_c)))
```

  Checked on 2000 random poses inside the joint ranges: analytic FK vs MuJoCo
  `site_xpos` max error `2.8e-16 m`; IK round trip max error `4.4e-16 m`. All of
  it is elementwise torch (`atan2`, `acos`, `sqrt`), batched over `(N, 4)` with
  no loops and no Jacobian.

Entity-local ids to hard-wire (verified by probe 2): leg joints
`[[0,1,2],[4,5,6],[8,9,10],[12,13,14]]`, wheels `[3,7,11,15]`, axle sites
`[3,5,7,9]`, root body `0`.

---------------------------------------------------------------------------

## 6. Recommended `GaitTGAction` skeleton

Design rule that drives everything below: **the term's only outputs are
`joint_pos_target` on the 12 leg joints and `joint_vel_target` on the 4 wheels,
and the quantity it exposes for observations/labels is the 16-d raw-equivalent
vector `r16` such that the student's Pos/Vel terms would produce the identical
sim command.** Formally

    r_leg_j   = (q_IK_j + encoder_bias_j - q_default_j) / scale_j      (scale hip 0.125, thigh 0.25, calf 0.25)
    r_wheel_i = w_cmd_i / 5.0                                          (|w_cmd| <= 45  ->  |r_wheel| <= 9)

and `apply_actions` writes `q_IK_j` (= `q_default + scale*r_leg - bias`, the
same expression `JointPositionAction.apply_actions` evaluates) and `w_cmd_i`.

### 6.1 Where the TG math should live

Put the trajectory generator + IK in a **stateless torch module**
`GaitTGDecoder(nn.Module)` (constants as non-persistent buffers), with

    decode(phase_sin_cos[N,8] | phase[N,4], duty[N], freq[N], twist[N,3], residual[N,A]) -> (q12[N,12], w4[N,4], r16[N,16], extras)

and call it from two places: `GaitTGAction.process_actions` (teacher PPO env)
and a `TeacherWithDecoder` actor wrapper in the distillation env (section 7.3).
This is forced by rsl_rl's `Distillation` building the teacher with the
*student env's* `num_actions` (section 4), and it keeps the label definition in
one place. It requires the per-leg phase residual to be **additive and
non-integrated** (`phi_i = frac(phase + offset_i + s_phi * dphi_i)`); an
integrated phase shift would make the decoder stateful and the label would
depend on history the student cannot see **(inferred design constraint)**. If
integration is wanted, put the integrator in the clock command term and feed
its state through the `teacher` obs group.

The clock itself should stay a `CommandTerm` (reuse the reverted
`GaitClockCommand`: `phase`, `freq`, `duty`, `offsets`, `gait_idx`, `on`,
command `[sin,cos x4, duty, f/4]`, phase advanced in place in `_update_command`
by `freq * step_dt`), because (a) it must exist in the student env too (no
action term there), (b) its sin/cos must be in the teacher obs group, and (c)
`command_manager.compute` runs at the right point (table row 8). Its `v_on`
gating (clock zeroed below 3.2 m/s) is a modelling choice: the TG must still
produce a sensible "clock off" output (default pose + pure rolling at hub
speed) so low-speed envs are not undefined.

### 6.2 Cfg dataclass

```python
@dataclass(kw_only=True)
class GaitTGActionCfg(ActionTermCfg):
    entity_name: str = "robot"
    clock_name: str = "gait_clock"            # CommandTerm with .phase/.offsets/.duty/.freq/.on
    twist_name: str = "twist"
    leg_joint_names: tuple[tuple[str, str, str], ...] = tuple(
        (f"{l}_hip_joint", f"{l}_thigh_joint", f"{l}_calf_joint") for l in ("FL", "FR", "RL", "RR"))
    wheel_joint_names: tuple[str, ...] = tuple(f"{l}_wheel_joint" for l in ("FL", "FR", "RL", "RR"))
    axle_site_names: tuple[str, ...] = ("FL_axle", "FR_axle", "RL_axle", "RR_axle")
    # geometry (section 5)
    hip_offsets: tuple[tuple[float, float, float], ...] = ((0.2235, 0.0535, 0.0), (0.2235, -0.0535, 0.0),
                                                           (-0.2235, 0.0535, 0.0), (-0.2235, -0.0535, 0.0))
    l1: float = 0.25
    l2: float = 0.22088353
    dy: float = 0.14411966
    wheel_radius: float = 0.086
    # nominal gait geometry (base frame, relative to the hip offset)
    nominal_x: tuple[float, float, float, float] = (0.0056, 0.0056, -0.0842, -0.0842)   # default-pose sagittal axle offsets
    nominal_z: float = -0.3545                 # axle drop at the default pose (stance height 0.4405 with the wheel)
    swing_height: float = 0.08                 # m above nominal_z at mid swing
    stance_retraction_ratio: float = 0.5       # fraction of v_cmd the stance axle sweeps backward; wheel takes the rest
    # residual layout and scales (A = 4 + 12 + 4 = 20)
    phase_shift_scale: float = 0.1             # cycles per unit residual
    foot_offset_scale: tuple[float, float, float] = (0.05, 0.03, 0.03)   # m per unit residual, base frame xyz
    wheel_offset_scale: float = 5.0            # rad/s per unit residual (same as DHAV1W_WHEEL_ACTION_SCALE)
    # decode to the student's raw units (MUST equal the student terms)
    leg_action_scale: tuple[float, float, float] = (0.125, 0.25, 0.25)
    wheel_action_scale: float = 5.0
    wheel_vel_limit: float = 45.0              # DHAV1W_WHEEL_VEL_LIMIT (clip on the target)
    clamp_to_soft_limits: bool = True

    def build(self, env) -> "GaitTGAction":
        return GaitTGAction(self, env)
```

`action_dim = 20`: `[dphi_FL..RR (4), dp_FL(xyz), dp_FR, dp_RL, dp_RR (12), dw_FL..RR (4)]`.
A 24-d variant adds per-leg swing-height or stride-length scalings; keep the
layout a cfg property so the decoder and the obs/reward code read it from one
place. With `clip_actions=100` and the PPO std cap (`std_range` upper 0.5 at
stage>=2, rl_cfg.py:254-258), residual dims should be O(1) and the scales
above are what make a unit residual physically modest.

### 6.3 The term

```python
class GaitTGAction(ActionTerm):
    cfg: GaitTGActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)                                     # sets self._env, self._entity
        ent, dev, N = self._entity, self.device, self.num_envs
        leg_ids = [ent.find_joints(list(names), preserve_order=True)[0] for names in cfg.leg_joint_names]
        self._leg_ids = torch.tensor(leg_ids, device=dev, dtype=torch.long)            # (4, 3)  -> [[0,1,2],[4,5,6],[8,9,10],[12,13,14]]
        self._leg_ids_flat = self._leg_ids.reshape(-1)                                 # (12,)
        self._wheel_ids = torch.tensor(ent.find_joints(list(cfg.wheel_joint_names), preserve_order=True)[0], device=dev)  # (4,) -> [3,7,11,15]
        self._axle_site_ids = torch.tensor(ent.find_sites(list(cfg.axle_site_names), preserve_order=True)[0], device=dev)  # (4,) -> [3,5,7,9]
        # interleaved 16-slot order: col = 4*leg + {0,1,2,3}
        self._r16_leg_cols = torch.tensor([4*l + k for l in range(4) for k in range(3)], device=dev)
        self._r16_wheel_cols = torch.tensor([4*l + 3 for l in range(4)], device=dev)
        self._decoder = GaitTGDecoder(cfg, device=dev)                                 # stateless; constants only
        self._action_dim = 20
        # persistent buffers: allocate here, write in place later (section 8.1)
        self._raw_actions = torch.zeros(N, self._action_dim, device=dev)
        self._q12 = ent.data.default_joint_pos[:, self._leg_ids_flat].clone()           # (N, 12) true-frame targets
        self._w4 = torch.zeros(N, 4, device=dev)                                        # (N, 4) wheel targets, rad/s
        self._r16 = torch.zeros(N, 16, device=dev)                                      # (N, 16) raw-equivalent label/obs
        self._p_cmd_b = torch.zeros(N, 4, 3, device=dev)                                # commanded axle positions (base frame), for rewards
        self._stance = torch.zeros(N, 4, dtype=torch.bool, device=dev)                  # planned stance mask, for rewards

    @property
    def action_dim(self) -> int: return self._action_dim
    @property
    def raw_action(self) -> torch.Tensor: return self._raw_actions                      # the 20-d residual (mjlab semantics)
    @property
    def decoded_raw16(self) -> torch.Tensor: return self._r16                            # what the student would have output
    @property
    def commanded_axle_pos_b(self) -> torch.Tensor: return self._p_cmd_b
    @property
    def planned_stance(self) -> torch.Tensor: return self._stance

    def process_actions(self, actions: torch.Tensor) -> None:                            # once per control step
        self._raw_actions[:] = actions
        clock = self._env.command_manager.get_term(self.cfg.clock_name)                  # phase (N,), offsets (N,4), duty (N,), freq (N,), on (N,)
        twist = self._env.command_manager.get_command(self.cfg.twist_name)              # (N, 3)
        data = self._entity.data
        q12, w4, r16, p_cmd_b, stance = self._decoder(
            phase=clock.phase, offsets=clock.offsets, duty=clock.duty, freq=clock.freq, on=clock.on,
            twist=twist, residual=actions,
            q_default=data.default_joint_pos[:, self._leg_ids_flat],
            encoder_bias=data.encoder_bias[:, self._leg_ids_flat],
            soft_limits=data.soft_joint_pos_limits[:, self._leg_ids_flat] if self.cfg.clamp_to_soft_limits else None,
        )
        self._q12.copy_(q12); self._w4.copy_(w4); self._r16.copy_(r16)
        self._p_cmd_b.copy_(p_cmd_b); self._stance.copy_(stance)

    def apply_actions(self) -> None:                                                    # once per physics substep, pure write
        bias = self._entity.data.encoder_bias[:, self._leg_ids_flat]
        self._entity.set_joint_position_target(self._q12 - bias, joint_ids=self._leg_ids_flat)
        self._entity.set_joint_velocity_target(self._w4, joint_ids=self._wheel_ids)

    def reset(self, env_ids=None) -> None:                                               # called from ActionManager.reset BEFORE commands resample
        if env_ids is None: env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._r16[env_ids] = 0.0                                                         # mirrors ActionManager zeroing `action` for reset envs
        self._q12[env_ids] = self._entity.data.default_joint_pos[env_ids][:, self._leg_ids_flat] if isinstance(env_ids, torch.Tensor) \
                             else self._entity.data.default_joint_pos[:, self._leg_ids_flat]
        self._w4[env_ids] = 0.0
        self._p_cmd_b[env_ids] = 0.0
        self._stance[env_ids] = True
```

`GaitTGDecoder.forward` (all `(N,4)` elementwise, then IK, then decode) --
proposed nominal TG, **(inferred)** from the paper summary in the task text and
the stage-5 physics notes, not from mjlab:

1. `phi_i = frac(phase + offset_i + s_phi * dphi_i)`; stance fraction
   `beta = 1 - duty` (the reverted clock's `duty` is the *swing* fraction;
   `planned_stance = phi_i < 1 - duty`). `stance_i = phi_i < beta`.
2. Per-leg commanded ground speed (skid-steer, base frame):
   `v_i = (vx - wz*y_i, vy + wz*x_i)` with `(x_i, y_i)` the nominal axle position.
3. Stride along the leg's ground-velocity direction, per cycle
   `L_i = |v_i| * beta / freq` (what the body travels during one stance).
   Stance: axle sweeps backward relative to the hip
   `x_i(phi) = x_nom + r_s * L_i * (0.5 - phi/beta)` with `r_s = stance_retraction_ratio`
   (the remaining `(1 - r_s)` of the ground speed is rolled by the wheel);
   `z = nominal_z`. Swing (`s = (phi - beta)/(1 - beta)`): `x` returns from
   `x_nom - r_s L_i/2` to `x_nom + r_s L_i/2` with a smooth profile,
   `z = nominal_z + swing_height * sin(pi s)`.
4. Wheel hub speed: in stance `w_i = ((1 - r_s) * |v_i| ) / R`, in swing the same
   (or a retouch-matched value); clamp to `+-wheel_vel_limit`, then
   `w_cmd_i = clamp(w_i + s_w * dw_i, -45, 45)`. Numbers: at `v_cmd = 5 m/s`,
   `R = 0.086`, the practical wheel ceiling 40 rad/s = 3.44 m/s means
   `r_s >= 1 - 3.44/5 = 0.31` before the wheel target saturates; `r_s = 0.5`
   leaves the wheel at 29 rad/s with torque headroom.
5. `p_cmd_i = (x_i, y_nom_i, z_i) + s_p * dp_i + hip_offset_i`, clamp the
   planar reach to `L1 + L2 - 1e-3`, IK (section 5), clamp to the soft limits.
6. `r16` as defined at the top of section 6; `q12`, `w4` as the sim targets.
7. Clock off (`~on`): `phi` irrelevant, `x = x_nom`, `z = nominal_z`, wheel at
   `|v_i|/R`, residuals still applied -> the TG degrades to "the stage-5 default
   pose plus skid-steer rolling".

What the term stores per step and who reads it:

| buffer | shape | readers |
|---|---|---|
| `_raw_actions` (20) | `(N,20)` | `raw_action` -> `mdp.last_action(action_name=...)`, viewer; `ActionManager.action` holds the same values for reward terms |
| `_r16` | `(N,16)` | the actor group's `actions` term in the teacher env; distillation label (via the decoder, section 7.3) |
| `_q12`, `_w4` | `(N,12)`, `(N,4)` | `apply_actions`; tracking rewards (`|q - q12|`) |
| `_p_cmd_b`, `_stance` | `(N,4,3)`, `(N,4)` | TG-tracking reward (axle site vs commanded position, base frame), swing/stance contact rewards keyed on the planned mask |

---------------------------------------------------------------------------

## 7. Keeping the 16-d student contract and the actor group intact

### 7.1 What `actions` in the actor group contains if nothing is done

`cfg.observations["actor"].terms["actions"] = ObservationTermCfg(func=mdp.last_action)`
(env_cfgs.py:232) with no params, and

```python
def last_action(env, action_name=None):              # mjlab/envs/mdp/observations.py:80-83
    if action_name is None:
        return env.action_manager.action             # the FULL raw policy vector
    return env.action_manager.get_term(action_name).raw_action
```

In a teacher env whose only action term is 20-wide, the actor frame becomes
`3+3+3+16+16+20+3 = 64` and the group `384`, the critic widens too,
`XTerraOnPolicyRunner._num_one_step_obs` reports 64, and any widened-9799
initialisation or later student reuse of the group is off by 4 columns per
frame. The obs manager sizes terms by calling the function once at
construction (observation_manager.py:446), so this happens silently at startup.

### 7.2 The minimal change: re-point the `actions` term, keep the layout

The group layout -- term names, order, per-term `clip=(-100,100)`
(env_cfgs.py:291-293), `noise=None` on `actions`, `history_length=6`
(env_cfgs.py:240) -- stays byte-for-byte what `estimator.ACTOR_TERMS`
(`xterra_loco/mjlab/rl/estimator.py:80-88`: command 3, base_ang_vel 3,
projected_gravity 3, joint_pos 16, joint_vel 16, actions 16, pose_commands 3)
pins. Only the callable behind `actions` changes, in the **teacher env cfg**
(a `dataclasses.replace` on the term, as the reverted
`dhav1w_phase3_teacher_env_cfg` already did for its `teacher` group):

Option A (new obs function, recommended):

```python
# xterra_loco/mjlab/tasks/velocity/mdp/observations.py
def decoded_joint_targets(env, action_name: str = "gait_tg") -> torch.Tensor:
    """16-d raw-equivalent of the TG term's decoded targets (what a 16-d policy would have emitted)."""
    return env.action_manager.get_term(action_name).decoded_raw16

# teacher env cfg
actor.terms["actions"] = dataclasses.replace(actor.terms["actions"], func=xo.decoded_joint_targets, params={"action_name": "gait_tg"})
```

Option B (no new function): keep `func=mdp.last_action`, set
`params={"action_name": "gait_tg"}`, and have `GaitTGAction.raw_action` return
`_r16` instead of the 20-d residual. Smaller diff, but it bends mjlab's
`raw_action` semantics (the viewer and `get_active_iterable_terms` still show
the 20-d slice of `ActionManager.action`, so nothing breaks), and a reader of
the cfg cannot tell the term is not the raw action. A is clearer.

Do the same replacement on the critic group's `actions` term (env_cfgs.py:260)
in the teacher env so the teacher critic layout equals "stage-5 critic +
clock" and a widened-9799 critic init stays possible; the critic is privileged,
so this is a convenience, not a contract.

Add a startup assert in the teacher runner: `observation_manager.group_obs_term_dim["actor"]`
summed equals 360 and the term list equals `[n for n, _ in ACTOR_TERMS]`
(the existing `_check_estimator_layout`, runner.py:169-195, does this check but
only when the actor class name contains "estimator"; call it unconditionally
for the teacher with `{"actor": {"class_name": "estimator"}}` or factor the
check out).

Reset consistency: `ActionManager.reset` zeroes `action[env_ids]`
(action_manager.py:146) so a reset env's first `actions` frame is 0 in the
student env; `GaitTGAction.reset` must zero `_r16[env_ids]` for the same reason
(section 6.3), and the history buffer then backfills all 6 frames with that
first post-reset frame (`circular_buffer.py:210-216`).

### 7.3 Distillation: labels are the post-IK targets, env is the student env

Because `Distillation` builds the teacher with `env.num_actions` (section 4),
run DAgger in the **student env**: stage-5 env + `gait_clock` command +
`teacher` obs group, with the stock eight Pos/Vel terms (so
`_assert_dhav1w_deploy_contract` passes and deploy.yaml is the student's).
The teacher there is a wrapper

```python
class TeacherWithDecoder(MLPModel):              # same class as the PPO teacher actor, same state_dict keys
    def __init__(self, obs, obs_groups, obs_set, output_dim, *, residual_dim=20, decoder_cfg=..., **kw):
        super().__init__(obs, obs_groups, obs_set, residual_dim, **kw)     # the MLP still emits the 20-d residual
        self.decoder = GaitTGDecoder(decoder_cfg)                          # buffers registered persistent=False
    def forward(self, obs, **kw):
        res = super().forward(obs, **kw)                                   # deterministic mean in Distillation.act
        clock, twist = split_from_teacher_obs(obs)                         # sin/cos x4, duty, f/4 and the twist are in the teacher group
        return self.decoder.from_obs(clock, twist, res)[2]                 # -> r16
```

so `Distillation.act` (distillation.py:94-101) stores `privileged_actions =
r16` and the student (`EstimatorMLPModel`, 360 -> 16) regresses it with the
stock MSE (:140). `load(..., {"teacher": True})` reads the PPO teacher's
`actor_state_dict`; with the decoder's buffers non-persistent the keys match.
The label equals the teacher env's command by construction:
student env `Pos_*` -> `q_default + scale*r_leg - bias = q_IK`,
`Vel_*` -> `clamp(5*r_wheel, +-45) = w_cmd`. The `MixedDistillation` beta mix
(teacher drives the env early) works unchanged because both actions are 16-d
raw vectors, and the executed one lands in `ActionManager.action`, i.e. in the
student's next `actions` frame, exactly as on the robot.

The phase the decoder uses for the label must be the phase in the teacher
obs (the one the clock published at row 8 of the previous step), which is
also the phase `GaitTGAction.process_actions` used in the teacher env -- the
two code paths see the same `phi_k`.

### 7.4 Runner / registration consequences

* Teacher task: `cfg.actions = {"gait_tg": GaitTGActionCfg(...)}`; runner must
  **not** be `Dhav1wVelocityRunner` (its assert wants eight Pos/Vel terms,
  rl_cfg.py:47-52); subclass `XTerraOnPolicyRunner` directly and assert the
  actor-group layout and the teacher-group layout instead. `clip_actions=100`
  stays (the residual scales keep the useful range far inside it).
* Student task: `Dhav1wStudentRunner`-style subclass of the reverted
  `XTerraDistillationRunner` (asserts the deploy contract + teacher layout),
  `obs_groups={"student": ("actor",), "teacher": ("teacher",)}`.
* Reward terms that index the raw action vector by the 16-slot layout must be
  dropped or re-pointed in the teacher env: `xr.stance_symmetry` slices
  `a[:, 0:3], a[:, 4:7], a[:, 8:11], a[:, 12:15]` (rewards.py:703-705) and would
  read residual columns; mjlab `action_rate_l2` / `action_smoothness`
  (`mjlab/envs/mdp/rewards.py:62-77`) and `gpr.joint_torque_rate`-style terms
  are layout-agnostic and will penalise residual rate (reasonable, re-weight;
  the stage-5 cfg speed-relaxes `action_rate` and `smoothness`,
  phase3_env_cfg.py:435-439).

---------------------------------------------------------------------------

## 8. Pitfalls

1. **Inference mode.** The rsl_rl rollout, including `env.step`, runs under
   `torch.inference_mode()` (`on_policy_runner.py:82-87`). A tensor *created*
   there is an inference tensor; if a term rebinds an attribute to one
   (`self._r16 = torch.cat(...)`), any later in-place write outside inference
   mode (`env.reset()` from a play script, a `set_fixed`-style helper, pytest)
   raises `RuntimeError: Inplace update to inference tensor outside InferenceMode`.
   The reverted clock hit exactly this (its `_update_command` comment). Rule:
   allocate every persistent buffer in `__init__` and write with `[:] =`,
   `copy_`, `add_`, `remainder_`; temporaries inside `process_actions` are fine.
   `BaseAction.process_actions` rebinding `_processed_actions` each step is
   harmless only because nothing writes into it in place.
2. **Reset ordering and `env_ids` type.** `term.reset` runs inside `_reset_idx`
   before `command_manager.reset` (env :569 vs :581): do not read the clock in
   `reset`, only zero buffers. `env_ids` is a tensor from `_reset_idx` and
   `slice(None)` from `reset(None)`; `buf[env_ids] = c` works for both, but
   2-D gathers like `default_joint_pos[env_ids][:, cols]` need the tensor form
   (see 6.3). Obs history buffers are zeroed for those envs and backfilled with
   the first post-reset frame on the next append (circular_buffer.py:177-216).
3. **Decimation.** `apply_actions` runs 4x per step (env :421-423) and must be
   a pure write of what `process_actions` computed; integrating or sampling
   anything there runs 4x too fast. Per-substep interpolation of the TG
   target is possible (a substep counter reset in `process_actions`) but the
   student can only reproduce one target per 20 ms, so the label would then
   differ from the executed command -- do not.
4. **Clock timing.** The phase used at step k is `phi_k` (advanced at :456 of the
   previous step, after physics); the TG target is held for `[t_k, t_k+0.02)`.
   Using `phi_k + f*dt/2` for the nominal would halve the sampling lag, but the
   label/obs must then use the same convention in both code paths.
5. **Device.** `self.device` is a string; build constants with
   `torch.tensor(..., device=self.device)`; actions arrive on the env device
   already (`actions.to(self.env.device)` in the runner, `action.to(self.device)`
   at env :419 and again in `process_action` :169); avoid `.item()`/`.cpu()`
   per step.
6. **Term sizing at construction.** The observation manager calls every obs
   function once in `_prepare_terms` (:446) right after the action manager is
   built (env :320-322): `decoded_raw16` must exist and be `(N,16)` after
   `__init__`, before any `process_actions`.
7. **Feed-forward channels.** The actuator honours `joint_vel_target` and
   `joint_effort_target` on the legs (`pd_torque`, pd_actuator.py:29-31), but
   the 16-d student cannot set them; the TG term must leave them at zero.
8. **Encoder bias.** Zero today (no cfg registers the DR event), but keep the
   `- encoder_bias` in `apply_actions` and the `+ encoder_bias` in `r16` so the
   label stays exact if it is enabled.
9. **Command delay on legs.** Training uses 1-4 substep delays on the leg
   position targets (dhav1w_constants.py:101-103,113-115); the TG's swing
   profile arrives 5-20 ms late; play/eval is undelayed (env_cfgs.py:113).
10. **Wheel target clip and saturation.** `|w_cmd| <= 45` rad/s by the term; the
    motor ceiling is `14*(1 - w/45)` so above 40 rad/s there is < 1.6 N.m and
    above 45 the clip forces braking (section 2.3). Choose
    `stance_retraction_ratio` so the stance hub speed stays <= ~40.
11. **Deploy writer and jit export.** `dump_deploy_descriptor` skips a cfg
    without `scale` (mjlab_writer.py:200-203); the teacher's `deploy.yaml` will
    have an empty `actions` block and `_export_jit` will script the 377 -> 20
    teacher MLP. Both are non-fatal (runner.py:97-106, 368-372); just never feed
    a teacher checkpoint to the eval suite.
12. **Soft limits / reach.** Clamp IK outputs to `data.soft_joint_pos_limits`
    (factor 0.9) and the planar reach to `L1+L2-eps`; an `acos` of an out-of-range
    cosine is NaN and `check_nan` aborts the run (`on_policy_runner.py:90`)
    -- the xterra `obs_guard` only sanitises observations, not targets.
13. **Raw-action rewards and the mirror maps.** Section 7.4 lists the reward
    terms that read `ActionManager.action`. The estimator's `mirror_maps`
    (estimator.py) assume the 16-d action layout -- they apply to the student
    only; the teacher (if mirrored) needs residual-layout maps: swap FL<->FR,
    RL<->RR, negate `dp_y` and the hip-related sign conventions, swap wheel
    columns.
14. **Terrain frame.** The TG above is in the base frame; on slopes or under
    pitch the "nominal_z" plane tilts with the body. A yaw-only frame
    (`quat_apply_yaw` / `yaw_quat`) with `projected_gravity_b` would keep
    swing heights gravity-aligned; design choice, both are one line.

---------------------------------------------------------------------------

## 9. Open questions for the design step

* Residual phase shift: additive (stateless decoder, recommended here) vs the
  paper's exact definition -- check 2601.10723 section on the policy outputs
  before fixing `phase_shift_scale` semantics.
* Whether the XML `<motor>`s' keyframe ctrl is ever applied (section 2.3 side
  finding) -- one print in a running env settles it.
* Stance retraction ratio and swing profile shape; whether the wheel target in
  swing should pre-spin to the touchdown ground speed.
* Whether the teacher critic should read `teacher_critic` (critic + clock) as
  in the reverted attempt; nothing in mjlab constrains it.

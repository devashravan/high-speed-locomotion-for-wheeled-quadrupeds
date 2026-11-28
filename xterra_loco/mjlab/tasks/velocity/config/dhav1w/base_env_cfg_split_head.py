"""dhav1w base env for the split-head ladder
(``phaseN_env_cfg_split_head.py``).

The env side of ``SplitHeadActor`` (``rl/split_head.py``,
``split_head_rl_cfg.py``): a leg head and a wheel head, the forward command
split between them. Stage 1 locks the wheels and teaches the legs to walk and
run; stage 2 unlocks them, and the wheels carry the command up to the split
cap while the legs add the rest.

Standalone on purpose: nothing is imported from the ``*_split_vpies`` ladder,
even where the two are the same today, so either can change without moving
the other.

Builds on :func:`.phase1_env_cfg.dhav1w_phase1_env_cfg` for its deploy
contract: actions, the 60-value actor frame (incl. ``pose_commands``) and the
critic layout are inherited unchanged. Not registered as a task: every stage
builds on it and warm-starts from the one before, so everything that must stay
identical across the ladder lives here (sensors, observations and label
groups, terrain columns, command terms, terminations, the core rewards, the
curriculum mechanism). What a stage teaches lives in the stage files: command
ranges, events (randomisation, the wheel lock), extra rewards and curriculum
settings.

Simulation
  - 25 s episodes (3-4 commands each). The 100 m from the tile centre to
    its edge holds a straight run at Phase 1's 3.5 m/s cap (87 m); in
    Phase 3, at-cap commands held at 6.5 m/s with a yaw command under
    ~0.13 rad/s (~2 % of the fleet) run 100-160 m into the neighbouring
    tile (the same column one row up or down) or onto the border.
Scene
  - The evaluator's contact (``EVAL_COLLISION``, copied from the MJCF that
    sim2sim and xTerra's evaluator load): condim-6 wheels with rolling
    resistance, condim-3 body geoms, self-collisions on.
  - Sensors: phase1's (``wheels_ground_contact``, ``terrain_scan``,
    ``foot_terrain_patch``, ``trunk_ground_touch``) plus ``base_clearance``
    (height above terrain), ``leg_terrain_contact`` and ``self_contact``.
  - Terrain: 200 x 200 m tiles, 20 rows, a 60 m border, three columns from
    the start, in this order, 0.35 / 0.35 / 0.30 (the problem statement: flat and
    uneven ground, obstacles up to ~10 cm):
      ``flat``.
      ``uneven``: a random height every 0.4 m, interpolated onto the 0.2 m
      grid (``HfBumpsTerrainCfg``), drawn from a 1 -> 10 cm range by row
      (the spline overshoots: a tile's peak-to-trough is 2 cm on row 0,
      ~16 cm on the top row), so each wheel stands at its own height (the
      wheels of a pair differ by 7 cm, front-rear by 8 cm, p95, on the top
      row). It replaced Perlin swells ~8 m long, under which the wheels of a
      pair differed by < 1 cm.
      ``blocks``: separate box blocks, 5 -> 15 cm, 100 -> 240 in the central
      30 x 30 m (0.6x the density of the 18 x 18 m layout), sides 0.3-0.8 m,
      0.6 m apart. They catch one wheel at a time.
    Every terrain box geom is checked in every env each physics step, so the
    obstacles are laid out for encounters per geom (~3400 blocks over all
    rows; the split VPIES layout had ~2000 blocks + ~370 hurdle bars).
    The grid is centred on the world origin and the far rows sit ~2.1 km
    out, where float32 positions resolve to ~0.24 mm: keep the tiles from
    growing much further. Every
    stage trains on the same columns, so column ids and the critic's terrain
    distribution never change across a warm start.
Commands
  - twist: forward cap owned by the curriculum, one per terrain column
    (starts at 0.5 m/s), blocks capped at 1.2 m/s (also ||cmd_xy||); lateral
    and yaw 0 until a stage sets them; new command every 7.5-8.5 s; the speed
    check waits 1 s after each new command. 8 % standing; the rest draw a
    command mode per command (``_COMMAND_MODE_SHARES``): vx only, vx + yaw,
    vx + lateral or all three (the stage's axis-only lane, pure lateral or
    pure yaw, comes on top), so most at-cap running is straight.
  - base_pose: pinned to the nominal stance, height measured above terrain.
  - The split (and stage 2's wheel feed-forward) reads the ``command`` term
    of the actor history raw: m/s and rad/s, no noise, no scale (as
    ``env_cfgs.py`` builds it). Keep it that way.
Observations
  - Actor: phase1's terms, history = the model's ``history`` (20), read
    from ``dhav1w_split_head_softlock_ppo_runner_cfg`` so the two cannot drift (the
    runner also checks it at startup).
  - Critic: phase1's, plus ``heading_error`` (heading_hold's signed error,
    clipped to 1 rad) as the last term.
  - Training-only labels of the leg estimator: ``leg_est_target`` (vx - R x
    mean speed of the grounded wheels, vy, height above terrain minus the
    nominal, terrain-relative gravity x/y) and ``wheel_contact_target`` (1 / 0
    per wheel, FL FR RL RR).
Terminations (all of them, final for the ladder)
  - ``time_out``, ``base_contact`` (trunk touches the ground),
    ``bad_root_state`` (20 rad/s, 12 m/s: above the 5.5 m/s top command),
    ``fell_over`` (70 deg, the hardware's stop), ``self_collision`` (a leg
    pressing on the trunk or another leg > 10 N at any substep: the problem
    statement rules self collisions out like falls, and a penalty alone can
    be traded for speed). All but ``time_out`` pay the -200 failure penalty;
    the curriculum's ``fall_terms`` are ``fell_over``, ``base_contact`` and
    ``self_collision`` (it ends an episode on hardware and in the evaluator
    like a fall). The ``self_contact`` sensor counts a leg touching the
    trunk, another leg, or a non-adjacent part of itself.
Events
  - Resets only (``reset_base``, ``reset_robot_joints``). Stages add
    friction, encoder bias, payload, pushes and (stage 1) the wheel lock.
Rewards (the core set, fixed for the ladder; see ``_base_split_head_rewards``)
  - phase1's tracking, stability, smoothness and standing terms and weights,
    with ``base_height`` above terrain, terrain-relative orientation and the
    speed kernels' ``std_max`` tied to ``target``; linear lateral and yaw
    terms; ``heading_hold``.
  - Safety: ``termination``, ``self_collision``, ``leg_contact``,
    ``joint_pos_limits`` (legs; stage 1 steps from the start).
  - ``wheel_action_rate`` / ``wheel_action_smoothness``: 0 in stage 1 (the
    wheel actions are 0), kept so stage 2's critic sees the same set.
  - Stages add gait, stroke, energy and wheel shaping on top, and change the
    speed target with ``with_speed_target``.
Curriculum
  - ``speed_terrain_levels``: ``column_speed_and_terrain_levels``. One
    forward cap per column, +-0.1 m/s on tracking error and falls, at most
    once per 625 steps (half an episode) per column; ceiling =
    ``target`` x column fraction (flat 1.0, uneven 0.8; blocks 1.2 m/s
    whatever the target). Rows (all but flat) promote once
    the column's cap is at its ceiling and the episode had no real fall and
    covered >= 90 % of the commanded distance (65 % on blocks, where every
    obstacle costs a stall and a step); down on a real fall or
    < 40 %, and on every episode end while the cap is below the promotion
    bar (``demote_below_row_bar``).
"""

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import BoxFlatTerrainCfg, TerrainGeneratorCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS, EVAL_COLLISION
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    column_speed_and_terrain_levels,
)
from xterra_loco.mjlab.terrains import (
    BoxScatteredBlocksTerrainCfg,
    HfBumpsTerrainCfg,
)

from .env_cfgs import (
    LEG_JOINT_NAMES,
    POS_ACTION_TERMS,
    VEL_ACTION_TERMS,
    WHEEL_JOINT_NAMES,
)
from .phase1_env_cfg import dhav1w_phase1_env_cfg
from .split_head_rl_cfg import dhav1w_split_head_softlock_ppo_runner_cfg

_EPISODE_LENGTH_S = 25.0

# ---- terrain ----
_TILE_M = 200.0
_NUM_ROWS = 20
_BORDER_M = 60.0  # m flat ring around the grid: long runs leave their tile
_HF_SCALE = 0.2  # m per heightfield cell; >= 0.2 keeps contacts in budget
_PROPORTIONS = {"flat": 0.35, "uneven": 0.35, "blocks": 0.30}
# Uneven: a height every 0.4 m, interpolated onto the 0.2 m grid; drawn from
# 1 -> 10 cm by row (spline overshoot: ~16 cm peak-to-trough per top-row
# tile). Wheel-to-wheel height differences reach 7-8 cm (p95) on the top row
# (Perlin at 15 cm: < 1 cm).
_UNEVEN_HEIGHT = (0.0, 0.10)  # m, sampled height range at the top row
_UNEVEN_POINT_SPACING = 0.4  # m
_UNEVEN_STEP = 0.005  # m height quantisation
# Every terrain box geom is checked in every env each physics step (the
# broadphase runs over the whole terrain), so obstacles are laid out for
# encounters per geom. Blocks catch one wheel at a time.
_BLOCK_HEIGHT = (0.05, 0.15)  # m, row 0 -> top row; each block U[0.6, 1] x this
_BLOCK_COUNT = (100, 240)  # blocks inside the placement square, row 0 -> top row
_BLOCK_SIZE = (0.3, 0.8)  # m block side, x and y drawn independently
_BLOCK_GAP = 0.6  # m flat ground between blocks (no impassable clusters)
_BLOCKS_MAX_RADIUS = 15.0  # m half-side of the placement square
_BLOCKS_MAX_TRIES = 8000

# The actor model's history: the env must hand it exactly this many frames.
_ACTOR_HISTORY = dhav1w_split_head_softlock_ppo_runner_cfg().actor.history

# ---- commands and curriculum ----
_TWIST_RESAMPLE_S = (7.5, 8.5)
# Policy steps between two changes of a column's cap: half a 25 s episode at
# 50 Hz (~26 iterations). A phase that changes the episode length sets its own.
_CAP_COOLDOWN_STEPS = 625
_SETTLE_S = 1.0
_X_MIN = 0.5
_TARGET = 2.5  # flat ceiling; stage 1 keeps it, stage 2 raises it
_X_REVERSE = 1.0
_STANDING_ENVS = 0.08
# Command modes of the non-standing envs outside the axis-only lane (a stage
# sets that lane; at 12 % of the non-standing envs these make 40 / 25 / 15 / 8 %).
_COMMAND_MODE_SHARES = {"x": 0.455, "x_yaw": 0.284, "x_y": 0.170, "all": 0.091}
_COLUMN_FRACS = {"flat": 1.0, "uneven": 0.8}  # obstacle columns: cap / target
# Obstacle columns: fixed forward ceiling and max ||cmd_xy|| [m/s], and a lower
# promotion ratio (every obstacle costs a stall and a step).
_OBSTACLE_SPEED_CAPS = {"blocks": 1.2}
_OBSTACLE_PROMOTE_RATIO = 0.65

# ---- terminations ----
_FALL_ANGLE_DEG = 70.0
_MAX_LIN_VEL = 12.0  # m/s, bad_root_state; must stay above the top command
_SELF_CONTACT_FORCE = 10.0  # N, as the self_collision penalty
_OBS_CLIP = (-100.0, 100.0)  # repo-wide obs bound, see env_cfgs.py
_HEADING_ERR_CLIP = 1.0  # rad, critic's heading_error term
_LEGS = ("FL", "FR", "RL", "RR")

# Per-command tracking std = clip(k * |cmd|, std_min, std_max). std_max must be
# k * the top commanded speed, or the kernel goes flat above it and standing
# still wins. ``with_speed_target`` keeps it tied.
_TRACK_K = 0.4
_TRACK_STD_MIN = 0.1
_SPEED_STD_TERMS = ("track_lin_vel_x", "track_avg_lin_vel_xy")
# The ladder's full lateral / yaw envelope, so the y and yaw kernels stay
# fixed across stages. std_min keeps zero commands (no drift, no spin) tight.
_Y_MAX = 1.0  # m/s
_WZ_MAX = 2.0  # rad/s
# Per-step weight x dt (scale_rewards_by_dt): -200 is -4 once per real
# termination, about 1 s of full tracking reward.
_TERMINATION_WEIGHT = -200.0
_JOINT_POS_LIMITS_WEIGHT = -1.0


def _base_split_head_rewards(target: float) -> dict[str, RewardTermCfg]:
    """Core reward set shared by every stage of the ladder.

    phase1's weights, with: ``base_height`` measured above terrain
    (``base_clearance``), ``flat_orientation`` relative to the terrain plane,
    the x / averaged-xy kernels' ``std_max`` tied to ``target``, the y / yaw
    kernels sized for the full +-1 m/s / +-2 rad/s envelope plus linear y and
    yaw terms, ``heading_hold`` (heading drift on straight commands), and four
    safety terms (termination, self-collision, leg-terrain contact, leg joint
    limits). Stages add their own terms on top and should leave these weights
    alone: the warm-started critic learned them.
    """
    R = RewardTermCfg
    std_top = _TRACK_K * float(target)

    def percmd(std_max: float) -> dict:
        return {"command_name": "twist", "k": _TRACK_K, "std_min": _TRACK_STD_MIN,
                "std_max": std_max}

    return {
        # ---- tracking ----
        "track_lin_vel_x": R(
            func=xr.track_lin_vel_x_percmd_exp, weight=1.0, params=percmd(std_top),
        ),
        "track_lin_vel_x_lin": R(
            func=xr.track_lin_vel_x_lin,
            weight=0.3,
            params={"command_name": "twist", "scale": 5.0},
        ),
        "track_lin_vel_y": R(
            func=xr.track_lin_vel_y_percmd_exp, weight=1.0, params=percmd(_TRACK_K * _Y_MAX),
        ),
        "track_lin_vel_y_lin": R(
            func=xr.track_lin_vel_y_lin,
            weight=1.0,
            params={"command_name": "twist", "scale": 2.5},
        ),
        "track_avg_lin_vel_xy": R(
            func=xr.track_avg_lin_vel_xy_percmd_exp,
            weight=0.5,
            params={**percmd(std_top), "window_s": 1.0},
        ),
        "track_ang_vel_z": R(
            func=xr.track_ang_vel_z_percmd_exp, weight=1.0, params=percmd(_TRACK_K * _WZ_MAX),
        ),
        # Linear yaw term: gradient at errors the exp kernel has flattened.
        "track_ang_vel_z_lin": R(
            func=xr.track_ang_vel_z_lin,
            weight=1.0,
            params={"command_name": "twist", "scale": _WZ_MAX},
        ),
        # Heading drift on (near-)straight commands (|wz_cmd| <= 0.35). The yaw
        # kernels only see the rate, so a small steady bias integrates into a
        # large heading error.
        "heading_hold": R(func=xr.heading_hold, weight=-0.5, params={"command_name": "twist"}),
        # ---- body stability ----
        "lin_vel_z": R(func=gpr.lin_vel_z_l2, weight=-2.0, params={}),
        "ang_vel_xy": R(func=gpr.ang_vel_xy_l2, weight=-0.05, params={}),
        "flat_orientation": R(
            func=xr.orientation_command_terrain_relative,
            weight=-2.5,
            params={
                "command_name": "base_pose",
                "sensor_names": ("terrain_scan",),
                "max_slope_deg": 40.0,
            },
        ),
        "base_height": R(
            func=xr.base_height_command,
            weight=-5.0,
            params={"command_name": "base_pose", "height_sensor_name": "base_clearance"},
        ),
        # ---- smoothness and effort ----
        "joint_torques": R(
            func=gpr.joint_torques_l2,
            weight=-2.0e-5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
        ),
        "action_rate": R(
            func=xr.action_rate_l2_term,
            weight=-0.08,
            params={"action_term_names": POS_ACTION_TERMS},
        ),
        "smoothness": R(
            func=xr.smoothness_term,
            weight=-0.04,
            params={"action_term_names": POS_ACTION_TERMS},
        ),
        # Full wheel action (feed-forward included in stage 2); 0 in stage 1.
        "wheel_action_rate": R(
            func=xr.action_rate_l2_term,
            weight=-0.01,
            params={"action_term_names": VEL_ACTION_TERMS},
        ),
        "wheel_action_smoothness": R(
            func=xr.smoothness_term,
            weight=-0.005,
            params={"action_term_names": VEL_ACTION_TERMS},
        ),
        # ---- standing (rel_standing_envs) ----
        "stand_still": R(
            func=gpr.stand_still,
            weight=-0.5,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "velocity_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
            },
        ),
        "no_command_motion": R(
            func=xr.no_command_base_velocity,
            weight=-5e-3,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            },
        ),
        # ---- safety ----
        # Real terminations only (time-outs excluded): without it a negative
        # per-step total makes falling early pay.
        "termination": R(func=envs_mdp.is_terminated, weight=_TERMINATION_WEIGHT, params={}),
        # Substeps with a leg pressing on the robot > 10 N.
        "self_collision": R(
            func=mjlab_mdp.self_collision_cost,
            weight=-1.0,
            params={"sensor_name": "self_contact", "force_threshold": _SELF_CONTACT_FORCE},
        ),
        # Hip / thigh / calf on the ground (only the wheels should touch it).
        "leg_contact": R(
            func=gpr.undesired_contacts,
            weight=-1.0,
            params={"sensor_name": "leg_terrain_contact", "threshold": 1.0},
        ),
        # Leg joints near their soft limits: stage 1 steps from the start.
        "joint_pos_limits": R(
            func=gpr.joint_pos_limits,
            weight=_JOINT_POS_LIMITS_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
        ),
    }


_SPLIT_HEAD_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(_TILE_M, _TILE_M),
    border_width=_BORDER_M,
    num_rows=_NUM_ROWS,
    num_cols=len(_PROPORTIONS),
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=_PROPORTIONS["flat"]),
        "uneven": HfBumpsTerrainCfg(
            proportion=_PROPORTIONS["uneven"],
            noise_range=_UNEVEN_HEIGHT,
            noise_step=_UNEVEN_STEP,
            downsampled_scale=_UNEVEN_POINT_SPACING,
            horizontal_scale=_HF_SCALE,
            vertical_scale=_UNEVEN_STEP,
        ),
        # Separate box blocks with vertical faces (a heightfield edge is a
        # one-cell ramp the wheel rolls up, which teaches pushing).
        "blocks": BoxScatteredBlocksTerrainCfg(
            proportion=_PROPORTIONS["blocks"],
            height_range=_BLOCK_HEIGHT,
            count_range=_BLOCK_COUNT,
            size_range=_BLOCK_SIZE,
            min_gap=_BLOCK_GAP,
            max_radius=_BLOCKS_MAX_RADIUS,
            max_tries=_BLOCKS_MAX_TRIES,
        ),
    },
)


def dhav1w_base_split_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_env_cfg(play=play)

    # ================= simulation =================
    if not play:
        cfg.episode_length_s = _EPISODE_LENGTH_S

    # ================= scene: the evaluator's contact =================
    # EVAL_COLLISION includes self-collisions (conaffinity 1). A copy, not an
    # in-place edit: the entity cfg is shared with other tasks.
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(EVAL_COLLISION,))

    # ================= scene: sensors =================
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        # Height above terrain under the base (mean of a 0.4 x 0.2 m grid).
        TerrainHeightSensorCfg(
            name="base_clearance",
            frame=(ObjRef(type="body", name="base", entity="robot"),),
            pattern=xo.ElevatedPatternCfg(
                inner=GridPatternCfg(size=(0.4, 0.2), resolution=0.1),
                origin_height=2.0,
            ),
            max_distance=8.0,
            include_geom_groups=(0,),
            ray_alignment="yaw",
            reduction="mean",
        ),
        # Thigh/calf on the ground.
        ContactSensorCfg(
            name="leg_terrain_contact",
            primary=ContactMatch(
                mode="geom", entity="robot",
                pattern=r"(FL|FR|RL|RR)_(hip|thigh|calf)_collision\d*",
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            history_length=4,
        ),
        # A leg touching the trunk, another leg, or a non-adjacent part of
        # itself (wheel on thigh): the secondary ``base`` subtree is the
        # whole robot, and MuJoCo skips only parent-child pairs.
        ContactSensorCfg(
            name="self_contact",
            primary=ContactMatch(
                mode="subtree", entity="robot",
                pattern=tuple(f"{leg}_hip_link" for leg in _LEGS),
            ),
            secondary=ContactMatch(mode="subtree", entity="robot", pattern="base"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            history_length=4,
        ),
    )

    # ================= scene: terrain =================
    generator = dataclasses.replace(
        _SPLIT_HEAD_TERRAIN_CFG,
        sub_terrains={
            k: dataclasses.replace(v) for k, v in _SPLIT_HEAD_TERRAIN_CFG.sub_terrains.items()
        },
    )
    if play:
        generator.num_rows = 5
        generator.border_width = 10.0
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = generator
    cfg.scene.terrain.max_init_terrain_level = generator.num_rows - 1 if play else 0

    # ================= commands =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    if not play:
        # lin_vel_x is rewritten by the speed curriculum; this is its start.
        twist.ranges.lin_vel_x = (-_X_MIN, _X_MIN)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (0.0, 0.0)
        twist.heading_command = False
        twist.rel_heading_envs = 0.0
        twist.ranges.heading = None
        twist.resampling_time_range = _TWIST_RESAMPLE_S
        twist.rel_standing_envs = _STANDING_ENVS
        twist.command_mode_shares = dict(_COMMAND_MODE_SHARES)
        twist.rel_atcap_envs = 0.25
        twist.atcap_band_frac = 0.10
        twist.rel_probe_envs = 0.0
        twist.rel_lowspeed_envs = 0.0
        twist.rel_axis_only_envs = 0.0
        twist.band_settle_s = _SETTLE_S
        twist.terrain_speed_caps = {**twist.terrain_speed_caps, **_OBSTACLE_SPEED_CAPS}

    # Pinned to nominal (the RC only sends velocity); the obs term stays, so
    # the actor input is unchanged.
    pose = cfg.commands["base_pose"]
    assert isinstance(pose, UniformBasePoseCommandCfg)
    pose.height_sensor_name = "base_clearance"
    pose.ranges.height = (0.0, 0.0)
    pose.ranges.pitch = (0.0, 0.0)
    pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0

    # ================= observations =================
    # The model reads ``history`` frames (each head the newest of them); the
    # split reads the raw command. Only the length changes, not the layout.
    cfg.observations["actor"].history_length = _ACTOR_HISTORY

    # Critic only: heading_hold's signed error, last term. The clip is fixed
    # at 1 rad (the largest max_err of the ladder) so the input means the same
    # in every phase. Not mirrored: the critic never is.
    cfg.observations["critic"].terms["heading_error"] = ObservationTermCfg(
        func=xo.heading_error, params={"max_err": _HEADING_ERR_CLIP}
    )

    # Training-only labels of the leg estimator (rl/split_head.py). They feed
    # neither the actor nor deploy.yaml. Column order is the estimator's:
    # vx_leg, vy, height, g_x, g_y; then the 4 contacts in wheel-joint order.
    cfg.observations["leg_est_target"] = ObservationGroupCfg(
        terms={
            "base_lin_vel_minus_grounded_wheel_roll": ObservationTermCfg(
                func=xo.base_lin_vel_minus_grounded_wheel_roll,
                params={
                    "wheel_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=tuple(f"{leg}_wheel_joint" for leg in _LEGS),
                        preserve_order=True,
                    ),
                    "wheel_radius": DHAV1W_WHEEL_RADIUS,
                    "sensor_name": "wheels_ground_contact",
                },
                clip=_OBS_CLIP,
            ),
            "base_clearance_deviation": ObservationTermCfg(
                func=xo.base_clearance_deviation,
                params={"command_name": "base_pose", "height_sensor_name": "base_clearance"},
                clip=_OBS_CLIP,
            ),
            "terrain_relative_gravity_xy": ObservationTermCfg(
                func=xo.terrain_relative_gravity_xy,
                params={"sensor_names": ("terrain_scan",)},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.observations["wheel_contact_target"] = ObservationGroupCfg(
        terms={
            "wheel_ground_contact": ObservationTermCfg(
                func=xo.wheel_ground_contact,
                params={"sensor_name": "wheels_ground_contact"},
            )
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    # ================= terminations =================
    # time_out, base_contact (inherited); bad_root_state's speed limit must
    # stay above the top commanded speed.
    cfg.terminations["bad_root_state"].params = {
        **cfg.terminations["bad_root_state"].params,
        "max_lin_vel": _MAX_LIN_VEL,
    }
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation,
        params={"limit_angle": math.radians(_FALL_ANGLE_DEG)},
    )
    cfg.terminations["self_collision"] = TerminationTermCfg(
        func=mjlab_mdp.illegal_contact,
        params={"sensor_name": "self_contact", "force_threshold": _SELF_CONTACT_FORCE},
    )

    # ================= events: resets only =================
    for name in ("push_robot", "foot_friction", "encoder_bias", "base_inertia", "base_com"):
        cfg.events.pop(name, None)

    # ================= rewards: the core set =================
    cfg.rewards = _base_split_head_rewards(_TARGET)

    # ================= curriculum =================
    if not play:
        cfg.curriculum = {
            # One forward cap per column, rows promote once it is reached.
            # Stages set ``target`` (and may retune the rest).
            "speed_terrain_levels": CurriculumTermCfg(
                func=column_speed_and_terrain_levels,
                params={
                    "command_name": "twist",
                    "target": _TARGET,
                    "column_fracs": {
                        **_COLUMN_FRACS,
                        **{k: cap / _TARGET for k, cap in _OBSTACLE_SPEED_CAPS.items()},
                    },
                    "x_min": _X_MIN,
                    "x_reverse": _X_REVERSE,
                    "step": 0.1,
                    "promote_err": 0.10,
                    "demote_err": 0.20,
                    "promote_abs_err": 0.15,
                    "demote_abs_err": 0.30,
                    # Absolute bars: at high speed a 10-15 % relative error
                    # passes while 0.4-0.6 m/s short.
                    "max_abs_err_up": 0.35,
                    "max_abs_err_down": 0.50,
                    "max_fall_frac_up": 0.03,
                    "min_fall_frac_down": 0.10,
                    "min_count": 5000,
                    "min_episodes": 30,
                    # Half an episode: every episode judged after a change
                    # ran at least half its time under the new cap.
                    "cooldown_steps": _CAP_COOLDOWN_STEPS,
                    # self_collision too: it ends the episode on hardware and in
                    # the evaluator like a fall, and in training it is mostly a
                    # thigh hitting the trunk while the robot rolls over.
                    "fall_terms": ("fell_over", "base_contact", "self_collision"),
                    # Rows step down while the cap is below their promotion
                    # bar, so hard rows cannot hold the cap down.
                    "demote_below_row_bar": True,
                    "promote_ratio": 0.9,
                    "demote_ratio": 0.4,
                    "promote_ratio_by_column": {k: _OBSTACLE_PROMOTE_RATIO for k in _OBSTACLE_SPEED_CAPS},
                    # 25 s at the 0.5 m/s starting cap is at most 12.5 m.
                    "min_expected_m": 2.0,
                    "fixed_columns": ("flat",),
                },
            ),
        }

    return cfg


def with_speed_target(
    cfg: ManagerBasedRlEnvCfg, target: float, k: float | None = None
) -> ManagerBasedRlEnvCfg:
    """Set the flat column's speed ceiling and everything tied to it.

    The curriculum's ``target`` (other columns follow by their fractions; the
    obstacle columns' fractions are recomputed so their ceilings stay at
    their fixed caps, the twist's ``terrain_speed_caps``: blocks 1.2 m/s
    unless a stage changed it), the x /
    averaged-xy tracking ``std_max`` (``k * target``) and, when a stage has
    added it, ``directional_progress``'s ``max_progress_rate``. Stages call
    this instead of setting ``target`` alone. ``k`` (default: keep the
    terms' own, the base's 0.4) sets those two kernels' per-command factor
    (std = k |cmd|) and their ``std_max`` = k x target.
    """
    target = float(target)
    max_lin_vel = cfg.terminations["bad_root_state"].params["max_lin_vel"]
    if target >= max_lin_vel:
        raise ValueError(f"target {target} m/s must stay below bad_root_state's {max_lin_vel}")
    curriculum = cfg.curriculum.get("speed_terrain_levels")
    if curriculum is not None:
        fracs = dict(curriculum.params["column_fracs"])
        caps = {**_OBSTACLE_SPEED_CAPS, **getattr(cfg.commands["twist"], "terrain_speed_caps", {})}
        for name, cap in caps.items():
            if name in fracs:
                fracs[name] = cap / target
        curriculum.params = {**curriculum.params, "target": target, "column_fracs": fracs}
    for name in _SPEED_STD_TERMS:
        term = cfg.rewards.get(name)
        if term is not None:
            k_term = float(k) if k is not None else float(term.params.get("k", _TRACK_K))
            term.params = {**term.params, "k": k_term, "std_max": k_term * target}
    progress = cfg.rewards.get("directional_progress")
    if progress is not None:
        progress.params = {**progress.params, "max_progress_rate": target}
    return cfg

"""dhav1w ``highspeed_stride3_gait_sprint7`` env: sprint6's hardware-safe policy
taught to take the hardest terrain at a full stick (slowing down by itself),
to trot again, and to hold its heading on slopes, at 6+ m/s on flat.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint7-Dhav1w-Phase3``
(``highspeed_stride3_gait_sprint7_rl_cfg.py``, CaT PPO). Same actor / critic
observations, actions, network and deploy contract as gait_sprint6: sprint6
``model_1999`` warm-starts as is. Builds on
:func:`.highspeed_stride3_gait_sprint6_env_cfg.dhav1w_highspeed_stride3_gait_sprint6_env_cfg`.
Plan: project doc ``claude/sprint7-plan.md`` (variant A). Train with
``--max_delay 6``.

Measured on sprint6 model_1999 (100 m sprint test, 70 runs; eval v3): 7 / 70
failures, all on the hardest stairs (trunk at the first 15 cm riser), hardest
obstacles (18 cm) and one hardest-steps run; every hardest-slope run turned
across the 25 deg ridge and left the strip. Training never had 15 cm risers or
18 cm blocks, capped the stairs command at 1 m/s and never dashed on stairs or
slopes. Gait: across sprint6's checkpoints the diagonal correlation at 5-7 m/s
fell as the calf margin was respected (corr -0.77): the trot gave way to a
one-wheel gallop, and ``diag_pair_state`` (a sampled state) barely saw it.

T. TERRAIN AT A FULL STICK
T1. Past the sprint test's hardest row: stairs risers 0.05-0.17 m (was
    0.05-0.12), obstacles 0.02-0.20 m and 200 per tile (0.02-0.10, 150), both
    pyramid slopes 0-0.50 (0-0.466), random rough 0.005-0.12 m (0.005-0.10).
T2. Full-stick lane: stairs and both slopes become dash columns, and every hard
    column dashes at U(4.5, 7.0) (rough 4.0-5.5, obstacles 3.5-5.5 before); the
    stairs command cap (1 m/s) is gone. A new command term ``twist_target``
    (:class:`commands.TerrainTargetVelocityCommand`, read by no observation)
    clips the commanded speed to a per-column cap for the column UNDER the
    robot; every speed-tracking / progress / gating reward and the terrain
    curriculum read it instead of ``twist`` (``overspeed`` keeps the stick).
    Caps start at stairs 1.5, obstacles 3.0, slopes 3.5, rough 4.0 m/s and
    move by 0.25 m/s per 50 iterations (``terrain_target_speed_caps``: up when
    <= 5 % of the episodes ending there fell and the robot keeps >= 80 % of
    the cap, down when > 15 % fell).
T3. Terrain mix: flat 0.40 -> 0.25, obstacles 0.15 -> 0.20, stairs 0.10 -> 0.20
    (rough 0.15, slopes 0.10 + 0.10 unchanged).
T4. Spawn rows 0-10 (``max_init_terrain_level`` 0 -> 10): the warm-started
    policy already handles the middle rows.
T5. New ``heading_slope`` (-1.5): the heading-hold error while on a slope
    column at >= 2-3 m/s (on top of ``heading_hold`` -0.5).
G. TROT
G1. New ``diag_touchdown_sync`` (+0.06 per touchdown): +1 when the diagonal
    partner landed within 15 ms, -1 per same-side / lateral partner that did;
    replaces ``diag_pair_state``.
G2. ``stance_duration`` removed (no effect in sprint6, ~0.6 / s of cost).
S. SPEED
S1. ``sprint_speed`` 2.0 -> 2.6, ``track_lin_vel_x`` 1.0 -> 1.3 (HOUND: speed pay
    up as constraints are added); both read ``twist_target``, so they only pay
    full speed where the terrain allows it.
Kept from sprint6: real calf stop, CaT on calf / hip tuck / tilt / wheel gap,
calf target penalty, wheel clearance, cruise and stop lanes, overspeed.

Schedule: the new reward terms ramp in over iterations 0-300; every term the
donor trained with is on at full weight from iteration 0.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    TerrainTargetVelocityCommandCfg,
    XTerraSprint6VelocityCommandCfg,
)

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT, _dotted
from .highspeed_stride3_gait_sprint6_env_cfg import dhav1w_highspeed_stride3_gait_sprint6_env_cfg

TARGET_CMD = "twist_target"
# T1
_STAIR_STEP = (0.05, 0.17)              # [m] riser, rows 0 -> 19
_OBSTACLE_HEIGHT = (0.02, 0.20)         # [m]
_OBSTACLE_COUNT = 200
_SLOPE = (0.0, 0.50)                    # tan
_ROUGH_NOISE = (0.005, 0.12)            # [m]
# T2
_HARD_COLUMNS = ("random_rough", "obstacles", "stairs", "hf_pyramid_slope", "hf_pyramid_slope_inv")
_SLOPE_COLUMNS = ("hf_pyramid_slope", "hf_pyramid_slope_inv")
_HARD_DASH = (4.5, 7.0)                 # [m/s] stick on hard columns
_CAPS = {"stairs": (1.5, 4.0), "obstacles": (3.0, 5.5), "hf_pyramid_slope": (3.5, 6.5),
         "hf_pyramid_slope_inv": (3.5, 6.5), "random_rough": (4.0, 6.5)}
_CAP_PERIOD = 50 * _STEPS_PER_IT
# T3
_PROPORTIONS = {"flat": 0.25, "random_rough": 0.15, "hf_pyramid_slope": 0.10,
                "hf_pyramid_slope_inv": 0.10, "obstacles": 0.20, "stairs": 0.20}
# T4
_MAX_INIT_LEVEL = 10
# T5
_HEADING_SLOPE_WEIGHT = -1.5
# G
_SYNC_WEIGHT = 0.06
# S
_SPRINT_SPEED_WEIGHT = 2.6
_TRACK_X_WEIGHT = 1.3
# rewards that keep reading the stick
_KEEP_STICK = ("overspeed",)
# schedule
_RAMP = 300 * _STEPS_PER_IT
_ADAPT_PERIOD = 50 * _STEPS_PER_IT


def _retarget(params: dict) -> dict:
    """``params`` with every reference to the ``twist`` command moved to
    ``twist_target`` (``command_name`` and the speed-gate wrappers' ``_cmd``)."""
    out = dict(params)
    for key in ("command_name", "_cmd"):
        if out.get(key) == "twist":
            out[key] = TARGET_CMD
    return out


def dhav1w_highspeed_stride3_gait_sprint7_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """gait_sprint6 + T (harder terrain, full-stick lane with per-column reward
    speed caps, terrain mix, spawn rows, heading on slopes) + G (touchdown
    synchrony trot reward) + S (speed pay)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint6_env_cfg(play=play)
    R = cfg.rewards
    new_keys: list[str] = []

    def add(name: str, weight: float, inner, **params) -> None:
        assert name not in R, name
        R[name] = RewardTermCfg(func=xr.adaptive_scaled, weight=weight,
                                params={"_ainner": _dotted(inner), "_akey": name, **params})
        new_keys.append(name)

    gate = {"command_name": TARGET_CMD, "v0": 3.5, "v1": 4.0}

    # ================= T2: the reward-side command =================
    assert TARGET_CMD not in cfg.commands
    cfg.commands[TARGET_CMD] = TerrainTargetVelocityCommandCfg(source="twist", caps=dict(_CAPS))
    for name, term in R.items():
        if name not in _KEEP_STICK:
            term.params = _retarget(term.params)

    # ================= G: trot by touchdown events =================
    for gone in ("diag_pair_state", "stance_duration"):
        assert gone in R, gone
        R.pop(gone)
    add("diag_touchdown_sync", _SYNC_WEIGHT, xr.diag_touchdown_sync,
        sensor_name="wheels_ground_contact", tol=0.015, **gate)

    # ================= T5: heading on slopes =================
    assert "heading_hold" in R
    add("heading_slope", _HEADING_SLOPE_WEIGHT, xr.heading_error_on_columns,
        command_name=TARGET_CMD, columns=_SLOPE_COLUMNS)

    # ================= S1: speed pay =================
    for name, w0, w1 in (("sprint_speed", 2.0, _SPRINT_SPEED_WEIGHT), ("track_lin_vel_x", 1.0, _TRACK_X_WEIGHT)):
        assert R[name].weight == w0, (name, R[name].weight)
        R[name].weight = w1

    # ================= T1 / T3: terrain =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        sub = gen.sub_terrains
        assert set(_PROPORTIONS) == set(sub), sorted(sub)
        for name, p in _PROPORTIONS.items():
            sub[name].proportion = p
        assert sub["stairs"].step_height_range == (0.05, 0.12), sub["stairs"].step_height_range
        sub["stairs"].step_height_range = _STAIR_STEP
        assert sub["obstacles"].obstacle_height_range == (0.02, 0.1), sub["obstacles"].obstacle_height_range
        sub["obstacles"].obstacle_height_range = _OBSTACLE_HEIGHT
        sub["obstacles"].num_obstacles = _OBSTACLE_COUNT
        for name in _SLOPE_COLUMNS:
            sub[name].slope_range = _SLOPE
        sub["random_rough"].noise_range = _ROUGH_NOISE

    if play:
        return cfg

    # ================= T4: spawn rows =================
    cfg.scene.terrain.max_init_terrain_level = _MAX_INIT_LEVEL

    # ================= T2: full-stick lane on hard columns =================
    twist = cfg.commands["twist"]
    assert type(twist) is XTerraSprint6VelocityCommandCfg, type(twist)
    assert twist.terrain_speed_caps == {"stairs": 1.0}, twist.terrain_speed_caps
    twist.terrain_speed_caps = {}
    twist.dash_terrains = tuple(dict.fromkeys((*twist.dash_terrains, *_HARD_COLUMNS)))
    twist.dash_terrain_ranges = {name: _HARD_DASH for name in _HARD_COLUMNS}

    # ================= curricula =================
    tl = cfg.curriculum["terrain_levels"]
    assert tl.params["command_name"] == "twist", tl.params
    tl.params = {**tl.params, "command_name": TARGET_CMD}
    cfg.curriculum["target_caps"] = CurriculumTermCfg(
        func=xc.terrain_target_speed_caps,
        params={"command_name": TARGET_CMD, "step": 0.25, "period_steps": _CAP_PERIOD,
                "min_steps": 2000, "min_ends": 20, "ratio_up": 0.8, "fall_up": 0.05, "fall_down": 0.15},
    )
    pb = cfg.curriculum["phase_b"]
    terms = {k: {"always_on": True, "adaptive": False} for k in pb.params["terms"]
             if k not in ("diag_pair_state", "stance_duration")}
    terms.update({k: {"adaptive": False} for k in new_keys})
    cfg.curriculum["phase_b"] = CurriculumTermCfg(
        func=xc.adaptive_penalty_weights,
        params={"terms": terms, "start_step": 0, "ramp_steps": _RAMP, "period_steps": _ADAPT_PERIOD,
                "eta": 0.0, "mult_max": 1.0},
    )
    return cfg


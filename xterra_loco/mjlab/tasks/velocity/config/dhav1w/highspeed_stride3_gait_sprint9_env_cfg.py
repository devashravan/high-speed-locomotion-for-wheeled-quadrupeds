"""dhav1w ``highspeed_stride3_gait_sprint9`` env: sprint8's trot policy trained
for xTerra's hidden check AT ITS WORST, with the forward envelope opened to
9 m/s and following the speed the robot actually reaches.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint9-Dhav1w-Phase3``
(12-frame actor, warm start sprint8 B ``model_1200``) and
``...GaitSprint9Hist16...`` (16-frame actor: an ARCHITECTURE change; extend the
donor with ``scripts/mjlab/extend_history.py --to 16``), plus ``...Polish``
variants, all with ``highspeed_stride3_gait_sprint9_rl_cfg.py``. Builds on
:func:`.highspeed_stride3_gait_sprint8_env_cfg.dhav1w_highspeed_stride3_gait_sprint8_env_cfg`.
Plan: project doc ``claude/sprint9-8ms-plan.md``; repo ``docs/doc.md`` §33-34.
Latency 0-40 ms is set here (no ``--max_delay`` needed; passing it overrides).

Worst-case reading of every open question (doc.md §33.3): the check runs at the
``deploy.yaml`` forward limit, on uneven ground too; the COM shift is the
WHOLE robot's; the 250 N push can come at full speed; friction 0.4-1.2; a turn
command at speed; the stick slammed from standing; 0-40 ms latency; kp / kd
stay 40 / 1.0 (wheel kd 0.5).

W. WORST CASE (hidden check)
W1. Payload: ``base_inertia`` (trunk pseudo-inertia, about +-4 cm of whole-robot
    COM) -> :func:`domain_randomization.payload_whole_body_com`: 0-15 kg box
    on the trunk placed so the WHOLE robot's COM moves up to +-7 / +-7 / +14 cm
    (30 % of payload envs at a corner of that box); 15 % no payload; shift box
    ramps 0.25 -> 1.0 over iterations 0-1000 (restart of 14 Nov: at full size from
    iteration 0 the dash speed fell from ~6 to ~4 m/s and flat falls rose to 30 %).
W2. Pushes: 150-280 N x 0.1 s every 4-8 s at ANY speed (``push_relax_start``
    0.5 -> 0: no smaller pushes while running).
W3. Friction: wheels 0.25-1.5 (unchanged; covers 0.4-1.2).
W4. Latency: every actuator group, wheels included, delayed U[0, 8] physics
    steps = 0-40 ms (was legs 5-20 ms, wheels 0), HELD for 1000 physics steps
    (5 s, staggered per env) instead of redrawn every 5 ms step: a lag that
    jumps between 0 and 40 ms every step replays stale and fresh targets out of
    order, which no real bus does (and the stand-in holds one latency per run).
    CaT wheel-gap look-ahead 0.03 -> 0.04 s.
W5. Self-contact ENDS the episode (``terminations.self_contact``, sensor history
    4 substeps, > 1 N), so ``fall_penalty`` (-20) charges it; the -3 / contact
    penalty stays.
W6. Turn at speed: beyond-envelope yaw share of the dash segments 0.2 -> 0.3
    (stick at full yaw; the yaw rewards pay the lateral-acceleration-safe rate).
W7. Stick slammed: start ramp 0.5 -> 0.2 s; launch fixed after sprint8
    (``launch_accel`` a_ref 5.0 -> 2.0, weight 2.0 -> 3.0; ``launch_transient``
    -0.5 -> -2.0).
W8. Motor characterisation (xTerra 14 Nov: "the policy is expected to be
    robust" to its torque-speed curve): stall torque x U(0.85, 1.1) AND no-load
    speed x U(0.9, 1.1) per joint (was torque x U(0.88, 1.1) only).
W9. Full stick on uneven ground: rough and obstacle columns dash at the
    envelope top; the reward-side command ``twist_target``
    (:class:`commands.TerrainTargetVelocityCommand`, read by no observation)
    clips the PAID speed to a per-column cap that rises from 5.0 (rough) /
    4.5 m/s (obstacles) while that column stays clean
    (``terrain_target_speed_caps``). The robot is paid to slow itself on
    rough ground at a full stick instead of never seeing one there. Every
    reward and the terrain curriculum read ``twist_target`` except
    ``overspeed`` (the stick). Uncapped columns: identical to ``twist``.
W10. kp 40 / kd 1.0 legs, wheel kd 0.5: asserted, not changed.

S. SPEED (8+ m/s)
S1. Envelope top follows the robot (:func:`curriculums.speed_envelope_follow`):
    starts at 6.9, becomes ``v_top + 0.6`` whenever the straight-dash speed
    near the top rises and the at-cap fall share is < 12 %, up to 9.0. Moves
    dash, eval dash, step-high, cruise and rough-dash tops together.
S2. Pay limits: speed exam ``x_max`` 6.6 -> 9.0, ``sprint_speed`` ``v_ceiling``
    6.6 -> 9.0, ``directional_progress`` rate 7.0 -> 9.5.

T. TRACKING AT EVERY SPEED (1 ... 8 m/s)
T1. Cruise lane (adaptive command scheduling, one constant command per
    segment, the worst-tracked 0.5 m/s bins drawn most): range 4.0-6.6 ->
    1.0-envelope top, share of dash episodes 0.25 -> 0.4.
T2. Tracking kernel k 0.15 -> 0.12, std clip (0.2, 1.0) -> (0.15, 0.8):
    a 10 % miss costs ~45 % of the pay at every speed.
T3. ``overspeed`` -2 -> -4 (ratio 1.02): no running past the command (the
    submitted soup ran 6.1 m/s at a 5.0 limit and fell).

C. CALF: CaT calf-stop margin 0.02 -> 0.05 rad (sprint8 lost the margin, -0.07).

Kept from sprint8: the trot reward, fixed tracking kernel shape, fall penalty,
55 deg cut, heading hold, stand pose, real calf stop, CaT (hip tuck, tilt,
wheel gap), terrain (flat 0.40, rough 0.15, obstacles 0.15, slopes 0.2,
stairs 0.1).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    TerrainTargetVelocityCommandCfg,
    XTerraSprint6VelocityCommandCfg,
)

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint8_env_cfg import dhav1w_highspeed_stride3_gait_sprint8_env_cfg

ACTOR_HISTORY = 12                      # [frames] donor sprint8 B
ACTOR_HISTORY_HIST16 = 16
# P (Tall variant): default pose with straighter legs, wheels at the same x
# under the hips and level (MuJoCo FK of dhav1w.xml). Hip-to-axle height
# 0.355 -> 0.389 m; base height 0.4405 -> 0.4749 m. Rear calf 0.19 rad from the
# -0.94 training stop (was 0.44): push-off must come from the thigh.
TALL_POSE = {"FL": (0.5433, -1.2000), "FR": (0.5433, -1.2000),
             "RL": (0.7392, -1.1305), "RR": (0.7392, -1.1305)}       # (thigh, calf) [rad]
TALL_NOMINAL_HEIGHT = 0.4749            # [m] base above flat ground at TALL_POSE
_TALL_SPAWN_Z = 0.49                    # [m] (nominal 0.45 for 0.4405)
TARGET_CMD = "twist_target"
# W1
_PAYLOAD_MASS = (0.0, 15.0)             # [kg]
_COM_SHIFT = ((-0.07, 0.07), (-0.07, 0.07), (0.0, 0.14))   # [m] whole robot
_PAYLOAD_ZERO_FRAC = 0.15
_PAYLOAD_CORNER_FRAC = 0.3
_PAYLOAD_RAMP = 1000 * _STEPS_PER_IT
_PAYLOAD_SEVERITY_START = 0.25
# W2
_PUSH_FORCE = (150.0, 280.0)            # [N]
_PUSH_COOLDOWN = (4.0, 8.0)             # [s]
# W4
_MAX_LAG = 8                            # physics steps of 5 ms = 40 ms
_LAG_HOLD_STEPS = 1000                  # physics steps (5 s) between lag redraws
_WHEEL_GAP_LOOKAHEAD = 0.04             # [s]
# W5
_SELF_CONTACT_HISTORY = 4               # = decimation
_SELF_CONTACT_FORCE = 1.0               # [N]
# W6, W7
_DASH_OVER_FRAC = 0.3
_START_RAMP_S = 0.2
_LAUNCH_A_REF = 2.0
_LAUNCH_WEIGHT = 3.0
_LAUNCH_TRANSIENT_WEIGHT = -2.0
# W8
_MOTOR_TORQUE = (0.85, 1.1)
_MOTOR_SPEED = (0.9, 1.1)
# W9
_ROUGH_COLUMNS = ("random_rough", "obstacles")
_CAPS = {"random_rough": (5.0, 9.0), "obstacles": (4.5, 9.0)}   # [m/s] (start, max)
_ROUGH_DASH_LO = 4.5
_CAP_PERIOD = 50 * _STEPS_PER_IT
_KEEP_STICK = ("overspeed",)
# W10
_KP, _KD, _WHEEL_KD = 40.0, 1.0, 0.5
# S
_ENVELOPE_START = 6.9
_ENVELOPE_MAX = 9.0
_ENVELOPE_MARGIN = 0.6
_X_MAX = 9.0
_V_CEILING = 9.0
_PROGRESS_MAX_RATE = 9.5
# T
_CRUISE_LO = 1.0
_REL_CRUISE_DASH = 0.4
_TRACK_K = 0.12
_TRACK_STD = (0.15, 0.8)
_OVERSPEED_WEIGHT = -4.0
# C
_CAT_CALF_STOP_MARGIN = 0.05


def _retarget(params: dict) -> dict:
    """``params`` with every reference to ``twist`` moved to ``twist_target``."""
    out = dict(params)
    for key in ("command_name", "_cmd"):
        if out.get(key) == "twist":
            out[key] = TARGET_CMD
    return out


def _check_gains(cfg: ManagerBasedRlEnvCfg) -> None:
    """kp / kd stay xTerra's only hardware-tested set (judge item 4)."""
    for act in cfg.scene.entities["robot"].articulation.actuators:
        names = " ".join(act.target_names_expr)
        if "wheel" in names:
            assert act.stiffness == 0.0 and act.damping == _WHEEL_KD, (names, act.stiffness, act.damping)
        else:
            assert act.stiffness == _KP and act.damping == _KD, (names, act.stiffness, act.damping)


def dhav1w_highspeed_stride3_gait_sprint9_env_cfg(play: bool = False, history: int = ACTOR_HISTORY) -> ManagerBasedRlEnvCfg:
    """gait_sprint8 (``history``-frame actor) + W (worst-case hidden check) +
    S (envelope to 9 m/s) + T (tracking at every speed) + C (calf margin)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint8_env_cfg(play=play, history=history)
    R = cfg.rewards

    def set_weight(name: str, old: float, new: float) -> None:
        assert R[name].weight == old, (name, R[name].weight)
        R[name].weight = new

    # ================= W10: gains untouched =================
    _check_gains(cfg)

    # ================= W4: latency 0-40 ms, every group =================
    art = cfg.scene.entities["robot"].articulation
    art.actuators = tuple(dataclasses.replace(
        a, delay_min_lag=0, delay_max_lag=_MAX_LAG, delay_update_period=_LAG_HOLD_STEPS, delay_per_env_phase=True) for a in art.actuators)
    cat = cfg.observations["cat"].terms["cat_delta"]
    assert cat.params["wheel_gap_lookahead"] == 0.03, cat.params
    assert cat.params["calf_stop_margin"] == 0.02, cat.params
    cat.params = {**cat.params, "wheel_gap_lookahead": _WHEEL_GAP_LOOKAHEAD,
                  "calf_stop_margin": _CAT_CALF_STOP_MARGIN}             # C

    # ================= W5: self-contact ends the episode =================
    sensors = list(cfg.scene.sensors)
    i = [s.name for s in sensors].index("self_contact")
    sensors[i] = dataclasses.replace(sensors[i], history_length=_SELF_CONTACT_HISTORY)
    cfg.scene.sensors = tuple(sensors)
    assert "self_contact" not in cfg.terminations
    cfg.terminations["self_contact"] = TerminationTermCfg(
        func=xt.self_contact, params={"sensor_name": "self_contact", "force_threshold": _SELF_CONTACT_FORCE})

    # ================= W7: launch =================
    la = R["launch_accel"]
    assert la.params["a_ref"] == 5.0, la.params
    la.params = {**la.params, "a_ref": _LAUNCH_A_REF}
    set_weight("launch_accel", 2.0, _LAUNCH_WEIGHT)
    set_weight("launch_transient", -0.5, _LAUNCH_TRANSIENT_WEIGHT)

    # ================= T2 / T3: tracking =================
    tx = R["track_lin_vel_x"]
    assert tx.params["k"] == 0.15 and (tx.params["std_min"], tx.params["std_max"]) == (0.2, 1.0), tx.params
    tx.params = {**tx.params, "k": _TRACK_K, "std_min": _TRACK_STD[0], "std_max": _TRACK_STD[1]}
    set_weight("overspeed", -2.0, _OVERSPEED_WEIGHT)

    # ================= S2: pay up to 9 m/s =================
    sp = R["sprint_speed"]
    assert sp.params["v_ceiling"] == 6.6, sp.params
    sp.params = {**sp.params, "v_ceiling": _V_CEILING}
    prog = R["directional_progress"]
    assert prog.params["max_progress_rate"] == 7.0, prog.params
    prog.params = {**prog.params, "max_progress_rate": _PROGRESS_MAX_RATE}

    # ================= W9: the reward-side command =================
    assert TARGET_CMD not in cfg.commands
    cfg.commands[TARGET_CMD] = TerrainTargetVelocityCommandCfg(source="twist", caps=dict(_CAPS))
    for name, term in R.items():
        if name not in _KEEP_STICK:
            term.params = _retarget(term.params)

    if play:
        return cfg

    # ================= W1: whole-robot COM payload =================
    assert "base_inertia" in cfg.events
    cfg.events.pop("base_inertia")
    cfg.events["payload"] = EventTermCfg(
        func=xdr.payload_whole_body_com, mode="reset",
        params={"mass_range": _PAYLOAD_MASS, "shift_x": _COM_SHIFT[0], "shift_y": _COM_SHIFT[1],
                "shift_z": _COM_SHIFT[2], "zero_frac": _PAYLOAD_ZERO_FRAC,
                "corner_frac": _PAYLOAD_CORNER_FRAC, "severity_start": _PAYLOAD_SEVERITY_START, "ramp_steps": _PAYLOAD_RAMP,
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",))},
    )

    # ================= W2: full-size pushes at any speed =================
    push = cfg.events["push_force"]
    assert push.params["push_relax_start"] == 0.5, push.params
    push.params = {**push.params, "force_magnitude": _PUSH_FORCE, "cooldown_s": _PUSH_COOLDOWN,
                   "push_relax_start": 0.0}

    # ================= W8: motor characterisation =================
    mot = cfg.events["motor_strength"]
    cfg.events["motor_strength"] = EventTermCfg(
        func=xdr.motor_characterisation_scale, mode="reset",
        params={"torque_range": _MOTOR_TORQUE, "speed_range": _MOTOR_SPEED,
                **({"asset_cfg": mot.params["asset_cfg"]} if "asset_cfg" in mot.params else {})},
    )

    # ================= commands: W6, W7, W9, S1, T1 =================
    twist = cfg.commands["twist"]
    assert type(twist) is XTerraSprint6VelocityCommandCfg, type(twist)
    twist.dash_over_frac = _DASH_OVER_FRAC
    twist.start_ramp_s = _START_RAMP_S
    assert twist.band_settle_s >= twist.start_ramp_s
    assert set(_ROUGH_COLUMNS) <= set(twist.dash_terrains), twist.dash_terrains
    twist.dash_terrain_ranges = {c: (_ROUGH_DASH_LO, _ENVELOPE_START) for c in _ROUGH_COLUMNS}
    twist.dash_range = (twist.dash_range[0], _ENVELOPE_START)
    twist.evaldash_range = (_ENVELOPE_START - 0.6, _ENVELOPE_START)
    twist.step_range_hi = (twist.step_range_hi[0], _ENVELOPE_START)
    twist.cruise_range = (_CRUISE_LO, _ENVELOPE_START)
    twist.rel_cruise_dash = _REL_CRUISE_DASH

    # ================= curricula =================
    speed = cfg.curriculum["speed_levels"]
    assert speed.params["x_max"] == 6.6, speed.params
    speed.params = {**speed.params, "x_max": _X_MAX}
    tl = cfg.curriculum["terrain_levels"]
    assert tl.params["command_name"] == "twist", tl.params
    tl.params = {**tl.params, "command_name": TARGET_CMD}
    cfg.curriculum["target_caps"] = CurriculumTermCfg(
        func=xc.terrain_target_speed_caps,
        params={"command_name": TARGET_CMD, "step": 0.25, "period_steps": _CAP_PERIOD,
                "min_steps": 2000, "min_ends": 20, "ratio_up": 0.8, "fall_up": 0.05, "fall_down": 0.15},
    )
    cfg.curriculum["speed_envelope"] = CurriculumTermCfg(
        func=xc.speed_envelope_follow,
        params={"command_name": "twist", "start_hi": _ENVELOPE_START, "max_hi": _ENVELOPE_MAX,
                "margin": _ENVELOPE_MARGIN, "rough_columns": _ROUGH_COLUMNS,
                "period_steps": 50 * _STEPS_PER_IT},
    )
    return cfg


def dhav1w_highspeed_stride3_gait_sprint9_hist16_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sprint9 with a 16-frame actor history (320 ms, more than a stride at
    4 Hz). Warm start from a checkpoint extended with
    ``scripts/mjlab/extend_history.py --to 16``."""
    return dhav1w_highspeed_stride3_gait_sprint9_env_cfg(play=play, history=ACTOR_HISTORY_HIST16)


def dhav1w_highspeed_stride3_gait_sprint9_tall_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sprint9 (12 frames) with the TALL default pose (judge items 3 and 8:
    default joint positions may change, the nominal height follows). The
    speed lever of ``claude/sprint9-8ms-plan.md`` section 1: 8 m/s needs a
    straighter stance leg (0.39-0.40 m) driven by the thigh, not the knee.
    Warm start from a checkpoint shifted with
    ``scripts/mjlab/shift_default_pose.py`` (exact: same joint targets on the
    same robot state). ``deploy.yaml`` then carries the new
    ``default_joint_pos`` and ``pose_command.nominal_height``."""
    cfg = dhav1w_highspeed_stride3_gait_sprint9_env_cfg(play=play, history=ACTOR_HISTORY)
    robot = cfg.scene.entities["robot"]
    jp = dict(robot.init_state.joint_pos)
    for leg, (thigh, calf) in TALL_POSE.items():
        assert f"{leg}_thigh_joint" in jp and f"{leg}_calf_joint" in jp, sorted(jp)
        jp[f"{leg}_thigh_joint"] = thigh
        jp[f"{leg}_calf_joint"] = calf
    pos = (robot.init_state.pos[0], robot.init_state.pos[1], _TALL_SPAWN_Z)
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, init_state=dataclasses.replace(robot.init_state, joint_pos=jp, pos=pos))
    pose = cfg.commands["base_pose"]
    assert abs(pose.default_height - 0.44049) < 1e-4, pose.default_height
    pose.default_height = TALL_NOMINAL_HEIGHT
    return cfg

"""dhav1w split-head ladder, stage 2 / Phase 4: yaw over speed, and slowing
down after an obstacle hit.

Builds on :func:`.phase3_env_cfg_split_head.dhav1w_phase3_split_head_env_cfg`
(everything as Phase 3 unless listed). Train with
:func:`.split_head_rl_cfg.dhav1w_split_head_unlocked_warm_ppo_runner_cfg`
(Phase 3's: entropy 0, std cap 0.35, but the donor's wheel std is kept),
warm-started from Phase 3 run
2026-11-30_01-37-29, ``model_2700.pt``.

Plain-MuJoCo evals of model_2700 (``analysis/scenario_dhav1w/
2026-11-30_01-37-29/model_2700_jit/``, measured actuator curves):
  - Turns on flat (``turn_*``, 8 s, mu 0.8). The wheels sit on their
    torque-speed curve (14 (1 - w / 45) N m) from 3 m/s even straight
    (39 rad/s, 45 % of steps saturated at (3, 0, 0.3)), so skid-steer has
    no torque left to turn: 23-31 % of the yaw command at 4-5 m/s. Below
    vx + |wz| ~ 3 nothing saturates, yet it reached only 57-73 % of yaw at
    (1.5-2, 0, 1.5) and overshot small yaw commands by 16-19 %. It kept vx
    and dropped yaw: the sampler's 3 m/s^2 limit lets (3, 0, 1) and
    (2, 0, 1.5) through, and they were scored at full vx.
  - Blocks after a 30 m run-up (``blocks_*``, 30 % of the strip covered,
    training ~8 %): falls 0/6 entering at 3 m/s, 1/6 at 4.2, 3/6 at 5.0,
    5/6 at 5.4 (its top speed). Every fall came 4.6-21 m into the blocks,
    after several hits, mostly pitching over: the first hits at 5.4 m/s
    were survived. It slowed from ~5 to ~4 m/s in the first 5 m and did
    not hold that.
  - Phase 3 training (iterations 1000-2999): the turn lane held 11-16 envs,
    at 36-45 % of the yaw command and 105-123 % of its forward reference,
    flat over the run. Blocks were met only from a standstill (the spawn
    sat inside the 30 x 30 m field) at commands up to the blocks cap.

Commands and scoring
  - Turn speed limit for every env (``turn_speed_limit`` (3.0, 1.0)):
    forward is scored at min(|vx|, 3.0 - |wz|) once |wz| > 0.05 rad/s, by
    the velocity rewards, the row exam and the speed-cap judge; yaw is
    scored as commanded. 2.7 m/s at 0.3 rad/s, 2.0 at 1.0, 1.5 at 1.5:
    the line below which model_2700's wheels never saturated. Any yaw
    command at speed is a slowdown: a turn on the move is tracked rather
    than missed (controllability over top speed). The actor still sees the
    command. The turn lane's 3 / |wz| (grip) never binds under this line.
  - Turn lane share 0.15 -> 0.30 per resample.
  - Obstacle hold on blocks (``overcap_terrains`` blocks 0.5,
    ``overcap_hold_s`` 2.0): half of the blocks column's moving envs are
    commanded forward between the blocks cap and the top (flat) cap. They
    are scored at the command until a wheel touches a block face (terrain
    force > 10 N, horizontal above vertical) or a hip / thigh / calf
    touches the ground, then at the blocks cap until 2 s after the last
    such contact. The actor is blind; it can only react to a hit. The
    blocks cap keeps its curriculum and fall gate, so it is the obstacle
    speed: falls at speed lower it. Over-cap envs never certify. Logged as
    ``Metrics/twist/obst_*``: obst_hits (holds started), obst_v_frac_sum /
    obst_n (v_x over the cap while held).
Terrain
  - Blocks laid around a clear 28 m square (``platform_size``) out to 22 m
    from the centre (``max_radius``; Phase 3: blocks from the 3 m spawn
    platform out to 15 m): a 14 m run-up, ~8 m of blocks, then flat. Same
    count and heights, so ~20 % sparser (1152 m^2 against 900 m^2).
Rewards
  - ``track_ang_vel_z`` and ``track_ang_vel_z_lin`` 1 -> 2.
  - ``self_collision`` -1 -> -3 (Phase 3: ~0.36 self-collision terminations
    per log step against ~0.12 fell_over; in the evals they came during
    the falls).
  - Stall (``wheel_stall``, the swing terms' ``stall_cfg``) judged against
    the scored forward (``use_reference``): a robot slowed to a turn's or an
    obstacle's reference is not stalled. The inner wheels of a 1.5 rad/s
    turn at 1.5 m/s roll at ~1.2 m/s, under 30 % of a 5 m/s command.
  - Not changed: the gait terms' gate and ``lift_limb_on_face_contact``'s
    stall bar read the command (the leg head is told the command's share).
Curriculum
  - Speed caps start at model_2700's (training, iterations 2640-2700, the
    lowest in that window): flat 5.6, uneven 4.8, blocks 3.4 m/s.
  - Kept: ``max_abs_err_up`` 0.35 (model_2700 topped out at 5.5 m/s on a
    6 m/s command against a 5.6-5.8 flat cap), the fall gate 7 / 19 %.
Watch: ``Metrics/twist/turn_*`` (both near 1), the yaw band errors
(``lo/mid/band_yaw_err / _mag``), ``obst_v_frac`` near 1 and ``obst_hits``,
blocks fall_frac and cap (high-speed hits will push falls up first), flat
and uneven caps (fewer high-band forward samples now that yaw commands
score lower), ``wheel_stall`` and ``self_collision``.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .phase3_env_cfg_split_head import dhav1w_phase3_split_head_env_cfg

# ---- commands ----
_TURN_SPEED_LIMIT = (3.0, 1.0)  # (v0 m/s, k s): forward scored at <= v0 - k |wz|
_TURN_SPEED_MIN_WZ = 0.05  # rad/s, below this the limit leaves forward alone
_TURN_ENVS = 0.30  # turn-priority lane (Phase 3: 0.15)
_OVERCAP = {"blocks": 0.5}  # share of the blocks column's moving envs
_OBSTACLE_HOLD_S = 2.0  # s after the last obstacle contact

# ---- terrain: run-up, then a band of blocks ----
_BLOCKS_PLATFORM = 28.0  # m clear square at the centre (Phase 3: 3.0)
_BLOCKS_MAX_RADIUS = 22.0  # m half-side of the placement square (Phase 3: 15.0)

# ---- rewards ----
_YAW_WEIGHT = 2.0  # track_ang_vel_z and _lin (Phase 3: 1.0)
_SELF_COLLISION_WEIGHT = -3.0  # Phase 3: -1.0
_STALL_TERMS = ("wheel_air_time", "swing_clearance")  # carry a stall_cfg

# ---- curriculum ----
_START_CAPS = {"flat": 5.6, "uneven": 4.8, "blocks": 3.4}  # m/s, model_2700's


def dhav1w_phase4_split_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase3_split_head_env_cfg(play=play)

    # ================= terrain: run-up, then blocks =================
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    blocks = cfg.scene.terrain.terrain_generator.sub_terrains["blocks"]
    blocks.platform_size = _BLOCKS_PLATFORM
    blocks.max_radius = _BLOCKS_MAX_RADIUS

    # ================= rewards =================
    for name in ("track_ang_vel_z", "track_ang_vel_z_lin"):
        cfg.rewards[name].weight = _YAW_WEIGHT
    cfg.rewards["self_collision"].weight = _SELF_COLLISION_WEIGHT
    # Stall against the scored forward; every stall term shares one cache,
    # so all of them pass the same parameters.
    stall = cfg.rewards["wheel_stall"]
    stall.params = {**stall.params, "use_reference": True}
    for name in _STALL_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "stall_cfg": {**term.params["stall_cfg"], "use_reference": True}}

    # ================= commands: yaw over speed =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.turn_speed_limit = _TURN_SPEED_LIMIT
    twist.turn_speed_min_wz = _TURN_SPEED_MIN_WZ

    if play:
        return cfg

    twist.rel_turn_envs = _TURN_ENVS

    # ================= commands: obstacle hold on blocks =================
    twist.overcap_terrains = dict(_OVERCAP)
    twist.overcap_hold_s = _OBSTACLE_HOLD_S

    # ================= curriculum: speed caps from the donor =================
    speed = cfg.curriculum["speed_terrain_levels"]
    speed.params = {**speed.params, "start_cap_by_column": dict(_START_CAPS)}

    return cfg

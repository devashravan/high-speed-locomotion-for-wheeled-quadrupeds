"""dhav1w ``phase4_stab`` env: the Phase4-FastV65 speed recipe trained on the PS envelope (23 Nov,
design review, design notes).

Why: the delivered own2_200 (FastV65 checkpoint 200) runs 5.98 m/s held, but the PS-faithful suite
(``tools/ps_suite.sh``, 32 cases) failed 7: 10 cm blocks at 6 m/s self-collide on 3/5 seeds,
10 cm uneven falls 1/5, the 10 kg top payload at COM x+7 cm falls 2/3 and every +-7 cm lateral COM
curves the path ~45 m sideways. The lineage never trained on that envelope:
- ``max_init_terrain_level = 0`` and every fine-tune restarts the curriculum, so own2's fleet averaged
  row 3.9 of 19 (obstacles ~6.5 cm, rough ~2.5 cm); 10 cm is row ~13 (obstacles) / 19 (rough);
- dashes start on flat only and no flat tile borders the obstacles, so nothing ever hit an obstacle
  at speed; the obstacle reward target stayed at 1.5 m/s;
- the PS payload (10 kg on top, whole-robot COM +-7 / +-7 / +14 cm) on 10 % of resets only.

Changes on top of ``_fast_env_cfg(dash=V65)``:
T. TERRAIN: columns reordered (obstacles | flat | rough | slopes) so flat borders both hazards; robots
   start uniformly over all 20 rows (``max_init_terrain_level`` 19) instead of row 0; rough noise
   2-12 cm (was 0.5-10), obstacles 5-12 cm (unchanged); proportions 0.30 / 0.35 / 0.30 / 0.05.
H. HAZARD AT SPEED: ``HAZARD_AIM_FRAC`` of the flat-column resets start on the tile's centre line,
   heading +-x tilted so a straight run crosses into the obstacle (-y) or rough (+y) neighbour after
   ``HAZARD_AIM_RUN_M``: a dash at full speed meets the hazard, as in the PS sprint with an uneven end.
   Hazard reward targets start at obstacles 3.0 / rough 5.0 m/s (were 1.5 / 4.5) and rise by the
   existing exam.
P. PS PAYLOAD on ``PS_PAYLOAD_FRAC`` of resets (was 0.10): exactly 10 kg at one of the nine
   whole-robot COM targets, all +14 cm (``payload_full_extent_cases``).
Rewards, observations, actions, gains and the network are unchanged, so a FastV65 checkpoint warm
starts strictly (``--warm_start``: weights only, curriculum fresh = rows spread from update 0).
"""

import dataclasses
import math

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_root_state_uniform

from .phase4_fast_env_cfg import FAST_STAGES, _fast_env_cfg
from .phase4_motor_env_cfg import _runner

STAB_ORDER = ("obstacles", "flat", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv")
STAB_PROPORTIONS = {"obstacles": 0.30, "flat": 0.35, "random_rough": 0.30,
                    "hf_pyramid_slope": 0.025, "hf_pyramid_slope_inv": 0.025}
STAB_ROUGH_NOISE = (0.02, 0.12)
STAB_OBSTACLE_HEIGHT = (0.05, 0.12)
STAB_TARGET_CAPS = {"obstacles": (3.0, 6.5), "random_rough": (5.0, 6.5)}
HAZARD_AIM_FRAC = 0.30
HAZARD_AIM_RUN_M = 45.0
"""[m] straight run from the flat tile's centre line to the neighbour column's edge (tile 24 m)."""
PS_PAYLOAD_FRAC = 0.50
STAB_ITERATIONS = 1500
STAB_DESIRED_KL = 0.0075
STAB_LR = 1e-5          # cold Adam after a warm start: 1e-4 gave KL 0.93 on the first thaw (23 Nov)
STAB_FREEZE = 30        # critic-only updates: the state distribution (terrain rows, payload) changes


def _hazard_yaw(tile_half_width: float) -> float:
    return math.asin(min(tile_half_width / HAZARD_AIM_RUN_M, 1.0))


def _reset_hazard_aim(env, env_ids, pose_range, velocity_range):
    """``reset_root_state_uniform``, except that HAZARD_AIM_FRAC of the robots spawned on the flat column
    start at y = tile centre heading +-x, tilted toward the obstacle (-y) or rough (+y) neighbour (half
    each). Robots in the -x half of the grid head +x, the others -x, so the run stays on the grid."""
    terrain = env.scene.terrain
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
    flat_col = names.index("flat")
    half_w = 0.5 * float(env.cfg.scene.terrain.terrain_generator.size[1])
    yaw0 = _hazard_yaw(half_w)
    flat = terrain.terrain_types[env_ids] == flat_col
    aimed = flat & (torch.rand(env_ids.shape, device=env.device) < HAZARD_AIM_FRAC)
    to_rough = torch.rand(env_ids.shape, device=env.device) < 0.5          # +y; else obstacles -y
    east = env.scene.env_origins[env_ids, 0] < 0                            # head +x
    groups = (
        (~aimed, None),
        (aimed & east & to_rough, yaw0),
        (aimed & east & ~to_rough, -yaw0),
        (aimed & ~east & to_rough, math.pi - yaw0),
        (aimed & ~east & ~to_rough, math.pi + yaw0),
    )
    for mask, yaw in groups:
        ids = env_ids[mask]
        if ids.numel():
            pose = pose_range if yaw is None else dict(pose_range, y=(0.0, 0.0), yaw=(yaw, yaw))
            reset_root_state_uniform(env, ids, pose, velocity_range)


def _stab_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    cfg = _fast_env_cfg(play, FAST_STAGES["V65"])
    gen = cfg.scene.terrain.terrain_generator
    subs = dict(gen.sub_terrains)
    assert set(subs) == set(STAB_ORDER), sorted(subs)
    subs["random_rough"] = dataclasses.replace(subs["random_rough"], noise_range=STAB_ROUGH_NOISE)
    subs["obstacles"] = dataclasses.replace(subs["obstacles"], obstacle_height_range=STAB_OBSTACLE_HEIGHT)
    gen.sub_terrains = {n: dataclasses.replace(subs[n], proportion=STAB_PROPORTIONS[n]) for n in STAB_ORDER}
    if play:
        return cfg

    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1

    tw = cfg.commands["twist"]
    tw.terrain_target_caps = {n: lo for n, (lo, _hi) in STAB_TARGET_CAPS.items()}
    caps_term = cfg.curriculum["terrain_target_caps"]
    caps_term.params = {**caps_term.params, "caps": dict(STAB_TARGET_CAPS)}

    assert cfg.events["reset_base"].func is reset_root_state_uniform, cfg.events["reset_base"].func
    cfg.events["reset_base"].func = _reset_hazard_aim

    full = cfg.events["payload_full_cases"]
    full.params = {**full.params, "frac": PS_PAYLOAD_FRAC}
    return cfg


# ---------------------------------------------------------------- Stab2 (design review folded in)
# design review: rough tiles already sample 0.5-10 cm on EVERY row (scale_with_difficulty false), so the noise
# floor stays at the default; 40 % flat keeps the speed income; a quarter of obstacle resets sit on rows
# 14-19 (10-12 cm) throughout; aimed dashes meet the hazard after 15-40 m (entry 4.5-6 m/s); hazard
# targets 2.5 / 4.5 rising to 6; the remaining resets carry a uniform 10-12 kg top payload half the time;
# Phase 7's straight_course_error -0.35; limb contacts x2; pushes exactly 250 N x 0.1 s to the side;
# critic warm-up 50 with the estimator frozen too.
STAB2_PROPORTIONS = {"obstacles": 0.275, "flat": 0.40, "random_rough": 0.275,
                     "hf_pyramid_slope": 0.025, "hf_pyramid_slope_inv": 0.025}
STAB2_TARGET_CAPS = {"obstacles": (2.5, 6.0), "random_rough": (4.5, 6.0)}
STAB2_AIM_FRAC = 0.50
STAB2_AIM_RUNS_M = (15.0, 25.0, 40.0)
STAB2_HARD_ROWS = (14, 19)
STAB2_HARD_FRAC = 0.25
STAB2_UNIFORM_PAYLOAD_FRAC = 0.50
STAB2_COURSE_W = -0.35
STAB2_LIMB_SCALE = 2.0
STAB2_FREEZE = 50


def _reset_stab2(env, env_ids, pose_range, velocity_range, hard_frac: float | None = None, pure_frac: float = 0.0):
    """Stab2 reset: STAB2_HARD_FRAC of the obstacle-column envs move to a row in STAB2_HARD_ROWS; then
    STAB2_AIM_FRAC of the flat-column envs start on the centre line aimed at the obstacle (-y) or rough
    (+y) neighbour, which a straight run reaches after one of STAB2_AIM_RUNS_M."""
    terrain = env.scene.terrain
    gen = env.cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains.keys())
    dev = env.device
    types = terrain.terrain_types[env_ids]
    frac = STAB2_HARD_FRAC if hard_frac is None else hard_frac
    hard = (types == names.index("obstacles")) & (torch.rand(env_ids.shape, device=dev) < frac)
    if hard.any():
        ids = env_ids[hard]
        lo, hi = STAB2_HARD_ROWS
        terrain.terrain_levels[ids] = torch.randint(lo, hi + 1, (ids.numel(),), device=dev,
                                                    dtype=terrain.terrain_levels.dtype)
        terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]

    half_w = 0.5 * float(gen.size[1])
    aimed = (types == names.index("flat")) & (torch.rand(env_ids.shape, device=dev) < STAB2_AIM_FRAC)
    run = torch.randint(len(STAB2_AIM_RUNS_M), env_ids.shape, device=dev)
    to_rough = torch.rand(env_ids.shape, device=dev) < 0.5
    east = env.scene.env_origins[env_ids, 0] < 0
    if pure_frac > 0.0:
        # Stab5 sprint rehearsal (round 32): pure sprints among the NON-aimed flat resets - no payload
        # (payload events skip them, `_stab5_pure_nominal` restores the trunk), no pushes, forced dash.
        pure = getattr(env, "_xt_pure", None)
        if pure is None or pure.shape[0] != env.num_envs:
            pure = env._xt_pure = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        force = getattr(env, "_xt_force_dash", None)
        if force is None or force.shape[0] != env.num_envs:
            force = env._xt_force_dash = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        chosen = (types == names.index("flat")) & ~aimed & (torch.rand(env_ids.shape, device=dev) < pure_frac)
        pure[env_ids] = chosen
        force[env_ids] = chosen
        # round 32: physically flat rehearsal - centreline of the flat column, straight along it, -x half
        # heading +x (yaw 0), +x half heading -x (yaw pi), so the whole run stays on flat tiles.
        for m, yaw in ((chosen & east, 0.0), (chosen & ~east, math.pi)):
            ids = env_ids[m]
            if ids.numel():
                reset_root_state_uniform(env, ids, dict(pose_range, y=(0.0, 0.0), yaw=(yaw, yaw)), velocity_range)
        aimed_or_pure = aimed | chosen
    else:
        aimed_or_pure = aimed
    rest = env_ids[~aimed_or_pure]
    if rest.numel():
        reset_root_state_uniform(env, rest, pose_range, velocity_range)
    for k, run_m in enumerate(STAB2_AIM_RUNS_M):
        y0 = math.asin(min(half_w / run_m, 1.0))
        for mask, yaw in ((east & to_rough, y0), (east & ~to_rough, -y0),
                          (~east & to_rough, math.pi - y0), (~east & ~to_rough, math.pi + y0)):
            ids = env_ids[aimed & (run == k) & mask]
            if ids.numel():
                reset_root_state_uniform(env, ids, dict(pose_range, y=(0.0, 0.0), yaw=(yaw, yaw)),
                                         velocity_range)


def _stab2_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import stab_rewards as sr

    cfg = _fast_env_cfg(play, FAST_STAGES["V65"])
    gen = cfg.scene.terrain.terrain_generator
    subs = dict(gen.sub_terrains)
    assert set(subs) == set(STAB_ORDER), sorted(subs)
    subs["obstacles"] = dataclasses.replace(subs["obstacles"], obstacle_height_range=STAB_OBSTACLE_HEIGHT)
    gen.sub_terrains = {n: dataclasses.replace(subs[n], proportion=STAB2_PROPORTIONS[n]) for n in STAB_ORDER}
    if play:
        return cfg

    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1
    tw = cfg.commands["twist"]
    tw.terrain_target_caps = {n: lo for n, (lo, _hi) in STAB2_TARGET_CAPS.items()}
    caps_term = cfg.curriculum["terrain_target_caps"]
    caps_term.params = {**caps_term.params, "caps": dict(STAB2_TARGET_CAPS)}

    assert cfg.events["reset_base"].func is reset_root_state_uniform, cfg.events["reset_base"].func
    cfg.events["reset_base"].func = _reset_stab2

    full = cfg.events["payload_full_cases"]
    full.params = {**full.params, "frac": PS_PAYLOAD_FRAC}
    events = dict(cfg.events)
    order = list(events)
    i = order.index("payload_full_cases")
    new = EventTermCfg(func=sr.payload_ps_uniform, mode="reset",
                       params={"frac": STAB2_UNIFORM_PAYLOAD_FRAC, "asset_cfg": full.params["asset_cfg"]})
    cfg.events = {k: events[k] for k in order[: i + 1]} | {"payload_ps_uniform": new} |\
                 {k: events[k] for k in order[i + 1:]}

    push = cfg.events["push_force"]
    push.params = {**push.params, "force_magnitude": (250.0, 250.0), "duration_s": (0.1, 0.1),
                   "lateral_frac": 1.0}

    R = cfg.rewards
    R["straight_course_error"] = RewardTermCfg(func=sr.straight_course_error, weight=STAB2_COURSE_W,
                                               params={"command_name": "twist"})
    R["limb_contact"].weight = R["limb_contact"].weight * STAB2_LIMB_SCALE
    return cfg


# ---------------------------------------------------------------- Stab3 (design review Nov)
# the team lead: "the robot should go to the maximum training difficulty rows at highest of speeds". design review
# design: own2's hazard targets never rose (obstacles 1.5 m/s all run) and Stab2's exam held them at
# 2.5 because obstacles end 0.66 episodes per exposure vs 0.37 on flat. So DASHES get the full target on
# every tile (``dash_full_target``) while ordinary envs keep Stab2's exam-driven caps; a quarter of the
# flat resets are aimed crossings that are forced to dash (50 % of flat starts dash in total); half of the
# obstacle-aimed crossings start on flat rows 13-18 heading +x so they ENTER rows 14-19; ~10 % of all
# resets per hazard type are dashes from standing on that hazard. Stab2's 25 % hard-row redraw, payload
# mix, course term, limb x2 and 250 N pushes are kept. Estimator LR 1e-3 -> 1e-4 (design review).
STAB3_AIM_FRAC = 0.25
STAB3_HARD_ENTRY_FRAC = 0.5
STAB3_HARD_ENTRY_ROWS = (14, 19)
"""Obstacle rows a hard entry CROSSES INTO (design review): the robot spawns on the flat tile of that row, moved
back along x by the run's x length, so the straight run meets the obstacle column at the entry row."""
STAB3_DASH_TERRAINS = ("flat", "obstacles", "random_rough")
STAB3_DASH_FRAC = {"flat": 1.0 / 3.0, "obstacles": 0.36, "random_rough": 0.36}
"""Flat: 1/3 of the non-aimed 75 % dash, so 0.25 + 0.75 / 3 = 50 % of flat starts dash. Hazards: 0.36 x
0.275 spawn share = ~10 % of all resets per hazard type (design review)."""
STAB3_FREEZE = 50          # design review: same critic warm-up as Stab2
STAB3_ESTIMATOR_LR = 1e-4


def _set_rows(env, ids, lo: int, hi: int) -> None:
    terrain = env.scene.terrain
    terrain.terrain_levels[ids] = torch.randint(lo, hi + 1, (ids.numel(),), device=env.device,
                                                dtype=terrain.terrain_levels.dtype)
    terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]


def _reset_stab3(env, env_ids, pose_range, velocity_range, pure_frac: float = 0.0):
    """Stab3 reset: Stab2's hard-row redraw on obstacles; STAB3_AIM_FRAC of flat envs are aimed at a hazard
    neighbour (half rough +y, half obstacles -y) after one of STAB2_AIM_RUNS_M and flagged
    ``env._xt_force_dash`` so the command reset makes them dash; STAB3_HARD_ENTRY_FRAC of the
    obstacle-aimed ones take an entry row in STAB3_HARD_ENTRY_ROWS, head +x and spawn the run's x length
    behind that row's flat tile centre, so they cross into the obstacles AT that row (design review)."""
    terrain = env.scene.terrain
    gen = env.cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains.keys())
    dev = env.device
    types = terrain.terrain_types[env_ids]
    hard = (types == names.index("obstacles")) & (torch.rand(env_ids.shape, device=dev) < STAB2_HARD_FRAC)
    if hard.any():
        lo, hi = STAB2_HARD_ROWS
        _set_rows(env, env_ids[hard], lo, hi)
    aimed = (types == names.index("flat")) & (torch.rand(env_ids.shape, device=dev) < STAB3_AIM_FRAC)
    to_rough = torch.rand(env_ids.shape, device=dev) < 0.5
    hard_entry = aimed & ~to_rough & (torch.rand(env_ids.shape, device=dev) < STAB3_HARD_ENTRY_FRAC)
    if hard_entry.any():
        lo, hi = STAB3_HARD_ENTRY_ROWS
        _set_rows(env, env_ids[hard_entry], lo, hi)
    force = getattr(env, "_xt_force_dash", None)
    if force is None or force.shape[0] != env.num_envs:
        force = env._xt_force_dash = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    force[env_ids] = aimed
    half_w = 0.5 * float(gen.size[1])
    run = torch.randint(len(STAB2_AIM_RUNS_M), env_ids.shape, device=dev)
    east = env.scene.env_origins[env_ids, 0] < 0
    if pure_frac > 0.0:
        # Stab5 sprint rehearsal (round 32): pure sprints among the NON-aimed flat resets - no payload
        # (payload events skip them, `_stab5_pure_nominal` restores the trunk), no pushes, forced dash.
        pure = getattr(env, "_xt_pure", None)
        if pure is None or pure.shape[0] != env.num_envs:
            pure = env._xt_pure = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        force = getattr(env, "_xt_force_dash", None)
        if force is None or force.shape[0] != env.num_envs:
            force = env._xt_force_dash = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        chosen = (types == names.index("flat")) & ~aimed & (torch.rand(env_ids.shape, device=dev) < pure_frac)
        pure[env_ids] = chosen
        force[env_ids] = chosen
    rest = env_ids[~aimed]
    if rest.numel():
        reset_root_state_uniform(env, rest, pose_range, velocity_range)
    for k, run_m in enumerate(STAB2_AIM_RUNS_M):
        y0 = math.asin(min(half_w / run_m, 1.0))
        for mask, yaw in ((east & to_rough, y0), (east & ~to_rough, -y0),
                          (~east & to_rough, math.pi - y0), (~east & ~to_rough, math.pi + y0)):
            ids = env_ids[aimed & ~hard_entry & (run == k) & mask]
            if ids.numel():
                reset_root_state_uniform(env, ids, dict(pose_range, y=(0.0, 0.0), yaw=(yaw, yaw)),
                                         velocity_range)
        ids = env_ids[hard_entry & (run == k)]
        if ids.numel():
            dx = run_m * math.cos(y0)
            reset_root_state_uniform(env, ids, dict(pose_range, x=(-dx, -dx), y=(0.0, 0.0), yaw=(-y0, -y0)),
                                     velocity_range)


def _stab3_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    cfg = _stab2_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    tw.dash_terrains = STAB3_DASH_TERRAINS
    tw.dash_frac_by_terrain = dict(STAB3_DASH_FRAC)
    tw.dash_full_target = True
    rb = cfg.events["reset_base"]
    assert rb.func is _reset_stab2, rb.func
    rb.func = _reset_stab3
    return cfg


# ---------------------------------------------------------------- Stab4 (design review Nov 11:20)
# Stab3m collapsed to a ~4.25 m/s gait on every surface (the training machine 300: flat 24.06 s); Stab2 kept speed better.
# Stab4 = Stab2's environment unchanged + exactly two changes: (a) the adaptive PPO LR capped at 2e-5 on
# every minibatch (the training machine batches drove it to 5e-5), 1e-5 pinned through the 50-update freeze, estimator LR
# 1e-4; (b) -2.5 x min(|EMA_0.5s(wz - wz_cmd)|, 0.5) on straight commands above 3.5 m/s on a flat tile:
# a 10 kg payload 7 cm to the side holds a +0.19 rad/s yaw bias at 6 m/s (Stab2-150) that the per-step yaw
# reward tolerates. Warm start raw Stab2-150.
STAB4_YAW_BIAS_W = -2.5
STAB4_MAX_LR = 2e-5
STAB4_ESTIMATOR_LR = 1e-4


def _stab4_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    from mjlab.managers.reward_manager import RewardTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import stab_rewards as sr

    cfg = _stab2_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["yaw_rate_bias"] = RewardTermCfg(
        func=sr.yaw_rate_bias, weight=STAB4_YAW_BIAS_W,
        params={"command_name": "twist", "tau_s": 0.5, "cap": 0.5, "min_vx": 3.5, "straight_tol": 0.02,
                "terrain_name": "flat"})
    return cfg


def phase4_stab_tasks():
    def env_fn(play: bool = False):
        return _stab_env_cfg(play)

    def env_fn2(play: bool = False):
        return _stab2_env_cfg(play)

    def rl_fn(freeze: int = STAB_FREEZE):
        cfg = _runner("phase4_stab")
        cfg.max_iterations = STAB_ITERATIONS
        cfg.algorithm.actor_freeze_updates = freeze
        cfg.algorithm.learning_rate = STAB_LR
        cfg.algorithm.desired_kl = STAB_DESIRED_KL
        cfg.num_steps_per_env = 48
        cfg.save_interval = 50
        return cfg

    def env_fn3(play: bool = False):
        return _stab3_env_cfg(play)

    def rl_fn3():
        cfg = rl_fn(STAB3_FREEZE)
        cfg.algorithm.estimator_learning_rate = STAB3_ESTIMATOR_LR
        return cfg

    def env_fn4(play: bool = False):
        return _stab4_env_cfg(play)

    def rl_fn4():
        cfg = rl_fn(STAB2_FREEZE)
        cfg.algorithm.estimator_learning_rate = STAB4_ESTIMATOR_LR
        cfg.algorithm.max_learning_rate = STAB4_MAX_LR
        return cfg

    return [("Stab", env_fn, rl_fn), ("Stab2", env_fn2, lambda: rl_fn(STAB2_FREEZE)),
            ("Stab3", env_fn3, rl_fn3), ("Stab4", env_fn4, rl_fn4),
            ("Stab5", lambda play=False: _stab5_env_cfg(play), rl_fn4)]


def dhav1w_phase4_stab_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Stab2's environment under the ``dhav1w_<name>_env_cfg`` convention (``scripts/term_probe.py
    --task-cfg phase4_stab``). ``stage`` is accepted and ignored (the base pins stage 5)."""
    return _stab2_env_cfg(play)


# ---------------------------------------------------------------- Stab5 (design review Nov 13:50)
# the team lead: "terrain difficulty and speed cap both improving, falls on those terrains as low as possible,
# check the plots". In Stab2 neither climbed: rows 9.65 -> 7.54 (uniform init + hard redraw, demotions
# 0.5 vs promotions 0.27), cap 6.0 all run (exam error 1.40 m/s = transients + loaded / pushed robots),
# hazard targets 2.5 / 4.5 all run. Stab5 = Stab2 + (a) everyone starts on row 0, no forced hard rows,
# promotion at 0.80 (was 0.90) of the target-capped commanded distance; (b) the forward cap comes from an
# EXTERNAL exam on the evaluator (watcher writes STAB5_CAP_FILE; `curriculums.speed_from_file`) and dashes
# follow it (dash_cap_band 0.1 -> 0.9 cap .. cap); (c) uniform payload height +5.9..+14 cm (5.9 = box flush
# on the trunk, design review); (d) the rough tile exam scores all rows (roughness is row-independent).
STAB5_PROMOTE = 0.80
STAB5_UNIFORM_Z = (0.059, 0.14)
STAB5_DASH_BAND = 0.1
STAB5_CAP_FILE = "~/train_root/cap_stab5.txt"
STAB5_CAP_RANGE = (6.0, 8.0)
STAB5_SEV_ATTR = "_xt_payload_sev"
STAB5_GATE_ATTR = "_xt_payload_full_ok"
STAB5_SEV = {"s_start": 0.3, "s_min": 0.2, "s_max": 1.0, "step": 0.1, "up_fall": 0.10, "down_fall": 0.25,
             "min_episodes": 400, "cooldown_steps": 480, "attr": STAB5_SEV_ATTR, "fall_term": "fell_over",
             "full_ok_attr": "_xt_payload_full_ok"}


def _stab5_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_file

    cfg = _stab2_env_cfg(play)
    if play:
        return cfg
    cfg.scene.terrain.max_init_terrain_level = 0
    rb = cfg.events["reset_base"]
    assert rb.func is _reset_stab2, rb.func
    rb.params = {**rb.params, "hard_frac": 0.0}
    lv = cfg.curriculum["terrain_levels"]
    lv.params = {**lv.params, "promote_ratio": STAB5_PROMOTE}
    pu = cfg.events["payload_ps_uniform"]
    pu.params = {**pu.params, "shift_z": STAB5_UNIFORM_Z, "mass_range": (10.0, 10.0)}   # design review: exactly 10 kg
    cfg.commands["twist"].dash_cap_band = STAB5_DASH_BAND
    caps = cfg.curriculum["terrain_target_caps"]
    rows = dict(caps.params.get("exam_min_row") or {})
    rows["random_rough"] = 0
    caps.params = {**caps.params, "exam_min_row": rows}
    sp = cfg.curriculum["speed_levels"]
    sp.func = speed_from_file
    sp.params = {"command_name": sp.params["command_name"], "path": STAB5_CAP_FILE,
                 "x_min": STAB5_CAP_RANGE[0], "x_max": STAB5_CAP_RANGE[1], "x_reverse": 1.0, "poll_steps": 240,
                 "gate_attr": STAB5_GATE_ATTR}
    caps.params = {**caps.params, "gate_attr": STAB5_GATE_ATTR,   # design review: wait for full payload,
                   "min_exposure_episodes": 100.0, "min_capped_episodes": 25.0}   # then judge on fresh evidence
    # (e) payload curriculum (design review 13:55, design review): term_probe on Stab2-250 in its own training env gave
    # 0.69 falls per 30 s episode with the PS payload and 0.048 without it. Mass and COM shift scale with a
    # fleet-wide severity s that rises only while loaded episodes rarely fall.
    from mjlab.managers import CurriculumTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import payload_severity
    for k in ("payload_full_cases", "payload_ps_uniform"):
        ev = cfg.events[k]
        ev.params = {**ev.params, "severity_attr": STAB5_SEV_ATTR}
    cfg.curriculum["payload_severity"] = CurriculumTermCfg(func=payload_severity, params=dict(STAB5_SEV))
    return cfg


# ---------------------------------------------------------------- Stab6 (round 32, 23 Nov 14:30)
# Every the training machine fine-tune collapsed in speed (Stab5m: 100 m 18.88 -> 19.46 -> 25.84 s at 100 / 150 / 200): with
# 98k samples / update PPO finds the slow optimum of these environments, where a blind policy cannot tell
# flat / unloaded from hazard / loaded before impact. The scored unloaded flat sprint was ~2.5 % of
# episodes. Stab6 = Stab5 + (A) sprint rehearsal: STAB6_PURE_FRAC of the non-aimed flat resets are pure
# sprints - no payload (events skip them, `pure_nominal` restores the trunk), no pushes, forced straight dash
# over the full dash range 5.5-6.5; optional (B) reference anchor in the runner (rl_fn6).
STAB6_PURE_FRAC = 0.75          # x non-aimed flat share (0.40 x 0.5) = ~15 % of all resets
STAB6_ANCHOR = (0.0, 0.0, 1000)  # (lambda at thaw, lambda end, decay updates); set from design review


def _stab6_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    from mjlab.managers.event_manager import EventTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import stab_rewards as sr

    cfg = _stab5_env_cfg(play)
    if play:
        return cfg
    rb = cfg.events["reset_base"]
    rb.params = {**rb.params, "pure_frac": STAB6_PURE_FRAC}
    asset = cfg.events["payload_full_cases"].params["asset_cfg"]
    cfg.events["pure_nominal"] = EventTermCfg(func=sr.pure_nominal, mode="reset", params={"asset_cfg": asset})
    push = cfg.events["push_force"]
    push.params = {**push.params, "exclude_attr": "_xt_pure"}
    yaw = cfg.events.get("yaw_moment")
    if yaw is not None:                                   # round 32: no yaw torque on rehearsal sprints
        yaw.params = {**yaw.params, "exclude_attr": "_xt_pure"}
    return cfg


def phase4_stab6_tasks():
    def env_fn(play: bool = False):
        return _stab6_env_cfg(play)

    def rl_fn():
        cfg = [f for n, _e, f in phase4_stab_tasks() if n == "Stab5"][0]()
        a0, a1, nd = STAB6_ANCHOR
        cfg.algorithm.anchor_lambda = a0
        cfg.algorithm.anchor_lambda_end = a1
        cfg.algorithm.anchor_decay_updates = nd
        return cfg

    return [("Stab6", env_fn, rl_fn)]


# ---------------------------------------------------------------- Stab7 (design review Nov 16:00)
# Loaded sweep on the evaluator (measured law, seeds 200-209): with 10 kg 7 cm forward (whole-robot COM, +14 cm)
# on 10 cm bumps, Stab2-250 tips nose-down 9/10 at 4.5 m/s where team evaluator's Robust3 tips 0/10 - a policy gap, not
# physics. Both ride ~8-12 deg nose-down, but ours peaks 30-36 deg (a 30.6 deg dip at the launch, flat or bumps)
# vs 13-15 deg. Stab7 = Stab2 (terrain, rows, full-severity payload mix: 50 % exact PS cases, uniform 10-12 kg
# on half the rest) + Stab6's flat sprint rehearsal + STAB7_PITCH_W x |pitch rate| on loaded episodes + the
# measured leg law on 80 % of resets; forward cap pinned at 6.0; fixed LR 1e-5, estimator LR 1e-5, no anchor.
STAB7_PURE_FRAC = 0.75
STAB7_PITCH_W = -0.15
STAB7_MEASURED_FRAC = 0.8
STAB7_CAP = 6.0
STAB7_LR = 1e-5
STAB7_ESTIMATOR_LR = 1e-5


def _stab7_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import stab_rewards as sr
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_file

    cfg = _stab2_env_cfg(play)
    cfg.rewards["loaded_pitch_rate"] = RewardTermCfg(func=sr.loaded_pitch_rate, weight=STAB7_PITCH_W, params={})
    if play:
        return cfg
    rb = cfg.events["reset_base"]
    assert rb.func is _reset_stab2, rb.func
    rb.params = {**rb.params, "pure_frac": STAB7_PURE_FRAC}
    asset = cfg.events["payload_full_cases"].params["asset_cfg"]
    cfg.events["pure_nominal"] = EventTermCfg(func=sr.pure_nominal, mode="reset", params={"asset_cfg": asset})
    push = cfg.events["push_force"]
    push.params = {**push.params, "exclude_attr": "_xt_pure"}
    yaw = cfg.events.get("yaw_moment")
    if yaw is not None:
        yaw.params = {**yaw.params, "exclude_attr": "_xt_pure"}
    law = cfg.events["leg_motor_law"]
    law.params = {**law.params, "measured_frac": STAB7_MEASURED_FRAC}
    sp = cfg.curriculum["speed_levels"]
    sp.func = speed_from_file              # x_min = x_max: the cap is pinned whatever the file says
    sp.params = {"command_name": sp.params["command_name"], "path": "~/train_root/cap_stab7_fixed.txt",
                 "x_min": STAB7_CAP, "x_max": STAB7_CAP, "x_reverse": sp.params.get("x_reverse", 1.0),
                 "poll_steps": 240}
    return cfg


def phase4_stab7_tasks():
    def rl_fn():
        cfg = [f for n, _e, f in phase4_stab_tasks() if n == "Stab2"][0]()
        cfg.algorithm.schedule = "fixed"
        cfg.algorithm.learning_rate = STAB7_LR
        cfg.algorithm.estimator_learning_rate = STAB7_ESTIMATOR_LR
        cfg.algorithm.anchor_lambda = 0.0
        cfg.algorithm.anchor_lambda_end = 0.0
        return cfg

    return [("Stab7", lambda play=False: _stab7_env_cfg(play), rl_fn)]

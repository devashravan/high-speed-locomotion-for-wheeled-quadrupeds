"""dhav1w ``phase3_course`` env: Sprint2 + a terrain-capped TARGET command for the rewards.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course``. Builds on
:func:`.phase3_sprint2_env_cfg.dhav1w_phase3_sprint2_env_cfg`. The policy slows down by itself on
stairs, obstacles and rough ground; the per-column target caps rise as the fleet earns them.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase3_sprint2_env_cfg import dhav1w_phase3_sprint2_env_cfg

_COURSE_TARGET_CAPS = {"stairs": 1.0, "obstacles": 1.5, "random_rough": 4.5}
"""Target ||v_xy|| per column [m/s]. stairs 1.0: the stair speed every stage-5 checkpoint was
trained at; obstacles 1.5: 10600 crossed the course blocks at 1.53 m/s at cmd 2 and 7800 at 1.15
at cmd 5 (analysis/course_diag); random_rough 4.5: the old command cap, now a target cap."""
_COURSE_CAP_RANGES = {"stairs": (1.0, 3.0), "obstacles": (1.5, 3.0), "random_rough": (4.5, 6.0)}
"""(start, ceiling) of each column's target cap [m/s]: the cap starts at _COURSE_TARGET_CAPS and
rises 0.25 m/s at a time while the robots on that column's exam tiles fall no more often than on
flat tiles and keep up with the capped target (``terrain_target_caps_from_falls``). Ceilings are
design choices: stairs and obstacles stop at 3.0, the speed where `speed_relaxed` (3.0 -> 3.5)
would start cutting the smoothness / posture penalties again, so they stay at full weight there;
rough 6.0 = sprint top (relaxed as in Sprint2)."""
_COURSE_EXAM_MIN_ROW = {"stairs": 13, "obstacles": 9, "random_rough": 10}
"""First terrain row (of 20) whose tiles count towards a column's cap exam: the rows at or near
the evaluator course. Stage-5 stairs riser 0.05 + 0.07 * row / 19 m: row 13 = 9.8 cm, row 14 =
10.2 cm (the course's stairs are 10 cm). Obstacles 0.02 + 0.18 * row / 19 m: row 9 = 10.5 cm (the course's blocks are
10-20 cm). Rough noise 0.005 + 0.095 * row / 19 m: row 10 = 5.5 cm. Easier rows still train; they
just cannot earn speed."""
_COURSE_CAP_EXAM = {"promote_margin": 0.10, "demote_margin": 0.25,
                    "min_exposure_episodes": 100.0, "min_capped_episodes": 25.0}
"""Hazard margins (falls per 30 s on the tiles, over flat's) and the data a column needs before
it is judged, from model_11800 run in this env (analysis/run2_calib, 1024 envs x 3000 steps,
fleet rows sampled from the checkpoint). Observing the CAPPED command (a stand-in for a policy
that has learned to slow): flat 0.045, stairs exam rows 0.113 (progress 0.83), obstacles 0.067
(0.97), rough 0.284 (0.80) -- stairs and obstacles pass flat + 0.10, so the bar is reachable; rough
at 4.5 m/s does not yet. Observing the raw command (Run 2's start): stairs 2.00, obstacles 0.41.
At 4096 envs one 1500-step window holds ~460 episodes of stairs exam exposure and ~240 capped,
so 100 / 25 is met every window and a hazard of 0.1 is measured to about +-0.015."""
_COURSE_SPRINT_TERRAINS = ("flat", "random_rough", "obstacles", "stairs")
_COURSE_OBSTACLE_HEIGHT = (0.02, 0.20)   # course blocks are 10-20 cm; Sprint trained 2-10 cm


def dhav1w_phase3_course_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Sprint2 + a terrain-capped TARGET command for the rewards (analysis/course_diag).

    The observed twist command is no longer capped on stairs / rough tiles and the sprint lane
    (3.5-6 m/s, straight) also runs on obstacles and stairs, so the policy sees course-like
    commands there. Every reward reads ``twist_target`` instead: ``command`` with ||xy||
    capped by the column of the tile UNDER the robot (Run 2; Run 1 used the spawn tile, wrong
    for a sprinter that crosses ~6 tiles of 24 m per episode). So on stairs a 5 m/s command pays for
    1.0 m/s, ``sprint_speed`` / the speed gate see 1.0 (no sprint pay, no wheel-brake or
    flight terms) and the speed-relaxed smoothness / posture penalties stay at full weight.
    The terrain exam's expected displacement follows the target too, so slowing on stairs
    is not demoted. The speed exam (flat, uncapped) and all obs groups are unchanged.
    """
    from mjlab.managers import CurriculumTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.commands import TwistTargetCommandCfg
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_target_caps_from_falls

    cfg = dhav1w_phase3_sprint2_env_cfg(play=play, stage=stage)
    tw = cfg.commands["twist"]
    tw.terrain_speed_caps = {k: v for k, v in tw.terrain_speed_caps.items()
                             if k not in _COURSE_TARGET_CAPS}
    tw.terrain_target_caps = dict(_COURSE_TARGET_CAPS)
    tw.sprint_terrains = _COURSE_SPRINT_TERRAINS
    cfg.commands["twist_target"] = TwistTargetCommandCfg(source="twist")
    for t in cfg.rewards.values():
        for k in ("command_name", "_cmd"):
            if t.params.get(k) == "twist":
                t.params = {**t.params, k: "twist_target"}
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "obstacles" in gen.sub_terrains:
        gen.sub_terrains["obstacles"].obstacle_height_range = _COURSE_OBSTACLE_HEIGHT
    if not play:
        # FIRST in the curriculum: terrain_levels_tracking moves the resetting envs'
        # env_origins to their new tile, and this term measures progress from them.
        episode_steps = int(round(cfg.episode_length_s / (cfg.sim.mujoco.timestep * cfg.decimation)))
        caps_term = CurriculumTermCfg(
            func=terrain_target_caps_from_falls,
            params={"command_name": "twist", "caps": dict(_COURSE_CAP_RANGES), "step": 0.25,
                    "ref_terrain": "flat", "exam_min_row": dict(_COURSE_EXAM_MIN_ROW),
                    **_COURSE_CAP_EXAM,
                    "min_progress": 0.8, "min_progress_by_terrain": {"stairs": 0.6},
                    "episode_steps": episode_steps, "cooldown_steps": episode_steps},
        )
        cfg.curriculum = {"terrain_target_caps": caps_term, **cfg.curriculum}
    return cfg

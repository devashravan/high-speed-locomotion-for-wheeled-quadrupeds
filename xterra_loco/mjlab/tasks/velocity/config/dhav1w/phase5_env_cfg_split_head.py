"""dhav1w split-head ladder, stage 2 / Phase 5: robustness at the edges of the
payload envelope, on uneven ground and blocks.

Builds on :func:`.phase4_env_cfg_split_head.dhav1w_phase4_split_head_env_cfg`
(everything as Phase 4 unless listed). Train with
:func:`.split_head_rl_cfg.dhav1w_split_head_unlocked_warm_ppo_runner_cfg`
(Phase 4's), warm-started from Phase 4a run 2026-11-30_21-11-26,
``model_150.pt``.

Plain-MuJoCo evals of that donor (``analysis/scenario_dhav1w/
2026-11-30_21-11-26/model_150_jit/``, 2 seeds per case, 10 kg on top, the
COM centred or at the +-7 / +-7 / +14 cm corners):
  - 10 cm blocks after a 30 m run-up: 12 falls in 20 runs, 9 of 10 at a
    5 m/s command and 3 of 10 at 3 m/s (both +7 / +7 runs), pitching or
    rolling over 4-23 m into the blocks. Without payload: 0 of 12.
  - Flat at 6 m/s and 10 cm uneven at 3 and 5 m/s: no falls; 10 kg cuts the
    top speed to 3.8-4.4 m/s (unloaded 5.3).
  - Training draws the mass from U(0, 15) kg (20 % unloaded) and each COM
    axis independently, so a >= 10 kg payload near the corner on all three
    axes is ~0.2 % of the envs.

Events
  - Payload edge lane (``payload_on_top``'s ``edge_frac``): 40 % of the envs
    carry 10-15 kg with the whole robot's COM at 85-100 % of the envelope on
    every axis at once (x and y either sign, z up); 10 % carry none (Phase
    1-4: 20 %); the other 50 % are drawn as before. 10 kg reaches the full
    +-7 / +-7 / +14 cm inside the mounting box.
Commands
  - Blocks ceiling 4.5 -> 3.0 m/s (``terrain_speed_caps``, the curriculum's
    column fraction): the obstacle hold's reference after a hit is the blocks
    cap, so a hit at the flat cap now asks for ~2 m/s of braking (Phase 4:
    at most ~0.7 m/s, from ~5.2 to the 4.5 ceiling). The donor entering
    unloaded at 3 m/s never fell.
  - Over-cap share of the blocks column's moving envs 0.5 -> 0.7: more hits
    at full speed, where the falls start.
Terrain
  - Blocks band: clear square 28 -> 20 m (a 10 m run-up), placement square
    out to 24 m (Phase 4: 22): a 14 m band (Phase 4: 8 m). Block count x1.65
    (100-240 -> 165-396) for Phase 4's density: ~5600 blocks over the rows
    against ~3400; every box is checked in every env each physics step, so
    iterations run slower.
Curriculum
  - Fall gate on uneven and blocks: raise below 3 %, lower above 10 % of
    episodes (Phase 3-4: 7 / 19 %); flat keeps 7 / 19 %. The edge envs count,
    so a column slows until they stop falling.
  - Speed caps start at the donor's (training, iterations 90-150, the lowest
    in that window): flat 4.9, uneven 4.7; blocks at its new 3.0 ceiling.
  - ``payload_falls`` (logging only): fall fraction per column for the edge
    envs and the rest (``Curriculum/payload_falls/edge/<column>``,
    ``.../other/<column>``).
Watch: ``payload_falls`` edge against other per column, the uneven and
blocks caps and fall_frac, ``obst_v_frac`` and ``obst_hits``, the flat cap
(heavier payloads on 40 % of the envs), ``self_collision`` and ``fell_over``,
and the iteration time.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import payload_fall_split

from .base_env_cfg_split_head import with_speed_target
from .phase4_env_cfg_split_head import dhav1w_phase4_split_head_env_cfg

# ---- events: payload edge lane ----
_PAYLOAD_EDGE_FRAC = 0.4  # share of all envs
_PAYLOAD_EDGE_MASS = (10.0, 15.0)  # kg
_PAYLOAD_EDGE_SHIFT_FRAC = (0.85, 1.0)  # of each axis' bound
_PAYLOAD_ZERO_FRAC = 0.1  # Phase 1-4: 0.2

# ---- commands ----
_BLOCKS_CEILING = 3.0  # m/s, the obstacle speed after a hit (Phase 3-4: 4.5)
_OVERCAP = {"blocks": 0.7}  # Phase 4: 0.5

# ---- terrain: 10 m run-up, 14 m band of blocks ----
_BLOCKS_PLATFORM = 20.0  # m clear square (Phase 4: 28)
_BLOCKS_MAX_RADIUS = 24.0  # m half-side of the placement square (Phase 4: 22)
_BLOCKS_COUNT = (165, 396)  # Phase 4's density over 1904 m^2 (base: 100-240 over 1152)

# ---- curriculum ----
_FALL_GATE = {"uneven": (0.03, 0.10), "blocks": (0.03, 0.10)}  # (raise below, lower above)
_START_CAPS = {"flat": 4.9, "uneven": 4.7, "blocks": _BLOCKS_CEILING}  # m/s, 4a model_150's


def dhav1w_phase5_split_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase4_split_head_env_cfg(play=play)

    # ================= terrain: longer blocks band =================
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    blocks = cfg.scene.terrain.terrain_generator.sub_terrains["blocks"]
    blocks.platform_size = _BLOCKS_PLATFORM
    blocks.max_radius = _BLOCKS_MAX_RADIUS
    blocks.count_range = _BLOCKS_COUNT

    if play:
        return cfg

    # ================= events: payload edge lane =================
    payload = cfg.events["payload"]
    payload.params = {
        **payload.params,
        "zero_frac": _PAYLOAD_ZERO_FRAC,
        "edge_frac": _PAYLOAD_EDGE_FRAC,
        "edge_mass_range": _PAYLOAD_EDGE_MASS,
        "edge_shift_frac": _PAYLOAD_EDGE_SHIFT_FRAC,
    }

    # ================= commands: obstacle speed and over-cap share =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.terrain_speed_caps = {**twist.terrain_speed_caps, "blocks": _BLOCKS_CEILING}
    twist.overcap_terrains = dict(_OVERCAP)

    # ================= curriculum =================
    speed = cfg.curriculum["speed_terrain_levels"]
    # Recomputes the blocks column fraction from terrain_speed_caps.
    with_speed_target(cfg, speed.params["target"])
    speed.params = {
        **speed.params,
        "start_cap_by_column": dict(_START_CAPS),
        "fall_frac_by_column": dict(_FALL_GATE),
    }
    cfg.curriculum["payload_falls"] = CurriculumTermCfg(
        func=payload_fall_split,
        params={"fall_terms": tuple(speed.params["fall_terms"])},
    )

    return cfg

"""SprintTrotSpec without the slope columns, with a per-terrain speed-cap exam
that moves a cap only on statistical evidence.

Why (SprintTrotSpecBlend run 2026-11-15_03-04-52, iterations 33196-34026):

- Speed caps rose on noise. Every hard column went from its start cap to its
  ceiling in ~780 iterations (slopes, blocks and drop 3.0 -> 5.0 m/s; uneven
  and obstacles -> 5.5), while the per-window fall rate in the cap band
  averaged 0.13-0.14 on slopes, blocks and drop against a 0.10 bar. Each
  decision judged one ~100-episode window on its point estimate. At a true
  fall rate of 0.14 such a window shows < 0.10 with probability 0.09, while a
  cut needed > 0.25 (probability 0.001), so a cap could only rise. At the
  ceilings the tracking error was 0.12-0.22 of the command, against
  0.05-0.06 at 3 m/s.
  Now a window holds >= 200 episodes and the fall rate is judged by its
  one-sided 95 % Wilson bounds (``fall_conf_z`` in
  :func:`.curriculums.terrain_speed_caps_from_tracking`):
  - A raise needs the upper bound below 0.10, i.e. <= 13 falls in 200. Per
    window, that happens with probability 0.06 at a true rate of 0.10 and
    0.001 at 0.14.
  - A cut needs the lower bound above 0.15, i.e. >= 39 falls in 200. Per
    window, that happens with probability 0.11 at 0.16 and 0.60 at 0.20.
  The cut bar sits above the raise bar because, in that run, the fall rate of
  the hard columns did not grow with their cap: blocks 0.16 at 3.25 m/s ->
  0.13 at 5.0, drop 0.11 -> 0.11, uneven 0.10 -> 0.09, obstacles 0.09 ->
  0.10. With the cut at 0.10, a column whose falls come from the payload,
  the pushes or its row would slide to the floor for falls that speed does
  not cause. Start caps, ceilings, step size and the error bars are
  unchanged.
- Terrain: no slope columns (they were 30 % of the envs). The other columns
  keep their relative shares.

Only env terms change (no observation, action or network change), so a
SprintTrotSweepWideBlend checkpoint (model_33196) resumes onto it. The
terrain grid goes from 6 to 5 columns, so terrain levels restart at row 0 on
resume. That checkpoint holds no per-terrain cap state, so every column
starts at its start cap.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_spec_env_cfg import ROUGH_YAW_GAIN, dhav1w_sprint_trot_spec_env_cfg
from .sprint_trot_spec_env_cfg import TERRAIN_CAPS as SPEC_TERRAIN_CAPS
from .sprint_trot_spec_env_cfg import TERRAIN_PROPORTIONS as SPEC_TERRAIN_PROPORTIONS

SLOPE_TERRAINS = ("hf_pyramid_slope", "hf_pyramid_slope_inv")

# ---- terrain: the spec's columns without slopes, shares renormalised
_KEPT = {n: s for n, s in SPEC_TERRAIN_PROPORTIONS.items() if n not in SLOPE_TERRAINS}
TERRAIN_PROPORTIONS = {n: s / sum(_KEPT.values()) for n, s in _KEPT.items()}

# ---- per-terrain speed caps: name -> (start, ceiling) [m/s], as the spec
TERRAIN_CAPS = {n: c for n, c in SPEC_TERRAIN_CAPS.items() if n not in SLOPE_TERRAINS}
TCAP_MIN_EPISODES = 200  # was 100 (the fleet speed exam also uses 200)
TCAP_FALL_CONF_Z = 1.645  # one-sided 95 % Wilson bounds on the window fall rate
TCAP_FALL_DOWN = 0.15  # cut when the lower bound is above this (was 0.25, point estimate)


def _drop_slopes(cfg: ManagerBasedRlEnvCfg) -> None:
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is None:
        return
    subs = gen.sub_terrains
    for name in SLOPE_TERRAINS:
        subs.pop(name)
    if set(subs) != set(TERRAIN_PROPORTIONS):
        raise ValueError(f"sub_terrains {sorted(subs)} != {sorted(TERRAIN_PROPORTIONS)}")
    for name, share in TERRAIN_PROPORTIONS.items():
        subs[name].proportion = share


def dhav1w_sprint_trot_spec_no_slope_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotSpec without slopes; terrain caps judged on Wilson bounds."""
    cfg = dhav1w_sprint_trot_spec_env_cfg(play=play)
    _drop_slopes(cfg)

    cfg.commands["twist"].terrain_speed_caps = {n: start for n, (start, _ceil) in TERRAIN_CAPS.items()}
    yaw = cfg.rewards["track_ang_vel_z_barrier"]
    names = tuple(cfg.scene.terrain.terrain_generator.sub_terrains) if cfg.scene.terrain is not None else ()
    yaw.params = {**yaw.params, "_gains": {n: ROUGH_YAW_GAIN for n in names if n != "flat"}}

    if play:  # play configs drop the curricula
        return cfg

    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {
        **caps.params,
        "caps": dict(TERRAIN_CAPS),
        "min_episodes": TCAP_MIN_EPISODES,
        "min_fall_frac_down": TCAP_FALL_DOWN,
        "fall_conf_z": TCAP_FALL_CONF_Z,
    }
    return cfg

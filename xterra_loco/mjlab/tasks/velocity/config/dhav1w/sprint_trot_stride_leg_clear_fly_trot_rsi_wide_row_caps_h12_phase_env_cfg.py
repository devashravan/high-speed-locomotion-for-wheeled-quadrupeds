"""SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12Phase: RsiWide with the
gait-phase estimator's target, a speed cap per terrain row band, and commands
above the cap on capped terrain.

Changes vs RsiWide (``sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg``):

* ``observations["phase_target"]`` (:func:`.sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg.apply_phase_target`):
  per leg, wheel contact and time since touchdown, the regression target of
  the actor's phase estimator (rl cfg ``moe_fly_trot_explore_h12_phase``), at
  the deploy contract's 12-frame history. No actor or critic group reads it.
  The time scale is ``PHASE_TAU_MAX`` = 1.0 s, as RsiWideH30Phase: the wide
  reference's strides last up to 0.94 s (4.0 m/s).
* Per-row-band speed caps (training only): the ``terrain_speed_caps``
  curriculum (one cap per column) becomes
  :func:`curriculums.terrain_band_speed_caps_from_tracking`, one cap per band
  of ``ROW_EDGES`` rows on each capped column, with the same starts, ceilings
  and thresholds. In the RsiImit run (2026-11-21_02-58-26), as the mean terrain
  row rose 6.4 -> 11.8 (iterations 40500 -> 44000) the pooled column caps fell
  (random_rough 5.5 -> 4.6, obstacles 5.0 -> 4.5, uneven 5.25 -> 5.0 m/s) and
  the rough columns' at-cap tracking error stayed at 14-17%: the hard rows
  pulled the easy rows' commands down and were themselves still asked for the
  pooled cap. A band is never capped above the band below it. Resuming a
  checkpoint with per-column caps seeds each column's bands at its cap.
* Over-asked commands (training only, ``OVERASK_FRAC`` of the resamples a
  terrain cap cuts): the actor sees the command before the cut (up to the
  fleet cap), while rewards, metrics and the critic score the capped one
  (``twist.terrain_cap_overask_frac``; the actor's ``command`` term reads
  :func:`observations.generated_commands`, which keeps mjlab's name, so
  ``deploy.yaml`` is unchanged, and returns mjlab's value when nothing is
  over-asked, as in play and on the robot). Why: on the day the command is
  the top speed on every surface, but in training a capped cell never sees a
  command above its cap, so the policy has not learnt what to do when asked
  for more than the ground allows. Sim2sim with 10 kg (``analysis/
  terrain_speed_map/model_43200``): a higher command made model_43200 slower
  and less stable on rough ground (mean 3.36 -> 3.05 m/s on 8 cm uneven, 2.66
  -> 2.24 on 12 cm, 3.09 -> 2.57 on 10 cm bars for commands 4.0 -> 5.5; on 15
  cm bars at 5.5 a self collision and 57 deg of tilt), and it fell on 10 cm
  blocks at 4.0 and 5.5 m/s. The gate's speed label is the true base speed
  (``moe_route_ppo``), so over-asked envs that run slow route to the slow
  expert.

Actor observation layout, history and deploy contract are RsiWide's (and so
RsiImit's); the actor network gains the phase estimator, so RsiImit / RsiWide
checkpoints resume through ``Dhav1wMoeStrideRunner`` with the phase head's new
columns at zero weight, policy unchanged at load.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as mjlab_mdp

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xobs

from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg import apply_phase_target
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg,
)

PHASE_TAU_MAX = 1.0  # [s] >= the wide reference's longest period (0.94 s at 4.0 m/s, 0 kg)
ROW_EDGES = (5, 10, 15)  # bands of rows 0-4, 5-9, 10-14, 15-19
OVERASK_FRAC = 0.5  # of the resamples a terrain cap cuts; the other half are shown the capped command


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg(play=play)
    apply_phase_target(cfg, tau_max=PHASE_TAU_MAX)

    cmd_obs = cfg.observations["actor"].terms["command"]
    assert cmd_obs.func is mjlab_mdp.generated_commands and cmd_obs.params == {"command_name": "twist"}
    assert cfg.observations["critic"].terms["command"].func is mjlab_mdp.generated_commands  # scores the cap
    cmd_obs.func = xobs.generated_commands

    if apply_row_band_caps(cfg, ROW_EDGES):  # training only
        cfg.commands["twist"].terrain_cap_overask_frac = OVERASK_FRAC
    return cfg


def apply_row_band_caps(cfg: ManagerBasedRlEnvCfg, row_edges: tuple[int, ...]) -> bool:
    """Turn the per-column ``terrain_speed_caps`` curriculum into
    :func:`curriculums.terrain_band_speed_caps_from_tracking` (one cap per band
    of ``row_edges`` rows on each capped column, same starts, ceilings and
    thresholds) and give the twist command the matching bands. Returns False,
    changing nothing, when the config has no such curriculum (play)."""
    if cfg.curriculum is None or "terrain_speed_caps" not in cfg.curriculum:
        return False
    rows = cfg.scene.terrain.terrain_generator.num_rows
    assert 0 < row_edges[0] and list(row_edges) == sorted(row_edges) and row_edges[-1] < rows, (row_edges, rows)
    col = cfg.curriculum.pop("terrain_speed_caps")
    assert col.func is curriculums.terrain_speed_caps_from_tracking, col.func
    col.func = curriculums.terrain_band_speed_caps_from_tracking
    col.params = {**col.params, "row_edges": row_edges}
    cfg.curriculum["terrain_band_speed_caps"] = col

    twist = cfg.commands["twist"]
    banded = col.params["caps"]
    twist.terrain_cap_row_edges = row_edges
    twist.terrain_band_speed_caps = {n: (start,) * (len(row_edges) + 1) for n, (start, _ceil) in banded.items()}
    twist.terrain_speed_caps = {n: c for n, c in twist.terrain_speed_caps.items() if n not in banded}
    return True

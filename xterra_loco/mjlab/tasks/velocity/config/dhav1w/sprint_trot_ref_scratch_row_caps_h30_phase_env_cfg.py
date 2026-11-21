"""SprintTrotRefScratchRowCapsH30Phase: RefScratchExploreH30Phase with one speed
cap per terrain row band.

Changes vs RefScratchExploreH30Phase (``sprint_trot_ref_scratch_explore_h30_phase_env_cfg``):

* Per-row-band speed caps (training only,
  :func:`.sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg.apply_row_band_caps`):
  the ``terrain_speed_caps`` curriculum (one cap per column) becomes one cap
  per band of ``ROW_EDGES`` rows, with the same starts, ceilings and
  thresholds. In the RefScratchExploreCapped run (2026-11-21_22-52-38), as the
  mean terrain row rose 7.3 -> 12.0 (iterations 2804 -> 6400), the blocks cap
  sat at its 2.0 m/s floor: the column's falls (0.32 -> 0.18; upper bound
  0.22) never got under the 0.10 a raise needs, at a 2 m/s command, so the
  falls come from the rows (blocks 10 -> 15 cm, 8 -> 50 of them), not the
  speed. drop (2.0 -> 2.75) and uneven (3.25 -> 4.25) climbed as slowly. With
  bands, in the RowCapsNearAsk run blocks rows 0-4 reached 3.0 m/s at 6% falls
  while rows 15+ stayed at the floor. A ``--resume`` from a per-column
  checkpoint seeds each column's bands at its cap.

No over-asked commands (``terrain_cap_overask_frac`` stays 0). Actor, critic,
rewards and deploy contract are RefScratchExploreH30Phase's, so its
checkpoints resume as they are.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_ref_scratch_explore_h30_phase_env_cfg import dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg import apply_row_band_caps

ROW_EDGES = (5, 10, 15)  # bands of rows 0-4, 5-9, 10-14, 15-19, as RowCaps


def dhav1w_sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg(play=play)
    apply_row_band_caps(cfg, ROW_EDGES)
    return cfg

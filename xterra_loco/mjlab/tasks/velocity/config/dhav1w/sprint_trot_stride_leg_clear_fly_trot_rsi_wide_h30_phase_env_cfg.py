"""SprintTrotStrideLegClearFlyTrotRsiWideH30Phase: RsiWide with the 30-frame
actor history and the gait-phase target of RsiImitH30Phase.

Changes vs RsiWide (``sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg``):
:func:`.sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg.apply_h30_phase`
(actor history 12 -> 30, ``phase_target`` group), with ``tau_max`` = ``PHASE_TAU_MAX``
= 1.0 s instead of 0.75: the wide reference's slowest stride (4.0 m/s, 0 kg) takes
0.94 s, so time since touchdown would clip at 0.75 s inside a stride.

Architecture change (as RsiImitH30Phase): resumes 12-frame RsiWide / RsiImit /
Rsi checkpoints widened at load (``Dhav1wMoePhaseRunner``), policy unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg import apply_h30_phase
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg,
)
from . import to_rsi_reference_wide as ref

PHASE_TAU_MAX = 1.0  # [s], > the wide reference's longest period


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    assert max(max(row) for row in ref.PERIOD) < PHASE_TAU_MAX, ref.PERIOD
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg(play=play)
    return apply_h30_phase(cfg, tau_max=PHASE_TAU_MAX)

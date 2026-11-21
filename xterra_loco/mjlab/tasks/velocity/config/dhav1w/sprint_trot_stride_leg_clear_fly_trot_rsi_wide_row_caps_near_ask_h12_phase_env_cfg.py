"""SprintTrotStrideLegClearFlyTrotRsiWideRowCapsNearAskH12Phase: RsiWideRowCapsH12Phase
with fewer, smaller over-asked commands.

Changes vs RsiWideRowCapsH12Phase (``sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg``):

* ``OVERASK_FRAC`` 0.5 -> 0.25 of the resamples a terrain cap cuts.
* An over-asked env is shown at most its terrain cap + ``OVERASK_MARGIN``
  (``twist.terrain_cap_overask_margin``), not the uncut command up to the fleet
  cap.

Why: in the RowCaps run (2026-11-21_22-55-26, resumed from model_43200) the
flat exam's at-cap error stayed at 0.77-0.84 m/s whatever the cap was, so the
fleet cap fell 6.1 -> 5.2 m/s (iterations 43200 -> 44587), where RsiImit held
6.1 with 0.72 m/s at the same exam. Over the same span the mean sprint speed
fell 3.85 -> 3.29 m/s and flat envs routed to the fast expert 47% -> 27%. The
flat exam has no terrain cap, so the policy undershoots commands it is paid to
meet: on capped cells half the cut resamples showed the actor up to the fleet
cap (e.g. 5.8 on a band capped at 3.5) and paid it for the cap, and the blind
policy cannot always tell those cells from flat ground. The smaller, rarer
over-ask keeps the "asked for more than the ground allows" case in training
without a 2+ m/s gap between what is shown and what is paid.

Everything else (phase target, band caps, actor layout, deploy contract, RL
config) is RowCaps', so its checkpoints resume as they are.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg,
)

OVERASK_FRAC = 0.25  # of the resamples a terrain cap cuts
OVERASK_MARGIN = 1.0  # [m/s] shown at most cap + this


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg(play=play)
    twist = cfg.commands["twist"]
    if twist.terrain_cap_overask_frac > 0.0:  # training only (play shows the command as is)
        twist.terrain_cap_overask_frac = OVERASK_FRAC
        twist.terrain_cap_overask_margin = OVERASK_MARGIN
    return cfg

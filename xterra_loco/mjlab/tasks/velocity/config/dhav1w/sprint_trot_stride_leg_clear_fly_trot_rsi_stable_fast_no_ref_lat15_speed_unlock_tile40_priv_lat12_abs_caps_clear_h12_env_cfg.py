"""...Tile40PrivLat12AbsCapsClear: the AbsCapsCeil env (AbsCapsSettle with the per-terrain cap ceilings +0.5) with a self-collision TERMINATION.

Stage 2 of the report's plan (MOE_IMPLEMENTATION_REPORT.md, M.22): the judge fails any self-contact, while
the Settle line only charges it as a reward (``self_collision`` -20, a contact count): 4400 / 5400 have 9 / 16
sweep runs with a self-collision. The report's preferred direction keeps the clearance signal that is already
there (``leg_pair_clearance_xz``, the same-side axle gap in the base x-z plane, and ``leg_pair_clearance``) and
adds the hard failure with the judge's semantics: any touch of the ``self_contact`` sensor above
``SELF_CONTACT_FORCE`` ends the episode (ShortStance's termination, :mod:`..._short_stance_h12_env_cfg`).

The termination is a failure (``time_out=False``), so the value is not bootstrapped through it. The cap exams
count it as a fall (``terminated``), so the speed and terrain caps already stop rising on collisions in this
stage. Rewards, observations, commands, events, the other terminations and the deploy contract are the parent's.
Known risk from ShortStance's probe: a policy not trained with it (36899) fell on 19-20 of 32 envs in 5.5 s of
the CapRestoreAcs env; the first iterations after the resume will show shorter episodes (watch
``Episode_Termination/self_collision`` and ``Train/mean_episode_length``).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.velocity import mdp

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg import (
    SELF_CONTACT_FORCE,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg,
)


def apply_clear(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Add the self-collision termination to ``cfg`` (also used by the combined stage)."""
    assert "self_collision" not in cfg.terminations, "the parent has no self-collision termination"
    assert "self_contact" in [s.name for s in cfg.scene.sensors], "needs the self_contact sensor"
    cfg.terminations["self_collision"] = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_name": "self_contact", "force_threshold": SELF_CONTACT_FORCE},
    )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_clear(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg(
            play=play
        )
    )

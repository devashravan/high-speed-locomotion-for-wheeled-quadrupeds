"""SprintTrotStrideLegClearFlyTrotRsi: JointRef plus reference-state
initialisation (DeepMimic) from the speed-capped trajectory optimisation, with
speed paid up to 7.5 m/s.

Why: five reward-only stages (ToGait, FlyTrot, LongFlight, LongFlightPitch,
JointRef) did not move the gait off a 0.28-0.32 s stride with 20 ms flights.
On model_38600 (reward_balance_probe, flat, no randomisation) speed is paid
2.1-3.1 /s per m/s up to a 6.5 m/s command, yet it runs 5.04 m/s at a 5.5
command and SLOWER at higher ones (5.00 / 4.71 / 4.45 / 4.13 at 6.0 / 6.5 /
7.0 / 7.5): the pay is there, the policy never reaches the states that earn
it. JointRef's per-step pose reward stayed at 0.15 of its maximum for 1,500
iterations. The trajectory optimisation, with the sim's motors, damping,
friction and armature and every joint under its no-load speed, runs a flying
trot up to 8.9 m/s (0 kg) / 7.9 m/s (15 kg).

DeepMimic (Peng et al. 2018, Sec. 7 and Table 3): with a fixed start state the
policy must find the reference's high-reward states before it can learn them;
starting episodes ON the reference (RSI) is what made dynamic skills (flips,
spins) learnable at all, while the pose reward alone was not enough.

Changes vs JointRef (``sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg``):

* ``commands["rsi"]`` (:class:`mdp.ReferenceStateInitCommandCfg`): half of the
  eligible flat-ground resets (not continuing, not the speed exam's group)
  start mid-stride on the speed-capped flying trot (``to_rsi_reference.py``)
  at 5.0-7.5 m/s, commanded at that speed along the flat column. Off in play.
* ``sprint_joint_ref`` follows the same speed-capped trajectory and period
  (JointRef used the uncapped one, whose calves run at 107% of no-load), on
  its 5.0-7.5 m/s grid; the stride clock of a reference start is seeded from
  the reference, so the pose reward is in phase from the first step.
* ``sprint_stride_period_to`` targets the same speed-capped period; three terms
  are removed (``PRUNED``, with the audit numbers).
* Speed paid up to 7.5 m/s: ``sprint_speed`` ceiling, ``directional_progress``
  rate cap, the sprint lane's top and the speed curriculum's ``x_max`` 6.5 ->
  7.5 (``bad_root_state`` stays at 12 m/s).

Actor observations, actions, network and deploy contract unchanged: model_38600
resumes.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity import mdp

from . import to_rsi_reference as ref
from .sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg,
)

RSI_PROB = 0.5  # of eligible flat resets (flat is 30% of envs; ~10% of all episodes)
RSI_V = (5.0, 7.5)  # [m/s], inside ref.V_GRID
V_TOP = 7.5  # [m/s] speed paid / commanded up to this
# Measured on model_38600 in the JointRef task (term_audit_probe, all terrains, cap 5.8,
# 64 envs x 450 steps; runs/term_audit_38600.txt). No pair of terms correlates at
# |r| >= 0.9; these three are removed:
PRUNED = (
    "sprint_stance_knee_to",  # stance calf targets of the UNCAPPED TO: a subset of sprint_joint_ref (r +0.82)
    "sprint_flight_time_to",  # 0.002 /s, non-zero on 0.0% of steps: no learning signal
    "wheel_action_smoothness",  # 0.002 /s, 0.000 of the variance; wheel_action_rate (r +0.66) stays
)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg(play=play)
    assert "twist" in cfg.commands and "rsi" not in cfg.commands, list(cfg.commands)
    # appended last, so it resets after twist (and continuation, when present)
    cfg.commands["rsi"] = mdp.ReferenceStateInitCommandCfg(
        prob=0.0 if play else RSI_PROB, v_range=RSI_V, terrain_names=("flat",),
        reference_module=ref.__name__,
    )

    R = cfg.rewards
    R["sprint_joint_ref"].params.update(v_grid=ref.V_GRID, kg_grid=ref.KG_GRID, joint_ref=ref.JOINT_REF,
                                        period_grid=ref.PERIOD)
    R["sprint_stride_period_to"].params.update(v_grid=ref.V_GRID, kg_grid=ref.KG_GRID, period_grid=ref.PERIOD)
    for name in PRUNED:
        R.pop(name)

    R["sprint_speed"].params["v_ceiling"] = V_TOP
    R["directional_progress"].params["max_progress_rate"] = V_TOP
    tw = cfg.commands["twist"]
    tw.sprint_range = (tw.sprint_range[0], V_TOP)
    if cfg.curriculum is not None and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params["x_max"] = V_TOP
    assert cfg.terminations["bad_root_state"].params["max_lin_vel"] > V_TOP
    return cfg

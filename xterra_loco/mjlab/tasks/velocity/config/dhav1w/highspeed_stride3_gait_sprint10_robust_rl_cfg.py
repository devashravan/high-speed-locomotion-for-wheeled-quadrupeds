"""Runner cfgs for ``highspeed_stride3_gait_sprint10_robust`` (Robust7.7, see
``highspeed_stride3_gait_sprint10_robust_env_cfg.py``): Speed6's runner
(12-frame mirror velocity-estimator actor, CaT PPO, std cap 0.4, entropy
0.002, lr 1e-4 fixed), 1500 iterations, warm start Speed6 ``model_1000``.

* main: ``AnchoredCaTVelocityEstimatorPPO`` (``rl/anchor_ppo.py``): the
  warm-start policy is frozen at the first update and the actor is pulled
  toward it on the env's ``anchor`` mask (fast flat dash of the speed lane),
  KL weight 1.0 -> 0.1 over 500 updates;
* ``noanchor``: plain ``CaTVelocityEstimatorPPO`` on the same env (ablation:
  what the anchor buys).

Same network and observations as Speed6: ``--warm_start`` loads strictly.
Register with ``Dhav1wVelocityEstimatorRunner``.
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import AnchoredCaTVelocityEstimatorPpoCfg, CaTVelocityEstimatorPpoCfg

from .highspeed_stride3_gait_sprint9_rl_cfg import _sprint9_runner_cfg
from .highspeed_stride3_gait_sprint10_robust_env_cfg import ANCHOR_GROUP

_MAX_ITERATIONS = 1_500
_ANCHOR = {"anchor_beta": 1.0, "anchor_beta_min": 0.1, "anchor_decay_updates": 500}


def _robust_runner_cfg(experiment: str) -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg(experiment, std_cap=0.4, entropy=0.002, learning_rate=1.0e-4,
                               max_iterations=_MAX_ITERATIONS)


def dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = _robust_runner_cfg("highspeed_stride3_gait_sprint10_robust")
    base = cfg.algorithm
    assert type(base) is CaTVelocityEstimatorPpoCfg, type(base)
    cfg.algorithm = AnchoredCaTVelocityEstimatorPpoCfg(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.name != "class_name"},
        anchor_group=ANCHOR_GROUP, **_ANCHOR)
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_robust_noanchor_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Ablation: the same env without the anchor (own experiment folder)."""
    return _robust_runner_cfg("highspeed_stride3_gait_sprint10_robust_noanchor")


def dhav1w_highspeed_stride3_gait_sprint10_robust2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Robust2 (relative lane gate, rough to 10 cm, payload lane at 10 kg): the
    anchored runner, own experiment folder; warm start Robust7.7 ``model_1300``
    (the anchor's teacher is then that policy)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust2"
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Robust3 (Robust2 + curbs at the full stick, line holding, gentler
    launch): the anchored runner, own experiment folder; warm start Robust7.7
    ``model_1300`` (the anchor's teacher is then that policy)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust3"
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_robust4_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Robust4 (Robust3 + payload lane at full severity, 50 % straight dashes,
    line_drift -2): the anchored runner, own experiment folder; warm start
    Robust3 ``model_1499`` (the anchor's teacher is then that policy)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust4"
    return cfg


def _robust5_runner_cfg(variant: str) -> RslRlOnPolicyRunnerCfg:
    """Robust5 E / Y / EY / EYS (Robust3 + terrain at speed / yaw bias under load
    / leg-to-leg contact termination): the anchored runner, own experiment
    folder per variant; warm start Robust3 ``model_1499`` (the anchor's teacher
    is then that policy)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg()
    cfg.experiment_name = f"mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust5{variant}"
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_robust5e_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _robust5_runner_cfg("e")


def dhav1w_highspeed_stride3_gait_sprint10_robust5y_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _robust5_runner_cfg("y")


def dhav1w_highspeed_stride3_gait_sprint10_robust5ey_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _robust5_runner_cfg("ey")


def dhav1w_highspeed_stride3_gait_sprint10_robust5eys_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _robust5_runner_cfg("eys")


def _hw_runner_cfg(variant: str) -> RslRlOnPolicyRunnerCfg:
    """HW / HWStrong / HWScratch (hardware-safe gait): plain CaT runner (no
    anchor: it would pull the policy back to the donor's gait), own
    experiment folder per variant."""
    return _robust_runner_cfg(f"highspeed_stride3_gait_sprint10_hw{variant}")


def dhav1w_highspeed_stride3_gait_sprint10_hw_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _hw_runner_cfg("")


def dhav1w_highspeed_stride3_gait_sprint10_hw_strong_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _hw_runner_cfg("_strong")


def dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _hw_runner_cfg("_scratch")

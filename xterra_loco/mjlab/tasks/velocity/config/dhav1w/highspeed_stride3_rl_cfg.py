"""Runner cfgs for the ``highspeed_stride3`` tasks (see ``highspeed_stride3_env_cfg.py``).

Build on :func:`.highspeed_stride2_rl_cfg.dhav1w_highspeed_stride2_ppo_runner_cfg`:
the same velocity-estimator actor, widths, activation, critic, std cap (0.5),
entropy (0.008) and mirror-equivariant actor OFF, so a ``highspeed_stride2``
checkpoint loads with ``--warm_start``. Register with
``Dhav1wVelocityEstimatorRunner``.

``dhav1w_highspeed_stride3_ppo_runner_cfg``: the algorithm becomes
``SymmetricVelocityEstimatorPPO`` (``rl/symmetric_ppo.py``): left/right
mirror loss ramped 0 -> 0.5 over the first 200 updates, then from update 300
mirror data augmentation (Mittal et al., ICRA 2024) with the mirror loss held
at 0.1, mirrored batches also train the velocity estimator. The staging
matters for a warm start: the stride2 trot is lopsided (-7 deg lean, right
hips tucked 0.3 rad more than the left), so mirrored samples start far from
the policy and would mostly be clipped. The mirror maps are Manit's
(``rl/symmetry.py``); the network is unchanged.

``dhav1w_highspeed_stride3_nomirror_ppo_runner_cfg``: stock velocity-estimator
PPO (the ablation of the symmetry).
"""

import copy
import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SymmetricVelocityEstimatorPpoCfg

from .highspeed_stride2_rl_cfg import dhav1w_highspeed_stride2_ppo_runner_cfg

_MAX_ITERATIONS = 2_500
_SYMMETRY_FUNC = "xterra_loco.mjlab.rl.symmetry:dhav1w_symmetry"


def _with_symmetry(cfg: RslRlOnPolicyRunnerCfg) -> RslRlOnPolicyRunnerCfg:
    base = cfg.algorithm
    cfg.algorithm = SymmetricVelocityEstimatorPpoCfg(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.name != "class_name"},
        symmetry_cfg={"data_augmentation_func": _SYMMETRY_FUNC},
    )
    return cfg


def dhav1w_highspeed_stride3_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = _with_symmetry(copy.deepcopy(dhav1w_highspeed_stride2_ppo_runner_cfg()))
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3"
    return cfg


def dhav1w_highspeed_stride3_nomirror_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride2_ppo_runner_cfg())
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_nomirror"
    return cfg

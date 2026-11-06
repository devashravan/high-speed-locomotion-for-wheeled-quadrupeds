"""Runner cfgs for the ``highspeed_stride3_gait`` tasks (see ``highspeed_stride3_gait_env_cfg.py``).

Both keep the stride3 networks (velocity-estimator actor, widths, activation,
critic, std cap 0.5), so a stride3 checkpoint loads with ``--warm_start``.
Register with ``Dhav1wVelocityEstimatorRunner``. Shared change:

E1. ``entropy_coef`` 0.008 -> 0.003 (Soumil Phase3 Stage 2). stride3 sat at the
    0.5 std cap with ~11 % at-cap falls that held the speed exam; Soumil found
    the same pattern was exploration noise (his deterministic model_4600 did
    not fall where training did). The cap stays; the policy may now lower its
    own std as the stride settles.

``dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg`` (main): the
mirror-equivariant actor (Soumil Phase3 Stage 4,
``VelocityEstimatorMLPModel(mirror=True)``):
``mu(s) = 0.5 * [f(s) + M_a f(M_s s)]``, exact for any weights, so no built-in
turn or lean can survive (his drift 14.6 m -> 0.4 m with no retraining; ours
open-loop -0.34 m/s with augmentation). The estimator is also trained on the
mirrored histories. Stock velocity-estimator PPO: augmentation and the mirror
loss would be no-ops on an equivariant mean. Caveat: from an EXACTLY symmetric
state the mean action is symmetric, so a deterministic straight start can only
leave the symmetric (rolling / bound) manifold through asymmetries in the
state; check the launch into the trot in sim2sim before trusting a checkpoint
(``scripts/mirror_policy.py`` tests this post hoc on any stride3 export).

``dhav1w_highspeed_stride3_gait_ppo_runner_cfg`` (ablation): the stride3
augmentation PPO at its final stage from update 0 (augmentation on, mirror
loss 0.1): the stride3 donor is already symmetric (``Loss/symmetry`` ~0.0035),
so the ramp is not needed.
"""

import copy
import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride2_rl_cfg import dhav1w_highspeed_stride2_ppo_runner_cfg
from .highspeed_stride3_rl_cfg import dhav1w_highspeed_stride3_ppo_runner_cfg

_MAX_ITERATIONS = 2_000
_ENTROPY = 0.003
_MIRROR_LOSS = 0.1


def dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride2_ppo_runner_cfg())
    assert not cfg.actor.obs_normalization, "the mirror point must be the zero vector"
    cfg.actor.mirror = True
    cfg.algorithm.entropy_coef = _ENTROPY
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_mirror"
    return cfg


def dhav1w_highspeed_stride3_gait_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_ppo_runner_cfg())
    cfg.algorithm = dataclasses.replace(
        cfg.algorithm,
        entropy_coef=_ENTROPY,
        mirror_loss_coeff_max=_MIRROR_LOSS,
        mirror_loss_ramp=1,
        augment_start=0,
        mirror_loss_coeff_hold=_MIRROR_LOSS,
    )
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait"
    return cfg

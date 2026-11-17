"""RL config for the DHAV-1W split-head VPIES actor (``rl/split_vpies.py``).

Builds on :func:`.wheel_ff_vpies_rl_cfg.dhav1w_wheel_ff_vpies_ppo_runner_cfg`
(its encoder sizes, wheel feed-forward and PPO constants) and swaps the actor
for ``SplitVpiesActorCfg`` and the algorithm for ``SplitVpiesPpoCfg``.

Two stages, one network (identical parameter shapes, so stage 2 warm-starts
from stage 1 under the strict load):
  - Stage 1, ``wheels_locked=True`` (from scratch): the legs learn to walk and
    run on locked wheels; the whole forward command goes to the leg head.
    PPO: entropy 0.002, std cap 0.6, init std 0.6, lr 1e-3 (at 0.005 every
    leg std sat at the 0.6 cap from iteration ~600 on).
  - Stage 2, ``wheels_locked=False`` (warm start): the wheels take the forward
    command up to ``split_cap`` (34 rad/s, 2.92 m/s) through the feed-forward
    and the wheel head, the legs the rest; the runner sets the wheel std to
    ``unlock_wheel_std`` (0.2). PPO settings: ``split_vpies_unlocked_rl_cfg.py``.

Mirror weights 0.55 / 0.45 (``mirror_bias`` 0.05) at a standstill, gated off
as the legs move (``mirror_bias_gate_speed`` 4 rad/s): exact equivariance
kept the deterministic policy from starting a trot out of a symmetric stand,
and a constant bias yawed the running gait.

The env must provide the leg estimator's label group ``leg_vel_target``
(vx - mean wheel speed x R, vy, vz) next to ``vel_target``.

Architecture change: train from scratch, and commit the config together with
the checkpoint it produced (README section 1).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesActorCfg, SplitVpiesPpoCfg
from xterra_loco.mjlab.rl.runner import XTerraSplitVpiesRunner

from .rl_cfg import _assert_dhav1w_deploy_contract
from .wheel_ff_vpies_rl_cfg import dhav1w_wheel_ff_vpies_ppo_runner_cfg

# Wheel share of the forward command (rad/s): at 34 a trot with 10 kg on top
# still has ~11 N of net wheel thrust; above ~35 it has none.
_SPLIT_CAP = 34.0
_UNLOCK_WHEEL_STD = 0.2
# Mirror weights 0.55 / 0.45 at a standstill: an exactly equivariant mean
# cannot start a trot from a symmetric stand. Gated off as the legs move
# (4 rad/s: standing ~0.97, trotting ~0), since a constant bias yaws the
# running gait (see rl/split_vpies.py).
_MIRROR_BIAS = 0.05
_MIRROR_BIAS_GATE_SPEED = 4.0  # rad/s, leg joint-speed norm


class Dhav1wSplitVpiesRunner(XTerraSplitVpiesRunner):
    """Split-head VPIES runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_split_vpies_ppo_runner_cfg(
    wheels_locked: bool,
    entropy_coef: float = 0.002,
    std_cap: float = 0.6,
    init_std: float = 0.6,
    learning_rate: float = 1.0e-3,
) -> RslRlOnPolicyRunnerCfg:
    """Split-head VPIES runner cfg; PPO defaults are stage 1's (see the module docstring)."""
    cfg = dhav1w_wheel_ff_vpies_ppo_runner_cfg(
        entropy_coef=entropy_coef,
        std_cap=std_cap,
        init_std=init_std,
        learning_rate=learning_rate,
    )
    cfg.actor = SplitVpiesActorCfg(
        **{k: v for k, v in vars(cfg.actor).items() if k != "class_name"},
        wheels_locked=bool(wheels_locked),
        split_cap=_SPLIT_CAP,
        unlock_wheel_std=_UNLOCK_WHEEL_STD,
        mirror_bias=_MIRROR_BIAS,
        mirror_bias_gate_speed=_MIRROR_BIAS_GATE_SPEED,
    )
    cfg.algorithm = SplitVpiesPpoCfg(**{k: v for k, v in vars(cfg.algorithm).items() if k != "class_name"})
    cfg.experiment_name = "mjlab/dhav1w_split_vpies"
    return cfg

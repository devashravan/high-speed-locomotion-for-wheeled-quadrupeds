"""RL config for stage 2 of the DHAV-1W split-head VPIES ladder: wheels unlocked.

Builds on :func:`.split_vpies_rl_cfg.dhav1w_split_vpies_ppo_runner_cfg` with
``wheels_locked=False``. Same network as stage 1, so it warm-starts from a
stage 1 checkpoint under the strict load.

What unlocking does (``rl/split_vpies.py``):
  - The forward command splits on every history frame: the wheels take
    min(vx, 34 rad/s x R = 2.92 m/s) through the skid-steer feed-forward plus
    the wheel head; the leg head gets the rest, vx - v_wheels (0 up to
    2.92 m/s). The wheel head's last layer starts at zero, so the wheel
    targets start as the feed-forward alone.
  - The wheel path (encoders, head) trains; the runner sets the wheel action
    std to ``unlock_wheel_std`` (0.2 = 1 rad/s) on the warm start.

Changes against stage 1:
  - ``leg_lr_scale`` 0.1: the leg path trains at a tenth of the adaptive PPO
    rate. It comes trained; the wheel head starts from zero and the critic
    from locked-wheel values, so early advantages are noisy.
  - std cap 0.6 -> 0.5: the legs mostly hold their stance under the wheels.
    The warm start projects the donor's leg std (0.6) onto the cap.
  - ``mirror_bias`` 0.05 -> 0: the bias is gated off by leg joint speed only,
    and on wheels the legs stand still while the robot rolls, so it would stay
    on for the whole run (a constant bias yawed stage 1 +14 deg in 13 s), and
    it weights the wheel outputs too. The symmetric feed-forward now starts
    the motion. If a noise-free start locks the trot again, gate it on wheel
    speed as well.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesActorCfg, SplitVpiesPpoCfg

from .split_vpies_rl_cfg import dhav1w_split_vpies_ppo_runner_cfg

_STD_CAP = 0.5
_LEG_LR_SCALE = 0.1
_MIRROR_BIAS = 0.0


def dhav1w_split_vpies_unlocked_ppo_runner_cfg(
    entropy_coef: float = 0.002,
    std_cap: float = _STD_CAP,
    learning_rate: float = 1.0e-3,
    leg_lr_scale: float = _LEG_LR_SCALE,
) -> RslRlOnPolicyRunnerCfg:
    """Stage 2 split-head VPIES runner cfg (see the module docstring)."""
    cfg = dhav1w_split_vpies_ppo_runner_cfg(
        wheels_locked=False,
        entropy_coef=entropy_coef,
        std_cap=std_cap,
        init_std=std_cap,
        learning_rate=learning_rate,
    )
    assert isinstance(cfg.actor, SplitVpiesActorCfg)
    assert isinstance(cfg.algorithm, SplitVpiesPpoCfg)
    cfg.actor.mirror_bias = _MIRROR_BIAS
    cfg.algorithm.leg_lr_scale = float(leg_lr_scale)
    return cfg

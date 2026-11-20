"""RL config for stage 2 of the DHAV-1W split-head VPIES ladder: wheels unlocked.

Builds on :func:`.split_vpies_rl_cfg.dhav1w_split_vpies_ppo_runner_cfg` with
``wheels_locked=False``. Same network as stage 1, so it warm-starts from a
stage 1 checkpoint under the strict load.

What unlocking does (``rl/split_vpies.py``):
  - The forward command splits on every history frame: the wheels take
    min(vx, 32 rad/s x R = 2.75 m/s) through the skid-steer feed-forward plus
    the wheel head; the leg head gets the rest, vx - v_wheels (0 up to
    2.75 m/s). The wheel head's last layer starts at zero, so the wheel
    targets start as the feed-forward alone.
  - The wheel path (encoders, head) trains; the runner sets the wheel action
    std to ``unlock_wheel_std`` (0.2 = 1 rad/s) on the warm start.

Changes against stage 1:
  - ``split_cap`` 34 -> 30 rad/s and wheel targets soft-limited at 36 rad/s
    (identity up to 34): run 2026-11-17_22-12-58 (cap 34, no limit) commanded
    40-43 rad/s (feed-forward +3.8 rad/s of loss compensation, then the
    head's residual), so the wheels spun at 35-38 rad/s with their torque
    saturated and the legs, sweeping only 2.1-2.4 m/s against the body,
    topped out near 5.5 m/s. At 30 the feed-forward asks ~33.7 rad/s on a
    straight run, leaving ~2.9 N m (34 N) per wheel to push with; the 2 rad/s
    over the knee covers turning at speed and the head's corrections.
    Then 30 -> 32: run 2026-11-18_22-16-01 (30) never saturated the wheels,
    but at 4.5-5 m/s the stance axles moved 0.3-0.55 m/s faster than the
    rims (~2.5 m/s), so every stance braked the robot. At 32 the feed-forward
    asks ~35.7 rad/s (soft-limited to ~35.3), the rims run ~2.8 m/s and
    ~1.9 N m (21 N) per wheel is left at 33 rad/s.
  - Soft limit 34 / 36 -> 38 / 40 rad/s (knee / max). On a rolling wheel a
    leg pushes only through wheel torque, 0.5 x (target - omega) from the
    velocity loop: run 2026-11-19_20-02-23 at 5 m/s had stance targets at
    ~35.3 (soft-limited) against ~29.8 rad/s, ~2.75 N m (~32 N) per wheel,
    where the motor gives ~4.7 N m. Pushing harder only slowed the wheel,
    and the stroke shrank (~9 cm at 5 Hz against stage 1's ~16 cm at
    4 Hz). The straight-run feed-forward (~35.7) now sits under the knee,
    so the room above is the wheel head's: ~+4 rad/s while a wheel is down
    is ~4.5 N m (~52 N). The same room in swing spins a lifted wheel past
    its axle speed, which brakes it at touchdown; Phase 2's
    ``wheel_contact_slip`` -1 charges that.
  - ``leg_lr_scale`` 0.3: the leg path trains at 0.3 x the adaptive PPO rate.
    It comes trained; the wheel head starts from zero and the critic from
    locked-wheel values, so early advantages are noisy. 0.1 at first; 0.3
    so the legs can learn a faster stroke once the speed cap passes 5 m/s
    (run 2026-11-18_22-16-01 ran 0.3 without the gait breaking down).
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

_SPLIT_CAP = 32.0  # rad/s; stage 1's 34 never applied (wheels locked)
_WHEEL_TARGET_MAX = 40.0  # rad/s, soft limit on feed-forward + head
_WHEEL_TARGET_KNEE = 38.0  # rad/s, identity below
_STD_CAP = 0.5
_LEG_LR_SCALE = 0.3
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
    cfg.actor.split_cap = _SPLIT_CAP
    cfg.actor.wheel_target_max = _WHEEL_TARGET_MAX
    cfg.actor.wheel_target_knee = _WHEEL_TARGET_KNEE
    cfg.algorithm.leg_lr_scale = float(leg_lr_scale)
    return cfg

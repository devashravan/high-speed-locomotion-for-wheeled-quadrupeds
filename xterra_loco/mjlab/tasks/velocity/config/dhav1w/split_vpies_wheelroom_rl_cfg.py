"""RL config for the DHAV-1W split-head VPIES "wheel room" stage (Exp A7,
``phase2_env_cfg_split_vpies_wheelroom.py``).

A6's :func:`.split_vpies_legwork_rl_cfg.dhav1w_split_vpies_legwork_ppo_runner_cfg`
with the wheel target soft limit moved up 2 rad/s: knee / max 38 / 40 ->
40 / 42 rad/s. Everything else is inherited: ``split_cap`` 32 (so the leg
head's input v_legs = vx - v_wheels is unchanged at every command), network,
PPO, entropy, std cap, ``clip_actions`` and every deploy-contract field. The
soft limit sits inside the actor (``rl/split_vpies.py`` :func:`soft_limit`,
also in the JIT export); the env still clips wheel targets at +-45 rad/s and
the actuator, its curve and the XML are untouched.

Why (A6 resumed run 2026-11-24_16-48-44, ``model_1100``, eval_policy wheel
stats, flat, commands 5.7-6.6 m/s):
  - Body speed flat at 5.76-5.85 m/s from a 5.7 command up.
  - Front wheel targets average 38.3-38.5 rad/s, inside the 38-40 bend, peaks
    39.99; the wheels run ~34.7 rad/s (rim ~2.98 m/s). Rear targets ~36.2,
    below the knee: the policy's choice, not the limit.
  - Front stance slip -0.2 to -0.25 m/s: the stance contact moves at
    ~3.18 m/s (body minus the leg's 2.65 m/s sweep), faster than the rim, so
    each front touchdown brakes. Zero slip needs ~37 rad/s.
  - Steady state of the wheel loop 0.5 (target - w) against the actuator curve
    14 (1 - w / 45) N.m and the losses (0.2 + 0.0339 w + ~0.5 rolling): a
    38.4 target gives 34.65 rad/s on the ground (measured 34.7). With the max
    at 42 (mean target ~40.4) it gives ~36.5-37, near zero slip with
    ~0.2-0.7 N.m left to push with; above a ~43 target the wheel stops at
    ~38.5 rad/s on the ground with no torque left, the failure the limit was
    added for (``split_vpies_unlocked_rl_cfg.py``).

Same parameter shapes: A6 ``model_1100.pt`` warm-starts under the strict load
(the limit constants are plain attributes, not state).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesActorCfg

from .split_vpies_legwork_rl_cfg import dhav1w_split_vpies_legwork_ppo_runner_cfg

_WHEEL_TARGET_KNEE = 40.0  # rad/s, identity below (A6: 38)
_WHEEL_TARGET_MAX = 42.0  # rad/s, soft limit on feed-forward + head (A6: 40)


def dhav1w_split_vpies_wheelroom_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """A6's runner cfg with the wheel target soft limit at 40 / 42 rad/s."""
    cfg = dhav1w_split_vpies_legwork_ppo_runner_cfg()
    assert isinstance(cfg.actor, SplitVpiesActorCfg)
    cfg.actor.wheel_target_knee = _WHEEL_TARGET_KNEE
    cfg.actor.wheel_target_max = _WHEEL_TARGET_MAX
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_wheelroom"
    return cfg

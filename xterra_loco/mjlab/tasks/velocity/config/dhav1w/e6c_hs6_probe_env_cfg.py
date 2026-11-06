"""E6c: E1 + the E6 command / curriculum changes, NO CPG (the E6 control).

Builds on :func:`.e1_hs6_env_cfg.dhav1w_hs6_env_cfg`. E6 adds the CPG on top
of exactly these changes, so E6 vs E6c isolates the CPG and E6c vs E1
isolates the curriculum changes.

Why (E5 s42 run, cap stuck near 3.1 m/s from ~1700 iterations):
- The probe lane (envs commanded just above the cap, never scored) reached
  only ``min(1.2 cap, cap + 0.5)`` and half its forward probes were NEGATIVE,
  i.e. reverse commands of up to -3.6 m/s while the reverse cap is 1.0. So
  few envs ever practised speeds past the wheel ceiling.
  -> 20 % of envs, reach ``min(1.3 cap, cap + 0.8)``, forward probes positive.

Unchanged on purpose: the curriculum's gates. In that run the raise was
blocked by the at-cap fall fraction (~0.10 vs ``max_fall_frac_up`` 0.08),
not by tracking (rel_err ~0.08 < 0.20, abs_err ~0.24 < 0.35). That is a
real stability limit; loosening it would only trade falls for speed.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .e1_hs6_env_cfg import dhav1w_hs6_env_cfg

PROBE_FRAC = 0.20
PROBE_GAIN = 1.3
PROBE_ABS = 0.8


def apply_probe_lane(cfg: ManagerBasedRlEnvCfg) -> None:
    """Widen the above-cap probe lane (training only)."""
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.rel_probe_envs = PROBE_FRAC
    twist.probe_gain = PROBE_GAIN
    twist.probe_abs = PROBE_ABS
    twist.probe_x_forward_only = True


def dhav1w_hs6_probe_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_hs6_env_cfg(play=play)
    if not play:
        apply_probe_lane(cfg)
    return cfg

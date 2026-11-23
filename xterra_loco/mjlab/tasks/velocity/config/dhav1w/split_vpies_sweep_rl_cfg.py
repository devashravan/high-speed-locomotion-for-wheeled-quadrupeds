"""RL config for the DHAV-1W split-head VPIES "sweep" stage (Exp A3,
``phase2_env_cfg_split_vpies_sweep.py``).

As :func:`.split_vpies_stroke_rl_cfg.dhav1w_split_vpies_stroke_ppo_runner_cfg`
(stage 2 network, split 32 rad/s, wheel soft limit 38 / 40, ``leg_lr_scale``
0.3, split-VPIES PPO + CaT, entropy 0.002, std cap 0.5), own experiment name.
The stroke 2 stage's entropy 0.0005 / std cap 0.35 are not kept: run
2026-11-22_17-09-08_stroke2's leg stds collapsed (calf 0.16 -> 0.08) and the
wheel stds still sat at the cap.

Same network: a Phase 2 checkpoint warm-starts under the strict load.
``clip_actions`` and every deploy-contract field are inherited untouched.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_stroke_rl_cfg import dhav1w_split_vpies_stroke_ppo_runner_cfg


def dhav1w_split_vpies_sweep_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 2 split-head VPIES runner cfg with CaT, for the sweep stage."""
    cfg = dhav1w_split_vpies_stroke_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_sweep"
    return cfg

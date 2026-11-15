"""Runner cfg and robot runner for SprintTrotStride (12-frame actor history).

The PPO / network config is :func:`.moe_blend_sym_h12_rl_cfg.dhav1w_moe_blend_sym_h12_ppo_runner_cfg`
unchanged. The runner differs only in how it restores terrain levels: the
SprintTrotStride grid has 6 columns (flat, random_rough, obstacles, blocks,
drop, uneven), the same count as SweepWideBlend's (flat, random_rough,
obstacles, stairs, two slopes), so a column-count check would put model_33196's
stairs and slope levels on blocks, drop and uneven. Checkpoints saved before
column names were stored therefore restart terrain levels at row 0 (the speed
cap is restored as before).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_blend_sym_h12_rl_cfg import Dhav1wMoeHistoryRunner, dhav1w_moe_blend_sym_h12_ppo_runner_cfg


class Dhav1wMoeStrideRunner(Dhav1wMoeHistoryRunner):
    """:class:`Dhav1wMoeHistoryRunner` that restores terrain levels only from a
    checkpoint whose column names match."""

    require_terrain_names = True


def dhav1w_moe_stride_h12_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    return dhav1w_moe_blend_sym_h12_ppo_runner_cfg(**moe_kwargs)

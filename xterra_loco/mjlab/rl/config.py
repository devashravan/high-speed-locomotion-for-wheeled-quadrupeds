"""Config dataclasses for the xTerra models and algorithms (mirrors ``mjlab/rl/config.py``).

Every field is passed to the class named by ``class_name`` as a keyword
argument, and lands in ``agent.yaml``, which is how the architecture is rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlPpoAlgorithmCfg


# --- VPIES without scaffold (Ma et al., RA-L 2026) ---------------------------
# Sizes are Table I unless marked "not in paper".
@dataclass
class VpiesActorCfg(RslRlModelCfg):
    class_name: str = "xterra_loco.mjlab.rl.vpies:VpiesActor"
    # Actor obs layout: per-frame term widths, in the env's term order.
    term_dims: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3)
    history_long: int = 50  # W_l
    history_short: int = 5  # W_s
    short_hidden_dims: tuple[int, ...] = (128,)  # short encoder [128, 64]
    short_out_dim: int = 64
    long_frame_hidden_dims: tuple[int, ...] = (64,)  # per-frame MLP -> 32 ch (not in paper)
    long_channels: int = 32
    long_kernels: tuple[int, ...] = (8, 5, 5)
    long_strides: tuple[int, ...] = (4, 1, 1)
    long_out_dim: int = 64  # d_l (not in paper)
    est_hidden_dims: tuple[int, ...] = (128, 64, 32)  # velocity estimator


@dataclass
class VpiesPpoCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.vpies_ppo:VpiesPPO"
    est_learning_rate: float = 1.0e-3

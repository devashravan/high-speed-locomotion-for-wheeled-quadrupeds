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


# --- Velocity estimator (concurrent body-velocity estimator, IROS 2025) -------
@dataclass
class VelocityEstimatorModelCfg(RslRlModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.velocity_estimator.VelocityEstimatorMLPModel`."""

    estimator_hidden_dims: tuple[int, ...] = (256, 128)
    estimator_activation: str = "elu"
    estimator_target_group: str = "estimator_target"
    wheel_ff: dict | None = None
    """Optional skid-steer wheel feed-forward (half_track, radius, scale,
    ramp_updates); columns come from velocity_estimator.ACTOR_TERMS."""
    mirror: bool = False
    """Left/right mirror-equivariant mean action (velocity_estimator.mirror_maps)."""
    class_name: str = "xterra_loco.mjlab.rl.velocity_estimator:VelocityEstimatorMLPModel"


@dataclass
class VelocityEstimatorPpoCfg(RslRlPpoAlgorithmCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.velocity_estimator_ppo.VelocityEstimatorPPO`."""

    estimator_learning_rate: float = 1.0e-3
    class_name: str = "xterra_loco.mjlab.rl.velocity_estimator_ppo:VelocityEstimatorPPO"


# --- Mixture of Experts (He et al., Front. Robot. AI 13:1788395, 2026) ---------
# Gate [128, 64] and top-1 routing are the paper's. ``hidden_dims`` /
# ``activation`` (inherited) are each expert's. See moe.py for ``routing``.
@dataclass
class MoeActorCfg(RslRlModelCfg):
    class_name: str = "xterra_loco.mjlab.rl.moe:MoeActor"
    num_experts: int = 2
    top_k: int = 1
    routing: str = "sparse"  # "sparse" (paper) | "sparse_st" (ours) | "dense"
    gate_hidden_dims: tuple[int, ...] = (128, 64)
    gate_activation: str = "elu"
    speed_obs_index: int | None = None
    """Column of the flat actor vector with the newest commanded vx (logging only)."""
    estimator_hidden_dims: tuple[int, ...] | None = None
    """Concurrent velocity estimator (None = off); its v_hat feeds gate and experts."""
    estimator_activation: str = "elu"
    estimator_target_group: str = "estimator_target"
    phase_hidden_dims: tuple[int, ...] | None = None
    """Gait-phase estimator (None = off): per-leg contact and time since touchdown,
    regressed against ``phase_target_group``; its estimate feeds gate and experts."""
    phase_activation: str = "elu"
    phase_target_group: str = "phase_target"


@dataclass
class MoePpoCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.moe_ppo:MoePPO"
    moe_aux_coef: float = 0.01  # c_moe in Eq. 7 (not in paper)
    moe_dead_frac: float = 0.01  # an expert routed < this fraction counts as dead
    wheel_action_ids: tuple[int, ...] = ()
    speed_band_edges: tuple[float, ...] = ()
    """|vx_cmd| edges (m/s) of the routing-per-speed-band log."""
    estimator_learning_rate: float = 1.0e-3  # only used with an actor estimator
    phase_learning_rate: float = 1.0e-3  # only used with an actor phase estimator
    kl_on_kept_routes: bool = False
    """Step the adaptive LR on the KL of states that kept their rollout expert."""
    project_std: bool = False
    """Clamp the std parameter into the actor's std_range after every step."""
    wheel_std_max: float | None = None
    """With project_std: also clamp the wheel dims (wheel_action_ids) to this cap."""
    leg_std_max: float | None = None
    """With project_std: also clamp the other (leg) dims to this cap."""
    moe_gate_entropy_coef: float = 0.0
    """Weight of the mean per-state gate entropy in the loss (0 = off): makes
    each routing decision confident while ``moe_aux_coef`` keeps usage balanced."""


# --- MoE with a speed-supervised gate (moe_route_ppo.py) -----------------------
@dataclass
class MoeRoutePpoCfg(MoePpoCfg):
    class_name: str = "xterra_loco.mjlab.rl.moe_route_ppo:MoeRoutePPO"
    route_v0: float = 3.8
    """Measured |v_x| (m/s) at which the routing label is 0.5."""
    route_width: float = 0.2
    """Width (m/s) of the label's sigmoid."""
    route_coef_start: float = 0.5
    route_coef_end: float = 0.05
    route_anneal_iters: int = 1500
    """Routing-loss weight: cosine start -> end over this many updates, then end."""
    route_high_expert: int = 1
    """Expert that takes the high-speed side of the label."""
    upcycle_from: int | None = 0
    """One-shot, on loading a checkpoint from before this algorithm: copy this
    expert into the others (None = off)."""
    tie_until_fast_share: float | None = None
    """From scratch: after every update copy expert ``upcycle_from`` into the
    others until this share of the batch moves faster than route_v0 -
    route_width, then stop for good (None = off). The high expert would
    otherwise start the high-speed regime untrained."""
    symmetry_coef: float = 0.0
    """Weight of the left/right mirror loss on the mean action (0 = off)."""


# --- MoE-route with staged std caps and entropy (moe_std_schedule_ppo.py) -------
@dataclass
class MoeStdSchedulePpoCfg(MoeRoutePpoCfg):
    class_name: str = "xterra_loco.mjlab.rl.moe_std_schedule_ppo:MoeStdSchedulePPO"
    std_stages: tuple[tuple[float, ...], ...] = ()
    """``(start_iter, start_speed, wheel_cap, leg_cap, entropy_coef)`` per stage
    (replaces ``wheel_std_max`` / ``leg_std_max``, which must stay None).
    A stage starts once the previous ramp is done and the update count reaches
    ``start_iter`` or the batch's ``|vx|`` quantile reaches ``start_speed``
    (<= 0: iteration only)."""
    std_ramp_iters: int = 300
    """Updates over which each stage ramps linearly to its caps."""
    std_speed_quantile: float = 0.95
    """Quantile of the batch's true ``|vx|`` (smoothed) tested against ``start_speed``."""


# --- MoE-route with a penalty on the wheel actor mean beyond the clip (moe_wheel_mean_ppo.py) ---
@dataclass
class MoeWheelMeanPpoCfg(MoeStdSchedulePpoCfg):
    class_name: str = "xterra_loco.mjlab.rl.moe_wheel_mean_ppo:MoeWheelMeanPPO"
    wheel_mean_coef: float = 0.0
    """Weight of ``mean(relu(|mu_wheel| - wheel_mean_limit)^2)`` in the actor loss (0 = logged only)."""
    wheel_mean_limit: float = 9.0
    """Executable range of the raw wheel action: the wheel target clip / the wheel action scale
    (45 rad/s / 5 rad/s per unit)."""
    wheel_mean_warmup_iters: int = 0
    """Updates of the run over which ``wheel_mean_coef`` ramps linearly from 0 (restarts on every resume)."""


# --- MoE std-schedule PPO kickstarted by A10 + a retention copy (kickstart_ppo.py) ----------------
@dataclass
class KickstartPpoCfg(MoeStdSchedulePpoCfg):
    class_name: str = "xterra_loco.mjlab.rl.kickstart_ppo:KickstartPPO"
    teacher_path: str | None = None
    """TorchScript sprint teacher (N, 3000) -> (N, 16); None = retention only."""
    teacher_obs_group: str = "teacher_a10"
    teacher_wheel_clip: float | None = 8.0
    """Clamp the teacher's wheel actions to +-this (raw units; 8 x 5 = 40 rad/s)."""
    route_obs_group: str = "distill_route"
    bc_action_weights: tuple[float, ...] = ()
    """Per action dim (16); () = all 1. DISTIL_PROGRESS.md §3.3: 1 / label variance."""
    a_coef_start: float = 0.5
    a_coef_end: float = 0.1
    a_anneal_iters: int = 1500
    a_warmup_iters: int = 0
    """lambda_A is multiplied by min(1, k / a_warmup_iters) (0 = no warm-up)."""
    b_coef_start: float = 1.0
    b_coef_end: float = 0.1
    b_hold_iters: int = 300
    b_anneal_iters: int = 1500
    a_min_vx: float = 4.5
    a_max_vy: float = 0.3
    a_max_wz: float = 0.3
    a_max_payload_kg: float = 10.0
    a_max_lag_steps: int = 4
    """Physics steps (5 ms): 4 = 20 ms, the largest latency A10 passed (§3.2)."""
    bc_reduction: str = "active"
    """"active": each term / its own active-sample count (P4); "batch": both / the batch size (§7)."""
    teacher_action_weights: tuple[float, ...] = ()
    """Per-dimension multipliers on ``bc_action_weights`` for the A10 term only (empty = ones)."""
    retention_action_weights: tuple[float, ...] = ()
    """Per-dimension multipliers on ``bc_action_weights`` for the retention term only (empty = ones)."""
    label_bounds_obs_group: str | None = None
    """Observation group of raw-action torque bounds both teachers' labels are clamped into (None = off)."""
    restart_on_load: bool = False
    """Ignore the checkpoint's ``kickstart_state``: schedule from 0 and the loaded student as the retention anchor
    (a new distillation stage resumed from an earlier distillation run; §8)."""

"""RL configuration for the xTerra DHAV-1W (wheeled) velocity tasks.

The actor obs group is 6 frames of a 60-dim one-step obs (3 command +
3 ang_vel + 3 gravity + 16 joint_pos with zeroed wheels + 16 joint_vel +
16 actions + 3 pose_commands) = 360 dims, laid out TERM-MAJOR: mjlab flattens
each term's history buffer oldest->newest and concatenates per term. The stock
``MLPModel`` actor consumes that vector verbatim.

MJLab instantiates runners as ``runner_cls(env, cfg, log_dir, device)``, so the
deploy-contract assertion below — interleaved per-leg action layout and 16-slot
joint ordering — is forced through a runner subclass. It matters because mjlab
resolves action-term joints in natural model order and the contract depends on
the MJCF joint nesting (see env_cfgs.py docstring).
"""

import dataclasses
from dataclasses import dataclass

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from xterra_loco.mjlab.rl import XTerraOnPolicyRunner

# 3 command + 3 base_ang_vel + 3 projected_gravity + 16 joint_pos (wheels
# zeroed) + 16 joint_vel + 16 actions + 3 pose_commands. The runner derives
# this from the env for deploy.yaml; kept here as the documented contract.
DHAV1W_NUM_ONE_STEP_OBS = 60

_LEG_ORDER = ("FL", "FR", "RL", "RR")
_EXPECTED_ACTION_TERMS = [
    f"{kind}_{leg}" for leg in _LEG_ORDER for kind in ("Pos", "Vel")
]
_EXPECTED_JOINT_ORDER = [
    f"{leg}_{j}_joint" for leg in _LEG_ORDER for j in ("hip", "thigh", "calf", "wheel")
]


def _assert_dhav1w_deploy_contract(env) -> None:
    """Fail fast if the built env's action/joint layout drifts from the
    interleaved deploy contract (identity remap in the controller)."""
    base_env = getattr(env, "unwrapped", env)
    am = base_env.action_manager

    assert list(am.active_terms) == _EXPECTED_ACTION_TERMS, (
        f"dhav1w action terms {list(am.active_terms)} != deploy order "
        f"{_EXPECTED_ACTION_TERMS}"
    )
    dims = list(am.action_term_dim)
    assert dims == [3, 1] * 4, f"dhav1w action term dims {dims} != [3,1]*4"
    flat_targets = [n for t in _EXPECTED_ACTION_TERMS for n in am.get_term(t).target_names]
    assert flat_targets == _EXPECTED_JOINT_ORDER, (
        f"dhav1w flat action joint order {flat_targets} != deploy order "
        f"{_EXPECTED_JOINT_ORDER}"
    )

    robot = base_env.scene["robot"]
    assert list(robot.joint_names) == _EXPECTED_JOINT_ORDER, (
        f"dhav1w model joint order {list(robot.joint_names)} != deploy order "
        f"{_EXPECTED_JOINT_ORDER} (obs blocks index joints in model order)"
    )


# --- Runner -----------------------------------------------------------------
class Dhav1wVelocityRunner(XTerraOnPolicyRunner):
    """Stock PPO runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


# --- PPO config (hyperparameters unchanged from the HIM pipeline) -----------
_PPO_CFG = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.01,
    num_learning_epochs=5,
    num_mini_batches=8,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
)

_CRITIC_CFG = RslRlModelCfg(
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=False,
)


def dhav1w_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Base PPO runner cfg for the dhav1w envs.

    Pair with :class:`Dhav1wVelocityRunner` (60-dim one-step obs x 6 frames).
    """
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                # Per-dimension std in LINEAR space. "scalar" names the
                # parameterization (vs "log"), not the shape: rsl_rl builds
                # ``std_param = init_std * ones(output_dim)``, so this is a
                # 16-vector, one std per action dim. Checkpoints carry all 16.
                "std_type": "scalar",
                # Cap the std at 4.0 (rsl_rl's default max is 1e6, i.e.
                # unbounded) to close the wheel free-entropy channel: the wheel
                # action terms are scale 5.0 into a (-60, +60) velocity-target
                # clip, so |action| > 12 saturates, every reward gradient w.r.t.
                # a wheel action is identically zero out there, and entropy_coef
                # keeps paying to grow the std. Observed wheel std climbing
                # 1.18 -> 84.0 over 10.6k iters at a steady ~7e-3/iter while the
                # 12 leg dims sat at 0.68. ``Policy/mean_std`` averages all 16,
                # so this reads as a whole-policy runaway when it is not — log
                # the leg and wheel groups separately.
                #
                # 4.0 is where the wheel's usable range runs out: 3*sigma = 12 is
                # exactly the clip saturation point, so ~99.7% of samples land
                # where the reward can see them. Legs operate at 0.42-0.85, so
                # this never binds on them (a leg dim at 4.0 would be 1.0 rad of
                # noise at the 0.25 position scale).
                #
                # The cap bites in the gradient, not just at sampling time:
                # ``update()`` builds the Normal from
                # ``std_param.clamp(*std_range)`` and ``entropy`` reads that
                # Normal, so clamping zeroes the entropy gradient per-dim above
                # the cap.
                #
                # Warm starts: a checkpoint saved with std > 4.0 loads its raw
                # parameter unchanged, so the EFFECTIVE std is capped but the
                # stored number stays misleading until it decays back under 4.0.
                "std_range": (1e-6, 4.0),
            },
        ),
        critic=_CRITIC_CFG,
        algorithm=_PPO_CFG,
        experiment_name="mjlab/dhav1w_minimal_him_velocity",
        save_interval=100,
        num_steps_per_env=100,
        max_iterations=5_000,
        # The runner writes a TorchScript ``model_<N>_jit.pt`` next to every
        # ``model_<N>.pt`` (xTerra's evaluator loads non-MLP actors only that
        # way). mjlab's default pattern ``model_.*.pt`` matches both and its
        # sort puts the jit file on top, so ``--resume`` would try to load
        # TorchScript as a checkpoint. Only digits before ``.pt`` resume.
        load_checkpoint=r"model_\d+\.pt",
        # Raw-action bound at the vecenv wrapper, clamped BEFORE env.step so
        # last_action obs, rate penalties and physics all see the bounded value.
        # 100 is the IsaacLab/controller contract value and a numerical-stability
        # bound only: unclamped, a raw-action/last_action feedback loop runs away
        # on the wheel slice (action_rate cascading -0.1 -> -1e6, Gaussian std ->
        # NaN, actions reaching ~1e8). The PHYSICAL wheel-speed bound is not here
        # — it is the velocity-target clip on the wheel action terms
        # (DHAV1W_WHEEL_VEL_LIMIT), enforced like a <velocity> ctrlrange.
        clip_actions=100.0,
    )


def dhav1w_phase1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner cfg for phase1 (the registered high-speed task).

    The base cfg with ``num_steps_per_env`` 100 -> 24: 8192 envs x 24 steps =
    196k transitions per update. PPO algorithm constants are left at the base
    cfg's values; phase1 owns its own cfg so the shared builder is not retuned
    for its sake.
    """
    cfg = dhav1w_ppo_runner_cfg()
    cfg.num_steps_per_env = 24
    return cfg


# --- Phase2: actor with a concurrent velocity estimator ---------------------
@dataclass
class EstimatorModelCfg(RslRlModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.estimator.EstimatorMLPModel`."""

    estimator_hidden_dims: tuple[int, ...] = (256, 128)
    estimator_activation: str = "elu"
    estimator_target_group: str = "estimator_target"
    wheel_ff: dict | None = None
    """Optional skid-steer wheel feed-forward (half_track, radius, scale,
    ramp_updates); columns come from estimator.ACTOR_TERMS."""
    mirror: bool = False
    """Left/right mirror-equivariant mean action (estimator.mirror_maps)."""
    class_name: str = "xterra_loco.mjlab.rl.estimator:EstimatorMLPModel"


@dataclass
class EstimatorPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.estimator.EstimatorPPO`."""

    estimator_learning_rate: float = 1.0e-3
    actor_freeze_updates: int = 0
    """Critic warm-up: the actor does not learn for this many PPO updates after the start."""
    estimator_before_ppo: bool = False
    """True = the old order (estimator trained before PPO; its drift inflates PPO's KL)."""
    max_learning_rate: float | None = None
    """Ceiling for the adaptive PPO learning rate on every minibatch (Codex round 25). None = off."""
    anchor_lambda: float = 0.0
    """Reference anchor weight at the thaw (round 32 option B); 0 = off."""
    anchor_lambda_end: float = 0.0
    anchor_decay_updates: int = 1000
    live_learning_epochs: int | None = None
    """PPO passes per update after the critic warm-up (None = ``num_learning_epochs``). The estimator keeps
    ``num_learning_epochs``."""
    anchor_mask_key: str | None = None
    """Masked anchor (arm 9): pull only the transitions the env flags in ``extras[key]`` toward the start policy,
    with its own Adam at ``anchor_learning_rate``. None = the old shared-optimiser anchor on every state."""
    anchor_learning_rate: float = 3e-5
    anchor_epochs: int = 1
    anchor_action_weights: tuple[float, ...] | None = None
    """Arm 20a: per-action weights on the masked anchor loss (no renormalisation); None = all 1."""
    anchor_weights_from_update: int = 0
    """First update of this run at which ``anchor_action_weights`` apply."""
    stand_bc_mask_key: str | None = None
    """Arm 20d: standing transitions flagged in extras[key] are cloned toward zero action (the default pose)."""
    stand_bc_learning_rate: float = 1e-5
    """Arm 20d: learning rate of the standing imitation's own Adam."""
    stand_bc_lambda: float | None = None
    """CleanScratch-1: weight of a standalone standing imitation (no reference anchor). None = only with the anchor."""
    stand_bc_min_samples: int = 0
    """CleanScratch-1: skip the standing imitation when fewer standing samples than this are in the rollout."""
    stand_bc_epochs: int = 1
    """CleanScratch-1: passes of ``num_mini_batches`` steps over the standing samples (standalone mode)."""
    launch_bc_weight_key: str | None = None
    """Arm 20f: the env's launch fade weight m(t) in extras[key]; None = no launch imitation."""
    launch_bc_teacher: str | None = None
    """Arm 20f: TorchScript teacher (raw actions in our action space)."""
    launch_bc_learning_rate: float = 1e-5
    launch_bc_term_dims: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3)
    """Arm 20f: widths of the actor observation terms (one frame), for building the teacher's history."""
    launch_bc_teacher_history: int = 12
    launch_bc_obs_group: str = "actor"
    anchor2_mask_key: str | None = None
    """Arm 20g: a second masked anchor (own Adam) toward the start policy on transitions flagged in extras[key]."""
    anchor2_learning_rate: float = 1e-5
    anchor2_cat_key: str | None = None
    """Arm 20h: per-transition category ids in extras[key] for per-category anchor2 deviation logging."""
    anchor_ref_path: str | None = None
    """Arm 20h-R: checkpoint whose actor is the anchor donor (None = the policy at the first update)."""
    risk_mask_key: str | None = None
    """Arm 20h-R: dangerous obstacle states flagged in extras[key] get an extra (mu - mu_ref)^2 term in the anchor2 pass."""
    risk_dilate_steps: int = 10
    risk_min_samples: int = 64
    class_name: str = "xterra_loco.mjlab.rl.estimator:EstimatorPPO"


def dhav1w_phase2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Phase1's runner cfg with the velocity-estimator actor.

    Same widths, activation (ELU) and PPO constants as phase1; the actor MLP
    reads ``[360-d actor obs, 3-d velocity estimate]``.
    """
    cfg = dhav1w_phase1_ppo_runner_cfg()
    cfg.actor = EstimatorModelCfg(
        **{f.name: getattr(cfg.actor, f.name)
           for f in dataclasses.fields(RslRlModelCfg) if f.name != "class_name"}
    )
    cfg.algorithm = EstimatorPpoAlgorithmCfg(
        **{f.name: getattr(cfg.algorithm, f.name)
           for f in dataclasses.fields(RslRlPpoAlgorithmCfg) if f.name != "class_name"}
    )
    # Exploration (after p2_run1): the wheel std climbed past 1.0 (= +-5 rad/s
    # target noise, ~+-0.43 m/s of ground speed at a 0.5 m/s command) because
    # wheel penalties are tiny and the entropy bonus kept paying. Halve the
    # bonus (mjlab's default) and cap every dim at 0.6 (= +-3 rad/s on wheels); legs sit near 0.3-0.4.
    cfg.algorithm.entropy_coef = 0.005
    cfg.actor.distribution_cfg = {
        **cfg.actor.distribution_cfg, "std_range": (1e-6, 0.6),
    }
    cfg.experiment_name = "mjlab/dhav1w_phase2_estimator"
    return cfg


def dhav1w_phase3_ppo_runner_cfg(stage: int = 8) -> RslRlOnPolicyRunnerCfg:
    """Phase2's runner cfg plus the Phase3 stage-dependent pieces.

    stage >= 4: mirror-symmetric actor (mean action equivariant under left/right).
    stage >= 7: wheel feed-forward in the actor, alpha ramped over 500 updates.
                NOTE: above the rolling limit a running stance needs the wheel
                HELD, while the feed-forward drives its target to the clip, so
                this stage is not meant to be combined with speed training.
                half_track = 0.1976 m (wheel y offset from the base in the MJCF),
                R = 0.086 m, wheel action scale 5.0.
    stage >= 2: entropy 0.005 -> 0.003, std cap 0.6 -> 0.5. In the first Stage 2
                run (4300-4694) the entropy rose 8.1 -> 8.9 and the leg std
                0.416 -> 0.432 without stopping, with the wheel std pinned at
                the 0.6 cap, while at-cap falls stayed at 11-14 % and the
                speed cap sat at 3.3 m/s; the deterministic policy did not
                fall at 3.3 m/s with the PS push, so the falls were noise.
    stage >= 8: hardware polish -- entropy 0.003 -> 0.001, std cap 0.5 -> 0.4.
    (Stages 3 = stair stepping, 4 = yaw robustness, 5 = speed, 6 = sideways
    live in the env cfg.)
    """
    cfg = dhav1w_phase2_ppo_runner_cfg()
    if stage >= 2:
        cfg.algorithm.entropy_coef = 0.003
        cfg.actor.distribution_cfg = {
            **cfg.actor.distribution_cfg, "std_range": (1e-6, 0.5),
        }
    if stage >= 4:
        cfg.actor.mirror = True
    if stage >= 7:
        cfg.actor.wheel_ff = {
            "half_track": 0.1976,
            "radius": 0.086,
            "scale": 5.0,
            "ramp_updates": 500,
        }
    if stage >= 8:
        cfg.algorithm.entropy_coef = 0.001
        cfg.actor.distribution_cfg = {
            **cfg.actor.distribution_cfg, "std_range": (1e-6, 0.4),
        }
    cfg.experiment_name = "mjlab/dhav1w_phase3"
    return cfg

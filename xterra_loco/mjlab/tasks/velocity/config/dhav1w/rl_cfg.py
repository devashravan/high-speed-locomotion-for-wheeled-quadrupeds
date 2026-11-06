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
from dataclasses import dataclass, field

from mjlab.rl import (
    RslRlBaseRunnerCfg,
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from xterra_loco.mjlab.rl import XTerraOnPolicyRunner
from xterra_loco.mjlab.rl.runner import XTerraDistillationRunner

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


# --- Phase3 stage 5c: clock-conditioned teacher ------------------------------
@dataclass
class TeacherModelCfg(RslRlModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.teacher.TeacherMLPModel`
    (377-d ``teacher`` group: actor layout + true velocity + contacts + clock)."""

    mirror: bool = True
    class_name: str = "xterra_loco.mjlab.rl.teacher:TeacherMLPModel"


def dhav1w_phase3_teacher_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage-5 runner cfg with the teacher actor on the ``teacher`` obs group.

    Plain PPO (no estimator loss: the teacher sees the true velocity), the
    stage-5 entropy / std cap, the same widths as the student so model_9799's
    weights widen into it (``scripts/make_teacher_init.py``).
    """
    cfg = dhav1w_phase3_ppo_runner_cfg(stage=5)
    cfg.actor = TeacherModelCfg(
        **{f.name: getattr(cfg.actor, f.name)
           for f in dataclasses.fields(RslRlModelCfg) if f.name != "class_name"},
        mirror=True,
    )
    cfg.algorithm = RslRlPpoAlgorithmCfg(
        **{f.name: getattr(cfg.algorithm, f.name)
           for f in dataclasses.fields(RslRlPpoAlgorithmCfg) if f.name != "class_name"}
    )
    # The critic reads the stage-5 critic terms plus the gait clock: the clock
    # rewards are a function of phase, which a clock-blind value function can
    # only see as noise (run 1). 9799's critic widens into it by ten zero columns.
    cfg.obs_groups = {"actor": ("teacher",), "critic": ("teacher_critic",)}
    cfg.experiment_name = "mjlab/dhav1w_phase3_teacher"
    return cfg


class Dhav1wTeacherRunner(Dhav1wVelocityRunner):
    """Teacher PPO runner: deploy contract + teacher obs layout asserted at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        from xterra_loco.mjlab.rl.teacher import check_teacher_layout

        check_teacher_layout(env, train_cfg)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


# --- Phase3 stage 5c: teacher -> student distillation -------------------------
@dataclass
class DistillationAlgorithmCfg:
    """Cfg for :class:`xterra_loco.mjlab.rl.distill.MixedDistillation`."""

    class_name: str = "xterra_loco.mjlab.rl.distill:MixedDistillation"
    num_learning_epochs: int = 1
    gradient_length: int = 8
    learning_rate: float = 1.0e-3
    max_grad_norm: float = 1.0
    loss_type: str = "mse"
    optimizer: str = "adam"
    beta_iters: int = 300
    """Updates over which the teacher-action share of the rollouts decays 1 -> 0."""
    estimator_coef: float = 1.0
    """Weight of the student's velocity-estimator loss next to the behaviour loss."""
    rnd_cfg: dict | None = None
    symmetry_cfg: dict | None = None


@dataclass
class RslRlDistillationRunnerCfg(RslRlBaseRunnerCfg):
    """Runner cfg for :class:`xterra_loco.mjlab.rl.runner.XTerraDistillationRunner`."""

    class_name: str = "DistillationRunner"
    student: EstimatorModelCfg = field(default_factory=EstimatorModelCfg)
    teacher: TeacherModelCfg = field(default_factory=TeacherModelCfg)
    algorithm: DistillationAlgorithmCfg = field(default_factory=DistillationAlgorithmCfg)
    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"student": ("actor",), "teacher": ("teacher",)}
    )


def dhav1w_phase3_student_runner_cfg() -> RslRlDistillationRunnerCfg:
    """Distil the clock teacher into the stage-5 student (model_9799's actor:
    360 -> 16, mirror, velocity estimator, no wheel feed-forward)."""
    base = dhav1w_phase3_ppo_runner_cfg(stage=5)
    common = {f.name: getattr(base, f.name) for f in dataclasses.fields(RslRlBaseRunnerCfg)}
    common.pop("obs_groups", None)
    cfg = RslRlDistillationRunnerCfg(
        **common,
        student=base.actor,
        teacher=dhav1w_phase3_teacher_ppo_runner_cfg().actor,
        algorithm=DistillationAlgorithmCfg(),
    )
    cfg.experiment_name = "mjlab/dhav1w_phase3_student"
    cfg.save_interval = 50
    cfg.num_steps_per_env = 24
    cfg.max_iterations = 1500
    return cfg


class Dhav1wStudentRunner(XTerraDistillationRunner):
    """Distillation runner that asserts the dhav1w deploy contract + teacher layout."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        from xterra_loco.mjlab.rl.teacher import check_teacher_layout

        _assert_dhav1w_deploy_contract(env)
        check_teacher_layout(env, {"actor": train_cfg["teacher"]})
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

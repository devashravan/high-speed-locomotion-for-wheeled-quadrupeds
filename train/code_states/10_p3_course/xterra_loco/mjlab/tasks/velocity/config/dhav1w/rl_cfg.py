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
import os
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


# --- Phase3 stage 5d: TG teacher (spec 2026-11-07-tg-teacher-design.md, 3E and 7) ---------------
@dataclass
class TeacherModelCfg(RslRlModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.teacher.TeacherMLPModel` (385-d ``teacher``
    group -> 20-d TG residual, left/right mirror-averaged)."""

    mirror: bool = True
    class_name: str = "xterra_loco.mjlab.rl.teacher:TeacherMLPModel"


TG_TEACHER_ENTROPY_COEF = 0.01
TG_TEACHER_ENTROPY_COEF_LOCKED = 0.003
TG_TEACHER_LOCK_SWITCH = 0.75
"""Entropy bonus 0.01 until an iteration's episode lock ratio (``phase_lock_sum / phase_lock_cnt``)
reaches 0.75, then 0.003 for good (spec 7)."""


def dhav1w_phase3_tg_teacher_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """PPO from scratch on the TG teacher env (spec 7): stage-5 actor / critic widths, a
    :class:`TeacherModelCfg` actor (init std 1.0 on the 20 residual dims, cap 1.5, mirror on),
    plain PPO (lr 1e-3 adaptive, KL 0.01, entropy 0.01 -> 0.003 in the runner), 5 epochs x 4
    minibatches of 24-step rollouts, 5000 iterations, a checkpoint every 250. No warm start."""
    cfg = dhav1w_phase3_ppo_runner_cfg(stage=5)
    base = {f.name: getattr(cfg.actor, f.name)
            for f in dataclasses.fields(RslRlModelCfg) if f.name != "class_name"}
    base["distribution_cfg"] = {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
        "std_range": (1e-6, 1.5),
    }
    cfg.actor = TeacherModelCfg(**base, mirror=True)
    cfg.algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=TG_TEACHER_ENTROPY_COEF,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    cfg.obs_groups = {"actor": ("teacher",), "critic": ("teacher_critic",)}
    cfg.num_steps_per_env = 24
    cfg.max_iterations = 5_000
    cfg.save_interval = 250
    cfg.experiment_name = "mjlab/dhav1w_phase3_tg_teacher"
    return cfg


_LOCK_SUM = "Metrics/gait_clock/phase_lock_sum"
_LOCK_CNT = "Metrics/gait_clock/phase_lock_cnt"


class Dhav1wTGTeacherRunner(XTerraOnPolicyRunner):
    """PPO runner for the TG teacher (spec 3E, 7).

    Not :class:`Dhav1wVelocityRunner`: its deploy assert expects the 8 stock action terms, and the
    teacher env has one 20-d ``tg`` term. At start it asserts the teacher layouts
    (``teacher.check_teacher_layout``: actor 360 with a 16-d ``actions`` term, ``teacher`` =
    ``TEACHER_TERMS``, ``teacher_critic`` = critic + 18, 20-d actions) and that the curriculum's
    iteration count uses this cfg's ``num_steps_per_env``.

    ``learn`` drops the entropy bonus to 0.003 after the first iteration whose episode lock ratio
    (sum of the ``phase_lock_sum`` episode means / sum of the ``phase_lock_cnt`` means reported at
    resets, i.e. the TensorBoard sum / cnt ratio) reaches 0.75; the switch is latched and carried in
    the checkpoint ``infos``. The env and the TG decoder (float64 inside) are never cast here.
    """

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        from xterra_loco.mjlab.rl.teacher import check_teacher_layout

        check_teacher_layout(env, train_cfg)
        self._check_curriculum_steps(env, train_cfg)
        self._tg_entropy_switch_iter: int | None = None
        self._tg_reset_lock()
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

    @staticmethod
    def _check_curriculum_steps(env, train_cfg: dict) -> None:
        uenv = getattr(env, "unwrapped", env)
        steps = int(train_cfg["num_steps_per_env"])
        for name, term in (uenv.cfg.curriculum or {}).items():
            got = (term.params or {}).get("steps_per_iter") if term is not None else None
            if got is not None and int(got) != steps:
                raise RuntimeError(
                    f"curriculum term {name!r} counts {got} env steps per iteration, the runner "
                    f"collects {steps} (num_steps_per_env)"
                )

    # ------------------------------------------------------------ entropy switch
    def _tg_reset_lock(self) -> None:
        self._tg_lock_sum = 0.0
        self._tg_lock_cnt = 0.0

    def _tg_track(self, extras: dict) -> None:
        """Accumulate the clock's episode lock metrics reported at this step's resets."""
        log = extras.get("log") or extras.get("episode") or {}
        if _LOCK_SUM in log and _LOCK_CNT in log:
            self._tg_lock_sum += float(log[_LOCK_SUM])
            self._tg_lock_cnt += float(log[_LOCK_CNT])

    def _tg_lock_ratio(self) -> float:
        return self._tg_lock_sum / self._tg_lock_cnt if self._tg_lock_cnt > 0 else float("nan")

    def _tg_after_iteration(self, it: int) -> float:
        """Judge this iteration's lock ratio, switch the entropy bonus once, restart the window."""
        ratio = self._tg_lock_ratio()
        if self._tg_entropy_switch_iter is None and ratio >= TG_TEACHER_LOCK_SWITCH:
            self.alg.entropy_coef = TG_TEACHER_ENTROPY_COEF_LOCKED
            self._tg_entropy_switch_iter = int(it)
            print(f"[INFO] TG teacher: lock ratio {ratio:.3f} >= {TG_TEACHER_LOCK_SWITCH} at iteration "
                  f"{it}: entropy_coef -> {TG_TEACHER_ENTROPY_COEF_LOCKED}")
        self._tg_reset_lock()
        return ratio

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        logger = self.logger
        process_env_step, log = logger.process_env_step, logger.log

        def _process_env_step(rewards, dones, extras, *args, **kwargs):
            self._tg_track(extras)
            return process_env_step(rewards, dones, extras, *args, **kwargs)

        def _log(*args, **kwargs):
            it = kwargs.get("it", args[0] if args else self.current_learning_iteration)
            ratio = self._tg_after_iteration(it)
            out = log(*args, **kwargs)
            if logger.writer is not None:
                if ratio == ratio:  # not nan
                    logger.writer.add_scalar("Train/phase_lock_ratio", ratio, it)
                logger.writer.add_scalar("Loss/entropy_coef", float(self.alg.entropy_coef), it)
            return out

        logger.process_env_step, logger.log = _process_env_step, _log
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            del logger.process_env_step, logger.log

    # ---------------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, {**(infos or {}), "tg_entropy_switch_iter": self._tg_entropy_switch_iter})

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos  # warm start: the schedule starts fresh
        switched = (infos or {}).get("tg_entropy_switch_iter")
        if switched is not None:
            self._tg_entropy_switch_iter = int(switched)
            self.alg.entropy_coef = TG_TEACHER_ENTROPY_COEF_LOCKED
            print(f"[INFO] TG teacher: entropy_coef {TG_TEACHER_ENTROPY_COEF_LOCKED} "
                  f"(switched at iteration {switched})")
        return infos


# --- Phase3 stage 5d: TG student (spec 2026-11-07-tg-teacher-design.md, section 8) --------------
@dataclass
class TGLabellerModelCfg(TeacherModelCfg):
    """Teacher cfg of the distillation: :class:`xterra_loco.mjlab.tg.labeller.TeacherLabeller`, the
    TG teacher's MLP (same fields as the PPO teacher's actor, so its ``actor_state_dict`` loads
    strictly) followed by the TG decoder (16-d decoded label)."""

    class_name: str = "xterra_loco.mjlab.tg.labeller:TeacherLabeller"


@dataclass
class DistillationAlgorithmCfg:
    """Cfg for :class:`xterra_loco.mjlab.rl.distill.MixedDistillation`."""

    class_name: str = "xterra_loco.mjlab.rl.distill:MixedDistillation"
    num_learning_epochs: int = 5
    gradient_length: int = 8
    learning_rate: float = 5.0e-4
    max_grad_norm: float = 1.0
    loss_type: str = "mse"
    optimizer: str = "adam"
    beta_iters: int = 300
    """Updates over which the label-driven share of the rollouts decays 1 -> 0."""
    estimator_coef: float = 1.0
    """Weight of the student's velocity-estimator loss next to the behaviour loss."""
    route_v: float = 3.5
    """|commanded vx| at or above which the TG labeller labels (else model_9799); = the clock's v_on."""
    rnd_cfg: dict | None = None
    symmetry_cfg: dict | None = None


@dataclass
class RslRlDistillationRunnerCfg(RslRlBaseRunnerCfg):
    """Runner cfg for :class:`xterra_loco.mjlab.rl.runner.XTerraDistillationRunner`."""

    class_name: str = "DistillationRunner"
    student: EstimatorModelCfg = field(default_factory=EstimatorModelCfg)
    teacher: TeacherModelCfg = field(default_factory=TGLabellerModelCfg)
    algorithm: DistillationAlgorithmCfg = field(default_factory=DistillationAlgorithmCfg)
    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"student": ("actor",), "teacher": ("teacher",)}
    )


TG_STUDENT_STD = 0.1
"""Student action std: ``distribution.std_param`` is filled with it after the model_9799 init (the
strict load copies 9799's std) and ``std_range`` pins it there (the behaviour loss is on the mean,
so nothing else would move the std)."""


def dhav1w_phase3_tg_student_runner_cfg() -> RslRlDistillationRunnerCfg:
    """Distil the TG teacher (|vx_cmd| >= 3.5) and model_9799 (below) into the stage-5 student
    (spec 8): the stage-5 actor cfg (360 -> 16, mirror, velocity estimator, no wheel feed-forward)
    with std pinned at 0.1; MSE on the routed label + estimator loss 1.0, lr 5e-4, 5 epochs,
    gradient_length 8, max_grad_norm 1.0, 64-step rollouts (4096 envs on the cluster), beta 1 -> 0
    over 300 updates, 1500 iterations."""
    base = dhav1w_phase3_ppo_runner_cfg(stage=5)
    common = {f.name: getattr(base, f.name) for f in dataclasses.fields(RslRlBaseRunnerCfg)}
    common.pop("obs_groups")
    student = dataclasses.replace(
        base.actor,
        distribution_cfg={**base.actor.distribution_cfg, "init_std": TG_STUDENT_STD,
                          "std_range": (TG_STUDENT_STD, TG_STUDENT_STD)},
    )
    ppo_teacher = dhav1w_phase3_tg_teacher_ppo_runner_cfg().actor
    teacher = TGLabellerModelCfg(**{f.name: getattr(ppo_teacher, f.name)
                                    for f in dataclasses.fields(TeacherModelCfg) if f.name != "class_name"})
    cfg = RslRlDistillationRunnerCfg(**common, student=student, teacher=teacher,
                                     algorithm=DistillationAlgorithmCfg())
    cfg.num_steps_per_env = 64
    cfg.max_iterations = 1500
    cfg.save_interval = 50
    cfg.experiment_name = "mjlab/dhav1w_phase3_tg_student"
    return cfg


class Dhav1wTGStudentRunner(XTerraDistillationRunner):
    """Distillation runner for the TG student: asserts the dhav1w deploy contract (8 stock action
    terms, 16 joints in deploy order) and the student layouts (``tg.labeller.check_student_layout``:
    actor 360, ``teacher`` = ``TEACHER_TERMS``, fixed-mode gait clock with ``v_on`` = the routing
    threshold, obs groups student -> actor, teacher -> teacher) before anything is built."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        from xterra_loco.mjlab.tg.labeller import check_student_layout

        from .phase3_env_cfg import parse_student_gait

        spec = os.environ.get("XT_STUDENT_GAIT")
        if spec is not None:  # registration falls back to the default on a bad value: refuse here
            try:
                parse_student_gait(spec)
            except ValueError as e:
                raise ValueError(f"XT_STUDENT_GAIT={spec!r}: {e}") from e
        _assert_dhav1w_deploy_contract(env)
        check_student_layout(env, train_cfg)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_phase3_sprint2_ppo_runner_cfg(stage: int = 5) -> RslRlOnPolicyRunnerCfg:
    """Sprint round 2: the Phase3 runner of ``stage`` with stage 8's exploration settings
    (entropy 0.003 -> 0.001, std cap 0.5 -> 0.4). The Sprint run (p3_s5f) ended with the mean std
    0.40 -> 0.45 and all four hips and all four wheels pinned at the 0.5 cap; thigh/calf ~0.40."""
    cfg = dhav1w_phase3_ppo_runner_cfg(stage=stage)
    cfg.algorithm.entropy_coef = 0.001
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (1e-6, 0.4)}
    return cfg

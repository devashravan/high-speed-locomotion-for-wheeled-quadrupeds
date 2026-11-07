"""Teacher model, runner, sprint-lane curriculum and task registration (spec 3E, 6, 7)."""
import dataclasses
import warnings
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.runner import XTerraOnPolicyRunner
from xterra_loco.mjlab.rl.teacher import (
    TEACHER_ACTION_DIM, TEACHER_OBS_DIM, TeacherMLPModel, check_teacher_layout, teacher_mirror_maps,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase3_env_cfg as p3
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import rl_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher"
STEPS = 24  # num_steps_per_env of the teacher runner cfg


def _train_cfg() -> dict:
    return dataclasses.asdict(rl_cfg.dhav1w_phase3_tg_teacher_ppo_runner_cfg())


# ---- runner cfg / model ------------------------------------------------------------------------

def test_runner_cfg():
    cfg = rl_cfg.dhav1w_phase3_tg_teacher_ppo_runner_cfg()
    stage5 = rl_cfg.dhav1w_phase3_ppo_runner_cfg(stage=5)
    a = cfg.actor
    assert isinstance(a, rl_cfg.TeacherModelCfg) and a.class_name.endswith("teacher:TeacherMLPModel")
    assert tuple(a.hidden_dims) == tuple(stage5.actor.hidden_dims) and a.mirror is True
    assert a.obs_normalization is False
    assert a.distribution_cfg["init_std"] == 1.0 and tuple(a.distribution_cfg["std_range"]) == (1e-6, 1.5)
    assert cfg.obs_groups == {"actor": ("teacher",), "critic": ("teacher_critic",)}
    alg = cfg.algorithm
    assert alg.class_name == "PPO"
    assert (alg.learning_rate, alg.schedule, alg.desired_kl, alg.entropy_coef) == (1e-3, "adaptive", 0.01, 0.01)
    assert (alg.num_learning_epochs, alg.num_mini_batches, alg.gamma, alg.lam) == (5, 4, 0.99, 0.95)
    assert (cfg.num_steps_per_env, cfg.max_iterations, cfg.save_interval) == (STEPS, 5000, 250)
    assert cfg.experiment_name == "mjlab/dhav1w_phase3_tg_teacher"
    # the stage-5 runner cfg is untouched
    assert stage5.obs_groups == {"actor": ("actor",), "critic": ("critic",)}
    assert stage5.actor.class_name.endswith("estimator:EstimatorMLPModel")


def _model(width: int = TEACHER_OBS_DIM, mirror: bool = True) -> TeacherMLPModel:
    obs = TensorDict({"teacher": torch.zeros(4, width)}, batch_size=[4])
    dist = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar",
            "std_range": (1e-6, 1.5)}
    return TeacherMLPModel(obs, {"actor": ["teacher"]}, "actor", TEACHER_ACTION_DIM,
                           hidden_dims=(32, 32), distribution_cfg=dist, mirror=mirror)


def test_teacher_model_width_and_mirror():
    with pytest.raises(ValueError, match="385"):
        _model(width=TEACHER_OBS_DIM - 1)
    torch.manual_seed(0)
    m = _model()
    oi, osg, ai, asg = teacher_mirror_maps()
    x = torch.randn(8, TEACHER_OBS_DIM)
    td = lambda v: TensorDict({"teacher": v}, batch_size=[v.shape[0]])  # noqa: E731
    y = m(td(x))
    assert y.shape == (8, TEACHER_ACTION_DIM)
    assert torch.allclose(m(td(x[:, oi] * osg)), y[:, ai] * asg, atol=1e-5)
    # the exported (jit) policy is the same mirror-averaged mean
    with warnings.catch_warnings():  # torch's "jit.script is deprecated"; the runner exports with it
        warnings.simplefilter("ignore", DeprecationWarning)
        jit = torch.jit.script(m.as_jit())
    assert torch.allclose(jit(x), y, atol=1e-5)


# ---- runner layout assert ----------------------------------------------------------------------

def test_layout_check_passes_on_teacher_env(tg_env):
    check_teacher_layout(tg_env, _train_cfg())


def test_runner_asserts_layouts():
    """A teacher cfg whose ``actions`` obs term is NOT re-pointed at the TG term reads the 20-d
    residual (actor 384, teacher 409): the runner refuses to start."""
    from mjlab.envs import ManagerBasedRlEnv

    stock = p3.dhav1w_phase3_env_cfg(stage=5).observations["actor"].terms["actions"].params
    cfg = p3.dhav1w_phase3_tg_teacher_env_cfg()
    for group in ("actor", "critic", "teacher"):
        t = cfg.observations[group].terms
        t["actions"] = dataclasses.replace(t["actions"], params=dict(stock))
    cfg.scene.num_envs = 2
    cfg.scene.terrain.terrain_generator.num_rows = 2
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    try:
        assert env.observation_manager.group_obs_dim["actor"] == (384,)
        with pytest.raises(RuntimeError, match="actions"):
            rl_cfg.Dhav1wTGTeacherRunner(env, _train_cfg(), None, device)
    finally:
        env.close()


# ---- entropy switch ----------------------------------------------------------------------------

def test_entropy_switch_on_lock_ratio():
    r = object.__new__(rl_cfg.Dhav1wTGTeacherRunner)
    r.alg = SimpleNamespace(entropy_coef=0.01)
    r._tg_reset_lock()
    r._tg_entropy_switch_iter = None
    key_s, key_c = "Metrics/gait_clock/phase_lock_sum", "Metrics/gait_clock/phase_lock_cnt"
    r._tg_track({"log": {key_s: 70.0, key_c: 100.0}})
    r._tg_track({"log": {"Episode_Reward/x": 1.0}})               # a reset with no clock metrics
    r._tg_track({"log": {key_s: 4.0, key_c: 10.0}})
    assert r._tg_lock_ratio() == pytest.approx(74.0 / 110.0)
    r._tg_after_iteration(it=3)                                   # 0.67 < 0.75
    assert r.alg.entropy_coef == 0.01 and r._tg_lock_ratio() != r._tg_lock_ratio()  # window reset -> nan
    r._tg_after_iteration(it=4)                                   # no episodes: nothing happens
    assert r.alg.entropy_coef == 0.01
    r._tg_track({"log": {key_s: 80.0, key_c: 100.0}})
    r._tg_after_iteration(it=5)
    assert r.alg.entropy_coef == 0.003 and r._tg_entropy_switch_iter == 5
    r._tg_track({"log": {key_s: 10.0, key_c: 100.0}})             # latched: a bad iteration keeps 0.003
    r._tg_after_iteration(it=6)
    assert r.alg.entropy_coef == 0.003 and r._tg_entropy_switch_iter == 5


# ---- curriculum --------------------------------------------------------------------------------

def _lane_env(stub_env, cap: float, n: int = 4):
    twist = SimpleNamespace(
        cfg=SimpleNamespace(rel_sprint_envs=0.7, sprint_range=(3.5, 6.0)),
        metrics={"sprint_v_sum": torch.zeros(n), "sprint_cnt": torch.zeros(n)},
    )
    env = stub_env(n, 0.0, terms={"twist": twist})
    env.common_step_counter = 0
    env._xt_speed_cap_x = cap
    return env, twist


def _lane(env, it: int, v: float | None = None, cnt: float = 100.0):
    """One curriculum call at iteration ``it``; every env ends an episode with mean sprint speed v."""
    env.common_step_counter = it * STEPS
    twist = env.command_manager.get_term("twist")
    if v is not None:
        twist.metrics["sprint_cnt"][:] = cnt
        twist.metrics["sprint_v_sum"][:] = v * cnt
    ids = torch.arange(env.num_envs)
    return xc.sprint_lane_switch(env, ids, command_name="twist", steps_per_iter=STEPS)


def test_sprint_lane_switch_and_widen(stub_env):
    env, twist = _lane_env(stub_env, cap=2.9)
    out = _lane(env, 10, v=5.0)
    assert twist.cfg.rel_sprint_envs == 0.0
    assert float(out["sprint_on_iter"]) == -1.0 and float(out["sprint_hi"]) == 4.5
    assert float(env._xt_speed_sprint_on_iter) == -1.0
    assert tuple(twist.cfg.sprint_range) == (3.5, 4.5)
    # cap reaches 3.0: lane on at 0.7, switch-on iteration stored as a 0-d tensor
    env._xt_speed_cap_x = 3.0
    out = _lane(env, 100, v=5.0)
    assert twist.cfg.rel_sprint_envs == 0.7
    assert torch.is_tensor(env._xt_speed_sprint_on_iter) and env._xt_speed_sprint_on_iter.ndim == 0
    assert float(env._xt_speed_sprint_on_iter) == 100.0 and float(out["sprint_on_iter"]) == 100.0
    assert torch.is_tensor(env._xt_speed_sprint_hi) and env._xt_speed_sprint_hi.ndim == 0
    # mean sprint speed 4.0 > hi - 1 = 3.5, but the 50-iteration window is not over yet
    _lane(env, 120, v=4.0)
    assert float(env._xt_speed_sprint_hi) == 4.5
    out = _lane(env, 150, v=4.0)
    assert float(env._xt_speed_sprint_hi) == 4.75 and float(out["sprint_hi"]) == 4.75
    assert tuple(twist.cfg.sprint_range) == (3.5, 4.75)
    # 3.7 < hi - 1 = 3.75: no widening
    _lane(env, 200, v=3.7)
    assert float(env._xt_speed_sprint_hi) == 4.75
    # an empty window (no sprint steps) does not widen
    _lane(env, 250, v=0.0, cnt=0.0)
    assert float(env._xt_speed_sprint_hi) == 4.75
    # fast lane: widens one step per window, capped at 6.0
    it = 250
    for _ in range(10):
        it += 50
        _lane(env, it, v=9.0)
    assert float(env._xt_speed_sprint_hi) == 6.0 and tuple(twist.cfg.sprint_range) == (3.5, 6.0)
    # the lane stays on (latched) if the exam cap drops back below 3.0
    env._xt_speed_cap_x = 2.5
    _lane(env, it + 1)
    assert twist.cfg.rel_sprint_envs == 0.7 and float(env._xt_speed_sprint_on_iter) == 100.0


def test_reward_weight_ramp(stub_env):
    term = SimpleNamespace(weight=1.0)
    env = stub_env(2, 0.0)
    env.reward_manager = SimpleNamespace(get_term_cfg=lambda name: {"sprint_speed": term}[name])
    ids = torch.arange(2)

    def ramp(it):
        env.common_step_counter = it * STEPS
        return xc.reward_weight_ramp(env, ids, term_name="sprint_speed", steps_per_iter=STEPS)

    ramp(10)
    assert term.weight == 0.5                                     # no switch-on yet
    env._xt_speed_sprint_on_iter = torch.tensor(-1.0)
    ramp(10)
    assert term.weight == 0.5
    env._xt_speed_sprint_on_iter = torch.tensor(100.0)
    ramp(100)
    assert term.weight == pytest.approx(0.5)
    out = ramp(600)
    assert term.weight == pytest.approx(0.75) and float(out["sprint_speed_weight"]) == pytest.approx(0.75)
    ramp(1100)
    assert term.weight == pytest.approx(1.0)
    ramp(5000)
    assert term.weight == pytest.approx(1.0)


def test_curriculum_state_carries_sprint_scalars(stub_env):
    env, _ = _lane_env(stub_env, cap=3.2)
    _lane(env, 40, v=5.0)
    _lane(env, 90, v=5.0)
    fake = SimpleNamespace(env=env, device="cpu")
    state = XTerraOnPolicyRunner._curriculum_state(fake)
    assert float(state["_xt_speed_sprint_on_iter"]) == 40.0
    assert float(state["_xt_speed_sprint_hi"]) == 4.75
    env._xt_speed_sprint_on_iter = torch.tensor(-1.0)
    env._xt_speed_sprint_hi = torch.tensor(4.5)
    XTerraOnPolicyRunner._restore_curriculum(fake, state)
    assert float(env._xt_speed_sprint_on_iter) == 40.0 and float(env._xt_speed_sprint_hi) == 4.75


# ---- env cfg + registration --------------------------------------------------------------------

def test_teacher_curriculum_cfg():
    cfg = p3.dhav1w_phase3_tg_teacher_env_cfg()
    assert list(cfg.curriculum)[-2:] == ["sprint_lane", "sprint_weight"]
    assert list(cfg.curriculum).index("speed_levels") < list(cfg.curriculum).index("sprint_lane")
    exam = cfg.curriculum["speed_levels"].params
    assert (exam["max_fall_frac_up"], exam["max_abs_err_up"], exam["max_abs_err_down"],
            exam["min_fall_frac_down"]) == (0.12, 0.50, 0.70, 0.25)
    lane = cfg.curriculum["sprint_lane"]
    assert lane.func is xc.sprint_lane_switch
    assert lane.params["steps_per_iter"] == rl_cfg.dhav1w_phase3_tg_teacher_ppo_runner_cfg().num_steps_per_env
    ramp = cfg.curriculum["sprint_weight"]
    assert ramp.func is xc.reward_weight_ramp and ramp.params["term_name"] == "sprint_speed"
    assert cfg.rewards["sprint_speed"].weight == 0.5
    twist = cfg.commands["twist"]
    assert twist.rel_sprint_envs == 0.0 and tuple(twist.sprint_range) == (3.5, 4.5)
    # the stage-5 env keeps its own exam and lane
    s5 = p3.dhav1w_phase3_env_cfg(stage=5)
    assert "sprint_lane" not in s5.curriculum and s5.commands["twist"].rel_sprint_envs == 0.7
    assert s5.curriculum["speed_levels"].params["max_abs_err_up"] == 0.35


def test_task_registered():
    import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls

    assert TASK in list_tasks()
    assert load_runner_cls(TASK) is rl_cfg.Dhav1wTGTeacherRunner
    env_cfg = load_env_cfg(TASK)
    assert list(env_cfg.actions) == ["tg"] and env_cfg.commands["gait_clock"].mode == "sample"
    assert {"teacher", "teacher_critic"} <= set(env_cfg.observations)
    assert "sprint_lane" in env_cfg.curriculum
    play = load_env_cfg(TASK, play=True)
    assert list(play.actions) == ["tg"] and not play.curriculum
    rl = load_rl_cfg(TASK)
    assert rl.obs_groups == {"actor": ("teacher",), "critic": ("teacher_critic",)}
    # the stage-5 task keeps its runner
    assert load_runner_cls("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3") is rl_cfg.Dhav1wVelocityRunner

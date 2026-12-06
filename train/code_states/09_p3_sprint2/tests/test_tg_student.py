"""TG student (spec 8): student env, TG + model_9799 labellers, MixedDistillation, runner, task.

The env tests use a module-scoped 4-env student env. mjlab cannot reset an env outside inference
mode once it has stepped inside it, and every runner construction resets (``RslRlVecEnvWrapper``),
so nothing here steps the student env: the ``runs`` fixture builds both runners first, and the
other tests only compute observations and call the labellers.
"""
import contextlib
import dataclasses
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from xterra_loco.mjlab.rl.distill import MixedDistillation
from xterra_loco.mjlab.rl.teacher import TEACHER_ACTION_DIM, TEACHER_OBS_DIM, TEACHER_TERMS, _group_layout
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase3_env_cfg as p3
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import rl_cfg

REPO = Path(__file__).resolve().parents[1]
DONOR = REPO / "runs" / "p3_s5b" / "model_9799.pt"
TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Student"
N = 4
_ENV_VARS = ("XTERRA_TEACHER_CKPT", "XTERRA_LOW_TEACHER_CKPT", "XTERRA_STUDENT_INIT", "XTERRA_RESUME_FROM",
             "XTERRA_WARM_START")

needs_donor = pytest.mark.skipif(not DONOR.exists(), reason="runs/p3_s5b/model_9799.pt absent")


@contextlib.contextmanager
def _env_vars(**kv):
    """Set exactly ``kv`` among the runner's env vars (others unset), restore afterwards."""
    saved = {k: os.environ.get(k) for k in _ENV_VARS}
    try:
        for k in _ENV_VARS:
            os.environ.pop(k, None)
        for k, v in kv.items():
            os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _build_env(cfg):
    from mjlab.envs import ManagerBasedRlEnv

    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        return ManagerBasedRlEnv(cfg, device=_device())


def _obs(env) -> TensorDict:
    return TensorDict(env.observation_manager.compute(), batch_size=[env.num_envs])


def _teacher_cfg() -> dict:
    d = dataclasses.asdict(rl_cfg.dhav1w_phase3_tg_student_runner_cfg().teacher)
    d.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        d.pop(k, None)
    return d


def _labeller(device, seed: int):
    from xterra_loco.mjlab.tg.labeller import TeacherLabeller

    torch.manual_seed(seed)
    obs = TensorDict({"teacher": torch.zeros(1, TEACHER_OBS_DIM)}, batch_size=[1])
    lab = TeacherLabeller(obs, {"teacher": ["teacher"]}, "teacher", 16, **_teacher_cfg())
    with torch.no_grad():  # a visible residual (the init std of the last layer is tiny)
        lab.mlp[-1].weight.mul_(20.0)
        lab.mlp[-1].bias.normal_(0.0, 0.3)
    return lab.to(device)


@pytest.fixture(scope="module")
def student_env():
    cfg = p3.dhav1w_phase3_tg_student_env_cfg()
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    for group in ("actor", "teacher"):
        cfg.observations[group].enable_corruption = False  # noise off (labeller parity)
    env = _build_env(cfg)
    env.reset()
    yield env
    env.close()


# ---- env cfg -----------------------------------------------------------------------------------

def test_student_gait_parse_and_library():
    assert p3.parse_student_gait(p3.STUDENT_GAIT_DEFAULT) == ("bound", 2.5, 0.65, 0.05)
    assert p3.STUDENT_GAIT_DEFAULT == "bound,2.5,0.65,0.05"
    assert p3.parse_student_gait(" trot , 2.5 , 0.675 , 0.04 ") == ("trot", 2.5, 0.675, 0.04)
    for bad, msg in (("bound,2.5,0.65", "4 fields"), ("pronk,2.5,0.65,0.05", "pronk"),
                     ("bound,3.0,0.65,0.05", "library"), ("bound,2.5,0.70,0.05", "library"),
                     ("trot,2.5,0.60,0.05", "library"), ("trot,2.5,0.65,0.08", "h_s")):
        with pytest.raises(ValueError, match=msg):
            p3.parse_student_gait(bad)
    with pytest.raises(ValueError, match="library"):
        p3.dhav1w_phase3_tg_student_env_cfg(fixed=("bound", 2.5, 0.70, 0.05))


def test_student_refuses_gallop():
    """Gallop's v_max is 5.0 but the student is commanded up to 6.0: the TG labels above 5.0 would
    come from a cell the sample-mode teacher never ran, so every gallop cell is refused."""
    for spec in ("gallop,2.5,0.75,0.06", "gallop,2.5,0.70,0.04", "gallop,2.5,0.65,0.05"):
        with pytest.raises(ValueError, match=r"gallop.*v_max 5\.0.*6\.0"):
            p3.parse_student_gait(spec)
    with pytest.raises(ValueError, match="never trained"):
        p3.dhav1w_phase3_tg_student_env_cfg(fixed=("gallop", 2.5, 0.72, 0.05))


def test_malformed_student_gait_does_not_break_registration():
    """A bad XT_STUDENT_GAIT is reported at import and the package still registers every task
    (the student task with the default gait); the student runner then refuses to start."""
    import subprocess
    import sys

    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg\n"
        "t = list_tasks()\n"
        "assert 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3' in t, t\n"
        "assert 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher' in t, t\n"
        "s = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Student'\n"
        "assert load_env_cfg(s).commands['gait_clock'].fixed == ('bound', 2.5, 0.65, 0.05)\n"
        "print('REGISTERED')\n"
    )
    for bad in ("bound,2.5", "gallop,2.5,0.75,0.06"):
        env = {**os.environ, "XT_STUDENT_GAIT": bad, "PYTHONUTF8": "1", "PYTHONPATH": str(REPO)}
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
        assert "REGISTERED" in out.stdout
        assert "XT_STUDENT_GAIT" in out.stdout + out.stderr and "WARNING" in out.stdout + out.stderr


def test_student_runner_refuses_malformed_gait(monkeypatch):
    monkeypatch.setenv("XT_STUDENT_GAIT", "bound,2.5")
    with pytest.raises(ValueError, match="XT_STUDENT_GAIT"):
        rl_cfg.Dhav1wTGStudentRunner(None, {}, None, "cpu")


def test_student_env_cfg():
    for play in (False, True):
        stage5 = p3.dhav1w_phase3_env_cfg(play=play, stage=5)
        cfg = p3.dhav1w_phase3_tg_student_env_cfg(play=play)
        assert list(cfg.actions) == list(stage5.actions)          # the 8 stock Pos_* / Vel_* terms
        assert list(cfg.commands)[-1] == "gait_clock" and list(cfg.commands)[:-1] == list(stage5.commands)
        clock = cfg.commands["gait_clock"]
        assert clock.mode == "fixed" and tuple(clock.fixed) == ("bound", 2.5, 0.65, 0.05)
        assert clock.v_on == 3.5
        assert "teacher" in cfg.observations and "teacher_critic" not in cfg.observations
        for group in ("actor", "critic", "estimator_target"):
            assert repr(cfg.observations[group]) == repr(stage5.observations[group]), group
        assert list(cfg.rewards) == list(stage5.rewards)
    custom = p3.dhav1w_phase3_tg_student_env_cfg(fixed=("trot", 2.5, 0.70, 0.04))
    assert tuple(custom.commands["gait_clock"].fixed) == ("trot", 2.5, 0.70, 0.04)


def test_student_terrain_caps():
    stage5 = p3.dhav1w_phase3_env_cfg(stage=5).commands["twist"].terrain_speed_caps
    caps = p3.dhav1w_phase3_tg_student_env_cfg().commands["twist"].terrain_speed_caps
    assert caps == {**stage5, "obstacles": 3.1, "hf_pyramid_slope": 3.1, "hf_pyramid_slope_inv": 3.1}
    assert caps["stairs"] == stage5["stairs"] and caps["random_rough"] == 4.5
    assert "flat" not in caps
    # the stage-5 and teacher envs are untouched
    assert "obstacles" not in p3.dhav1w_phase3_env_cfg(stage=5).commands["twist"].terrain_speed_caps
    assert "obstacles" not in p3.dhav1w_phase3_tg_teacher_env_cfg().commands["twist"].terrain_speed_caps


def test_teacher_group_identical_in_both_envs(tg_env, student_env):
    assert tuple(_group_layout(student_env, "teacher")) == TEACHER_TERMS
    assert _group_layout(student_env, "teacher") == _group_layout(tg_env, "teacher")
    assert list(student_env.observation_manager.active_terms["teacher"]) == list(
        tg_env.observation_manager.active_terms["teacher"])
    a, b = student_env.cfg.observations["teacher"], tg_env.cfg.observations["teacher"]
    for name in a.terms:
        ta, tb = a.terms[name], b.terms[name]
        assert ta.func is tb.func and ta.history_length == tb.history_length, name
        if name == "actions":  # stock last_action vs the TG term's decoded 16-d action
            assert ta.params == {} and tb.params == {"action_name": "tg"}
        else:
            assert repr(ta.params) == repr(tb.params), name
    # every term evaluates in the student env (no reference to a `tg` action term)
    obs = _obs(student_env)
    t = obs["teacher"]
    assert t.shape == (N, TEACHER_OBS_DIM) and bool(torch.isfinite(t).all())
    assert torch.allclose(t[:, 0:360], obs["actor"])                       # noise off: = actor group
    clock = student_env.command_manager.get_term("gait_clock")
    from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
    assert torch.allclose(t[:, 367:377], clock.command, atol=1e-6)
    assert torch.allclose(t[:, 377:385], xo.tg_state(student_env, "gait_clock", "twist"), atol=1e-6)
    assert student_env.action_manager.total_action_dim == 16


# ---- labeller ----------------------------------------------------------------------------------

def _set_sprint_state(env):
    """Clock on in envs 0-2 (3.5, 4.2, 5.5 m/s), off in env 3 (1.0), mid-ramp and past it, the
    body moving forward at 4.5 m/s (the decoder's achieved-speed reference reads it)."""
    twist = env.command_manager.get_term("twist")
    clock = env.command_manager.get_term("gait_clock")
    twist.vel_command_b[:] = torch.tensor([[3.5, 0.0, 0.0], [4.2, 0.1, 0.2], [5.5, 0.0, -0.1], [1.0, 0.0, 0.0]],
                                          device=env.device)
    clock.phase[:] = torch.tensor([0.1, 0.37, 0.62, 0.9], device=env.device)
    clock.time_on[:] = torch.tensor([0.5, 0.1, 1.0, 0.0], device=env.device)
    robot = env.scene["robot"]
    heading = robot.data.heading_w
    vel = torch.zeros(env.num_envs, 6, device=env.device)
    vel[:, 0] = 4.5 * torch.cos(heading)                     # world frame, along the body's heading
    vel[:, 1] = 4.5 * torch.sin(heading)
    robot.write_root_link_velocity_to_sim(vel)
    env.sim.forward()


@torch.no_grad()
def test_labeller_equals_action_term(student_env, tg_env):
    """Noise off, same robot / clock state: the labeller's decoded raw-16 equals what
    ``GaitTGAction`` applies for the same residual, in the student env (a ``GaitTGAction`` built
    against it) and in the teacher env (its own action term)."""
    from xterra_loco.mjlab.tg.action import GaitTGActionCfg

    _set_sprint_state(student_env)
    for env in (student_env, tg_env):
        lab = _labeller(env.device, seed=3)
        lab.bind_env(env)
        obs = _obs(env)
        res = lab.residual(obs)
        assert res.shape == (env.num_envs, TEACHER_ACTION_DIM) and float(res.abs().max()) > 0.05
        # the labeller's MLP is the teacher's (same keys, same deterministic mirror-averaged mean)
        assert torch.equal(res, super(type(lab), lab).forward(obs))
        raw = lab(obs)
        if env is student_env:
            term = GaitTGActionCfg(entity_name="robot", clock_name="gait_clock", twist_name="twist").build(env)
        else:
            term = env.action_manager.get_term("tg")
        term.process_actions(res)
        assert raw.shape == (env.num_envs, 16) and raw.dtype == torch.float32
        assert torch.allclose(raw, term.r16, atol=1e-6), (raw - term.r16).abs().max()
        clock = env.command_manager.get_term("gait_clock")
        assert bool(clock.on.any())
    vx_body = student_env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    assert float(vx_body.min()) > 4.0  # the state write took


def test_labeller_state_dict_is_the_teachers(student_env):
    from xterra_loco.mjlab.rl.teacher import TeacherMLPModel

    lab = _labeller(student_env.device, seed=0)
    obs = TensorDict({"teacher": torch.zeros(1, TEACHER_OBS_DIM)}, batch_size=[1])
    ppo = TeacherMLPModel(obs, {"actor": ["teacher"]}, "actor", TEACHER_ACTION_DIM, **_teacher_cfg())
    assert list(lab.state_dict()) == list(ppo.state_dict())
    ppo.load_state_dict(lab.state_dict(), strict=True)
    with pytest.raises(RuntimeError, match="bind_env"):
        lab(_obs(student_env))
    with pytest.raises(ValueError, match="16"):
        type(lab)(obs, {"teacher": ["teacher"]}, "teacher", 20, **_teacher_cfg())


# ---- MixedDistillation (unit, CPU) -------------------------------------------------------------

B, T, A = 4, 6, 3
GROUPS = {"student": ["actor"], "teacher": ["teacher"]}
DIST = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}


class _StubLabeller(MLPModel):
    """Teacher stand-in: an MLP with the labeller's ``command_vx``."""

    vx = torch.zeros(B)

    def command_vx(self) -> torch.Tensor:
        return self.vx


def _uobs():
    return TensorDict({"actor": torch.randn(B, 8), "teacher": torch.randn(B, 12)}, batch_size=[B])


def _make(**alg_kw):
    o = _uobs()
    student = MLPModel(o, GROUPS, "student", A, (16,), "elu", distribution_cfg=dict(DIST))
    teacher = _StubLabeller(o, GROUPS, "teacher", A, (16,), "elu")
    storage = RolloutStorage("distillation", B, T, o, [A], "cpu")
    return MixedDistillation(student, teacher, storage, gradient_length=2, learning_rate=1e-2, device="cpu",
                             **alg_kw)


def _rollout_and_update(alg, obs, steps=T):
    for _ in range(steps):
        alg.act(obs)
        alg.process_env_step(obs, torch.zeros(B), torch.zeros(B, dtype=torch.bool), {})
    return alg.update()


def test_low_teacher_is_frozen_student_copy():
    torch.manual_seed(0)
    alg = _make()
    low = alg.low_teacher
    assert type(low) is type(alg.student) and low is not alg.student
    assert all(not p.requires_grad for p in low.parameters()) and not low.training
    assert not any(p is q for p in low.parameters() for q in alg.optimizer.param_groups[0]["params"])
    alg.train_mode()
    assert not low.training and not alg.low_teacher_loaded


def test_routing_unit():
    torch.manual_seed(0)
    alg = _make()
    obs = _uobs()
    _StubLabeller.vx = torch.tensor([3.49, 3.5, -3.5, -3.49])
    label = alg.label(obs)
    tg, low = alg.teacher(obs), alg.low_teacher(obs)
    assert torch.equal(label[[1, 2]], tg[[1, 2]]) and torch.equal(label[[0, 3]], low[[0, 3]])
    alg.num_updates = 0  # beta 1: the env runs the routed label
    assert torch.equal(alg.act(obs), label) and torch.equal(alg.transition.privileged_actions, label)


def test_beta_schedule_and_update():
    torch.manual_seed(0)
    alg = _make()
    _StubLabeller.vx = torch.tensor([4.0, 1.0, 5.0, 0.0])
    assert alg.beta == 1.0 and alg.beta_iters == 300 and alg.route_v == 3.5
    alg.num_updates = 150
    assert alg.beta == pytest.approx(0.5)
    alg.num_updates = 300
    assert alg.beta == 0.0
    obs = _uobs()
    assert not torch.allclose(alg.act(obs), alg.label(obs))   # beta 0: the student's stochastic action
    alg.num_updates = 0
    first = _rollout_and_update(alg, obs)
    assert set(first) == {"behavior", "estimator", "beta", "tg_label_frac"}
    assert first["beta"] == pytest.approx(1 - 1 / 300) and first["tg_label_frac"] == pytest.approx(0.5)
    assert first["estimator"] == 0.0                            # plain MLP student: no estimator head
    for _ in range(20):
        last = _rollout_and_update(alg, obs)
    assert last["behavior"] < first["behavior"]


def test_save_load_round_trip():
    torch.manual_seed(0)
    alg = _make()
    with torch.no_grad():
        alg.low_teacher.mlp[0].bias.add_(1.0)
    alg.low_teacher_loaded = True
    alg.num_updates = 120
    saved = alg.save()
    assert {"student_state_dict", "teacher_state_dict", "low_teacher_state_dict", "distill_num_updates"} <= set(saved)
    fresh = _make()
    assert fresh.load(saved, None, strict=True) is True        # a distillation checkpoint: full resume
    assert fresh.num_updates == 120 and fresh.beta == pytest.approx(0.6)
    assert fresh.low_teacher_loaded and fresh.teacher_loaded
    for k, v in alg.low_teacher.state_dict().items():
        assert torch.equal(fresh.low_teacher.state_dict()[k], v)
    broken = {k: v for k, v in saved.items() if k != "low_teacher_state_dict"}
    with pytest.raises(KeyError, match="low_teacher_state_dict"):
        _make().load(broken, None, strict=True)
    # a PPO teacher checkpoint loads the TG teacher only; beta stays at 1
    only = _make()
    only.load({"actor_state_dict": alg.teacher.state_dict()}, {"teacher": True}, strict=True)
    assert only.teacher_loaded and not only.low_teacher_loaded and only.beta == 1.0


# ---- runner (real 4-env student env) -----------------------------------------------------------

def _random_teacher_ckpt(path: Path, seed: int) -> Path:
    lab = _labeller("cpu", seed)
    torch.save({"actor_state_dict": lab.state_dict(), "iter": 0, "infos": {}}, path)
    return path


def _runner(env):
    from mjlab.rl import RslRlVecEnvWrapper

    wrapped = RslRlVecEnvWrapper(env, clip_actions=100.0)
    cfg = dataclasses.asdict(rl_cfg.dhav1w_phase3_tg_student_runner_cfg())
    return rl_cfg.Dhav1wTGStudentRunner(wrapped, cfg, None, _device())


@pytest.fixture(scope="module")
def runs(student_env, tmp_path_factory):
    """A fresh runner (TG teacher from a checkpoint, 9799 low labeller + student init), its
    checkpoint with a perturbed student std / low labeller / beta, and a ``--resume_from`` runner
    built with the three init env vars pointing elsewhere."""
    if not DONOR.exists():
        pytest.skip("runs/p3_s5b/model_9799.pt absent")
    tmp = tmp_path_factory.mktemp("student")
    t0 = _random_teacher_ckpt(tmp / "teacher_a.pt", seed=0)
    t1 = _random_teacher_ckpt(tmp / "teacher_b.pt", seed=1)
    with _env_vars(XTERRA_TEACHER_CKPT=t0, XTERRA_LOW_TEACHER_CKPT=DONOR, XTERRA_STUDENT_INIT=DONOR):
        fresh = _runner(student_env)
    ckpt = tmp / "model_120.pt"
    fresh.alg.num_updates = 120
    with warnings.catch_warnings():  # torch's "jit.script is deprecated" from the runner's jit export
        warnings.simplefilter("ignore", DeprecationWarning)
        fresh.save(str(ckpt))
    fresh.alg.num_updates = 0
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved["student_state_dict"]["distribution.std_param"].fill_(0.2)     # not re-filled on resume
    saved["low_teacher_state_dict"]["mlp.0.bias"] += 0.01                # not re-read from 9799
    torch.save(saved, ckpt)
    with _env_vars(XTERRA_RESUME_FROM=ckpt, XTERRA_TEACHER_CKPT=t1, XTERRA_LOW_TEACHER_CKPT=t1,
                   XTERRA_STUDENT_INIT=t1):
        resumed = _runner(student_env)
    return SimpleNamespace(fresh=fresh, resumed=resumed, saved=saved, teacher_a=t0)


def _sd_equal(a: dict, b: dict) -> bool:
    return list(a) == list(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def test_student_std_reset_after_init(runs):
    alg = runs.fresh.alg
    donor = torch.load(DONOR, map_location="cpu", weights_only=False)["actor_state_dict"]
    student = alg._raw_student.state_dict()
    assert torch.equal(student["distribution.std_param"].cpu(), torch.full((16,), 0.1))
    assert float(donor["distribution.std_param"].min()) > 0.11   # the strict load did copy 9799's std
    assert _sd_equal({k: v for k, v in student.items() if k != "distribution.std_param"},
                     {k: v for k, v in donor.items() if k != "distribution.std_param"})
    obs = runs.fresh.env.get_observations().to(alg.device)
    with torch.no_grad():
        alg.student(obs, stochastic_output=True)
    assert torch.allclose(alg.student.output_std, torch.full_like(alg.student.output_std, 0.1))
    assert tuple(alg._raw_student.distribution.std_range) == (0.1, 0.1)
    # the low labeller is 9799 (strict), frozen; the TG labeller is the teacher checkpoint, bound
    assert _sd_equal(alg.low_teacher.state_dict(), donor) and alg.low_teacher_loaded
    assert _sd_equal(alg._raw_teacher.state_dict(),
                     torch.load(runs.teacher_a, map_location="cpu", weights_only=False)["actor_state_dict"])
    assert alg.teacher_loaded and alg._raw_teacher.bound
    # the student starts from 9799's speed curriculum (same stage-5 env)
    assert float(runs.fresh.env.unwrapped._xt_speed_cap_x) == pytest.approx(3.7)


def test_resume_restores_both_labellers(runs):
    new, saved = runs.resumed.alg, runs.saved
    assert _sd_equal(new._raw_student.state_dict(), saved["student_state_dict"])
    assert float(new._raw_student.distribution.std_param.detach()[0]) == pytest.approx(0.2)   # no std reset
    assert _sd_equal(new._raw_teacher.state_dict(), saved["teacher_state_dict"])
    assert _sd_equal(new.low_teacher.state_dict(), saved["low_teacher_state_dict"])
    assert new.teacher_loaded and new.low_teacher_loaded and new._raw_teacher.bound
    assert new.num_updates == 120 and new.beta == pytest.approx(0.6)
    assert runs.resumed.current_learning_iteration == saved["iter"]


def test_routing_at_3_5(runs, student_env):
    alg = runs.fresh.alg
    twist = student_env.command_manager.get_term("twist")
    saved_cmd = twist.vel_command_b.clone()
    try:
        twist.vel_command_b[:] = 0.0
        twist.vel_command_b[:, 0] = torch.tensor([3.49, 3.5, -3.5, 5.0], device=student_env.device)
        obs = runs.fresh.env.get_observations().to(alg.device)
        with torch.no_grad():
            label = alg.label(obs)
            tg, low = alg.teacher(obs), alg.low_teacher(obs)
        assert not torch.allclose(tg, low)
        assert torch.equal(label[[1, 2, 3]], tg[[1, 2, 3]]) and torch.equal(label[[0]], low[[0]])
        alg.num_updates = 0
        with torch.no_grad():
            assert torch.equal(alg.act(obs), label)
        alg.transition.clear()
    finally:
        twist.vel_command_b.copy_(saved_cmd)


def test_learn_refuses_without_labellers(runs):
    r = runs.fresh
    r.alg.low_teacher_loaded = False
    try:
        with pytest.raises(ValueError, match="XTERRA_LOW_TEACHER_CKPT"):
            r.learn(1)
    finally:
        r.alg.low_teacher_loaded = True
    r.alg.teacher_loaded = False
    try:
        with pytest.raises(ValueError, match="XTERRA_TEACHER_CKPT"):
            r.learn(1)
    finally:
        r.alg.teacher_loaded = True


# ---- runner cfg + task -------------------------------------------------------------------------

def test_student_runner_cfg():
    cfg = rl_cfg.dhav1w_phase3_tg_student_runner_cfg()
    assert isinstance(cfg, rl_cfg.RslRlDistillationRunnerCfg)
    d = dataclasses.asdict(cfg)
    assert d["class_name"] == "DistillationRunner"
    assert d["obs_groups"] == {"student": ("actor",), "teacher": ("teacher",)}
    alg = d["algorithm"]
    assert alg["class_name"].endswith("distill:MixedDistillation")
    assert {k: alg[k] for k in ("num_learning_epochs", "gradient_length", "learning_rate", "max_grad_norm",
                                "loss_type", "optimizer", "beta_iters", "estimator_coef", "route_v")} == {
        "num_learning_epochs": 5, "gradient_length": 8, "learning_rate": 5e-4, "max_grad_norm": 1.0,
        "loss_type": "mse", "optimizer": "adam", "beta_iters": 300, "estimator_coef": 1.0, "route_v": 3.5}
    assert alg["rnd_cfg"] is None and alg["symmetry_cfg"] is None
    stage5 = dataclasses.asdict(rl_cfg.dhav1w_phase3_ppo_runner_cfg(stage=5).actor)
    student = d["student"]
    assert {k: v for k, v in student.items() if k != "distribution_cfg"} == {
        k: v for k, v in stage5.items() if k != "distribution_cfg"}
    assert student["mirror"] is True and student["wheel_ff"] is None
    assert tuple(student["distribution_cfg"]["std_range"]) == (0.1, 0.1)
    teacher = d["teacher"]
    assert teacher["class_name"] == "xterra_loco.mjlab.tg.labeller:TeacherLabeller"
    ppo_teacher = dataclasses.asdict(rl_cfg.dhav1w_phase3_tg_teacher_ppo_runner_cfg().actor)
    assert {k: v for k, v in teacher.items() if k != "class_name"} == {
        k: v for k, v in ppo_teacher.items() if k != "class_name"}
    assert (d["num_steps_per_env"], d["max_iterations"], d["save_interval"]) == (64, 1500, 50)
    assert d["clip_actions"] == 100.0 and d["load_checkpoint"] == r"model_\d+\.pt"
    assert d["experiment_name"] == "mjlab/dhav1w_phase3_tg_student"


def test_student_task_registered():
    import xterra_loco.mjlab.tasks.velocity.config.dhav1w as pkg
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls

    assert TASK in list_tasks()
    assert load_runner_cls(TASK) is rl_cfg.Dhav1wTGStudentRunner
    env_cfg = load_env_cfg(TASK)
    assert env_cfg.commands["gait_clock"].mode == "fixed"
    assert tuple(env_cfg.commands["gait_clock"].fixed) == pkg._STUDENT_GAIT
    assert "teacher" in env_cfg.observations and len(env_cfg.actions) == 8
    assert tuple(load_env_cfg(TASK, play=True).commands["gait_clock"].fixed) == pkg._STUDENT_GAIT
    assert isinstance(load_rl_cfg(TASK), rl_cfg.RslRlDistillationRunnerCfg)

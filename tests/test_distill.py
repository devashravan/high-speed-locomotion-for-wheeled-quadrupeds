import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from xterra_loco.mjlab.rl.distill import MixedDistillation

B, T, A = 4, 6, 3
GROUPS = {"student": ["actor"], "teacher": ["teacher"]}
DIST = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}


def _obs():
    return TensorDict({"actor": torch.randn(B, 8), "teacher": torch.randn(B, 12)}, batch_size=[B])


@pytest.fixture
def obs():
    torch.manual_seed(0)
    return _obs()


def _make(student_cls=MLPModel, **alg_kw):
    o = _obs()
    student = student_cls(o, GROUPS, "student", A, (16,), "elu", distribution_cfg=dict(DIST))
    teacher = MLPModel(o, GROUPS, "teacher", A, (16,), "elu")
    storage = RolloutStorage("distillation", B, T, o, [A], "cpu")
    return MixedDistillation(student, teacher, storage, gradient_length=2, learning_rate=1e-2, device="cpu", **alg_kw)


@pytest.fixture
def alg():
    torch.manual_seed(0)
    return _make()


def _rollout_and_update(alg, obs, steps=T):
    for _ in range(steps):
        alg.act(obs)
        alg.process_env_step(obs, torch.zeros(B), torch.zeros(B, dtype=torch.bool), {})
    return alg.update()


def test_label_is_teacher_deterministic(alg, obs):
    alg.act(obs)
    assert torch.allclose(alg.transition.privileged_actions, alg.teacher(obs))


def test_beta_one_steps_env_with_teacher(alg, obs):
    alg.num_updates = 0  # beta = 1
    assert torch.allclose(alg.act(obs), alg.teacher(obs))


def test_beta_zero_steps_env_with_student(alg, obs):
    alg.num_updates = 300  # beta = 0: the env sees the student's (stochastic) action, never the teacher's
    a = alg.act(obs)
    assert not torch.allclose(a, alg.teacher(obs))


def test_beta_decays_to_zero(alg):
    alg.num_updates = 300
    assert alg.beta == 0.0
    alg.num_updates = 150
    assert alg.beta == pytest.approx(0.5)
    alg.num_updates = 600
    assert alg.beta == 0.0


def test_update_reduces_behavior_loss(alg, obs):
    first = _rollout_and_update(alg, obs)["behavior"]
    for _ in range(20):
        last = _rollout_and_update(alg, obs)["behavior"]
    assert last < first


def test_update_adds_estimator_loss():
    class StudentWithEstimator(MLPModel):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.est = torch.nn.Linear(8, 3)

        def estimator_loss(self, obs):
            return self.est(obs["actor"]).pow(2).mean()

    alg = _make(StudentWithEstimator, estimator_coef=2.0)
    losses = _rollout_and_update(alg, _obs())
    assert set(losses) >= {"behavior", "estimator"} and losses["estimator"] > 0.0
    first = losses["estimator"]
    for _ in range(10):
        last = _rollout_and_update(alg, _obs())["estimator"]
    assert last < first  # the estimator head is trained through the distillation optimizer


def test_plain_student_reports_zero_estimator_loss(alg, obs):
    assert _rollout_and_update(alg, obs)["estimator"] == 0.0


def test_num_updates_round_trips_through_save_load(alg):
    alg.num_updates = 120
    saved = alg.save()
    fresh = _make()
    assert fresh.load(saved, None, strict=True) is True  # distillation checkpoint: full load
    assert fresh.num_updates == 120 and fresh.beta == pytest.approx(0.6)


def test_teacher_only_load_keeps_beta_at_one(alg):
    teacher_sd = alg.teacher.state_dict()
    fresh = _make()
    fresh.num_updates = 0
    fresh.load({"actor_state_dict": teacher_sd}, {"teacher": True}, strict=True)
    assert fresh.teacher_loaded and fresh.num_updates == 0 and fresh.beta == 1.0


def test_update_reports_beta(alg, obs):
    assert _rollout_and_update(alg, obs)["beta"] == pytest.approx(1.0 - 1 / 300)

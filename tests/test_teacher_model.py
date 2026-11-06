from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from tests.conftest import make_clock as _clock
from xterra_loco.mjlab.rl.teacher import (
    TEACHER_OBS_DIM,
    TEACHER_TERMS,
    TeacherMLPModel,
    check_teacher_layout,
    teacher_mirror_maps,
)

TEACHER_CFG = {"actor": {"class_name": "xterra_loco.mjlab.rl.teacher:TeacherMLPModel"}}


def test_terms_pin_the_width():
    assert TEACHER_OBS_DIM == 377 == sum(d * h for _, d, h in TEACHER_TERMS)
    assert TEACHER_TERMS[-3:] == (("base_lin_vel", 3, 1), ("foot_contact", 4, 1), ("gait_clock", 10, 1))


def test_mirror_is_involution():
    oi, osg, ai, asg = teacher_mirror_maps()
    x = torch.randn(377)
    y = (x[oi] * osg)[oi] * osg
    assert torch.allclose(x, y) and sorted(oi.tolist()) == list(range(377))
    a = torch.randn(16)
    assert torch.allclose((a[ai] * asg)[ai] * asg, a)


def test_mirror_flips_lateral_velocity_and_swaps_contacts():
    oi, osg, _, _ = teacher_mirror_maps()
    x = torch.zeros(377)
    x[360:363] = torch.tensor([1.0, 2.0, 3.0])
    x[363:367] = torch.tensor([1.0, 0.0, 1.0, 0.0])  # FL, RL down
    m = x[oi] * osg
    assert m[360:363].tolist() == [1.0, -2.0, 3.0]
    assert m[363:367].tolist() == [0.0, 1.0, 0.0, 1.0]  # FR, RR down


def test_mirror_maps_gallop_to_other_lead():
    row = _clock((0, .1, .6, .5), 0.2, 0.35)[0]
    x = torch.zeros(377)
    x[367:] = row
    oi, osg, _, _ = teacher_mirror_maps()
    m = (x[oi] * osg)[367:]
    assert torch.allclose(m, _clock((.1, 0, .5, .6), 0.2, 0.35)[0], atol=1e-6)


def test_model_is_equivariant():
    obs = TensorDict({"teacher": torch.randn(8, 377)}, batch_size=[8])
    m = TeacherMLPModel(obs, {"actor": ["teacher"]}, "actor", 16, (64, 64), "elu", mirror=True)
    oi, osg, ai, asg = teacher_mirror_maps()
    a = m(obs)
    am = m(TensorDict({"teacher": obs["teacher"][:, oi] * osg}, batch_size=[8]))
    assert torch.allclose(am[:, ai] * asg, a, atol=1e-5)


def test_rejects_wrong_width():
    obs = TensorDict({"teacher": torch.randn(2, 370)}, batch_size=[2])
    with pytest.raises(ValueError):
        TeacherMLPModel(obs, {"actor": ["teacher"]}, "actor", 16, (64,), "elu")


def _layout_env(term_dims, hist6_names):
    """The slice of ManagerBasedRlEnv that check_teacher_layout reads."""
    names = [n for n, _ in term_dims]
    terms = {n: SimpleNamespace(history_length=6 if n in hist6_names else 0) for n in names}
    obs_mgr = SimpleNamespace(
        active_terms={"teacher": names},
        group_obs_term_dim={"teacher": [(d,) for _, d in term_dims]},
    )
    cfg = SimpleNamespace(observations={"teacher": SimpleNamespace(terms=terms)})
    unwrapped = SimpleNamespace(observation_manager=obs_mgr, cfg=cfg)
    return SimpleNamespace(unwrapped=unwrapped)


def test_check_teacher_layout_rejects_drift():
    hist6 = [n for n, _, h in TEACHER_TERMS if h == 6]
    good = _layout_env([(n, d * h) for n, d, h in TEACHER_TERMS], hist6)
    check_teacher_layout(good, TEACHER_CFG)  # no raise
    bad = _layout_env([(n, d * h) for n, d, h in TEACHER_TERMS[:-1]] + [("gait_clock", 8)], hist6)
    with pytest.raises(RuntimeError):
        check_teacher_layout(bad, TEACHER_CFG)
    swapped = _layout_env([(n, d * h) for n, d, h in TEACHER_TERMS[:-2]]
                          + [("gait_clock", 10), ("foot_contact", 4)], hist6)
    with pytest.raises(RuntimeError):
        check_teacher_layout(swapped, TEACHER_CFG)
    check_teacher_layout(bad, {"actor": {"class_name": "MLPModel"}})  # not a teacher cfg: no check

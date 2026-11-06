from types import SimpleNamespace

import torch

from xterra_loco.mjlab.rl.runner import XTerraDistillationRunner, XTerraOnPolicyRunner

DONOR = {"_xt_speed_cap_x": 3.7, "_xt_speed_last_change": 235364, "_xt_speed_win_eps": 113.0}


def _stub_runner(num_envs=64, step=0):
    uenv = SimpleNamespace(num_envs=num_envs, common_step_counter=step)
    return SimpleNamespace(env=SimpleNamespace(unwrapped=uenv), device="cpu"), uenv


def test_restore_curriculum_rebases_step_clock_on_warm_start():
    # The cooldown compares env.common_step_counter (reset to 0 on a warm start) with
    # _xt_speed_last_change (donor step units): without a rebase the cap is frozen for ~9.8k iterations.
    self_, uenv = _stub_runner(step=0)
    XTerraOnPolicyRunner._restore_curriculum(self_, dict(DONOR), rebase_clock=True)
    assert uenv._xt_speed_cap_x == 3.7 and uenv._xt_speed_win_eps == 113.0
    assert uenv._xt_speed_last_change == 0


def test_restore_curriculum_keeps_step_clock_on_true_resume():
    self_, uenv = _stub_runner(step=235536)
    XTerraOnPolicyRunner._restore_curriculum(self_, dict(DONOR))
    assert uenv._xt_speed_last_change == 235364


def test_restore_curriculum_drops_per_env_vectors_when_fleet_differs():
    self_, uenv = _stub_runner(num_envs=64)
    XTerraOnPolicyRunner._restore_curriculum(self_, {**DONOR, "_xt_speed_cap_vec_x": torch.ones(4096)}, rebase_clock=True)
    assert not hasattr(uenv, "_xt_speed_cap_vec_x") and uenv._xt_speed_cap_x == 3.7


def test_distillation_init_sources_skip_env_vars_on_resume(monkeypatch):
    monkeypatch.setenv("XTERRA_TEACHER_CKPT", "t.pt")
    monkeypatch.setenv("XTERRA_STUDENT_INIT", "s.pt")
    monkeypatch.delenv("XTERRA_RESUME_FROM", raising=False)
    assert XTerraDistillationRunner._init_sources() == ("t.pt", "s.pt")
    monkeypatch.setenv("XTERRA_RESUME_FROM", "model_300.pt")
    assert XTerraDistillationRunner._init_sources() == (None, None)  # the resumed checkpoint has both

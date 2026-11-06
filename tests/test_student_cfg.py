import dataclasses
import os

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
    DistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    dhav1w_phase3_student_runner_cfg,
    dhav1w_phase3_teacher_ppo_runner_cfg,
)


def test_student_cfg_dict():
    cfg = dhav1w_phase3_student_runner_cfg()
    assert isinstance(cfg, RslRlDistillationRunnerCfg) and isinstance(cfg.algorithm, DistillationAlgorithmCfg)
    d = dataclasses.asdict(cfg)
    assert d["class_name"] == "DistillationRunner"
    assert d["obs_groups"] == {"student": ("actor",), "teacher": ("teacher",)}
    assert d["algorithm"]["class_name"].endswith("distill:MixedDistillation") and d["algorithm"]["rnd_cfg"] is None
    assert d["algorithm"]["symmetry_cfg"] is None
    assert {k: d["algorithm"][k] for k in ("num_learning_epochs", "gradient_length", "learning_rate", "max_grad_norm",
                                           "loss_type", "optimizer", "beta_iters", "estimator_coef")} == {
        "num_learning_epochs": 1, "gradient_length": 8, "learning_rate": 1e-3, "max_grad_norm": 1.0,
        "loss_type": "mse", "optimizer": "adam", "beta_iters": 300, "estimator_coef": 1.0}
    assert d["student"]["mirror"] is True and "estimator:EstimatorMLPModel" in d["student"]["class_name"]
    assert d["student"]["wheel_ff"] is None
    assert d["teacher"] == dataclasses.asdict(dhav1w_phase3_teacher_ppo_runner_cfg().actor)
    assert d["experiment_name"] == "mjlab/dhav1w_phase3_student"
    assert d["save_interval"] == 50 and d["num_steps_per_env"] == 24 and d["clip_actions"] == 100.0


def test_student_task_registered():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    import xterra_loco.mjlab.tasks.velocity.config.dhav1w as pkg  # noqa: F401  (registers)
    from xterra_loco.mjlab.rl.runner import XTerraDistillationRunner

    tid = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Student"
    env_cfg = load_env_cfg(tid)
    assert env_cfg.commands["gait_clock"].mode == "fixed"
    assert env_cfg.commands["gait_clock"].fixed == pkg._STUDENT_GAIT == ("bound", 3.0, 0.4)
    assert load_env_cfg(tid, play=True).commands["gait_clock"].fixed == ("bound", 3.0, 0.4)
    assert isinstance(load_rl_cfg(tid), RslRlDistillationRunnerCfg)
    assert issubclass(load_runner_cls(tid), XTerraDistillationRunner)


def test_student_gait_env_parse():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import _parse_student_gait

    assert _parse_student_gait("gallop,3.25,0.35") == ("gallop", 3.25, 0.35)
    assert _parse_student_gait(" trot , 2.75 , 0.45 ") == ("trot", 2.75, 0.45)

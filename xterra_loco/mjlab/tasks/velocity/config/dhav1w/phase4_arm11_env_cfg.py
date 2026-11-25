"""Arm 10 with a separate settled high-speed flat exam."""

from dataclasses import dataclass
import math

import torch
from mjlab.managers import CurriculumTermCfg

from .phase4_arm10_env_cfg import Arm10Command, Arm10CommandCfg, _SpeedExam, arm10_env_cfg, arm10_runner_cfg

EXAM_MIN = 5.5


def _exam_window(step_dt):
    return math.ceil(4.0 / step_dt), math.ceil(8.0 / step_dt)


class Arm11Command(Arm10Command):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.flat_col = cfg.dash_terrains.index("flat")
        self.window_start, self.window_end = _exam_window(env.step_dt)
        for key in ("exam_abs_err", "exam_count", "exam_invalid"):
            self.metrics[key] = torch.zeros_like(self.exam_goal)

    def _exam_speed(self):
        return getattr(self._env, "_xt_speed_cap_x", EXAM_MIN)

    def _update_metrics(self):
        super()._update_metrics()
        self._update_exam_metrics(self.current_tiles()[1])

    def _update_exam_metrics(self, col):
        env = self._env
        age = env.episode_length_buf
        exam = env._xt_arm10_exam
        vx = self.robot.data.root_link_lin_vel_b[:, 0]
        valid = (col == self.flat_col) & torch.isfinite(vx)
        score = exam & valid & (age >= self.window_start) & (age < self.window_end)
        self.metrics["exam_invalid"] += exam & ~valid
        self.metrics["exam_abs_err"] += torch.where(score, (vx - self.exam_goal).abs(), 0.0)
        self.metrics["exam_count"] += score


@dataclass(kw_only=True)
class Arm11CommandCfg(Arm10CommandCfg):
    def build(self, env):
        return Arm11Command(self, env)


class _FastSpeedExam(_SpeedExam):
    speed_min = EXAM_MIN

    @staticmethod
    def promote_error(cap):
        if cap == EXAM_MIN:
            return 0.12, 0.65
        if cap < 6.0:
            return 0.10, 0.55
        return 0.09, 0.50

    def _tracking(self, env, ids, twist):
        count = twist.metrics["exam_count"][ids]
        incomplete = count < twist.window_end - twist.window_start
        invalid = (twist.metrics["exam_invalid"][ids] > 0) | incomplete
        return torch.stack((twist.metrics["exam_abs_err"][ids], count * twist.exam_goal[ids], count)), invalid

    def _apply_cap(self, twist, cap):
        # Exam assignments use the curriculum state directly. Ordinary draws stay fixed.
        pass

    def __call__(self, env, env_ids):
        result = super().__call__(env, env_ids)
        return {**result, "exam_checked_x": self.checked_cap, "exam_steps": self.checked_steps,
                "exam_passed_x": self.passed_cap}


def arm11_env_cfg(play=False):
    cfg = arm10_env_cfg(play)
    if not play:
        cfg.commands["twist"] = Arm11CommandCfg(**vars(cfg.commands["twist"]))
        cfg.curriculum["speed_levels"] = CurriculumTermCfg(func=_FastSpeedExam)
    return cfg


def arm11_runner_cfg():
    cfg = arm10_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm11"
    cfg.max_iterations = 151  # includes saved label 150
    return cfg

"""A2: deploy.yaml's ``twist_command`` must describe the TRAINED velocity envelope.

The writer runs once at training start, when the command's ``ranges`` still hold the
curriculum's starting box (Sprint run: lin_vel_x [-0.5, 0.5]); the speed exam then widens it
to ``x_max`` / ``x_reverse`` and the sprint lane commands up to ``sprint_range[1]``.
runs/p3_s5f/params/deploy.yaml said [-0.5, 0.5] for a policy that runs 5.12 m/s.
"""
from __future__ import annotations

from types import SimpleNamespace

from xterra_loco.deploy.mjlab_writer import twist_envelope
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import dhav1w_phase3_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_sprint2_env_cfg import dhav1w_phase3_sprint2_env_cfg


def test_sprint2_envelope_covers_the_exam_and_the_sprint_lane():
    c = dhav1w_phase3_sprint2_env_cfg(stage=5)
    tw = twist_envelope(c.commands, c.curriculum)
    assert tw["lin_vel_x"] == [-1.0, 6.0]           # x_reverse 1.0, sprint_range (3.5, 6.0)
    assert tw["lin_vel_y"] == [-0.5, 0.5] and tw["ang_vel_z"] == [-1.0, 1.0]


def test_stage5_phase3_envelope_reaches_the_exam_cap():
    c = dhav1w_phase3_env_cfg(stage=5)
    tw = twist_envelope(c.commands, c.curriculum)
    p = c.curriculum["speed_levels"].params
    assert tw["lin_vel_x"][1] >= p["x_max"] and tw["lin_vel_x"][0] <= -p["x_reverse"]


def test_plain_ranges_without_curriculum_or_sprint_lane():
    ranges = SimpleNamespace(lin_vel_x=(-0.5, 1.5), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0))
    cmds = {"twist": SimpleNamespace(ranges=ranges)}
    assert twist_envelope(cmds, {}) == {
        "lin_vel_x": [-0.5, 1.5], "lin_vel_y": [-0.3, 0.3], "ang_vel_z": [-1.0, 1.0]}


def test_no_twist_command():
    assert twist_envelope({"pose": SimpleNamespace(ranges=SimpleNamespace(height=(0.2, 0.4)))}, {}) is None

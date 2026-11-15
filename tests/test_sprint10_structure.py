"""Checks for the two structural speed probes and ``scripts/four_questions.py`` (CPU only).

    python -m pytest tests/test_sprint10_structure.py -q
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_knee70_and_tall_cfgs():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_structure_env_cfg as st
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint9_env_cfg import TALL_POSE
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_speed6_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg as s6)

    base = s6()
    k = st.dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_env_cfg()
    gains = {a.target_names_expr: (a.stiffness, a.damping) for a in k.scene.entities["robot"].articulation.actuators}
    assert gains[(".*_calf_joint",)] == (70.0, 2.0)
    assert gains[(".*_hip_joint", ".*_thigh_joint")] == (40.0, 1.0) and gains[(".*_wheel_joint",)] == (0.0, 0.5)
    b = {a.target_names_expr: (a.stiffness, a.damping) for a in base.scene.entities["robot"].articulation.actuators}
    assert b[(".*_calf_joint",)] == (40.0, 1.0)                        # parent untouched
    t = st.dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_env_cfg()
    jp = t.scene.entities["robot"].init_state.joint_pos
    assert (jp["FL_thigh_joint"], jp["RL_calf_joint"]) == (TALL_POSE["FL"][0], TALL_POSE["RL"][1])
    assert t.commands["base_pose"].default_height == pytest.approx(0.4749)
    assert (t.rewards["stance_leg_height"].params["h0"], t.rewards["stance_leg_height"].params["h1"]) == (0.38, 0.42)
    for c in (k, t):
        assert list(c.observations["actor"].terms) == list(base.observations["actor"].terms)
        assert set(c.rewards) == set(base.rewards)


def test_four_questions_rules(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fq", ROOT / "scripts" / "four_questions.py")
    fq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fq)
    monkeypatch.setattr(fq, "OUT", tmp_path)
    import json

    def usage(label, v, t=14.6, fell=False):
        d = tmp_path / "usage" / label
        d.mkdir(parents=True)
        (d / "usage.json").write_text(json.dumps(
            {"runs": {"v8.5": {"fell": fell, "finish_s": t, "steady": {"robot": {"vx_mean": v}}}}}))

    usage("s6_1000", 7.76)
    usage("q3_100", 7.80)
    usage("q3_200", 7.95)
    usage("q3_300", 8.20, fell=True)                  # a fall never counts as best
    usage("q4_100", 7.70)
    assert fq.best_label("q3") == "q3_200" and fq.held("q3_200")[0] == pytest.approx(7.95)
    fq.cmd_report(None)
    text = (tmp_path / "report.md").read_text()
    assert "Q3 Is the 7.6-7.8 m/s plateau set by the knee's PD stiffness (calf kp/kd 40/1 -> 70/2)? YES" in text
    assert "NO: -0.06" in text

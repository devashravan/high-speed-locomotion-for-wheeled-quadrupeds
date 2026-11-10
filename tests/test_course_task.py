"""Run 1 (Phase3-Course): the policy still OBSERVES the full twist command, but on stairs /
obstacles / rough tiles every reward and the terrain curriculum use a TARGET command whose
||xy|| is capped per terrain column (``terrain_target_caps``). A blind policy commanded 5 m/s
onto stairs learns to slow to the stair speed by itself (what 7800 does; analysis/course_diag),
and the speed-relaxed posture / smoothness penalties stay on there because their gate reads the
target. Obs groups are untouched."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_course_env_cfg import dhav1w_phase3_course_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import commands as xc

REPO = Path(__file__).resolve().parents[1]
CMD_KEYS = ("command_name", "_cmd")


def test_cap_xy_norm_scales_xy_keeps_sign_and_yaw():
    cmd = torch.tensor([[5.0, 0.0, 0.3], [-3.0, 4.0, -0.2], [0.8, 0.0, 0.1], [2.0, 0.0, 0.0]])
    cap = torch.tensor([1.0, 2.5, 1.0, float("inf")])
    out = xc.cap_xy_norm(cmd, cap)
    assert torch.allclose(out[0], torch.tensor([1.0, 0.0, 0.3]))
    assert torch.allclose(out[1], torch.tensor([-1.5, 2.0, -0.2]))      # norm 5 -> 2.5, direction kept
    assert torch.equal(out[2], cmd[2]) and torch.equal(out[3], cmd[3])   # under / no cap: unchanged
    assert torch.equal(cmd[0], torch.tensor([5.0, 0.0, 0.3]))            # input not modified


def test_twist_target_proxy_returns_source_target_and_forwards_attributes():
    src = SimpleNamespace(target_command=torch.ones(2, 3) * 0.5, time_since_resample=torch.zeros(2),
                          is_sprint_env=torch.tensor([True, False]))
    env = SimpleNamespace(num_envs=2, device="cpu",
                          command_manager=SimpleNamespace(get_term=lambda name: {"twist": src}[name]))
    term = xc.TwistTargetCommandCfg(source="twist").build(env)
    assert torch.equal(term.command, src.target_command)
    assert term.time_since_resample is src.time_since_resample          # heading_hold reads it
    assert term.is_sprint_env is src.is_sprint_env
    term.compute(0.02)                                                    # never resamples, no error


def test_course_env_cfg():
    c = dhav1w_phase3_course_env_cfg(stage=5)
    tw = c.commands["twist"]
    assert isinstance(c.commands["twist_target"], xc.TwistTargetCommandCfg)
    assert c.commands["twist_target"].source == "twist"
    assert tw.terrain_target_caps == {"stairs": 1.0, "obstacles": 1.5, "random_rough": 4.5}
    assert "stairs" not in tw.terrain_speed_caps and "random_rough" not in tw.terrain_speed_caps
    assert tw.terrain_yaw_caps == {"stairs": 0.3}
    assert set(tw.sprint_terrains) == {"flat", "random_rough", "obstacles", "stairs"}
    assert c.scene.terrain.terrain_generator.sub_terrains["obstacles"].obstacle_height_range == (0.02, 0.20)
    for name, t in c.rewards.items():
        for k in CMD_KEYS:
            assert t.params.get(k) != "twist", (name, k)
    assert c.rewards["sprint_speed"].params["command_name"] == "twist_target"
    assert c.rewards["action_rate"].params["_cmd"] == "twist_target"
    # Sprint2's exam and the observation's command are unchanged.
    assert c.curriculum["speed_levels"].params["command_name"] == "twist"
    assert c.curriculum["speed_levels"].params["max_abs_err_down"] == 0.70
    for term in c.observations["actor"].terms.values():
        assert term.params.get("command_name") in (None, "twist", "base_pose"), term.params


def test_course_task_registered_at_stage5():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course'\n"
        "assert t in list_tasks()\n"
        "c = load_env_cfg(t)\n"
        "assert 'twist_target' in c.commands and 'lateral_trot_sync' not in c.rewards\n"
        "r = load_rl_cfg(t)\n"
        "assert r.algorithm.entropy_coef == 0.001 and r.actor.distribution_cfg['std_range'][1] == 0.4\n"
        "print('COURSE_OK')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XT_STAGE"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "COURSE_OK" in out.stdout


def test_course_caps_rise_through_a_curriculum():
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_target_caps_from_falls

    c = dhav1w_phase3_course_env_cfg(stage=5)
    t = c.curriculum["terrain_target_caps"]
    assert t.func is terrain_target_caps_from_falls
    assert t.params["caps"] == {"stairs": (1.0, 3.0), "obstacles": (1.5, 3.0), "random_rough": (4.5, 6.0)}
    assert t.params["command_name"] == "twist" and t.params["step"] == 0.25
    for n, (lo, _hi) in t.params["caps"].items():
        assert c.commands["twist"].terrain_target_caps[n] == lo   # starts at the low cap
    assert "terrain_target_caps" not in dhav1w_phase3_course_env_cfg(play=True, stage=5).curriculum


def test_cap_curriculum_runs_before_the_terrain_levels():
    """terrain_levels_tracking moves env_origins of resetting envs to their new tile; the cap
    term measures progress from env_origins, so it must run first."""
    c = dhav1w_phase3_course_env_cfg(stage=5)
    keys = list(c.curriculum.keys())
    assert keys.index("terrain_target_caps") < keys.index("terrain_levels")
    p = c.curriculum["terrain_target_caps"].params
    assert p["min_progress_by_terrain"] == {"stairs": 0.6} and p["cooldown_steps"] == 1500
    assert p["episode_steps"] == 1500


def test_cap_exam_rows_sit_at_the_evaluator_heights():
    """Course stairs are 10 cm and blocks 10-20 cm (analysis/course_diag): the exam rows must
    start at or just below those heights and leave several rows of data."""
    c = dhav1w_phase3_course_env_cfg(stage=5)
    p = c.curriculum["terrain_target_caps"].params
    gen = c.scene.terrain.terrain_generator
    top = gen.num_rows - 1
    lo, hi = gen.sub_terrains["stairs"].step_height_range
    riser = lo + (hi - lo) * p["exam_min_row"]["stairs"] / top
    assert 0.085 <= riser <= 0.10 and top - p["exam_min_row"]["stairs"] >= 3
    lo, hi = gen.sub_terrains["obstacles"].obstacle_height_range
    block = lo + (hi - lo) * p["exam_min_row"]["obstacles"] / top
    assert 0.10 <= block <= 0.12


def test_stairs_and_obstacle_ceilings_keep_the_penalties_at_full_weight():
    """speed_relaxed cuts smoothness / posture penalties as the (target) speed rises from _v0;
    the stairs and obstacles caps must never reach it, or the jerky motion comes back."""
    c = dhav1w_phase3_course_env_cfg(stage=5)
    caps = c.curriculum["terrain_target_caps"].params["caps"]
    v0s = {t.params["_v0"] for t in c.rewards.values() if "_v0" in t.params}
    v0s |= {t.params["speed_v0"] for t in c.rewards.values() if "speed_v0" in t.params}
    assert v0s and min(v0s) == 3.0
    for name in ("stairs", "obstacles"):
        assert caps[name][1] <= min(v0s), name

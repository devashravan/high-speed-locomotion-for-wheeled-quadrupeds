"""The Phase3-EvalContact task trains on the evaluator's contact parameters.

xTerra's evaluator loads xmls/dhav1w.xml as written; mjlab training rewrote the wheel contact
(condim 3, friction 0.6, solimp width 0.023) and the body contacts (condim 1). These tests
compile the robot exactly as the EvalContact env builds it and compare every named geom's
contact fields with the compiled evaluator model, so a drift on either side fails here.
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
WHEELS = ("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision")
CONTACT_FIELDS = ("geom_condim", "geom_friction", "geom_solimp", "geom_solref", "geom_contype",
                  "geom_conaffinity", "geom_priority", "geom_margin", "geom_gap", "geom_solmix")


def _compile_robot(entity_cfg) -> mujoco.MjModel:
    from mjlab.entity.entity import Entity

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Entity(entity_cfg).spec.compile()


def _evaluator_robot() -> mujoco.MjModel:
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_XML

    return mujoco.MjModel.from_xml_path(str(DHAV1W_XML))


def _contact_diffs(ev: mujoco.MjModel, tr: mujoco.MjModel) -> list[str]:
    out = []
    for i in range(ev.ngeom):
        name = mujoco.mj_id2name(ev, mujoco.mjtObj.mjOBJ_GEOM, i)
        if not name:
            continue
        j = mujoco.mj_name2id(tr, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert j >= 0, f"{name} missing from the training robot"
        for f in CONTACT_FIELDS:
            a, b = getattr(ev, f)[i], getattr(tr, f)[j]
            if not np.allclose(a, b):
                out.append(f"{name}.{f}: evaluator {a} vs training {b}")
    return out


def test_eval_contact_env_matches_evaluator_mjcf():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_eval_contact_env_cfg import dhav1w_phase3_eval_contact_env_cfg

    ev = _evaluator_robot()
    for play in (False, True):
        tr = _compile_robot(dhav1w_phase3_eval_contact_env_cfg(play=play, stage=5).scene.entities["robot"])
        diffs = _contact_diffs(ev, tr)
        assert not diffs, "\n".join(diffs)


def test_eval_contact_wheels_have_rolling_friction():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_eval_contact_env_cfg import dhav1w_phase3_eval_contact_env_cfg

    tr = _compile_robot(dhav1w_phase3_eval_contact_env_cfg(stage=5).scene.entities["robot"])
    for w in WHEELS:
        g = mujoco.mj_name2id(tr, mujoco.mjtObj.mjOBJ_GEOM, w)
        assert tr.geom_condim[g] == 6
        np.testing.assert_allclose(tr.geom_friction[g], (0.8, 0.02, 0.01))
        assert tr.geom_solimp[g][2] == 0.001


def test_stock_phase3_contact_unchanged():
    """The old tasks keep FULL_COLLISION, so their checkpoints still mean what they meant."""
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import dhav1w_phase3_env_cfg

    tr = _compile_robot(dhav1w_phase3_env_cfg(stage=5).scene.entities["robot"])
    g = mujoco.mj_name2id(tr, mujoco.mjtObj.mjOBJ_GEOM, WHEELS[0])
    assert tr.geom_condim[g] == 3
    assert np.isclose(tr.geom_friction[g][0], 0.6)
    assert _contact_diffs(_evaluator_robot(), tr), "stock Phase3 unexpectedly matches the evaluator"


def test_eval_contact_only_changes_collisions():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import dhav1w_phase3_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_eval_contact_env_cfg import dhav1w_phase3_eval_contact_env_cfg

    a = dhav1w_phase3_env_cfg(stage=5)
    b = dhav1w_phase3_eval_contact_env_cfg(stage=5)
    assert a.scene.entities["robot"].articulation == b.scene.entities["robot"].articulation
    assert set(a.rewards) == set(b.rewards)
    assert set(a.observations) == set(b.observations)
    assert set(a.actions) == set(b.actions)


def test_eval_contact_task_registered():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg\n"
        "from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-EvalContact'\n"
        "assert t in list_tasks()\n"
        "for play in (False, True):\n"
        "    assert load_env_cfg(t, play=play).scene.entities['robot'].collisions == (EVAL_COLLISION,)\n"
        "print('REGISTERED')\n"
    )
    env = {**os.environ, "XT_STAGE": "5", "PYTHONUTF8": "1", "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "REGISTERED" in out.stdout

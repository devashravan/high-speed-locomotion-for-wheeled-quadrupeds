"""Wheel contact as the robot file (and xTerra's evaluator) defines it.

``get_dhav1w_robot_cfg()`` applies ``FULL_COLLISION`` to the robot spec, which
overwrites the wheel collision geoms of ``xmls/dhav1w.xml`` with condim 3,
friction 0.6 and solimp width 0.023. The evaluator
(``scripts/sim2sim_mujoco_dhav1w.py``) loads ``dhav1w.xml`` as written: condim 6
(torsional and rolling friction on), friction (0.8, 0.02, 0.01) and MuJoCo's
default solimp (width 0.001). The rolling term alone (0.01 m on a 0.086 m
wheel) drags the robot back with ~12% of its weight, so a policy trained on the
condim-3 wheel runs slower when scored.

:func:`apply_xml_wheel_contact` copies condim, friction, solimp and solref of
the wheel collision geoms from ``dhav1w.xml`` into the robot entity's collision
cfgs, so training simulates the wheel the evaluator simulates. Nothing is
hardcoded: the values are read from the robot file, which is not modified, and
neither are ``dhav1w_constants.py`` nor the evaluator. Every other collision
setting (contype/conaffinity, priority, the non-wheel geoms) is kept.

The startup ``foot_friction`` event still randomises the sliding coefficient
(axis 0 only); the torsional and rolling coefficients stay at the file's values.

Only the env changes (no observation, action or network change), so a policy
trained on the parent env can be ``--warm_start``-ed onto this one.
"""

from __future__ import annotations

import dataclasses
import re

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.utils.spec_config import CollisionCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_spec

from .velocity_estimator_new_env_cfg import dhav1w_velocity_estimator_new_env_cfg

WHEEL_GEOM_REGEX = "^[FR][LR]_wheel_collision$"
WHEEL_GEOM_NAMES = tuple(f"{leg}_wheel_collision" for leg in ("FL", "FR", "RL", "RR"))


def xml_wheel_contact() -> dict[str, object]:
    """condim, friction, solimp, solref of the wheel collision geoms in dhav1w.xml.

    Raises if the four wheels are missing or disagree, so a single regex entry
    can carry them.
    """
    spec = get_spec()  # keep a reference: geoms of a freed spec read as garbage
    values = {
        g.name: (
            int(g.condim),
            tuple(float(v) for v in g.friction),
            tuple(float(v) for v in g.solimp),
            tuple(float(v) for v in g.solref),
        )
        for g in spec.geoms
        if re.match(WHEEL_GEOM_REGEX, g.name)
    }
    if len(values) != 4 or len(set(values.values())) != 1:
        raise ValueError(f"expected 4 identical wheel collision geoms in dhav1w.xml, got {values}")
    condim, friction, solimp, solref = next(iter(values.values()))
    return {"condim": condim, "friction": friction, "solimp": solimp, "solref": solref}


def _with_wheel(field, value):
    """Field dict with the wheel pattern first (first matching pattern wins)."""
    rest = field if isinstance(field, dict) else ({} if field is None else {".*": field})
    return {WHEEL_GEOM_REGEX: value, **{k: v for k, v in rest.items() if k != WHEEL_GEOM_REGEX}}


def apply_xml_wheel_contact(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Set the robot's wheel collision geoms to the robot file's contact values.

    Copies, not in-place edits: the entity and collision cfgs are shared with
    the other tasks.
    """
    contact = xml_wheel_contact()
    robot = cfg.scene.entities["robot"]

    def patch(c: CollisionCfg) -> CollisionCfg:
        if not any(re.match(expr, name) for expr in c.geom_names_expr for name in WHEEL_GEOM_NAMES):
            return c
        return dataclasses.replace(c, **{k: _with_wheel(getattr(c, k), v) for k, v in contact.items()})

    patched = tuple(patch(c) for c in robot.collisions)
    if patched == robot.collisions:
        raise ValueError("no robot collision cfg covers the wheel collision geoms")
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=patched)
    return cfg


def dhav1w_velocity_estimator_xml_wheel_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``velocity_estimator_new_env_cfg`` with the robot file's wheel contact."""
    return apply_xml_wheel_contact(dhav1w_velocity_estimator_new_env_cfg(play=play))

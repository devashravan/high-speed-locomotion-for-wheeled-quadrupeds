"""Throwaway probe: what mjlab's Entity makes of the DHAV-1W asset.

Prints the entity-local joint/site order (what action terms and obs index),
the compiled actuator list (does mjlab keep the XML <motor> block?), the
keyframe ctrl, and the wheel-joint passive parameters.

Run:  PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/probe_dhav1w_mjlab_entity.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402

from mjlab.entity.entity import Entity  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w import get_dhav1w_robot_cfg  # noqa: E402

for delayed in (False, True):
    ent = Entity(get_dhav1w_robot_cfg(delayed=delayed))
    model = ent.spec.compile()
    print(f"\n=== delayed={delayed} ===")
    print("entity.joint_names   :", list(ent.joint_names))
    print("entity.site_names    :", list(ent.site_names))
    print("entity.body_names    :", list(ent.body_names))
    print("nu =", model.nu, " actuators:", [model.actuator(i).name for i in range(model.nu)])
    print("actuator trntype/gain:", [(model.actuator(i).name, int(model.actuator_trntype[i]), float(model.actuator_gainprm[i][0])) for i in range(model.nu)][:20])
    key = model.key("init_state")
    print("keyframe ctrl        :", key.ctrl.round(4).tolist())
    for jn in ("FL_wheel_joint", "FL_hip_joint", "FL_calf_joint"):
        j = model.joint(jn)
        print(f"{jn}: damping={float(j.damping[0]):.5f} armature={float(j.armature[0]):.5f} frictionloss={float(j.frictionloss[0]):.3f} range={j.range.tolist()} actfrcrange={j.actfrcrange.tolist()}")
    print("actuators (mjlab objects):", [(type(a).__name__, a.target_names) for a in ent._actuators])

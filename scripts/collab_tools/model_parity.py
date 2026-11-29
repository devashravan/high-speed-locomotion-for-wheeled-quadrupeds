"""Mars: compiled-model parity between the training env (mjlab, Arm17-NoMargin, 1 env, nominal) and the evaluator's scene
model (teammate A's eval_scenario_dhav1w load path: the robot MJCF the evaluator writes into its track scene).
Usage: model_parity.py <evaluator scene xml>
Prints differences in: solver options (timestep, integrator, cone, impratio, iterations, tolerance, noslip), per-dof
armature / damping / frictionloss, per-joint range and stiffness, per-body mass / inertia / ipos, per-geom friction /
condim / solref / solimp / margin for robot geoms, actuator gains / bias / forcerange / ctrlrange."""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "4")
os.environ.setdefault("A15_START_UNEVEN", "1")
import mujoco
import numpy as np
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm17-NoMargin")
cfg.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg, device="cpu")
tm = env.sim.mj_model
em = mujoco.MjModel.from_xml_path(sys.argv[1])


def name(m, obj, i):
    n = mujoco.mj_id2name(m, obj, i) or ""
    return n.split("/")[-1]


def by_name(m, obj, count):
    return {name(m, obj, i): i for i in range(count) if name(m, obj, i)}


def cmp(label, a, b, tol=1e-6):
    a, b = np.atleast_1d(np.asarray(a, dtype=float)), np.atleast_1d(np.asarray(b, dtype=float))
    if a.shape != b.shape or np.max(np.abs(a - b)) > tol * (1 + np.max(np.abs(b))):
        print(f"DIFF {label}: train {np.round(a, 6).tolist()}  eval {np.round(b, 6).tolist()}")


for f in ("timestep", "integrator", "cone", "impratio", "iterations", "ls_iterations", "tolerance", "noslip_iterations",
          "jacobian", "solver"):
    cmp(f"opt.{f}", getattr(tm.opt, f), getattr(em.opt, f))
cmp("opt.gravity", tm.opt.gravity, em.opt.gravity)
tj, ej = by_name(tm, mujoco.mjtObj.mjOBJ_JOINT, tm.njnt), by_name(em, mujoco.mjtObj.mjOBJ_JOINT, em.njnt)
for j in sorted(set(tj) & set(ej)):
    a, b = tj[j], ej[j]
    da, db = tm.jnt_dofadr[a], em.jnt_dofadr[b]
    for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
        cmp(f"{j}.{f}", getattr(tm, f)[da], getattr(em, f)[db])
    cmp(f"{j}.range", tm.jnt_range[a], em.jnt_range[b])
    cmp(f"{j}.limited", tm.jnt_limited[a], em.jnt_limited[b])
    cmp(f"{j}.stiffness", tm.jnt_stiffness[a], em.jnt_stiffness[b])
print("joints only in train:", sorted(set(tj) - set(ej))[:10], " only in eval:", sorted(set(ej) - set(tj))[:10])
tb, eb = by_name(tm, mujoco.mjtObj.mjOBJ_BODY, tm.nbody), by_name(em, mujoco.mjtObj.mjOBJ_BODY, em.nbody)
for bname in sorted(set(tb) & set(eb)):
    a, b = tb[bname], eb[bname]
    cmp(f"{bname}.mass", tm.body_mass[a], em.body_mass[b])
    cmp(f"{bname}.inertia", tm.body_inertia[a], em.body_inertia[b], 1e-4)
    cmp(f"{bname}.ipos", tm.body_ipos[a], em.body_ipos[b], 1e-4)
tg, eg = by_name(tm, mujoco.mjtObj.mjOBJ_GEOM, tm.ngeom), by_name(em, mujoco.mjtObj.mjOBJ_GEOM, em.ngeom)
for g in sorted(n for n in set(tg) & set(eg) if "collision" in n):
    a, b = tg[g], eg[g]
    for f in ("geom_friction", "geom_condim", "geom_solref", "geom_solimp", "geom_margin", "geom_gap", "geom_priority",
              "geom_contype", "geom_conaffinity", "geom_size"):
        cmp(f"{g}.{f}", getattr(tm, f)[a], getattr(em, f)[b], 1e-4)
ta, ea = by_name(tm, mujoco.mjtObj.mjOBJ_ACTUATOR, tm.nu), by_name(em, mujoco.mjtObj.mjOBJ_ACTUATOR, em.nu)
print(f"actuators: train {tm.nu} {sorted(ta)[:6]}..., eval {em.nu} {sorted(ea)[:6]}...")
for act in sorted(set(ta) & set(ea)):
    a, b = ta[act], ea[act]
    for f in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_ctrlrange", "actuator_gear"):
        cmp(f"{act}.{f}", getattr(tm, f)[a][:3], getattr(em, f)[b][:3], 1e-4)
print("parity check done")

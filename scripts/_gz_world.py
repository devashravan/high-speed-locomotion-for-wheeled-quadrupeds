"""MJCF -> Gazebo (gz-sim 8, SDF 1.11) world for the Gazebo sim2sim driver.

The MJCF is the source of truth. Every number is read from the COMPILED MuJoCo
model that ``sim2sim_mujoco_dhav1w.py`` runs (``_scene_load.load_model``, so a
``--payload-kg`` body comes along), never from ``urdf/dhav1w_rl.urdf``. The URDF
lacks the joint damping / frictionloss / armature and the wheel contact
parameters, and carries 6.8 rad/s leg velocity limits that Gazebo would enforce.

What carries over exactly:
  * link frames, masses, COMs and full inertia tensors;
  * hinge axes, ranges, damping and frictionloss (SDF ``<dynamics>``);
  * effort limits = the motor ``ctrlrange`` (MuJoCo clamps ctrl there; DART
    clamps joint force commands to ``<effort>``); no velocity limits (the MJCF
    has none);
  * collision primitives (box / sphere / cylinder / capsule / ellipsoid /
    plane), self-collision as the contype/conaffinity masks allow it;
  * sliding friction of every robot-vs-world pair (see ``_pair_friction``);
  * visual meshes, with the mesh ``refpos`` / ``refquat`` the MJCF applies.

What SDF cannot express (the driver handles or reports each):
  * ``armature``: no SDF field. ``armature="link"`` folds it into the child
    link's inertia as a thin rotor disk (``_rotor_tensor``): exact for the
    wheel spin, but parent joints with parallel axes also feel it, see
    ``armature_report``. ``"none"`` drops it.
  * rolling friction (condim 6): applied by the driver as an external wheel
    torque, see ``wheel_rolling_friction``.
  * torsional friction (condim >= 4) and MuJoCo's soft-contact solref/solimp:
    dropped; DART uses hard LCP contacts with no torsional friction.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass

import mujoco
import numpy as np

_GEOM = mujoco.mjtGeom
_JNT = mujoco.mjtJoint


def _f(x) -> str:
    return " ".join(f"{float(v):.9g}" for v in np.atleast_1d(x))


def _pose(pos, quat_wxyz, relative_to: str | None = None) -> str:
    w, x, y, z = (float(v) for v in quat_wxyz)
    rel = f' relative_to="{relative_to}"' if relative_to else ""
    return (f'<pose{rel} rotation_format="quat_xyzw">'
            f"{_f(pos)} {_f([x, y, z, w])}</pose>")


def _quat_mat(q) -> np.ndarray:
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(q, dtype=np.float64))
    return r.reshape(3, 3)


def _mat_quat(r) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(r, dtype=np.float64).reshape(9))
    return q


def _compose(p1, q1, p2, q2):
    """Pose (p2, q2) expressed in frame (p1, q1) -> parent frame."""
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.asarray(q1, float), np.asarray(q2, float))
    return np.asarray(p1, float) + _quat_mat(q1) @ np.asarray(p2, float), q


def _name(m, obj, i) -> str:
    return mujoco.mj_id2name(m, obj, i) or f"{obj.name.lower()}_{i}"


def _geometry(m, g) -> str | None:
    t, s = m.geom_type[g], m.geom_size[g]
    if t == _GEOM.mjGEOM_PLANE:
        sx = 2 * s[0] if s[0] > 0 else 2000.0
        sy = 2 * s[1] if s[1] > 0 else 2000.0
        return f"<plane><normal>0 0 1</normal><size>{_f([sx, sy])}</size></plane>"
    if t == _GEOM.mjGEOM_BOX:
        return f"<box><size>{_f(2 * s)}</size></box>"
    if t == _GEOM.mjGEOM_SPHERE:
        return f"<sphere><radius>{_f(s[0])}</radius></sphere>"
    if t == _GEOM.mjGEOM_CYLINDER:
        return (f"<cylinder><radius>{_f(s[0])}</radius>"
                f"<length>{_f(2 * s[1])}</length></cylinder>")
    if t == _GEOM.mjGEOM_CAPSULE:
        return (f"<capsule><radius>{_f(s[0])}</radius>"
                f"<length>{_f(2 * s[1])}</length></capsule>")
    if t == _GEOM.mjGEOM_ELLIPSOID:
        return f"<ellipsoid><radii>{_f(s)}</radii></ellipsoid>"
    return None  # hfield / mesh / sdf collision: not converted


def _collides(m, g) -> bool:
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def _pair_value(m, a, b, k):
    """MuJoCo's friction component k for the geom pair (a, b): the higher
    priority geom's value, else the max of the two."""
    pa, pb = m.geom_priority[a], m.geom_priority[b]
    if pa > pb:
        return float(m.geom_friction[a][k])
    if pb > pa:
        return float(m.geom_friction[b][k])
    return float(max(m.geom_friction[a][k], m.geom_friction[b][k]))


def _pair_condim(m, a, b) -> int:
    pa, pb = m.geom_priority[a], m.geom_priority[b]
    if pa != pb:
        return int(m.geom_condim[a] if pa > pb else m.geom_condim[b])
    return int(max(m.geom_condim[a], m.geom_condim[b]))


@dataclass
class _Split:
    base: int
    robot_bodies: list
    world_geoms: list  # collision geoms not on the robot
    ref_world_geom: int  # the ground the friction pairs are computed against


def _split(m) -> _Split:
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    if base < 0:
        raise RuntimeError("MJCF has no body named 'base'")
    robot = [b for b in range(m.nbody) if m.body_rootid[b] == base]
    world = [g for g in range(m.ngeom)
             if m.body_rootid[m.geom_bodyid[g]] != base and _collides(m, g)]
    if not world:
        raise RuntimeError("scene has no collision geom outside the robot (no floor?)")
    planes = [g for g in world if m.geom_type[g] == _GEOM.mjGEOM_PLANE]
    return _Split(base, robot, world, planes[0] if planes else world[0])


def _pair_friction(m, sp: _Split) -> tuple[dict, float]:
    """gz-side sliding mu per geom so that DART's pair rule (min of the two)
    reproduces MuJoCo's pair rule (priority, else max) for robot-vs-ground.

    Robot geom r gets MuJoCo's pair value against the reference ground geom;
    every world geom gets a mu no smaller than any of those, so min() returns
    the robot side. Exact while all world geoms share one friction."""
    ref = sp.ref_world_geom
    mu = {}
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] == sp.base and _collides(m, g):
            mu[g] = _pair_value(m, g, ref, 0)
    world_mu = max([float(m.geom_friction[ref][0])] + list(mu.values()))
    distinct = {round(float(m.geom_friction[g][0]), 9) for g in sp.world_geoms}
    if len(distinct) > 1:
        print(f"[WARN] world geoms have different sliding friction {sorted(distinct)}; "
              "robot pairs use the reference ground's value.")
    return mu, world_mu


def _surface(mu: float) -> str:
    return ("<surface><friction>"
            f"<ode><mu>{_f(mu)}</mu><mu2>{_f(mu)}</mu2></ode>"
            f"<bullet><friction>{_f(mu)}</friction><friction2>{_f(mu)}</friction2></bullet>"
            "</friction></surface>")


def _inertia_tensor(m, b) -> np.ndarray:
    r = _quat_mat(m.body_iquat[b])
    return r @ np.diag(m.body_inertia[b]) @ r.T


def _rotor_tensor(armature: float, axis) -> np.ndarray:
    """Armature as a thin rotor disk on the child link: ``armature`` about the
    joint axis, half of it about the two perpendicular axes. The perpendicular
    half is the least a rigid body needs: a tensor with the armature about the
    axis alone breaks the triangle inequality, and sdformat rejects it."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    return armature * np.outer(a, a) + 0.5 * armature * (np.eye(3) - np.outer(a, a))


def _actuator_effort(m, j) -> float:
    """|ctrlrange| (x gear) of the motor driving joint j, else -1 (no limit)."""
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a][0] == j:
            if m.actuator_ctrllimited[a]:
                return float(np.max(np.abs(m.actuator_ctrlrange[a])) * abs(m.actuator_gear[a][0]))
    if m.jnt_actfrclimited[j]:
        return float(np.max(np.abs(m.jnt_actfrcrange[j])))
    return -1.0


def armature_report(m, mode: str, q_default: dict[str, float]) -> str:
    """Effective joint inertia (1 / (M^-1)_jj, base free) at the default stance:
    MuJoCo with armature vs what Gazebo gets under ``mode``."""
    def eff(model):
        d = mujoco.MjData(model)
        mujoco.mj_resetData(model, d)
        for jn, v in q_default.items():
            d.qpos[model.jnt_qposadr[model.joint(jn).id]] = v
        mujoco.mj_forward(model, d)
        full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, d, full)
        inv = np.linalg.inv(full)
        return {jn: 1.0 / inv[model.jnt_dofadr[model.joint(jn).id]] [model.jnt_dofadr[model.joint(jn).id]]
                for jn in q_default}
    truth = eff(m)
    gz = copy.copy(m)
    for j in range(gz.njnt):
        if gz.jnt_type[j] != _JNT.mjJNT_HINGE:
            continue
        dof = gz.jnt_dofadr[j]
        ia = float(gz.dof_armature[dof])
        gz.dof_armature[dof] = 0.0
        if mode == "link" and ia:
            b = gz.jnt_bodyid[j]
            t = _inertia_tensor(gz, b) + _rotor_tensor(ia, gz.jnt_axis[j])
            w, v = np.linalg.eigh(t)
            if np.linalg.det(v) < 0:
                v[:, 0] *= -1
            gz.body_inertia[b] = w
            gz.body_iquat[b] = _mat_quat(v)
    approx = eff(gz)
    lines = [f"[INFO] armature={mode}: effective joint inertia at the default stance "
             "(MuJoCo with armature -> Gazebo):"]
    for jn in q_default:
        if not jn.startswith("FL_"):
            continue
        t, a = truth[jn], approx[jn]
        lines.append(f"         {jn:15s} {t:.4f} -> {a:.4f} kg.m^2 ({(a / t - 1) * 100:+.0f}%)")
    return "\n".join(lines)


def _visuals_from_spec(model_path: str, body_name: str, spec) -> list[str]:
    """Mesh visuals of one body, read from the uncompiled spec: the compiled
    model re-centres mesh vertices, the STL on disk is not."""
    out = []
    body = spec.body(body_name)
    if body is None:
        return out
    root = os.path.dirname(os.path.abspath(model_path))
    for k, g in enumerate(body.geoms):
        if g.type != _GEOM.mjGEOM_MESH or g.contype or g.conaffinity:
            continue
        mesh = spec.mesh(g.meshname)
        if mesh is None:
            continue
        path = os.path.normpath(os.path.join(root, spec.meshdir or "", mesh.file))
        if not os.path.isfile(path):
            print(f"[WARN] visual mesh not found, skipped: {path}")
            continue
        # MuJoCo puts vertex v at R_ref^T (v - refpos) in the geom frame, so
        # the STL's own frame sits at (-R_ref^T refpos, R_ref^T) in that frame.
        r_ref = _quat_mat(mesh.refquat)
        stl_pos = -r_ref.T @ np.asarray(mesh.refpos, float)
        stl_quat = _mat_quat(r_ref.T)
        pos, quat = _compose(g.pos, g.quat, stl_pos, stl_quat)
        rgba = g.rgba
        if g.material:
            mat = spec.material(g.material)
            if mat is not None:
                rgba = mat.rgba
        out.append(
            f'<visual name="{body_name}_visual_{k}">{_pose(pos, quat)}'
            f"<geometry><mesh><uri>{path}</uri><scale>{_f(mesh.scale)}</scale></mesh></geometry>"
            f"<material><ambient>{_f(rgba)}</ambient><diffuse>{_f(rgba)}</diffuse></material>"
            "</visual>")
    return out


def contact_topic(geom_name: str) -> str:
    return f"/dhav1w/contact/{geom_name}"


def build_world_sdf(m, model_path: str, *, physics_dt: float, rtf: float,
                    engine: str, armature: str, spawn_pos, spawn_yaw: float,
                    contact_geoms=(), collision_detector: str | None = None) -> str:
    """The whole world (physics, systems, ground, robot) as one SDF string.

    ``contact_geoms``: robot collision geoms that get a contact sensor,
    published every step on ``contact_topic(name)``. ``collision_detector``:
    DART's narrow phase (``fcl``, ``ode``, ``bullet``); None keeps
    gz-physics' default."""
    sp = _split(m)
    mu, world_mu = _pair_friction(m, sp)
    spec = mujoco.MjSpec.from_file(model_path)
    skipped = []

    # ---- robot ----
    links, joints = [], []
    for b in sp.robot_bodies:
        bname = _name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        parent = m.body_parentid[b]
        pose = "" if b == sp.base else _pose(
            m.body_pos[b], m.body_quat[b], _name(m, mujoco.mjtObj.mjOBJ_BODY, parent))
        tensor = _inertia_tensor(m, b)
        hinge = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
        if armature == "link":
            for j in hinge:
                if m.jnt_type[j] == _JNT.mjJNT_HINGE:
                    tensor = tensor + _rotor_tensor(
                        float(m.dof_armature[m.jnt_dofadr[j]]), m.jnt_axis[j])
        inertial = (
            f"<inertial>{_pose(m.body_ipos[b], [1, 0, 0, 0])}<mass>{_f(m.body_mass[b])}</mass>"
            f"<inertia><ixx>{_f(tensor[0, 0])}</ixx><ixy>{_f(tensor[0, 1])}</ixy>"
            f"<ixz>{_f(tensor[0, 2])}</ixz><iyy>{_f(tensor[1, 1])}</iyy>"
            f"<iyz>{_f(tensor[1, 2])}</iyz><izz>{_f(tensor[2, 2])}</izz></inertia></inertial>")
        parts = [inertial]
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b:
                continue
            gname = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            geo = _geometry(m, g)
            if _collides(m, g):
                if geo is None:
                    skipped.append(gname)
                    continue
                parts.append(f'<collision name="{gname}">{_pose(m.geom_pos[g], m.geom_quat[g])}'
                             f"<geometry>{geo}</geometry>{_surface(mu[g])}</collision>")
            elif geo is not None:  # primitive visual (e.g. an eval payload)
                parts.append(f'<visual name="{gname}">{_pose(m.geom_pos[g], m.geom_quat[g])}'
                             f"<geometry>{geo}</geometry><material><diffuse>"
                             f"{_f(m.geom_rgba[g])}</diffuse></material></visual>")
        parts += _visuals_from_spec(model_path, bname, spec)
        for g in range(m.ngeom):
            gname = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if m.geom_bodyid[g] == b and gname in contact_geoms:
                parts.append(
                    f'<sensor name="{gname}_contact" type="contact"><always_on>true</always_on>'
                    f"<update_rate>{_f(1.0 / physics_dt)}</update_rate>"
                    f"<contact><collision>{gname}</collision>"
                    f"<topic>{contact_topic(gname)}</topic></contact></sensor>")
        links.append(f'<link name="{bname}">{pose}{"".join(parts)}</link>')

        if b == sp.base:
            continue
        pname = _name(m, mujoco.mjtObj.mjOBJ_BODY, parent)
        if not hinge:
            joints.append(f'<joint name="{bname}_fixed" type="fixed">'
                          f"<parent>{pname}</parent><child>{bname}</child></joint>")
            continue
        if len(hinge) > 1 or m.jnt_type[hinge[0]] != _JNT.mjJNT_HINGE:
            raise RuntimeError(f"body {bname}: only one hinge per body is supported")
        j = hinge[0]
        dof = m.jnt_dofadr[j]
        lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-1e16, 1e16))
        joints.append(
            f'<joint name="{_name(m, mujoco.mjtObj.mjOBJ_JOINT, j)}" type="revolute">'
            f"{_pose(m.jnt_pos[j], [1, 0, 0, 0])}"
            f"<parent>{pname}</parent><child>{bname}</child>"
            f"<axis><xyz>{_f(m.jnt_axis[j])}</xyz>"
            f"<limit><lower>{_f(lo)}</lower><upper>{_f(hi)}</upper>"
            f"<effort>{_f(_actuator_effort(m, j))}</effort><velocity>-1</velocity></limit>"
            f"<dynamics><damping>{_f(m.dof_damping[dof])}</damping>"
            f"<friction>{_f(m.dof_frictionloss[dof])}</friction>"
            "<spring_reference>0</spring_reference><spring_stiffness>0</spring_stiffness>"
            "</dynamics></axis></joint>")

    robot_geoms = [g for g in range(m.ngeom)
                   if m.body_rootid[m.geom_bodyid[g]] == sp.base and _collides(m, g)]
    self_collide = any(
        (m.geom_contype[a] & m.geom_conaffinity[b]) or (m.geom_contype[b] & m.geom_conaffinity[a])
        for a in robot_geoms for b in robot_geoms
        if m.body_parentid[m.geom_bodyid[a]] != m.geom_bodyid[b]
        and m.body_parentid[m.geom_bodyid[b]] != m.geom_bodyid[a]
        and m.geom_bodyid[a] != m.geom_bodyid[b])
    half = 0.5 * float(spawn_yaw)
    robot = (f'<model name="dhav1w">{_pose(spawn_pos, [np.cos(half), 0, 0, np.sin(half)])}'
             f"<self_collide>{'true' if self_collide else 'false'}</self_collide>"
             f'{"".join(links)}{"".join(joints)}</model>')

    # ---- static world (floor, boxes, ...) at their qpos0 world poses ----
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ground = []
    for g in sp.world_geoms:
        gname = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        geo = _geometry(m, g)
        if geo is None:
            skipped.append(gname)
            continue
        pose = _pose(d.geom_xpos[g], _mat_quat(d.geom_xmat[g]))
        rgba = m.geom_rgba[g]
        ground.append(
            f'<link name="{gname}">{pose}'
            f'<collision name="{gname}_collision"><geometry>{geo}</geometry>{_surface(world_mu)}</collision>'
            f'<visual name="{gname}_visual"><geometry>{geo}</geometry><material>'
            f"<ambient>{_f(rgba)}</ambient><diffuse>{_f(rgba)}</diffuse></material></visual></link>")
    if skipped:
        print(f"[WARN] collision geoms Gazebo can't take from the MJCF, skipped: {skipped}")
    terrain = f'<model name="terrain"><static>true</static>{"".join(ground)}</model>'

    engine_lib = {"dart": "gz-physics-dartsim-plugin",
                  "bullet-featherstone": "gz-physics-bullet-featherstone-plugin"}[engine]
    return (
        '<?xml version="1.0"?><sdf version="1.11"><world name="dhav1w">'
        f'<physics name="mjcf" type="{engine}"><max_step_size>{_f(physics_dt)}</max_step_size>'
        f"<real_time_factor>{_f(rtf)}</real_time_factor>"
        + (f"<dart><collision_detector>{collision_detector}</collision_detector></dart>"
           if collision_detector and engine == "dart" else "")
        + "</physics>"
        f"<gravity>{_f(m.opt.gravity)}</gravity>"
        '<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics">'
        f"<engine><filename>{engine_lib}</filename></engine></plugin>"
        '<plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>'
        '<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>'
        '<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>'
        "<scene><ambient>0.4 0.4 0.4 1</ambient><background>0.3 0.5 0.7 1</background></scene>"
        '<light type="directional" name="sun"><cast_shadows>true</cast_shadows>'
        "<pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse>"
        "<direction>-0.5 0.1 -0.9</direction></light>"
        f"{terrain}{robot}</world></sdf>")


@dataclass
class RollingFriction:
    """Per-wheel rolling-friction coefficient [m] of the wheel-vs-ground pair
    (0 where the pair's condim < 6, i.e. MuJoCo applies none)."""
    geom_names: list
    body_names: list
    coef: np.ndarray
    axis_local: np.ndarray  # (n, 3) wheel spin axis in the wheel body frame


def wheel_rolling_friction(m, wheel_geom_names) -> RollingFriction:
    sp = _split(m)
    ref = sp.ref_world_geom
    bodies, coef, axes = [], [], []
    for gn in wheel_geom_names:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
        if g < 0:
            raise RuntimeError(f"wheel geom {gn!r} not in the MJCF")
        b = m.geom_bodyid[g]
        bodies.append(_name(m, mujoco.mjtObj.mjOBJ_BODY, b))
        coef.append(_pair_value(m, g, ref, 2) if _pair_condim(m, g, ref) >= 6 else 0.0)
        hinge = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
        axes.append(m.jnt_axis[hinge[0]] if hinge else [0.0, 1.0, 0.0])
    return RollingFriction(list(wheel_geom_names), bodies, np.asarray(coef), np.asarray(axes, float))


def dropped_contact_terms(m, wheel_geom_names) -> str:
    """One line on the wheel contact terms Gazebo does not model."""
    ref = _split(m).ref_world_geom
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, wheel_geom_names[0])
    condim = _pair_condim(m, g, ref)
    tors = _pair_value(m, g, ref, 1) if condim >= 4 else 0.0
    return (f"wheel-ground pair: sliding mu {_pair_value(m, g, ref, 0):g}, condim {condim}; "
            f"torsional {tors:g} m dropped (DART has none); soft-contact solref/solimp "
            "dropped (DART contacts are hard)")

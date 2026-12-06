"""Sim2sim driver for DHAV-1W policies in Gazebo (gz-sim 8 / Harmonic).

The Gazebo counterpart of ``sim2sim_mujoco_dhav1w.py``, for measuring the
MuJoCo -> Gazebo gap. Everything except the physics engine is shared with it:

* Setup is ``sim2sim_mujoco_dhav1w.build_context``: deploy.yaml parsing, policy
  loading, obs scales / clips / history layout, the actuator torque-speed model
  (``--actuator-model``), sensor noise, spawn height and payload.
* The robot and the scene are converted from the same compiled MJCF by
  ``_gz_world.build_world_sdf`` (the URDF is not used); see that module for what
  carries over exactly and what Gazebo cannot represent.
* The control law is the same as MuJoCo's: PD on legs, velocity damping on
  wheels, clipped by the actuator model, computed here at every physics step and
  applied as joint torques. The policy runs every ``policy_dt / physics_dt``
  steps.

Lockstep: Python steps the gz server itself (``gz.sim8.TestFixture``) and sets
the torques in its pre-update callback, so no message passing sits between the
policy and the physics. ``--gui`` attaches ``gz sim -g`` to the running server
and paces it at real time.

What the MJCF has and Gazebo does not, and how it is handled:
  * armature -> rotor-disk inertia on the child link (``--armature link``,
    default) or dropped (``none``); the effective-inertia error is printed.
  * rolling friction (condim-6 wheels) -> an external torque on each wheel,
    ``-mu_r * N * tanh(w_roll / 0.5 rad/s)`` about its axle. N is the wheel's
    contact-sensor normal force (one physics step old), low-passed over one
    policy step: DART's hard contacts give per-step impulses (0 to >1000 N at
    2 m/s around a ~50 N mean), and fed raw they kick the wheel ~1 rad/s per
    step, which MuJoCo's smooth soft contact never does.
    ``--no-rolling-friction`` turns it off.
  * torsional friction and soft contacts -> dropped (printed at startup).

Contact: DART with the FCL collision checker (``--collision-detector``). With
the gz default (ODE) the cylinder-plane contact was less stable: the same policy
at 2 m/s rolled over within 8 s where FCL held for 10 s.

Run it from a shell with ROS 2 Jazzy sourced (for the gz Python bindings and
libraries) and the ``dhav`` conda env active::

    source /opt/ros/jazzy/setup.zsh && conda activate dhav
    python scripts/sim2sim_gazebo_dhav1w.py -p submission/final.pt \\
        --cmd-vel 2.0 0 0 --duration 10 --gui
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim2sim_mujoco_dhav1w as mj  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402
from _gz_world import (  # noqa: E402
    armature_report, build_world_sdf, contact_topic, dropped_contact_terms,
    wheel_rolling_friction)
from _obs_noise import add_obs_noise_args  # noqa: E402
from _scene_load import add_scene_args  # noqa: E402

# A private gz-transport partition per run: parallel runs (and their GUIs, which
# inherit it) would otherwise read each other's contact topics.
os.environ.setdefault("GZ_PARTITION", f"dhav1w_sim2sim_{os.getpid()}")

try:
    import gz.math7 as gzm  # registers the Pose3d / Vector3d return types
    from gz.common5 import set_verbosity
    from gz.msgs10.contacts_pb2 import Contacts
    from gz.sim8 import Joint, Link, Model, TestFixture, World, world_entity
    from gz.transport13 import Node
except ImportError as e:  # pragma: no cover - environment problem
    sys.exit(f"[ERROR] gz-sim Python bindings not importable ({e}). Source ROS 2 "
             "Jazzy first: `source /opt/ros/jazzy/setup.zsh`, then activate the env.")

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_SCENE = _REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
# Rolling-friction smoothing speed [rad/s]: below it the torque ramps linearly
# instead of flipping sign, which an explicit torque can't do stably.
_ROLL_W0 = 0.5
# Low-pass time constant of the rolling-friction normal force [s] (one policy step).
_ROLL_N_TAU = 0.02
# Tilt at which the hardware stops (CLAUDE.md, Known Traps).
_FALL_TILT_DEG = 70.0


def _build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", "-m", default=str(_DEFAULT_SCENE),
                   help="MJCF scene to convert (robot + static geoms). Default: flat.")
    p.add_argument("--policy", "-p", required=True, help="Checkpoint (.pt, MLP or JIT).")
    p.add_argument("--deploy-cfg", default=None, help="deploy.yaml; auto-resolved otherwise.")
    p.add_argument("--legacy", action="store_true", help="As in the MuJoCo driver.")
    p.add_argument("--cmd-vel", "--cmd_vel", type=float, nargs=3, default=[0.5, 0.0, 0.0],
                   help="Commanded (lin_vel_x, lin_vel_y, ang_vel_z).")
    p.add_argument("--cmd-pose", "--cmd_pose", type=float, nargs=3, default=None,
                   help="Base-pose command (height, pitch, roll); as in the MuJoCo driver.")
    p.add_argument("--duration", type=float, default=None,
                   help="Seconds to simulate. Open-ended (Ctrl-C) if omitted.")
    p.add_argument("--spawn-x", type=float, default=0.0)
    p.add_argument("--spawn-y", type=float, default=0.0)
    p.add_argument("--spawn-z", type=float, default=None,
                   help="Absolute spawn height; default deploy.yaml init_pos_z.")
    p.add_argument("--push-force-n", type=float, default=None,
                   help="World-frame force on the base [N], held for --push-dur-s.")
    p.add_argument("--push-dir", type=float, nargs=3, default=[1.0, 0.0, 0.0])
    p.add_argument("--push-start-s", type=float, default=2.0)
    p.add_argument("--push-dur-s", type=float, default=0.1)
    p.add_argument("--trace-out", default=None,
                   help="Per-policy-step CSV, same columns as the MuJoCo driver's --trace-out.")
    # Gazebo-only
    g = p.add_argument_group("Gazebo")
    g.add_argument("--physics-dt", type=float, default=0.001,
                   help="Gazebo physics step [s]; must divide policy_dt. The torque "
                        "law runs at this rate.")
    g.add_argument("--engine", choices=("dart", "bullet-featherstone"), default="dart")
    g.add_argument("--collision-detector", choices=("fcl", "ode", "bullet"), default="fcl",
                   help="DART's collision checker. With rolling friction off, the "
                        "same policy at 2 m/s rolled over within 8 s with ode and held "
                        "10 s with fcl; DART's own checker has no cylinder shape.")
    g.add_argument("--armature", choices=("link", "none"), default="link",
                   help="How the MJCF armature (no SDF field) reaches Gazebo.")
    g.add_argument("--rolling-friction", action=argparse.BooleanOptionalAction, default=True,
                   help="Apply the MJCF's wheel rolling friction as an external torque.")
    g.add_argument("--gui", action="store_true", help="Attach the Gazebo GUI.")
    g.add_argument("--rtf", type=float, default=None,
                   help="Real-time factor; default 1 with --gui, else 0 (as fast as possible).")
    g.add_argument("--stop-on-fall", action=argparse.BooleanOptionalAction, default=True,
                   help=f"Stop when tilt > {_FALL_TILT_DEG:g} deg or the base is below 0.12 m.")
    g.add_argument("--zero-action", action="store_true",
                   help="Calibration: replace the policy output with zeros (hold the "
                        "default pose, wheels braked) to compare the stance with MuJoCo.")
    g.add_argument("--world-out", default=None,
                   help="Where to write the generated world SDF (default: a temp file).")
    add_actuator_args(p)
    add_obs_noise_args(p)
    add_scene_args(p)
    return p


def _mujoco_args(args):
    """The MuJoCo driver's namespace with every option this driver shares."""
    ns = mj._build_parser().parse_args(["--model", args.model, "--policy", args.policy])
    for k, v in vars(args).items():
        if hasattr(ns, k):
            setattr(ns, k, v)
    return ns


def _quat_mat(q) -> np.ndarray:
    """gz Quaterniond -> 3x3 rotation."""
    w, x, y, z = q.w(), q.x(), q.y(), q.z()
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _vec(v) -> np.ndarray:
    return np.array([v.x(), v.y(), v.z()])


class _PolicyStep:
    """One policy tick, mirroring ``sim2sim_mujoco_dhav1w._rollout`` line for line
    (obs terms, per-term clip then scale, history priming, layout, raw-action
    clip, targets). Keep the two in step."""

    def __init__(self, c):
        self.c = c
        self.obs_history = np.zeros(c.num_obs_history, dtype=np.float32)
        self.primed = False
        self.last_action = np.zeros(mj.NUM_JOINTS, dtype=np.float32)
        self.targets = c.default_joint_pos.copy()
        for i in range(mj.NUM_JOINTS):
            if c.per_joint_kind[i] == "velocity":
                self.targets[i] = 0.0

    def __call__(self, jpos, jvel, rot, ang_vel):
        import torch
        c = self.c
        proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        joint_pos_rel = (jpos - c.default_joint_pos).astype(np.float32)
        joint_pos_rel[mj.WHEEL_COLUMN_IDX] = 0.0
        jvel_for_obs = jvel[c.legacy_jvel_perm] if c.legacy_jvel_perm is not None else jvel
        jpos_o, jvel_o, ang_o, grav_o = c.noise.observe(
            joint_pos_rel, jvel_for_obs, ang_vel.astype(np.float32), proj_grav)

        def term(name, raw, scale=1.0):
            clip = c.term_clips.get(name)
            if clip is not None:
                raw = np.clip(raw, clip[0], clip[1])
            return raw * scale

        parts = [term("velocity_commands", c.cmd_vel),
                 term("base_ang_vel", ang_o, c.ang_vel_scale),
                 term("projected_gravity", grav_o),
                 term("joint_pos_rel", jpos_o),
                 term("joint_vel_rel", jvel_o, c.joint_vel_scale),
                 term("last_action", self.last_action)]
        if c.has_pose_cmd:
            parts.append(term("pose_commands", c.cmd_pose))
        cur = np.concatenate(parts).astype(np.float32)

        n_hist, n_one = c.num_obs_history, c.num_one_step_obs
        if not self.primed:
            est = getattr(c.torch_policy, "estimator", None)
            if hasattr(est, "reset"):
                est.reset()
            if c.backfill_history:
                self.obs_history = np.tile(cur, n_hist // n_one)
            else:
                self.obs_history = np.concatenate([cur, self.obs_history[: n_hist - n_one]])
            self.primed = True
        else:
            self.obs_history = np.concatenate([cur, self.obs_history[: n_hist - n_one]])
        if not c.is_v2:
            self.obs_history = np.clip(self.obs_history, -100.0, 100.0)
        self.obs_history = self.obs_history.astype(np.float32)

        net_in = mj._policy_input(self.obs_history, c.history_layout, n_one, c.has_pose_cmd)
        with torch.no_grad():
            obs_t = torch.from_numpy(net_in).unsqueeze(0)
            a = (c.torch_policy.act_inference(obs_t) if c.torch_policy_kind == "mlp"
                 else c.torch_policy(obs_t))
        actions = a.squeeze(0).cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(actions)):
            actions = np.zeros(mj.NUM_JOINTS, dtype=np.float32)
        if c.raw_action_clip is not None:
            actions = np.clip(actions, -c.raw_action_clip, c.raw_action_clip)
        self.last_action = actions.copy()

        for k in range(mj.NUM_JOINTS):
            j = int(c.action_to_joint[k])
            raw = float(actions[k]) * float(c.per_joint_scale[j])
            if c.per_joint_kind[j] == "position":
                raw += float(c.default_joint_pos[j])
            self.targets[j] = float(np.clip(raw, c.target_lo[j], c.target_hi[j]))
        return actions, proj_grav


class _WheelContacts:
    """Latest normal force per wheel from the Gazebo contact sensors."""

    def __init__(self, geom_names):
        self.node = Node()
        self.latest = {}
        for gn in geom_names:
            if not self.node.subscribe(Contacts, contact_topic(gn), self._cb(gn)):
                raise RuntimeError(f"could not subscribe to {contact_topic(gn)}")

    def _cb(self, gn):
        def cb(msg):
            self.latest[gn] = msg
        return cb

    def normal_force(self, gn, now_s, max_age_s) -> float:
        msg = self.latest.get(gn)
        if msg is None:
            return 0.0
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nsec
        if now_s - stamp > max_age_s:
            return 0.0  # no message since: the wheel is in the air
        n_tot = 0.0
        for c in msg.contact:
            for k, w in enumerate(c.wrench):
                f = w.body_1_wrench.force
                n = c.normal[k] if k < len(c.normal) else None
                n_tot += abs(f.x * n.x + f.y * n.y + f.z * n.z) if n is not None else abs(f.z)
        return n_tot


def main():
    args = _build_parser().parse_args()
    if args.sim_timestep:
        sys.exit("[ERROR] --sim-timestep is the MuJoCo solver step; use --physics-dt here.")
    ctx = mj.build_context(_mujoco_args(args))
    if ctx is None:  # --actuator-report
        return
    m = ctx.model
    if args.zero_action:
        import torch
        ctx.torch_policy_kind = "jit"
        ctx.torch_policy = lambda obs: torch.zeros(obs.shape[0], mj.NUM_JOINTS)
        print("[INFO] --zero-action: policy output replaced by zeros")

    decim = ctx.policy_dt / args.physics_dt
    if abs(decim - round(decim)) > 1e-6:
        sys.exit(f"[ERROR] --physics-dt {args.physics_dt} does not divide policy_dt {ctx.policy_dt}.")
    decim = int(round(decim))
    rtf = args.rtf if args.rtf is not None else (1.0 if args.gui else 0.0)

    wheel_geoms = list(mj.FOOT_GEOM_NAMES)
    roll = wheel_rolling_friction(m, wheel_geoms)
    if not args.rolling_friction:
        roll.coef[:] = 0.0
    q_default = dict(zip(mj.POLICY_JOINT_NAMES, ctx.default_joint_pos.astype(float)))
    print(armature_report(m, args.armature, q_default))
    print(f"[INFO] {dropped_contact_terms(m, wheel_geoms)}")
    print(f"[INFO] rolling friction: {'on' if roll.coef.any() else 'off'} "
          f"(mu_r = {roll.coef.tolist()} m, as an external wheel torque)")

    world = build_world_sdf(
        m, args.model, physics_dt=args.physics_dt, rtf=rtf, engine=args.engine,
        armature=args.armature,
        spawn_pos=[args.spawn_x, args.spawn_y, ctx.spawn_base_z],
        spawn_yaw=args.spawn_yaw, contact_geoms=wheel_geoms,
        collision_detector=args.collision_detector)
    if args.world_out:
        world_path = args.world_out
        os.makedirs(os.path.dirname(os.path.abspath(world_path)), exist_ok=True)
    else:
        world_path = os.path.join(tempfile.mkdtemp(prefix="dhav1w_gz_"), "world.sdf")
    with open(world_path, "w") as f:
        f.write(world)
    print(f"[INFO] world: {world_path}  (engine {args.engine}, physics_dt {args.physics_dt}s, "
          f"decimation {decim}, rtf {rtf:g})")

    set_verbosity(2)
    contacts = _WheelContacts(wheel_geoms)
    policy = _PolicyStep(ctx)
    pos_joint = np.asarray(ctx._is_position_joint)
    kp, kd = np.asarray(ctx.kp_arr, float), np.asarray(ctx.kd_arr, float)
    push_vec = None
    if args.push_force_n is not None:
        d = np.asarray(args.push_dir, float)
        push_vec = d / max(np.linalg.norm(d), 1e-9) * args.push_force_n

    st = dict(it=0, ps=0, done=False, fell=None, trace=[], vx=[],
              n_filt=np.zeros(len(wheel_geoms)))
    n_alpha = min(1.0, args.physics_dt / _ROLL_N_TAU)
    h = {}  # entity handles, filled on the first callback

    def pre_update(info, ecm):
        if info.paused or st["done"]:
            return
        if not h:
            w = World(world_entity(ecm))
            model = Model(w.model_by_name(ecm, "dhav1w"))
            h["joints"] = [Joint(model.joint_by_name(ecm, n)) for n in mj.POLICY_JOINT_NAMES]
            h["base"] = Link(model.link_by_name(ecm, "base"))
            h["wheels"] = [Link(model.link_by_name(ecm, b)) for b in roll.body_names]
            for j, q in zip(h["joints"], ctx.default_joint_pos):
                j.enable_position_check(ecm, True)
                j.enable_velocity_check(ecm, True)
                j.reset_position(ecm, [float(q)])
            for link in [h["base"], *h["wheels"]]:
                link.enable_velocity_checks(ecm, True)
            return  # states are filled from the next step on

        joints = h["joints"]
        qs = [j.position(ecm) for j in joints]
        dqs = [j.velocity(ecm) for j in joints]
        if not all(qs) or not all(dqs):
            return
        q = np.array([v[0] for v in qs])
        dq = np.array([v[0] for v in dqs])
        pose = h["base"].world_pose(ecm)
        rot = _quat_mat(pose.rot())
        ang_vel = rot.T @ _vec(h["base"].world_angular_velocity(ecm))
        t = info.sim_time.total_seconds()

        if st["it"] % decim == 0:
            actions, proj_grav = policy(q.astype(np.float32), dq.astype(np.float32), rot, ang_vel)
            lin_b = rot.T @ _vec(h["base"].world_linear_velocity(ecm))
            z = pose.pos().z()
            st["ps"] += 1
            st["vx"].append((t, lin_b[0]))
            if args.trace_out:
                pitch = math.degrees(math.asin(float(np.clip(proj_grav[0], -1, 1))))
                wz = min(w.world_pose(ecm).pos().z() for w in h["wheels"])
                st["trace"].append((t, pose.pos().x(), z, lin_b[0], ctx.cmd_vel[0], pitch,
                                    float(np.mean(np.abs(dq[mj.WHEEL_COLUMN_IDX]))), wz))
            if st["ps"] % 25 == 0:
                print(f"ps={st['ps']} t={t:.2f} h={z:.3f} vel=[{lin_b[0]:.2f},{lin_b[1]:.2f}] "
                      f"yaw_rate={ang_vel[2]:.2f} "
                      f"wheel|w|={np.mean(np.abs(dq[mj.WHEEL_COLUMN_IDX])):.2f} "
                      f"act=[{actions.min():.2f},{actions.max():.2f}]")
            tilt = math.degrees(math.acos(float(np.clip(-proj_grav[2], -1, 1))))
            if st["fell"] is None and (tilt > _FALL_TILT_DEG or z < 0.12):
                st["fell"] = (t, tilt, z)
                print(f"[INFO] FELL at t={t:.2f}s (tilt {tilt:.0f} deg, base z {z:.3f} m)")
                if args.stop_on_fall:
                    st["done"] = True

        targets = policy.targets
        tau_des = np.where(pos_joint,
                           kp * (ctx.noise.pd_target(targets) - q) + kd * (-dq),
                           kd * (targets - dq))
        tau, _, _ = ctx.actuator.clip(tau_des, dq)
        for j, v in zip(joints, tau):
            j.set_force(ecm, [float(v) if np.isfinite(v) else 0.0])

        if roll.coef.any():
            for k, (gn, link) in enumerate(zip(roll.geom_names, h["wheels"])):
                n_raw = contacts.normal_force(gn, t, 2.5 * args.physics_dt)
                st["n_filt"][k] += n_alpha * (n_raw - st["n_filt"][k])
                n_force = st["n_filt"][k]
                if n_force < 1e-3:
                    continue
                axis = _quat_mat(link.world_pose(ecm).rot()) @ roll.axis_local[k]
                w_roll = float(axis @ _vec(link.world_angular_velocity(ecm)))
                mag = -roll.coef[k] * n_force * math.tanh(w_roll / _ROLL_W0)
                link.add_world_wrench(ecm, gzm.Vector3d(0, 0, 0), gzm.Vector3d(*(mag * axis)))

        if push_vec is not None and args.push_start_s <= t < args.push_start_s + args.push_dur_s:
            h["base"].add_world_force(ecm, gzm.Vector3d(*push_vec))
        st["it"] += 1

    fixture = TestFixture(world_path)
    fixture.on_pre_update(pre_update)
    fixture.finalize()
    server = fixture.server()

    gui = None
    if args.gui:
        gui = subprocess.Popen(["gz", "sim", "-g", "-v", "1"])
        time.sleep(3.0)  # let the GUI subscribe before the robot moves
    wall0 = time.perf_counter()
    try:
        if args.duration is not None:
            remaining = int(round(args.duration / args.physics_dt)) + 1
            while remaining > 0 and not st["done"]:
                n = min(remaining, 1000)
                server.run(True, n, False)
                remaining -= n
        else:
            while not st["done"]:
                server.run(True, 1000, False)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    wall = time.perf_counter() - wall0

    if args.trace_out and st["trace"]:
        os.makedirs(os.path.dirname(os.path.abspath(args.trace_out)), exist_ok=True)
        np.savetxt(args.trace_out, np.array(st["trace"], dtype=np.float32), delimiter=",",
                   header="t,base_x,base_z,vfwd_body,cmd_vx,pitch_deg,mean_wheel_speed,min_wheel_z",
                   comments="")
        print(f"[INFO] Trace written: {args.trace_out} ({len(st['trace'])} rows)")

    if st["vx"]:
        tv = np.array(st["vx"])
        t_end = tv[-1, 0]
        late = tv[tv[:, 0] >= 0.5 * t_end, 1]
        print(f"[INFO] Final: t={t_end:.2f}s (wall {wall:.1f}s), fell="
              f"{'no' if st['fell'] is None else f'at {st['fell'][0]:.2f}s'}, "
              f"cmd vx={ctx.cmd_vel[0]:.2f}, body vx mean over 2nd half={late.mean():.2f} m/s "
              f"(peak {tv[:, 1].max():.2f})")
    if gui is not None:
        print("[INFO] Close the Gazebo window to exit.")
        gui.wait()


if __name__ == "__main__":
    main()

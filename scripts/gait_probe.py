#!/usr/bin/env python3
"""What the legs and wheels do at speed, measured on xTerra's UNMODIFIED evaluator driver.

Runs ``scripts/sim2sim_mujoco_dhav1w.py`` in this process with ``mujoco.mj_step`` wrapped (the
driver file is not touched), records every second physics step and prints:

* base speed, stride frequency, stance and swing time per leg, flight fraction;
* per wheel in stance: the axle's speed over the ground, the rim speed ``w x R``, their
  difference (skid) and the leg sweep ``v_base - v_axle`` -- above the rolling limit the body
  speed is "axle speed + sweep";
* per actuator: speed against the no-load speed, how often the torque sits on the torque-speed
  limit (in stance and in swing), positive mechanical power and the mechanical CoT;
* hip abduction range (how far the track narrows) and the peak load on one wheel.

    python scripts/gait_probe.py runs/p3_soup/soup_13500_14799_17000_jit.pt --cmd 5 --duration 20

The trace goes to ``<out>/gait_cmd<cmd>.npz`` (columns in ``cols``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCENE = REPO / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "scene_flat.xml"
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("hip", "thigh", "calf", "wheel")
WHEEL_R = 0.086
THIGH_L, CALF_L = 0.25, 0.2209                       # hip-pitch to knee, knee to axle [m]
MASS_KG = 22.914
# joint-side (stall torque, no-load speed), dhav1w_constants.py
DC = {"hip": (40.0, 19.0315), "thigh": (40.0, 19.0315), "calf": (80.0, 9.5157), "wheel": (14.0, 45.0)}
CONTACT_N = 5.0
GAP_STEPS = 15                                        # contact chatter shorter than this is stance


def record(policy: Path, cmd: float, wz: float, duration: float, payload_kg: float, every: int) -> tuple:
    """Roll the driver out and return (column names, [rows, cols] float array)."""
    sys.path.insert(0, str(REPO / "scripts"))
    import mujoco

    import sim2sim_mujoco_dhav1w as drv

    if not SCENE.exists():                             # scene_*.xml are generated files
        import _scene_builder

        _scene_builder.resolve_scene("flat")
    state: dict = {"n": 0, "rows": [], "ids": None}
    step = mujoco.mj_step
    f6, v6 = np.zeros(6), np.zeros(6)

    def ids(model):
        d = {"q": {}, "v": {}, "body": [], "g2slot": {}}
        for i, leg in enumerate(LEGS):
            for j in JOINTS:
                jid = model.joint(f"{leg}_{j}_joint").id
                d["q"][leg, j] = int(model.jnt_qposadr[jid])
                d["v"][leg, j] = int(model.jnt_dofadr[jid])
            d["body"].append(model.body(f"{leg}_wheel").id)
            d["g2slot"][model.geom(f"{leg}_wheel_collision").id] = i
        return d

    def wrapped(model, data, *a, **k):
        step(model, data, *a, **k)
        state["n"] += 1
        if state["n"] % every:
            return
        if state["ids"] is None:
            state["ids"] = ids(model)
        I = state["ids"]
        qw, qx, qy, qz = data.qpos[3:7]
        row = [data.time, data.qpos[0], data.qpos[2], data.qvel[0],
               np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1))]
        normal, fx = np.zeros(4), np.zeros(4)
        for ci in range(data.ncon):
            con = data.contact[ci]
            if model.body_rootid[model.geom_bodyid[con.geom1]] == model.body_rootid[model.geom_bodyid[con.geom2]]:
                continue                                # robot-robot
            slot, sign = I["g2slot"].get(con.geom2), 1.0
            if slot is None:
                slot, sign = I["g2slot"].get(con.geom1), -1.0
            if slot is None:
                continue
            mujoco.mj_contactForce(model, data, ci, f6)
            normal[slot] += abs(f6[0])
            fx[slot] += sign * (np.asarray(con.frame).reshape(3, 3).T @ f6[:3])[0]
        for i, leg in enumerate(LEGS):
            for j in JOINTS:
                dof = I["v"][leg, j]
                row += [data.qpos[I["q"][leg, j]], data.qvel[dof], data.qfrc_actuator[dof]]
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, I["body"][i], v6, 0)
            row += [v6[3], normal[i], fx[i]]
        state["rows"].append(row)

    mujoco.mj_step = wrapped
    argv = ["sim2sim", "--model", str(SCENE), "--policy", str(policy),
            "--cmd-vel", str(cmd), "0", str(wz), "--duration", str(duration)]
    if payload_kg > 0:
        argv += ["--payload-kg", str(payload_kg)]
    old_argv, sys.argv = sys.argv, argv
    try:
        drv.main()
    except SystemExit:
        pass
    finally:
        sys.argv, mujoco.mj_step = old_argv, step
    cols = ["t", "x", "z", "vx", "pitch"]
    for leg in LEGS:
        for j in JOINTS:
            cols += [f"{leg}_{j}_q", f"{leg}_{j}_dq", f"{leg}_{j}_tau"]
        cols += [f"{leg}_hub_vx", f"{leg}_N", f"{leg}_Fx"]
    return cols, np.asarray(state["rows"], dtype=np.float64)


def torque_limits(joint: str, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mjlab's ``dc_motor_clip`` with effort_limit = stall torque."""
    sat, vnl = DC[joint]
    vc = np.clip(dq, -2 * vnl, 2 * vnl)
    return np.maximum(sat * (-1 - vc / vnl), -sat), np.minimum(sat * (1 - vc / vnl), sat)


def report(cols: list, d: np.ndarray, t0: float) -> None:
    c = lambda n: d[:, cols.index(n)]  # noqa: E731
    t = c("t")
    m = t >= t0
    dt = float(np.median(np.diff(t)))
    vx = c("vx")
    v = vx[m].mean()
    q = c("FL_thigh_q")[m] - c("FL_thigh_q")[m].mean()
    freq = np.fft.rfftfreq(len(q), dt)[1:][np.argmax(np.abs(np.fft.rfft(q))[1:])]
    period = 1.0 / max(freq, 1e-6)
    load = np.stack([c(f"{leg}_N") for leg in LEGS], 1)
    touch = load > CONTACT_N
    stance = np.stack([np.convolve(touch[:, i].astype(float), np.ones(GAP_STEPS), "same") > 0
                       for i in range(4)], 1)
    print(f"window t >= {t0:g} s: speed mean {v:.2f} (min {vx[m].min():.2f}, max {vx[m].max():.2f}, "
          f"whole run max {vx.max():.2f}) m/s, pitch +-{np.degrees(np.abs(c('pitch')[m])).max():.1f} deg")
    moving = np.ptp(q) > 0.05
    if moving:
        print(f"stride {freq:.2f} Hz, {v * period:.2f} m per stride; all four wheels off the ground "
              f"{(~touch[m]).all(1).mean():.0%} of the time; peak load on one wheel {load[m].max():.0f} N "
              f"(weight {MASS_KG * 9.81:.0f} N)")
    else:
        print("no stride (rolling)")
    print("\nper wheel in stance: axle speed, rim speed w x R, skid = axle - rim, sweep = base - axle [m/s]")
    for i, leg in enumerate(LEGS):
        s = m & touch[:, i]
        if not s.any():
            print(f"  {leg}: never on the ground")
            continue
        w = c(f"{leg}_wheel_dq")
        rim = np.sign(np.mean(w[m])) * w * WHEEL_R
        hub = c(f"{leg}_hub_vx")
        st = stance[m, i].mean()
        print(f"  {leg}: axle {hub[s].mean():5.2f}  rim {rim[s].mean():5.2f} ({abs(w[s]).mean():4.1f} rad/s)  "
              f"skid {np.mean(hub[s] - rim[s]):+5.2f}  sweep {np.mean(vx[s] - hub[s]):+5.2f} "
              f"(p95 {np.percentile(vx[s] - hub[s], 95):+5.2f})  "
              + (f"stance {st * period * 1e3:4.0f} ms / swing {(1 - st) * period * 1e3:4.0f} ms" if moving else ""))
    print("\nactuators: |speed| p95 / max against no-load; share of samples on the torque-speed limit "
          "(stance, swing); positive power")
    power = 0.0
    for j in JOINTS:
        dq = np.stack([c(f"{leg}_{j}_dq") for leg in LEGS], 1)
        tau = np.stack([c(f"{leg}_{j}_tau") for leg in LEGS], 1)
        lo, hi = torque_limits(j, dq)
        on = (tau >= hi - 0.02 * DC[j][0]) | (tau <= lo + 0.02 * DC[j][0])
        pos = np.clip(tau * dq, 0, None)[m].sum(1).mean()
        power += pos
        sm, sw = m[:, None] & stance, m[:, None] & ~stance
        print(f"  {j:5s}: {np.percentile(abs(dq[m]), 95):5.1f} / {abs(dq[m]).max():5.1f} of {DC[j][1]:4.1f} rad/s   "
              f"on limit {on[sm].mean() if sm.any() else 0:4.0%} stance, {on[sw].mean() if sw.any() else 0:4.0%} swing   "
              f"over no-load {np.mean(abs(dq[m]) > DC[j][1]):4.0%}   {pos:6.1f} W")
    print(f"  positive mechanical power {power:.0f} W -> mechanical CoT {power / (MASS_KG * 9.81 * max(v, 0.1)):.2f}")
    print("\ngeometry: hip-to-axle height in stance, fore-aft stroke in stance, hip abduction range")
    for i, leg in enumerate(LEGS):
        s = m & stance[:, i]
        th, ca, hp = c(f"{leg}_thigh_q"), c(f"{leg}_calf_q"), c(f"{leg}_hip_q")
        z = THIGH_L * np.cos(th) + CALF_L * np.cos(th + ca)
        x = -THIGH_L * np.sin(th) - CALF_L * np.sin(th + ca)
        print(f"  {leg}: height {z[s].mean():.3f} m   stroke {np.ptp(x[s]):.3f} m   "
              f"hip {hp[m].min():+.2f} .. {hp[m].max():+.2f} rad")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("--cmd", type=float, default=5.0, help="forward command [m/s]")
    ap.add_argument("--wz", type=float, default=0.0, help="yaw command [rad/s]")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--warmup", type=float, default=None, help="seconds left out (default: half the run)")
    ap.add_argument("--payload-kg", type=float, default=0.0)
    ap.add_argument("--every", type=int, default=2, help="record every Nth physics step")
    ap.add_argument("--out", type=Path, default=REPO / "analysis" / "gait_probe")
    args = ap.parse_args()
    cols, data = record(args.policy.resolve(), args.cmd, args.wz, args.duration, args.payload_kg, args.every)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"gait_cmd{args.cmd:g}.npz"
    np.savez_compressed(path, cols=np.array(cols), data=data.astype(np.float32))
    print(f"\n[gait_probe] {len(data)} rows -> {path}\n")
    report(cols, data, args.duration / 2 if args.warmup is None else args.warmup)


if __name__ == "__main__":
    main()

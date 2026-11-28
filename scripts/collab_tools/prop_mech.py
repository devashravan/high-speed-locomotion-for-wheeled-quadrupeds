"""Propulsion mechanics of a gait (ChatGPT Round 71, Branch V diagnosis) from evaluator runs made with XT_EVAL_WHEEL_LOG=1,
over the steady part of a fixed-command run (from 3 s after the command until the end). Wheel order FL FR RL RR;
deploy joint order FL FR RL RR x (hip, thigh, calf, wheel). Ground force on the robot = -logged force.
Prints per run: mean speed; stride frequency (touchdowns per second per wheel, mean over wheels) and stride length
(speed / frequency); stance and swing duration per wheel; flight (no wheel loaded) fraction, p95 and max duration;
base-frame fore-aft excursion of each wheel (p95 - p5); stance retraction speed (body speed minus axle speed along the
body, mean over loaded wheels); forward / braking / vertical ground impulse per second (/ m g); positive / negative
leg and wheel mechanical work per second (W) ; touchdown rim-speed mismatch (|omega| R - axle speed along x, m/s);
saturation (evaluator metrics). Usage: prop_mech.py <run_dir> [...]"""
import json
import os
import sys

import numpy as np

R = 0.086
WHEEL_J = (3, 7, 11, 15)
LEG_J = tuple(j for j in range(16) if j not in WHEEL_J)


def runs_of(mask, dt):
    out, c = [], 0
    for v in mask:
        if v:
            c += 1
        elif c:
            out.append(c * dt)
            c = 0
    if c:
        out.append(c * dt)
    return np.array(out) if out else np.zeros(1)


def analyse(run):
    r = json.load(open(os.path.join(run, "metrics.json")))
    z = dict(np.load(os.path.join(run, "timeseries.npz")))
    t = z["t"]
    for k in ("wheel_force_w", "wheel_pos_w", "base_rot", "base_pos", "com_w"):
        if len(z[k]) < len(t):
            z[k] = np.concatenate([z[k]] + [z[k][-1:]] * (len(t) - len(z[k])))
    m = r["metrics"]
    mg = r["meta"]["mass_total_kg"] * 9.81
    dt = float(np.median(np.diff(t)))
    on = np.nonzero(z["cmd_vx"] > 0.1)[0]
    s = t >= (t[on[0]] if len(on) else 0) + 3.0
    F = -z["wheel_force_w"][s]
    P = z["wheel_pos_w"][s]
    Rb, Bp = z["base_rot"][s], z["base_pos"][s]
    vx = z["vx"][s]
    T = s.sum() * dt
    loaded = F[:, :, 2] > 10.0
    td = (loaded[1:] & ~loaded[:-1]).sum(0)                         # touchdowns per wheel
    f_stride = float(td.mean() / T)
    rel = np.einsum("tji,tkj->tki", Rb, P - Bp[:, None, :])          # base frame wheel centres
    vaxle_w = np.gradient(P, dt, axis=0)                              # world axle velocity
    xb = Rb[:, :, 0]                                                  # body x in world
    vaxle_x = np.einsum("tki,ti->tk", vaxle_w, xb)
    vbase_x = np.einsum("ti,ti->t", np.gradient(Bp, dt, axis=0), xb)
    retract = np.clip(vbase_x[:, None] - vaxle_x, 0, None)
    hd = xb.copy()
    hd[:, 2] = 0.0
    hd /= np.linalg.norm(hd, axis=1, keepdims=True)                   # horizontal heading (no pitch leakage of F_z)
    fx = np.einsum("tki,ti->tk", F, hd)
    fx_body = np.einsum("tki,ti->tk", F, xb)
    # joint-driven axle velocity relative to the rotating trunk, body frame: R^T (v_axle - v_base - w x (p_axle - p_base))
    Rfull = z["base_rot"]
    dR = np.gradient(Rfull, dt, axis=0)[s]
    Wsk = np.einsum("tij,tkj->tik", dR, Rb)                            # dR R^T = skew(w)
    w_w = np.stack([Wsk[:, 2, 1], Wsk[:, 0, 2], Wsk[:, 1, 0]], 1)
    vb_w = np.gradient(z["base_pos"], dt, axis=0)[s]
    rel_w = P - Bp[:, None, :]
    vrel_w = vaxle_w - vb_w[:, None, :] - np.cross(w_w[:, None, :], rel_w)
    vrel_b = np.einsum("tji,tkj->tki", Rb, vrel_w)
    sweep_joint = -vrel_b[..., 0]                                     # + = axle moving backward relative to trunk
    cmdx = z["cmd_vx"][s]
    cap = np.clip(np.abs(cmdx) - 3.3, 0, 5.5)
    n_l = np.maximum(loaded.sum(1), 1)
    inst = (retract * loaded).sum(1) / n_l
    bind = float(np.mean(inst[loaded.any(1)] > cap[loaded.any(1)])) if loaded.any() else np.nan
    jv, tau = z["jvel"][s], z["tau"][s]
    pw = tau * jv
    w_om = jv[:, list(WHEEL_J)]
    sign = np.sign(np.sum(w_om * vaxle_x, axis=0))                    # wheel joint sign convention per wheel
    rim = np.abs(w_om) * R
    tdm = []
    for k in range(4):
        idx = np.nonzero(loaded[1:, k] & ~loaded[:-1, k])[0] + 1
        tdm += list(rim[idx, k] - vaxle_x[idx, k] * np.sign(sign[k]) * np.sign(sign[k]))
    stance = [runs_of(loaded[:, k], dt) for k in range(4)]
    swing = [runs_of(~loaded[:, k], dt) for k in range(4)]
    air = runs_of(~loaded.any(1), dt)
    exc = np.percentile(rel[..., 0], 95, axis=0) - np.percentile(rel[..., 0], 5, axis=0)
    return dict(run=os.path.basename(run.rstrip("/")), v=float(vx.mean()), f_stride=f_stride,
                L_stride=float(vx.mean() / max(f_stride, 1e-6)),
                stance_s=float(np.mean([x.mean() for x in stance])), swing_s=float(np.mean([x.mean() for x in swing])),
                flight=float(np.mean(~loaded.any(1))), flight_p95=float(np.percentile(air, 95)), flight_max=float(air.max()),
                exc_front_mm=1000 * float(exc[:2].mean()), exc_rear_mm=1000 * float(exc[2:].mean()),
                retract=float(retract[loaded].mean()) if loaded.any() else np.nan,
                sweep_joint=float(sweep_joint[loaded].mean()) if loaded.any() else np.nan,
                cap_bind=bind,
                imp_fwd=float(np.clip(fx, 0, None).sum() * dt / T / mg), imp_brake=float(np.clip(fx, None, 0).sum() * dt / T / mg),
                net_h=float(fx.sum() * dt / T / mg), net_body=float(fx_body.sum() * dt / T / mg),
                accel=float((vx[-1] - vx[0]) / T / 9.81),
                imp_vert=float(F[:, :, 2].sum() * dt / T / mg),
                leg_pos_W=float(np.clip(pw[:, list(LEG_J)], 0, None).sum(1).mean()),
                leg_neg_W=float(np.clip(pw[:, list(LEG_J)], None, 0).sum(1).mean()),
                wheel_pos_W=float(np.clip(pw[:, list(WHEEL_J)], 0, None).sum(1).mean()),
                wheel_neg_W=float(np.clip(pw[:, list(WHEEL_J)], None, 0).sum(1).mean()),
                td_mismatch=float(np.mean(tdm)) if tdm else np.nan,
                leg_sat=m.get("leg_sat_frac"), thigh_p95=m.get("thigh_tau_p95_frac"), wheel_sat=m.get("wheel_sat_frac"),
                wheel_over40=m.get("wheel_over_max_frac"), clip=m.get("target_clip_frac"), cot=m.get("cot_steady"),
                fell=m["fell"], self=m["self_collision"])


rows = [analyse(d) for d in sys.argv[1:]]
keys = [k for k in rows[0] if k != "run"]
print("run".ljust(22) + " ".join(k[:9].rjust(9) for k in keys))
for r in rows:
    print(r["run"].ljust(22) + " ".join((f"{r[k]:9.3g}" if isinstance(r[k], float) else str(r[k]).rjust(9)) for k in keys))

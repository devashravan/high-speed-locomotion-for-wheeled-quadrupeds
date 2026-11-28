"""Launch-moment and stance-footprint diagnostics (ChatGPT Rounds 65-66) from evaluator runs made with XT_EVAL_WHEEL_LOG=1.
Wheel order FL, FR, RL, RR. Ground force on the robot = -logged force (logged z is negative; sum = m g).
LAUNCH (runs with a standing start): per run, from the command onset to +3 s: max nose-down pitch and when; the
nose-down external moment about the whole-body COM, M_down = sum_i ((p_i - c) x F_i) . y_body (contact point = wheel
centre - r_wheel z), normalised by m g L (L = 0.537 m); its peak and when; front load share; whether the moment peak
LEADS the pitch-rate peak; the integrated nose-down impulse before the dip peak.
STANCE (every run, moving, after 1 s): wheel centres in the base frame vs the nominal stand (x +0.229 / -0.308,
y +-0.1976); inward displacement of LOADED wheels (F_up > 10 N) and of UNLOADED ones separately (median / p95);
load-weighted footprint cost (ChatGPT's form: deadband 60 mm fore-aft / 25 mm lateral, scale 40 mm, weight
min(F/mg, 0.5)); same-side 3-D wheel distance p1 / min and the contact state of both wheels at the minimum.
Usage: force_diag.py <run_dir> [...]   (each run_dir holds timeseries.npz and metrics.json)"""
import json
import os
import sys

import numpy as np

R_WHEEL, L_REF = 0.086, 0.537
NOM = np.array([[0.229, 0.1976], [0.229, -0.1976], [-0.308, 0.1976], [-0.308, -0.1976]])
SIDE_PAIRS = ((0, 2), (1, 3))                     # same-side wheels (FL-RL, FR-RR)


def load(run):
    z = np.load(os.path.join(run, "timeseries.npz"))
    m = json.load(open(os.path.join(run, "metrics.json")))
    return z, m


def analyse(run):
    z, meta = load(run)
    if "wheel_force_w" not in z.files:
        return None
    t, pitch = z["t"], z["pitch"]
    F = -z["wheel_force_w"]                               # [T, 4, 3] ground on robot
    P = z["wheel_pos_w"].copy()
    P[:, :, 2] -= R_WHEEL                                 # contact point under the wheel centre
    C, Rb, Bp = z["com_w"], z["base_rot"], z["base_pos"]
    mass = meta["meta"]["mass_total_kg"]
    mg = mass * 9.81
    r = P - C[:, None, :]
    mom = np.cross(r, F).sum(axis=1)                      # [T, 3] world
    ybody = Rb[:, :, 1]                                   # body y axis in world
    m_down = np.einsum("ti,ti->t", mom, ybody) / (mg * L_REF)
    fup = F[:, :, 2]
    total = fup.sum(axis=1)
    front_share = fup[:, :2].sum(axis=1) / np.maximum(total, 1e-3)
    rel = np.einsum("tji,tkj->tki", Rb, z["wheel_pos_w"] - Bp[:, None, :])  # base frame wheel centres [T, 4, 3]
    out = {"run": os.path.basename(run.rstrip("/")), "fell": meta["metrics"]["fell"],
           "self": meta["metrics"]["self_collision"]}
    cmd = z["cmd_vx"]
    on = np.nonzero(cmd > 0.1)[0]
    if len(on) and on[0] > 5:                                         # standing start: launch analysis
        k0 = on[0]
        w = (t >= t[k0]) & (t <= t[k0] + 3.0)
        idx = np.nonzero(w)[0]
        kp = idx[np.argmax(pitch[idx])]
        prate = np.gradient(pitch, t)
        kr = idx[np.argmax(prate[idx])]
        km = idx[np.argmax(m_down[idx])]
        before = idx[idx <= kp]
        out.update(dip_deg=float(np.degrees(pitch[kp])), dip_t=float(t[kp] - t[k0]),
                   rate_peak_t=float(t[kr] - t[k0]), mom_peak=float(m_down[km]), mom_peak_t=float(t[km] - t[k0]),
                   mom_impulse_before_dip=float(np.trapezoid(np.clip(m_down[before], 0, None), t[before])) if len(before) > 1 else 0.0,
                   front_share_stand=float(np.mean(front_share[max(k0 - 10, 0):k0])),
                   front_share_at_dip=float(front_share[kp]), front_share_max=float(np.max(front_share[idx])),
                   hmin=float(np.min(z["height"][idx])), stand_h=float(np.mean(z["height"][max(k0 - 10, 0):k0])),
                   leads=bool(t[km] < t[kr]))
    mv = (t >= (t[on[0]] + 1.0 if len(on) else 1.0)) & (np.abs(z["vx"]) > 0.3)
    if mv.any():
        x, y = rel[mv, :, 0], rel[mv, :, 1]
        e_x = np.sign(NOM[:, 0]) * (NOM[:, 0] - x)          # + = inward
        e_y = np.sign(NOM[:, 1]) * (NOM[:, 1] - y)
        loaded = fup[mv] > 10.0
        lam = np.clip(fup[mv] / mg, 0, 0.5) * loaded
        px = np.clip((e_x - 0.060) / 0.040, 0, 2) ** 2
        py = np.clip((e_y - 0.025) / 0.040, 0, 2) ** 2
        out.update(in_x_loaded_med=1000 * float(np.median(e_x[loaded])) if loaded.any() else np.nan,
                   in_x_loaded_p95=1000 * float(np.percentile(e_x[loaded], 95)) if loaded.any() else np.nan,
                   in_x_swing_med=1000 * float(np.median(e_x[~loaded])) if (~loaded).any() else np.nan,
                   in_y_loaded_med=1000 * float(np.median(e_y[loaded])) if loaded.any() else np.nan,
                   in_y_loaded_p95=1000 * float(np.percentile(e_y[loaded], 95)) if loaded.any() else np.nan,
                   in_y_swing_med=1000 * float(np.median(e_y[~loaded])) if (~loaded).any() else np.nan,
                   stance_cost=float(np.mean((lam * px).sum(1) * 0.15 + (lam * py).sum(1) * 0.05)),
                   loaded_frac=float(loaded.mean()), flight=float(np.mean(~loaded.any(1))))
        Pw = z["wheel_pos_w"][mv]
        d = np.stack([np.linalg.norm(Pw[:, a] - Pw[:, b], axis=1) for a, b in SIDE_PAIRS], axis=1)
        kk = np.unravel_index(np.argmin(d), d.shape)
        a, b = SIDE_PAIRS[kk[1]]
        out.update(gap_p1=1000 * float(np.percentile(d, 1)), gap_min=1000 * float(d.min()),
                   gap_min_state=("L" if loaded[kk[0], a] else "S") + ("L" if loaded[kk[0], b] else "S"))
    return out


rows = [r for r in (analyse(d) for d in sys.argv[1:]) if r]
keys = ["dip_deg", "dip_t", "rate_peak_t", "mom_peak", "mom_peak_t", "leads", "mom_impulse_before_dip", "front_share_stand",
        "front_share_at_dip", "front_share_max", "stand_h", "hmin", "in_x_loaded_med", "in_x_loaded_p95", "in_x_swing_med",
        "in_y_loaded_med", "in_y_loaded_p95", "in_y_swing_med", "stance_cost", "flight", "gap_p1", "gap_min", "gap_min_state",
        "fell", "self"]
for r in rows:
    print(r["run"], " ".join(f"{k}={r[k]:.3g}" if isinstance(r.get(k), float) else f"{k}={r[k]}" for k in keys if k in r))
json.dump(rows, open("force_diag_last.json", "w"), indent=1, default=str)

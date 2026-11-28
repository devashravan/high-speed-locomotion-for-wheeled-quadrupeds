"""Gait phasing (ChatGPT Round 79): why does Robust3 keep same-side wheels further apart with a longer stride? From
evaluator runs with XT_EVAL_WHEEL_LOG=1, steady part (3 s after the command). Wheel order FL FR RL RR.
Per run: stride period (FL touchdowns); phase of each wheel's touchdown relative to FL (fraction of the cycle, circular
mean); phase lag of the base-frame fore-aft trajectory of RL behind FL and RR behind FR (cross-correlation, fraction of
the cycle); fore-aft amplitude (p95-p5) per wheel; mean same-side distance at FL's most-rearward and most-forward
points; front / rear thigh and calf angle range (rad). Usage: gait_phase.py <run_dir> [...]"""
import json
import os
import sys

import numpy as np


def circ_mean(ph):
    a = np.exp(2j * np.pi * np.asarray(ph))
    return float((np.angle(a.mean()) / (2 * np.pi)) % 1.0) if len(ph) else np.nan


def analyse(run):
    z = dict(np.load(os.path.join(run, "timeseries.npz")))
    t = z["t"]
    n = len(z["wheel_pos_w"])
    t = t[:n]
    on = np.nonzero(z["cmd_vx"][:n] > 0.1)[0]
    s = t >= t[on[0]] + 3.0
    dt = float(np.median(np.diff(t)))
    P, Rb, Bp = z["wheel_pos_w"][s], z["base_rot"][s], z["base_pos"][s]
    rel = np.einsum("tji,tkj->tki", Rb, P - Bp[:, None, :])
    x = rel[..., 0]
    load = (-z["wheel_force_w"][s][:, :, 2]) > 10.0
    td = [np.nonzero(load[1:, k] & ~load[:-1, k])[0] + 1 for k in range(4)]
    if len(td[0]) < 3:
        return None
    T = float(np.median(np.diff(td[0]))) * dt
    ph = {}
    for k, nm in enumerate(("FL", "FR", "RL", "RR")):
        rel_ph = []
        for i in td[k]:
            j = td[0][td[0] <= i]
            if len(j):
                rel_ph.append(((i - j[-1]) * dt / T) % 1.0)
        ph[nm] = circ_mean(rel_ph)

    def lag(a, b):                                      # how far b lags a, fraction of the cycle
        a, b = a - a.mean(), b - b.mean()
        n_ = int(round(T / dt))
        c = [np.dot(a[: len(a) - L], b[L:]) for L in range(n_)]
        return float(np.argmax(c) / n_)
    gL = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
    back, fwd = x[:, 0] <= np.percentile(x[:, 0], 10), x[:, 0] >= np.percentile(x[:, 0], 90)
    jp = z["jpos"][s]
    rng = lambda c: float(np.percentile(jp[:, c], 95) - np.percentile(jp[:, c], 5))     # noqa: E731
    meta = json.load(open(os.path.join(run, "metrics.json")))
    return dict(run=os.path.basename(run.rstrip("/")), v=float(z["vx"][:n][s].mean()), period_s=T,
                td_FR=ph["FR"], td_RL=ph["RL"], td_RR=ph["RR"],
                lag_RL_FL=lag(x[:, 0], x[:, 2]), lag_RR_FR=lag(x[:, 1], x[:, 3]),
                amp_FL=1000 * float(np.percentile(x[:, 0], 95) - np.percentile(x[:, 0], 5)),
                amp_RL=1000 * float(np.percentile(x[:, 2], 95) - np.percentile(x[:, 2], 5)),
                gap_at_FL_back=1000 * float(gL[back].mean()), gap_at_FL_fwd=1000 * float(gL[fwd].mean()),
                gap_min=1000 * float(gL.min()),
                thigh_F=rng(1), calf_F=rng(2), thigh_R=rng(9), calf_R=rng(10),
                fell=meta["metrics"]["fell"])


rows = [r for r in (analyse(d) for d in sys.argv[1:]) if r]
keys = [k for k in rows[0] if k != "run"]
print("run".ljust(22) + " ".join(k[:10].rjust(10) for k in keys))
for r in rows:
    print(r["run"].ljust(22) + " ".join((f"{r[k]:10.3g}" if isinstance(r[k], float) else str(r[k]).rjust(10)) for k in keys))

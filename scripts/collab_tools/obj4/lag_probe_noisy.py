"""Drift fix step 4 (4 Dec; plan collab/235): offline probe. Can the current actuator lag be predicted from k frames of
actor-available signals (joint positions, joint velocities, last actions; k = 6 / 8 / 12, 20 ms each)? And can a delay
RISE be detected early enough to act (>= 40 ms before the same-side wheel distance first drops below 220 mm)?
Data: m22 traces in probe_runs/ (drift tau 100 ms seeds 100-119; constant 3 ms and fixed 20 ms seeds 100-104).
Train on drift seeds 100-113, test on 114-119; false alarms measured on the constant and fixed traces.
Models: ridge regression and a small MLP (torch). Usage: python lag_probe.py"""
import glob, os
import numpy as np
import torch
import diag_drift as D            # FK gaps (same XML as the evaluator)

H = os.path.dirname(os.path.abspath(__file__))


def load(kind, seeds):
    out = []
    for s in seeds:
        f = glob.glob(os.path.join(H, "probe_runs", f"{kind}_s{s}", "**", "timeseries.npz"), recursive=True)
        if f:
            z = dict(np.load(f[0])); z["gap"] = D.gaps(z["jpos"]).min(1); z["seed"] = s; out.append(z)
    return out


def feats(z, k):
    legs = [i for i in range(16) if i % 4 != 3]
    rng = np.random.default_rng(int(z["seed"]) * 7 + k)
    jp = z["jpos"][:, legs] + rng.uniform(-0.01, 0.01, z["jpos"][:, legs].shape)        # deploy obs noise: joint pos +-0.01 rad
    jp = jp + rng.uniform(-0.015, 0.015, (1, jp.shape[1]))                               # encoder bias, fixed per run
    jv = z["jvel"] + rng.uniform(-0.5, 0.5, z["jvel"].shape)                             # joint vel +-0.5 rad/s
    x = np.concatenate([jp, 0.05 * jv, z["actions"]], 1)       # per tick, as the actor sees it
    n = len(x)
    X = np.stack([np.concatenate([x[max(t - j, 0)] for j in range(k)]) for t in range(n)])
    y = np.concatenate([[z["latency_ms"][0]], z["latency_ms"][:-1]])                  # lag that shaped the last action
    return X, y


def fit_eval(train, test, k):
    Xtr, ytr = map(np.concatenate, zip(*[feats(z, k) for z in train]))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    w = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    ridge = lambda X: ((X - mu) / sd) @ w + ytr.mean()
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 128), torch.nn.ELU(), torch.nn.Linear(128, 64), torch.nn.ELU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    At, yt = torch.tensor(A, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    for ep in range(60):
        perm = torch.randperm(len(At))
        for i in range(0, len(At), 512):
            b = perm[i:i + 512]
            loss = ((net(At[b]).squeeze(1) - yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    mlp = lambda X: net(torch.tensor((X - mu) / sd, dtype=torch.float32)).squeeze(1).detach().numpy()
    return ridge, mlp


def rises(lat):
    return [t for t in range(1, len(lat)) if lat[t] - lat[t - 1] >= 10 and lat[t] >= 15]


def detect(pred, thr_hi=12.0, lookback=5, thr_lo=8.0):
    """rise detector on a predicted-lag series: above thr_hi now and below thr_lo within the last `lookback` ticks."""
    det = np.zeros(len(pred), bool)
    for t in range(lookback, len(pred)):
        det[t] = pred[t] > thr_hi and pred[t - lookback:t].min() < thr_lo
    return det


def main():
    tr, te = load("drift", range(100, 114)), load("drift", range(114, 120))
    ref = load("const3", range(100, 105)) + load("fix20", range(100, 105))
    print(f"traces: train {len(tr)}, test {len(te)}, reference {len(ref)}")
    for k in (6, 8, 12):
        ridge, mlp = fit_eval(tr, te, k)
        for name, f in (("ridge", ridge), ("mlp", mlp)):
            err, base, err_after = [], [], []
            hits = lead_ok = n_rise = 0
            leads = []
            for z in te:
                X, y = feats(z, k); p = f(X)
                err.append(np.abs(p - y)); base.append(np.abs(y - y.mean()))
                det = detect(p)
                for t in rises(z["latency_ms"]):
                    n_rise += 1
                    err_after.append(np.abs(p[t:t + 5] - y[t:t + 5]).mean())
                    cross = next((u for u in range(t, min(t + 15, len(z["gap"]))) if z["gap"][u] < 220), None)
                    d = next((u for u in range(t, min(t + 15, len(det))) if det[u]), None)
                    if d is not None:
                        hits += 1
                        if cross is not None:
                            leads.append(20 * (cross - d))
                            lead_ok += (cross - d) * 20 >= 40
            fa = sum(detect(f(feats(z, k)[0])).sum() for z in ref) / sum(len(z["t"]) * 0.02 for z in ref)
            n_cross = len(leads)
            print(f"k {k:2d} {name:5s} | lag MAE {np.concatenate(err).mean():5.2f} ms (constant baseline {np.concatenate(base).mean():5.2f}) | "
                  f"MAE in the 0.1 s after a rise {np.mean(err_after):5.2f} | rises detected within 0.3 s {hits}/{n_rise} | "
                  f"with a 220 mm crossing after detection {n_cross}, of which >= 40 ms lead {lead_ok} (median lead {np.median(leads) if leads else float('nan'):.0f} ms) | "
                  f"false alarms {fa:.2f} per s on constant / fixed-20 traces")


if __name__ == "__main__":
    main()

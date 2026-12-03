"""Detector rule, step 2 (4 Dec): train the 6-frame delay-RISE detector on m22 traces (det_runs/), in the exact format
the wrapper reads from the policy input: per frame joint_pos_rel of the 12 leg joints (noisy, encoder bias), joint_vel
x 0.05 (16, noisy), last action (16); 6 frames oldest first (264 inputs).
Label at tick t: the actuator lag of the last action is high (>= 15 ms) and was low (<= 5 ms) within the previous
5 ticks, i.e. a rise happened within the window the policy can see.
Split: seeds 200-208 train, 209-211 test (positives); negatives seeds 200-202 train, 203-204 test.
Reports per detection threshold: rises detected, lead to the first 220 mm crossing (>= 40 ms counts), false alarms
per second on each negative kind. Saves the model to det_model.pt (TorchScript-able MLP + normalisation).
Usage: python det_train.py"""
import glob, json, os
import numpy as np
import torch
import diag_drift as D

H = os.path.dirname(os.path.abspath(__file__))
DEF = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
LEGS = [i for i in range(16) if i % 4 != 3]
K = 6


def load(pattern):
    out = []
    for d in sorted(glob.glob(os.path.join(H, "det_runs", pattern))):
        f = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)
        if f:
            z = dict(np.load(f[0])); z["name"] = os.path.basename(d); z["gap"] = D.gaps(z["jpos"]).min(1); out.append(z)
    return out


def frames(z, rng):
    n = len(z["t"])
    jp = (z["jpos"] - DEF)[:, LEGS] + rng.uniform(-0.01, 0.01, (n, 12)) + rng.uniform(-0.015, 0.015, (1, 12))
    jv = (z["jvel"] + rng.uniform(-0.5, 0.5, z["jvel"].shape)) * 0.05
    la = np.concatenate([np.zeros((1, 16)), z["actions"][:-1]], 0)          # last action at tick t = action of t-1
    per = np.concatenate([jp, jv, la], 1).astype(np.float32)                  # 44 per tick
    X = np.stack([per[np.clip(np.arange(n) - (K - 1) + j, 0, None)] for j in range(K)], 1).reshape(n, -1)   # oldest first
    lat = np.concatenate([[z["latency_ms"][0]], z["latency_ms"][:-1]])      # lag of the last action
    lo = np.array([lat[max(0, t - 5):t].min() if t > 0 else lat[0] for t in range(n)])
    y = ((lat >= 15) & (lo <= 5)).astype(np.float32)
    return X, y, lat


def rises(lat):
    return [t for t in range(1, len(lat)) if lat[t] - lat[t - 1] >= 10 and lat[t] >= 15]


def main():
    pos_tr = [z for z in load("drift*_s*") if int(z["name"].split("_s")[1]) <= 208] + load("brakedrift_s20[0-1]") + load("turn_s20[0-1]")
    pos_te = [z for z in load("drift*_s*") if int(z["name"].split("_s")[1]) >= 209]
    negk = ("const3", "fix20", "jit", "push", "brake", "uneven")
    neg_tr = [z for k in negk for z in load(f"{k}_s20[0-2]")]
    neg_te = {k: load(f"{k}_s20[3-4]") for k in negk}
    neg_te["brakedrift"] = load("brakedrift_s20[2-3]"); neg_te["turn"] = load("turn_s20[2-3]")
    rng = np.random.default_rng(0)
    Xs, ys = [], []
    for z in pos_tr + neg_tr:
        for rep in range(2):                                                 # two noise draws per trace
            X, y, _ = frames(z, rng); Xs.append(X); ys.append(y)
    X = np.concatenate(Xs); y = np.concatenate(ys)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    print(f"train ticks {len(y)}, positives {int(y.sum())} ({100 * y.mean():.1f} %)")
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.ELU(), torch.nn.Linear(128, 64), torch.nn.ELU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); yt = torch.tensor(y)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3))
    for ep in range(40):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            b = perm[i:i + 1024]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(1), yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    prob = lambda X: torch.sigmoid(net(torch.tensor((X - mu) / sd, dtype=torch.float32))).squeeze(1).detach().numpy()
    rng = np.random.default_rng(1)
    out = {}
    for thr in (0.5, 0.7, 0.85, 0.95):
        det_n = rise_n = lead_ok = cross_n = 0; leads = []
        for z in pos_te:
            X, _, lat = frames(z, rng); p = prob(X) > thr
            for t in rises(z["latency_ms"]):
                rise_n += 1
                d = next((u for u in range(t, min(t + 15, len(p))) if p[u]), None)
                c = next((u for u in range(t, min(t + 15, len(z["gap"]))) if z["gap"][u] < 220), None)
                det_n += d is not None
                if d is not None and c is not None:
                    cross_n += 1; leads.append(20 * (c - d)); lead_ok += 20 * (c - d) >= 40
        fa = {k: sum(int((prob(frames(z, rng)[0]) > thr).sum()) for z in zs) / max(sum(len(z["t"]) * 0.02 for z in zs), 1e-9)
              for k, zs in neg_te.items() if zs}
        out[thr] = dict(detected=f"{det_n}/{rise_n}", crossings=cross_n, lead_ok=lead_ok,
                        median_lead_ms=float(np.median(leads)) if leads else None, fa_per_s={k: round(v, 3) for k, v in fa.items()})
        print(f"thr {thr:.2f}: rises detected {det_n}/{rise_n}; crossings after detection {cross_n}, >= 40 ms lead {lead_ok} "
              f"(median {np.median(leads) if leads else float('nan'):.0f} ms); false alarms per s: "
              + ", ".join(f"{k} {v:.2f}" for k, v in fa.items()))
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, k=K), os.path.join(H, "det_model.pt"))
    json.dump({str(k): v for k, v in out.items()}, open(os.path.join(H, "det_report.json"), "w"), indent=1)
    print("saved det_model.pt")


if __name__ == "__main__":
    main()

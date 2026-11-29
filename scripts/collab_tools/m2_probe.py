"""Plan M step 1 checks c + d, from recordings made by rec_eval.py. Usage: m2_probe.py <speed/m2rec dir>
(c) 12-frame rebuild parity: from teammate B's recorded 720-input sequence, form what a 6-frame observer sees (the newest 6
    frames of every term), push it tick by tick through the same rebuild as R3SprintBCPPO._r3_labels (at a reset: the 6
    frames, older half = the oldest frame; then shift in the newest frame) and compare with the recorded 720 input.
(d) Can six frames tell a payload? Logistic regression on b1d_1076's recorded 360-dim inputs (standardised), loaded
    (10 kg at c0 / x+7 / x-7 / cFL) vs unloaded, trained on seeds 0-1 and tested on seed 2, accuracy by time since the
    start and by ground; rough-unloaded false-alarm rate reported separately.
(e) Label gap: at 1076's own states, mean |teammate B(obs12, forward command capped at 3) - 1076's action| per joint group."""
import glob
import os
import sys

import numpy as np
import torch

H = os.path.expanduser("~/claude_stab")
root = sys.argv[1]
DIMS = (3, 3, 3, 16, 16, 16, 3)


def frames(a, h):
    n, parts, c = a.shape[0], [], 0
    for d in DIMS:
        parts.append(a[:, c:c + h * d].reshape(n, h, d))
        c += h * d
    return torch.cat(parts, dim=-1)


def flat(f):
    n, h, _ = f.shape
    out, c = [], 0
    for d in DIMS:
        out.append(f[:, :, c:c + d].reshape(n, h * d))
        c += d
    return torch.cat(out, dim=-1)


def rebuild(x6):
    """x6 [T, 360] -> [T, 720] with the training-side rebuild (one env, reset at t = 0)."""
    f = frames(x6, 6)                                     # [T, 6, 60]
    hist = torch.cat([f[0:1, :1].expand(1, 6, 60), f[0:1]], dim=1)
    out = [flat(hist)]
    for t in range(1, x6.shape[0]):
        hist = torch.cat([hist[:, 1:], f[t:t + 1, -1:]], dim=1)
        out.append(flat(hist))
    return torch.cat(out, 0)


print("######## (c) 12-frame rebuild parity on teammate B's own runs")
for p in sorted(glob.glob(f"{root}/arpit_c3/*/policy_io.npz"))[:6]:
    X = torch.from_numpy(np.load(p)["X"])
    if X.shape[1] != 720:
        continue
    f12 = frames(X, 12)
    x6 = flat(f12[:, 6:])                                  # what a 6-frame observer sees
    R = rebuild(x6)
    err = (R - X).abs()
    late = err[12:].max().item() if X.shape[0] > 12 else float("nan")
    first = err[:12].amax(dim=1)
    print(f"{os.path.basename(os.path.dirname(p)):26s} T {X.shape[0]:5d}  max |rebuilt - recorded| after 12 ticks {late:.2e}; "
          f"first 12 ticks {[round(float(v), 3) for v in first]}")

print("######## (d) six-frame payload separability on b1d_1076's runs")
runs = []
for p in sorted(glob.glob(f"{root}/b1d_1076/*/policy_io.npz")):
    name = os.path.basename(os.path.dirname(p))               # <ground>__<load>__s<seed>
    ground, load, seed = name.split("__")
    X = np.load(p)["X"]
    runs.append((ground, load, int(seed[1:]), X))
if runs:
    def stack(sel):
        xs, ys, ts, gs = [], [], [], []
        for g, l, s, X in runs:
            if sel(s):
                xs.append(X); ys.append(np.full(len(X), float(l != "none"))); ts.append(np.arange(len(X)) * 0.02); gs += [g] * len(X)
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ts), np.array(gs)
    Xtr, ytr, _, _ = stack(lambda s: s < 2)
    Xte, yte, tte, gte = stack(lambda s: s == 2)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr_t = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.float32)
    torch.manual_seed(0)
    w = torch.zeros(Xtr.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.01)
    for _ in range(400):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr_t @ w + b, ytr_t) + 1e-4 * w.square().sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        pred = ((torch.tensor((Xte - mu) / sd, dtype=torch.float32) @ w + b) > 0).numpy()
    print(f"train ticks {len(ytr)}, test ticks {len(yte)}; overall held-out accuracy {np.mean(pred == yte):.3f}")
    for lo, hi in ((0.0, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 1e9)):
        m = (tte >= lo) & (tte < hi)
        if m.any():
            print(f"   t {lo:4.1f}-{min(hi, 99):4.1f} s: accuracy {np.mean(pred[m] == yte[m]):.3f}  "
                  f"(loaded recall {np.mean(pred[m & (yte == 1)]) if (m & (yte == 1)).any() else float('nan'):.3f}, "
                  f"unloaded false alarm {np.mean(pred[m & (yte == 0)]) if (m & (yte == 0)).any() else float('nan'):.3f})")
    for g in sorted(set(gte)):
        m = (gte == g) & (tte >= 1.0)
        print(f"   ground {g:7s} (t >= 1 s): loaded recall {np.mean(pred[m & (yte == 1)]):.3f}, unloaded false alarm {np.mean(pred[m & (yte == 0)]):.3f}")

print("######## (e) label gap at 1076's states: teammate B(obs12, vx <= 3) vs 1076's own action")
arp = torch.jit.load(f"{H}/ckpt/pkg_arpit_c4/model_jit.pt", map_location="cpu").eval()
for g, l, s, X in runs:
    if s != 0:
        continue
    x6 = torch.from_numpy(X)
    R = rebuild(x6)
    cols = torch.arange(0, 3 * 12, 3)                         # forward command of every frame (term-major, first term)
    R[:, cols] = R[:, cols].clamp(max=3.0)
    A0 = torch.from_numpy(np.load(f"{root}/b1d_1076/{g}__{l}__s{s}/policy_io.npz")["A"])
    with torch.no_grad():
        A1 = arp(R)
    d = (A1 - A0).abs()[50:]
    legs = [i for i in range(16) if i % 4 != 3]
    print(f"   {g:7s} {l:5s}: mean |d action| legs {d[:, legs].mean():.2f}, wheels {d[:, 3::4].mean():.2f}  (action units; leg scale 0.125-0.25 rad, wheel 5 rad/s)")
print("M2PROBE_DONE")

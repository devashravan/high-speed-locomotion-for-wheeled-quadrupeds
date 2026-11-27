"""Offline history-feasibility test: can a student with H frames reproduce A10's actions?

    python scripts/distil/fit_history.py <rec_dir> <test_rollouts comma list> [epochs]
    e.g. python scripts/distil/fit_history.py analysis/distil/rec dash60,push55,stopgo 60     (§3.3's run)

<rec_dir>/*.npz each hold obs (T, 3000) (A10 input, term-major, oldest first, 50 frames)
and act (T, 16). For H in (1, 12, 30, 50) the input is the newest H frames of every term
(per-term slicing, concatenated in term order), the same layout our H12 actor gets.
Train an MLP (512, 256, 128, ELU, like our experts) on the train rollouts, report
held-out error on whole held-out rollouts (split by trajectory, not by step).
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn

TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)   # A10 agent.yaml term_dims
HIST = 50
GROUPS = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "calf": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}

rec_dir, test_names = sys.argv[1], sys.argv[2].split(",")
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 60
torch.manual_seed(0)
np.random.seed(0)


def slice_hist(obs: np.ndarray, h: int) -> np.ndarray:
    out, off = [], 0
    for d in TERM_DIMS:
        block = obs[:, off: off + HIST * d]          # (T, 50*d), oldest frame first
        out.append(block[:, (HIST - h) * d:])         # newest h frames
        off += HIST * d
    assert off == obs.shape[1], (off, obs.shape)
    return np.concatenate(out, axis=1)


data = {os.path.splitext(os.path.basename(f))[0]: np.load(f) for f in sorted(glob.glob(os.path.join(rec_dir, "*.npz")))}
data = {k: v for k, v in data.items() if k != "smoke"}
train = [k for k in data if k not in test_names]
test = [k for k in data if k in test_names]
print("train:", {k: len(data[k]["act"]) for k in train})
print("test :", {k: len(data[k]["act"]) for k in test})

# layout check: the newest frame of the command block is the current command (constant in a dash)
o = data[train[0]]["obs"]
print("layout check, newest cmd frame (first step / last step):", o[0, 3 * (HIST - 1): 3 * HIST], o[-1, 3 * (HIST - 1): 3 * HIST])

Ytr = np.concatenate([data[k]["act"] for k in train])
Yte = np.concatenate([data[k]["act"] for k in test])
var = Ytr.var(0) + 1e-6
print("label std per dim:", np.round(np.sqrt(var), 3))

rows = []
for h in (1, 12, 30, 50):
    Xtr = np.concatenate([slice_hist(data[k]["obs"], h) for k in train])
    Xte = np.concatenate([slice_hist(data[k]["obs"], h) for k in test])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
    xt, yt = torch.tensor((Xtr - mu) / sd), torch.tensor(Ytr)
    xe, ye = torch.tensor((Xte - mu) / sd), torch.tensor(Yte)
    net = nn.Sequential(nn.Linear(xt.shape[1], 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                        nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 16))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    w = torch.tensor(1.0 / var, dtype=torch.float32)    # variance-normalised MSE
    n = len(xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            b = perm[i: i + 512]
            loss = (((net(xt[b]) - yt[b]) ** 2) * w).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        etr = (((net(xt) - yt) ** 2).numpy() / var).mean(0)
        pe = net(xe).numpy()
        ete = ((pe - Yte) ** 2 / var).mean(0)
    r = {"H": h, "train_nmse": etr.mean(), "test_nmse": ete.mean()}
    for g, idx in GROUPS.items():
        r[f"test_{g}"] = ete[idx].mean()
    # per held-out rollout
    off = 0
    for k in test:
        m = len(data[k]["act"])
        r[f"roll_{k}"] = ((pe[off: off + m] - data[k]["act"]) ** 2 / var).mean()
        off += m
    rows.append(r)
    print({k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in r.items()}, flush=True)

print("\nnormalised MSE = MSE / label variance per dim (1.0 = predicting the mean)")

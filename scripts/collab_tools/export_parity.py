"""Export / inference parity (ChatGPT Round 82, P0): rebuild the deterministic actor from a checkpoint's actor_state_dict
(estimator MLP + actor MLP + left/right mirror average, as trained) and compare it with the exported JIT on a frozen
observation bank (speed/obs_bank_395.pt, 148k actor observations; up to 10k sampled per run across its categories).
Reports max / RMS |difference| of raw actions, leg targets (rad, scales 0.125/0.25/0.25) and wheel targets (rad/s,
scale 5), NaN/Inf counts, and SHA-256 of the package files. Usage: export_parity.py <bank.pt> <pkg_dir> [...]"""
import glob
import hashlib
import os
import sys

import torch

from xterra_loco.mjlab.rl.estimator import _gather, actor_layout, mirror_maps

SCALE = torch.tensor([0.125, 0.25, 0.25, 5.0] * 4)
LEGS = [j for j in range(16) if j % 4 != 3]
WHEELS = [3, 7, 11, 15]

bank = torch.load(sys.argv[1])
X, L = bank["obs"], bank["labels"]
g = torch.Generator().manual_seed(0)
pick = torch.randperm(X.shape[0], generator=g)[:10000]
X = X[pick].float()
for pkg in sys.argv[2:]:
    pt = [p for p in glob.glob(os.path.join(pkg, "model_*.pt")) if not p.endswith("_jit.pt")]
    jt = glob.glob(os.path.join(pkg, "model_*_jit.pt"))
    print(f"== {pkg}")
    for f in sorted(glob.glob(os.path.join(pkg, "*.pt")) + glob.glob(os.path.join(pkg, "params", "*"))):
        print(f"  sha256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]}  {os.path.relpath(f, pkg)}")
    if not pt or not jt:
        print("  (no checkpoint .pt next to the JIT: parity skipped)")
        continue
    sd = torch.load(pt[0], map_location="cpu", weights_only=False)["actor_state_dict"]
    extra = sorted({k.split(".")[0] for k in sd} - {"estimator", "mlp"})
    print(f"  actor_state_dict groups other than estimator/mlp: {extra}")

    def mlp(prefix):
        keys = sorted({int(k.split(".")[1]) for k in sd if k.startswith(prefix + ".")})
        layers = []
        for i, k in enumerate(keys):
            w = sd[f"{prefix}.{k}.weight"]
            layers.append(torch.nn.Linear(w.shape[1], w.shape[0]))
            if i < len(keys) - 1:
                layers.append(torch.nn.ELU())
        net = torch.nn.Sequential(*layers)
        net.load_state_dict({kk.split(prefix + ".")[1]: v for kk, v in sd.items() if kk.startswith(prefix + ".")})
        return net.eval()
    est, actor = mlp("estimator"), mlp("mlp")
    dim = X.shape[-1]
    slices, _ = actor_layout(dim)
    oi, os_, ai, as_ = mirror_maps(dim)
    jit = torch.jit.load(jt[0], map_location="cpu").eval()
    with torch.no_grad():
        def mean(o):
            return actor(torch.cat((o, est(_gather(o, slices))), dim=-1))
        a_re = 0.5 * (mean(X) + mean(X.index_select(-1, oi) * os_).index_select(-1, ai) * as_)
        a_j = torch.cat([jit(x) for x in X.split(2048)])
    d = (a_re - a_j).abs()
    dt = d * SCALE
    print(f"  raw action |diff| max {float(d.max()):.2e} rms {float(d.square().mean().sqrt()):.2e}; leg target max "
          f"{float(dt[:, LEGS].max()):.2e} rad; wheel target max {float(dt[:, WHEELS].max()):.2e} rad/s; "
          f"NaN/Inf jit {int((~torch.isfinite(a_j)).sum())} rebuilt {int((~torch.isfinite(a_re)).sum())}")
    print(f"  raw action range jit [{float(a_j.min()):.2f}, {float(a_j.max()):.2f}]; |a| > 100 (raw clip): {int((a_j.abs() > 100).sum())}")

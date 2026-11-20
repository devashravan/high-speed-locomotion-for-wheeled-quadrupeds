#!/usr/bin/env python3
"""Fit and score estimator-probe regressors: which estimator heads can the
actor's inputs support, and does a 50-frame history help over 12 frames?

Step 2 of the estimator probe (step 1: ``scripts/mjlab/estimator_probe_record.py``;
env and labels: ``xterra_loco/mjlab/tasks/velocity/config/dhav1w/estimator_probe_env_cfg.py``).
No policy is trained. For each model in ``--models`` one regressor predicts
all 18 labels from the last ``h`` frames of the recorded history:

- ``ridge<h>``: linear (ridge) regression, the "is it linearly in the inputs" floor;
- ``mlp<h>``: MLP (h*60 -> 512 -> 256 -> 18, ELU), MSE on the 14 continuous
  labels (standardised) + BCE on the 4 wheel contacts, early stopping on a
  validation split.

Scoring is on rollouts the regressor never saw: whole envs held out
(``--test-frac``), or a separate recording (``--test``, e.g. another seed).
Continuous labels: R2 and RMSE; contacts: accuracy and balanced accuracy.
Payload COM is also scored on loaded samples only (mass >= 2 kg), and every
head is broken down by speed (rolling < 3.4 m/s / legged), terrain (flat /
not flat) and time since reset (< 3 s / later).

Pass rule (decided before the run, chat of 20 Nov): keep a head if
R2 > 0.7 (mass, COM x / y, COM z, wheel heights, slope) or contact balanced
accuracy > 0.9. Velocity is the positive control: it should pass easily.

Usage:

    python scripts/mjlab/estimator_probe_fit.py analysis/estimator_probe/robust3_1000 \\
        --out analysis/estimator_probe/robust3_1000/fit --device cuda:0
    # held-out recording instead of held-out envs:
    python scripts/mjlab/estimator_probe_fit.py <train_dir> --test <test_dir> --out <dir>

Writes ``<out>/summary.md`` and ``<out>/results.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

R2_PASS = 0.7
CONTACT_PASS = 0.9
LOADED_KG = 2.0
ROLLING_MAX = 3.4  # m/s, wheels-only ceiling (README section 5)
EARLY_S, POLICY_DT = 3.0, 0.02


# ---------------------------------------------------------------- data


def load_dir(d: Path) -> tuple[dict[str, torch.Tensor], dict]:
    meta = json.loads((d / "meta.json").read_text())
    chunks = sorted(d.glob("chunk_*.pt"))
    if not chunks:
        raise SystemExit(f"no chunk_*.pt in {d}")
    parts = [torch.load(c, map_location="cpu") for c in chunks]
    data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return data, meta


def frame_major(hist: torch.Tensor, history: int, dims: list[int]) -> torch.Tensor:
    """[N, sum_t history*d_t] term-major (each term's frames contiguous,
    oldest first) -> [N, history, sum_t d_t] frame-major."""
    out, c = [], 0
    for d in dims:
        out.append(hist[:, c : c + history * d].reshape(-1, history, d))
        c += history * d
    assert c == hist.shape[1], f"history width {hist.shape[1]} != {c}"
    return torch.cat(out, dim=-1)


def take(x: torch.Tensor, idx: torch.Tensor, h: int) -> torch.Tensor:
    """Last ``h`` frames of samples ``idx``, flattened, float32."""
    return x[idx, -h:].reshape(idx.numel(), -1).float()


# ---------------------------------------------------------------- models


class Mlp(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden=(512, 256)):
        super().__init__()
        layers, d = [], n_in
        for w in hidden:
            layers += [nn.Linear(d, w), nn.ELU()]
            d = w
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def input_stats(x: torch.Tensor, idx: torch.Tensor, h: int, n: int = 50000):
    sub = idx[torch.randperm(idx.numel(), device=idx.device)[:n]]
    xs = take(x, sub, h)
    return xs.mean(0), xs.std(0).clamp(min=1e-3)


def fit_ridge(x, y, tr, h, mu, sd, lam=1e-2, bs=8192):
    d = mu.numel() + 1
    xtx = torch.zeros(d, d, dtype=torch.float64, device=x.device)
    xty = torch.zeros(d, y.shape[1], dtype=torch.float64, device=x.device)
    for i in range(0, tr.numel(), bs):
        b = tr[i : i + bs]
        xb = torch.cat([(take(x, b, h) - mu) / sd, torch.ones(b.numel(), 1, device=x.device)], 1).double()
        xtx += xb.T @ xb
        xty += xb.T @ y[b].double()
    xtx += lam * tr.numel() * torch.eye(d, dtype=torch.float64, device=x.device)
    w = torch.linalg.solve(xtx, xty).float()

    def predict(idx):
        outs = []
        for i in range(0, idx.numel(), bs):
            b = idx[i : i + bs]
            xb = torch.cat([(take(x, b, h) - mu) / sd, torch.ones(b.numel(), 1, device=x.device)], 1)
            outs.append(xb @ w)
        return torch.cat(outs)

    return predict


def fit_mlp(x, y, tr, va, h, mu, sd, cont, cont_mu, cont_sd, contact, epochs, bs=4096, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = Mlp(mu.numel(), y.shape[1]).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def loss_fn(b):
        out = model((take(x, b, h) - mu) / sd)
        yb = y[b]
        l_cont = F.mse_loss(out[:, cont], (yb[:, cont] - cont_mu) / cont_sd)
        l_con = F.binary_cross_entropy_with_logits(out[:, contact], yb[:, contact]) if contact else 0.0
        return l_cont + l_con

    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(tr.numel(), device=tr.device)]
        for i in range(0, perm.numel(), bs):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(perm[i : i + bs])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = sum(float(loss_fn(va[i : i + bs])) * va[i : i + bs].numel() for i in range(0, va.numel(), bs))
            vl /= max(va.numel(), 1)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(idx):
        outs = []
        with torch.no_grad():
            for i in range(0, idx.numel(), bs):
                o = model((take(x, idx[i : i + bs], h) - mu) / sd)
                o[:, cont] = o[:, cont] * cont_sd + cont_mu
                o[:, contact] = torch.sigmoid(o[:, contact])
                outs.append(o)
        return torch.cat(outs)

    return predict, ep + 1, best


# ---------------------------------------------------------------- metrics


MIN_SUBSET = 50
MIN_SPREAD = 0.2  # a subset whose label sd is below this share of the whole test set's gets no R2


def r2(p: torch.Tensor, t: torch.Tensor, ref_sd: float | None = None) -> float:
    sst = ((t - t.mean()) ** 2).sum()
    if t.numel() < MIN_SUBSET or float(sst) / t.numel() < 1e-10:
        return float("nan")
    if ref_sd is not None and float(t.std()) < MIN_SPREAD * ref_sd:
        return float("nan")
    return float(1.0 - ((p - t) ** 2).sum() / sst)


def rmse(p, t) -> float:
    return float(((p - t) ** 2).mean().sqrt()) if t.numel() else float("nan")


def contact_scores(p: torch.Tensor, t: torch.Tensor) -> tuple[float, float]:
    if t.numel() == 0:
        return float("nan"), float("nan")
    pb, tb = p >= 0.5, t >= 0.5
    acc = float((pb == tb).float().mean())
    tpr = float((pb & tb).sum() / tb.sum().clamp(min=1))
    tnr = float((~pb & ~tb).sum() / (~tb).sum().clamp(min=1))
    bal = 0.5 * (tpr + tnr) if bool(tb.any()) and bool((~tb).any()) else acc
    return acc, bal


def head_scores(pred, y, names, mask, loaded, ref_sd=None):
    """Per-label scores on the samples in ``mask``. ``ref_sd`` (label sd on the
    whole test set) blanks R2 where the subset has too little spread."""
    s = {}
    for j, n in enumerate(names):
        p, t = pred[mask, j], y[mask, j]
        if n.startswith("contact"):
            acc, bal = contact_scores(p, t)
            s[n] = {"acc": acc, "bal_acc": bal}
        else:
            ref = None if ref_sd is None else ref_sd[j]
            s[n] = {"r2": r2(p, t, ref), "rmse": rmse(p, t), "std": float(t.std()) if t.numel() > 1 else float("nan")}
            if n.startswith("com_"):
                m2 = mask & loaded
                s[n]["r2_loaded"] = r2(pred[m2, j], y[m2, j], ref)
    return s


def verdicts(s: dict, names: list[str]) -> dict[str, tuple[str, float]]:
    """One number per head, compared with the pass rule."""
    def mean_of(keys, field):
        vals = [s[k][field] for k in keys if k in s and s[k][field] == s[k][field]]
        return sum(vals) / len(vals) if vals else float("nan")

    v = {
        "velocity vx": s["vx"]["r2"],
        "velocity vy": s["vy"]["r2"],
        "payload mass": s["mass_kg"]["r2"],
        "payload COM x (loaded)": s["com_x"]["r2_loaded"],
        "payload COM y (loaded)": s["com_y"]["r2_loaded"],
        "payload COM z (loaded)": s["com_z"]["r2_loaded"],
        "wheel contact (bal. acc.)": mean_of([n for n in names if n.startswith("contact")], "bal_acc"),
        "wheel height": mean_of([n for n in names if n.startswith("clear")], "r2"),
        "ground slope x": s["slope_x"]["r2"],
        "ground slope y": s["slope_y"]["r2"],
        "ground roughness": s["roughness"]["r2"],
    }
    out = {}
    for k, val in v.items():
        thr = CONTACT_PASS if "contact" in k else R2_PASS
        out[k] = ("PASS" if val == val and val > thr else "FAIL", val)
    return out


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train_dir")
    ap.add_argument("--test", default=None, help="separate recording to test on (default: held-out envs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="ridge12,mlp12,mlp50")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--max-samples", type=int, default=0, help="subsample (0 = all)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = torch.device(a.device)
    g = torch.Generator().manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    data, meta = load_dir(Path(a.train_dir))
    hist_len, dims, names = meta["history"], meta["term_frame_dims"], meta["label_names"]
    n_train_rec = data["labels"].shape[0]
    if a.test:
        tdata, tmeta = load_dir(Path(a.test))
        assert tmeta["term_frame_dims"] == dims and tmeta["label_names"] == names, "recordings differ in layout"
        for k in data:
            data[k] = torch.cat([data[k], tdata[k]])
    n = data["labels"].shape[0]

    # Split by env (whole rollouts held out), or by recording.
    env_key = data["env_id"].long()
    if a.test:
        is_test = torch.arange(n) >= n_train_rec
        env_key = env_key + is_test.long() * 10**6
        train_envs = env_key[~is_test].unique()
    else:
        envs = env_key.unique()
        perm = envs[torch.randperm(envs.numel(), generator=g)]
        n_test = max(1, int(round(a.test_frac * envs.numel())))
        is_test = torch.isin(env_key, perm[:n_test])
        train_envs = perm[n_test:]
    val_envs = train_envs[torch.randperm(train_envs.numel(), generator=g)[: max(1, int(round(a.val_frac * train_envs.numel())))]]
    is_val = torch.isin(env_key, val_envs) & ~is_test
    is_tr = ~is_test & ~is_val
    if a.max_samples and n > a.max_samples:
        keep = torch.zeros(n, dtype=torch.bool)
        keep[torch.randperm(n, generator=g)[: a.max_samples]] = True
        is_tr, is_val, is_test = is_tr & keep, is_val & keep, is_test & keep

    x = frame_major(data["hist"], hist_len, dims).to(dev)          # [N, H, F] float16
    y = data["labels"].float().to(dev)
    tr, va, te = (torch.nonzero(m).squeeze(-1).to(dev) for m in (is_tr, is_val, is_test))
    print(f"# {n} samples ({tr.numel()} train / {va.numel()} val / {te.numel()} test), "
          f"history {hist_len} x {x.shape[-1]}, labels {len(names)}  [{time.time() - t0:.0f} s]")

    contact = [j for j, nm in enumerate(names) if nm.startswith("contact")]
    cont = [j for j in range(len(names)) if j not in contact]
    cont_mu, cont_sd = y[tr][:, cont].mean(0), y[tr][:, cont].std(0).clamp(min=1e-4)

    # Subsets of the test set for the breakdown.
    vx = y[:, names.index("vx")]
    loaded = y[:, names.index("mass_kg")] >= LOADED_KG
    ep_len = data["ep_len"].to(dev)
    tnames = meta.get("terrain_names", [])
    tt = data["terrain_type"].to(dev).long() if "terrain_type" in data else None
    flat = (tt == tnames.index("flat")) if (tt is not None and "flat" in tnames) else None
    is_te = torch.zeros(n, dtype=torch.bool, device=dev)
    is_te[te] = True
    subsets = {"all": is_te,
               f"rolling (vx < {ROLLING_MAX})": is_te & (vx < ROLLING_MAX),
               f"legged (vx >= {ROLLING_MAX})": is_te & (vx >= ROLLING_MAX),
               f"early (< {EARLY_S:.0f} s after reset)": is_te & (ep_len < EARLY_S / POLICY_DT),
               f"later (>= {EARLY_S:.0f} s)": is_te & (ep_len >= EARLY_S / POLICY_DT)}
    if flat is not None:
        subsets["flat terrain"] = is_te & flat
        subsets["not flat"] = is_te & ~flat

    results = {"meta": {k: meta[k] for k in ("task", "policy", "samples", "falls", "mean_vx") if k in meta},
               "split": {"train": tr.numel(), "val": va.numel(), "test": te.numel(),
                         "test_source": a.test or f"held-out envs ({a.test_frac:.0%})"},
               "models": {}}
    for spec in [s.strip() for s in a.models.split(",") if s.strip()]:
        m = re.fullmatch(r"(ridge|mlp)(\d+)", spec)
        if not m:
            raise SystemExit(f"unknown model {spec!r} (use ridge<h> or mlp<h>)")
        kind, h = m.group(1), int(m.group(2))
        if h > hist_len:
            raise SystemExit(f"{spec}: history {h} > recorded {hist_len}")
        mu, sd = input_stats(x, tr, h)
        info = {}
        if kind == "ridge":
            predict = fit_ridge(x, y, tr, h, mu, sd)
        else:
            predict, epochs, best = fit_mlp(x, y, tr, va, h, mu, sd, cont, cont_mu, cont_sd, contact,
                                            a.epochs, seed=a.seed)
            info = {"epochs": epochs, "best_val_loss": best}
        pred = torch.zeros_like(y)
        pred[te] = predict(te)
        ref_sd = [float(v) for v in y[te].std(0)]
        scores = {k: head_scores(pred, y, names, msk, loaded, None if k == "all" else ref_sd)
                  for k, msk in subsets.items()}
        results["models"][spec] = {"info": info, "scores": scores,
                                   "verdicts": verdicts(scores["all"], names),
                                   "by_subset": {k: verdicts(v, names) for k, v in scores.items()}}
        print(f"  {spec:8s} done  [{time.time() - t0:.0f} s]  "
              + "  ".join(f"{k}={v[1]:.2f}" for k, v in results["models"][spec]["verdicts"].items()))

    (out / "results.json").write_text(json.dumps(results, indent=2))
    write_summary(out / "summary.md", results, a, meta)
    print(f"# wrote {out / 'summary.md'}  [{time.time() - t0:.0f} s]")


def _f(v: float) -> str:
    return "–" if v != v else f"{v:.2f}"


def write_summary(path: Path, res: dict, a, meta: dict) -> None:
    models = list(res["models"])
    heads = list(next(iter(res["models"].values()))["verdicts"])
    L = [f"# Estimator probe: {Path(a.train_dir).name}", "",
         f"- task `{meta.get('task')}`, policy `{meta.get('policy')}`",
         f"- recorded: {meta.get('samples')} samples, {meta.get('falls')} falls, mean vx {meta.get('mean_vx', float('nan')):.2f} m/s",
         f"- split: train {res['split']['train']}, val {res['split']['val']}, test {res['split']['test']} "
         f"({res['split']['test_source']})",
         f"- pass rule: R2 > {R2_PASS} (contact: balanced accuracy > {CONTACT_PASS}); "
         f"COM scored on loaded samples (mass >= {LOADED_KG} kg)", "",
         "## Verdict per head (test set)", "",
         "| head | " + " | ".join(models) + " | verdict (best) |",
         "|---|" + "---|" * (len(models) + 1)]
    for hd in heads:
        vals = [res["models"][m]["verdicts"][hd][1] for m in models]
        ok = [v for v in vals if v == v]
        best = max(ok) if ok else float("nan")
        thr = CONTACT_PASS if "contact" in hd else R2_PASS
        verdict = "PASS" if best == best and best > thr else "FAIL"
        L.append(f"| {hd} | " + " | ".join(_f(v) for v in vals) + f" | **{verdict}** ({_f(best)}) |")
    L += ["", "## Breakdown (best model per head)", ""]
    subs = list(next(iter(res["models"].values()))["by_subset"])
    L += ["| head | " + " | ".join(subs) + " |", "|---|" + "---|" * len(subs)]
    for hd in heads:
        best_m = max(models, key=lambda m: (lambda v: v if v == v else -1e9)(res["models"][m]["verdicts"][hd][1]))
        row = [res["models"][best_m]["by_subset"][s][hd][1] for s in subs]
        L.append(f"| {hd} ({best_m}) | " + " | ".join(_f(v) for v in row) + " |")
    L += ["", "## Error size (RMSE, test set, all samples)", "",
          "| label | label sd | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    any_m = next(iter(res["models"].values()))["scores"]["all"]
    for lab, s in any_m.items():
        if "rmse" not in s:
            continue
        L.append(f"| {lab} | {_f(s['std'])} | " + " | ".join(
            _f(res["models"][m]["scores"]["all"][lab]["rmse"]) for m in models) + " |")
    L += ["", f"R2 is within each subset; '–' = fewer than {MIN_SUBSET} samples or a label spread below "
          f"{MIN_SPREAD:.0%} of the whole test set's (e.g. slope on flat ground), where R2 says nothing: "
          "read RMSE there. Samples within one episode share a payload, so the number of independent "
          "payloads is the number of test episodes, not of samples.", ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()

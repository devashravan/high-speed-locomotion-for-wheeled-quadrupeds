#!/usr/bin/env python3
"""Model soup: average the weights of several TorchScript policies (uniform or
weighted) and save the result as a new TorchScript policy.

Works on the ``_jit.pt`` exports (the whole actor incl. velocity estimator and
mirror wrapper), so the soup is evaluated exactly like any checkpoint. Only
checkpoints of ONE lineage make sense (same architecture, fine-tuned from each
other): neighbouring checkpoints of a run, or a run and its warm-started child.

  python scripts/model_soup.py out_jit.pt a_jit.pt b_jit.pt c_jit.pt [--weights 1 2 1]

Non-float buffers (counters, masks) are taken from the first model. Prints the
max |difference| between each input and the soup, and checks the soup runs on a
360-d observation.
"""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--weights", type=float, nargs="+", default=None)
    a = ap.parse_args()
    if len(a.inputs) < 2:
        raise SystemExit("need at least two policies")
    w = a.weights or [1.0] * len(a.inputs)
    if len(w) != len(a.inputs):
        raise SystemExit("--weights must match the number of inputs")
    w = [x / sum(w) for x in w]

    models = [torch.jit.load(p, map_location="cpu") for p in a.inputs]
    sds = [m.state_dict() for m in models]
    keys = list(sds[0].keys())
    for p, sd in zip(a.inputs[1:], sds[1:]):
        if list(sd.keys()) != keys or any(sd[k].shape != sds[0][k].shape for k in keys):
            raise SystemExit(f"{p}: different architecture from {a.inputs[0]}")

    soup = {}
    for k in keys:
        t0 = sds[0][k]
        if torch.is_floating_point(t0):
            soup[k] = sum(wi * sd[k].double() for wi, sd in zip(w, sds)).to(t0.dtype)
        else:
            soup[k] = t0.clone()
    out = models[0]
    out.load_state_dict(soup)
    for p, sd in zip(a.inputs, sds):
        d = max((sd[k].double() - soup[k].double()).abs().max().item()
                for k in keys if torch.is_floating_point(sd[k]))
        print(f"  {os.path.basename(p):30s} weight {w[a.inputs.index(p)]:.3f}  max|w - soup| {d:.4f}")
    with torch.no_grad():
        y = out(torch.zeros(1, 360))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.jit.save(out, a.out)
    print(f"[soup] {len(a.inputs)} policies -> {a.out}  (360 -> {tuple(y.shape)})")


if __name__ == "__main__":
    main()

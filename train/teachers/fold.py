"""Objective 5 step 2 (4 Dec): fold "wheel-speed inputs x k" into the first layer of a policy.
Scales the 24 wheel joint-velocity input columns (6 frames x 4 wheels) of the actor's first layer and of the velocity
estimator's first layer by k, in both the training checkpoint (actor_state_dict; critic untouched) and the exported
TorchScript policy. Then checks parity: folded(x) == original(x with those columns x k), on random and on real inputs.
Usage: python fold.py <model.pt> <jit.pt> k <out_model.pt> <out_jit.pt> [real_net_in.npz]"""
import sys
import numpy as np
import torch

H = 6
WCOLS = [25 * H + 16 * f + w for f in range(H) for w in (3, 7, 11, 15)]


def main():
    mp, jp, k, omp, ojp = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
    j0 = torch.jit.load(jp, map_location="cpu")
    (a, b), = j0.slices
    ecols = [c - a for c in WCOLS if a <= c < b]
    assert len(ecols) == 24, ecols
    ck = torch.load(mp, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    sd["mlp.0.weight"][:, WCOLS] *= k
    sd["estimator.0.weight"][:, ecols] *= k
    torch.save(ck, omp)
    j1 = torch.jit.load(jp, map_location="cpu")
    with torch.no_grad():
        dict(j1.named_parameters())["mlp.0.weight"][:, WCOLS] *= k
        dict(j1.named_parameters())["estimator.0.weight"][:, ecols] *= k
    torch.jit.save(j1, ojp)
    j1 = torch.jit.load(ojp, map_location="cpu")
    xs = [torch.randn(256, 360) * 0.5]
    if len(sys.argv) > 6:
        xs.append(torch.tensor(np.load(sys.argv[6])["net_in"]))
    for x in xs:
        xk = x.clone()
        xk[:, WCOLS] *= k
        with torch.no_grad():
            d = (j1(x) - j0(xk)).abs().max().item()
            d0 = (j1(x) - j0(x)).abs().max().item()
        print(f"parity folded vs original-on-scaled-input: max |diff| {d:.2e} (vs unscaled original {d0:.3f}) on {len(x)} rows")
    # the training checkpoint's actor matches the exported policy's first layers
    print("checkpoint == jit first layers:",
          torch.equal(sd["mlp.0.weight"], dict(j1.named_parameters())["mlp.0.weight"]),
          torch.equal(sd["estimator.0.weight"], dict(j1.named_parameters())["estimator.0.weight"]))


if __name__ == "__main__":
    main()

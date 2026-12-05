"""Post-training export stage (5 Dec, sim2real plan, Codex 265 route a): fold a constant rear-thigh target offset into
the actor's last-layer bias of an exported policy and of its training checkpoint.

The export computes out = 0.5 * (f(x) + P f(M x)) with f = actor MLP (+ zero wheel feed-forward), P = output mirror
(swaps RL / RR channels 9 <-> 13 with sign +1). Adding d to the last-layer bias on channels 9 and 13 adds exactly d to
both, so the result equals "policy action + off / 0.25" on the rear thighs (joff.py wrapper) for every input.
Usage: python fold_offset.py <model.pt> <jit.pt> <off rad> <out_model.pt> <out_jit.pt> [wrapper_jit for the check]"""
import sys
import numpy as np
import torch

mp, jp, off, omp, ojp = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
d = off / 0.25                       # action units (thigh scale 0.25)
import os as _os
CH = tuple(int(c) for c in _os.environ.get("FOLD_CH", "9,13").split(","))   # 9,13 rear thighs; 1,5 front thighs

j = torch.jit.load(jp, map_location="cpu")
mlp_names = [n for n, _ in j.named_parameters() if n.startswith("mlp.") and n.endswith(".bias")]
last = sorted(mlp_names, key=lambda n: int(n.split(".")[1]))[-1]
with torch.no_grad():
    b = dict(j.named_parameters())[last]
    assert b.shape[0] == 16, (last, b.shape)
    for c in CH:
        b[c] += d
torch.jit.save(j, ojp)

ck = torch.load(mp, map_location="cpu", weights_only=False)
sd = ck["actor_state_dict"]
key = [k for k in sd if k.endswith(last)]
assert len(key) == 1, (last, key)
for c in CH:
    sd[key[0]][c] += d
ck.setdefault("infos", {}) if isinstance(ck.get("infos"), dict) or ck.get("infos") is None else None
ck["xt_post_fold"] = {"offset_rad": off, "channels": CH, "bias_delta_action_units": d, "layer": key[0]}
torch.save(ck, omp)

j0 = torch.jit.load(jp, map_location="cpu")
j1 = torch.jit.load(ojp, map_location="cpu")
X = torch.tensor(np.load(r"D:\inter iit\collab\obj5\x6_parity_inputs.npy"))
with torch.no_grad():
    diff = j1(X) - j0(X)
    print(f"layer {last}: d = {d:+.4f} action units; folded - original on 918 dash inputs: ch9 {diff[:, 9].min():+.6f}..{diff[:, 9].max():+.6f}, "
          f"ch13 {diff[:, 13].min():+.6f}..{diff[:, 13].max():+.6f}, other channels max |diff| "
          f"{diff[:, [i for i in range(16) if i not in CH]].abs().max():.2e}")
    if len(sys.argv) > 6:
        w = torch.jit.load(sys.argv[6], map_location="cpu")
        print(f"folded vs wrapper max |diff| {float((j1(X) - w(X)).abs().max()):.2e}")
        Xs = X.clone(); Xs[:, :18] *= 0.5                    # lower commands etc. (first frames' command block)
        print(f"folded vs wrapper, altered inputs max |diff| {float((j1(Xs) - w(Xs)).abs().max()):.2e}")
print("saved", omp, ojp)

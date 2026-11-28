"""Actor of one checkpoint with the velocity estimator of another (Codex round 44, question a: which of the two
moved when a fine-tune lost the sprint?).

    python mix_ckpt.py OUT.pt ACTOR_FROM.pt ESTIMATOR_FROM.pt      # writes OUT.pt
    python mix_ckpt.py --keys CKPT.pt                              # lists the actor_state_dict keys

Every key of ``actor_state_dict`` whose name contains "estimator" comes from ESTIMATOR_FROM; everything else
(the actor MLP, the action std, the normalisers, the critic, the rest of the file) from ACTOR_FROM. Prints how far
the two parts moved between the two checkpoints (relative L2)."""
import sys

import torch

if sys.argv[1] == "--keys":
    ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    for k, v in ck["actor_state_dict"].items():
        print(f"{k:60s} {tuple(v.shape)}")
    sys.exit()
out, a_path, e_path = sys.argv[1:4]
a = torch.load(a_path, map_location="cpu", weights_only=False)
e = torch.load(e_path, map_location="cpu", weights_only=False)
sa, se = a["actor_state_dict"], e["actor_state_dict"]
moved = {"estimator": [0.0, 0.0], "actor": [0.0, 0.0]}
n = 0
for k in sa:
    part = "estimator" if "estimator" in k else "actor"
    if sa[k].is_floating_point():
        moved[part][0] += float((sa[k] - se[k]).pow(2).sum())
        moved[part][1] += float(sa[k].pow(2).sum())
    if part == "estimator":
        sa[k] = se[k].clone()
        n += 1
assert n > 0, "no estimator keys found"
torch.save(a, out)
print(f"wrote {out}: {n} estimator tensors from {e_path}; relative change between the two checkpoints: "
      + ", ".join(f"{p} {(d / max(s, 1e-12)) ** 0.5:.4f}" for p, (d, s) in moved.items()))

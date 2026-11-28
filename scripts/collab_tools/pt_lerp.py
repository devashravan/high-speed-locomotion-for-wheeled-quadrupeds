"""The training-checkpoint (.pt) counterpart of jit_lerp.py: out = (1 - alpha) * A + alpha * B on every floating-point
tensor of ``actor_state_dict`` and ``critic_state_dict`` (optimizer state, iteration counter and everything else from A).

    python pt_lerp.py <out.pt> <A.pt> <B.pt> <alpha>

The exported policy (jit) is the source of truth for evaluation; this file exists so a blend can be warm-started or
re-exported. Prints the relative change of each part."""
import sys

import torch

out, a_path, b_path, alpha = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
a = torch.load(a_path, map_location="cpu", weights_only=False)
b = torch.load(b_path, map_location="cpu", weights_only=False)
for part in ("actor_state_dict", "critic_state_dict"):
    if part not in a:
        continue
    sa, sb = a[part], b[part]
    assert sa.keys() == sb.keys(), part
    d2 = n2 = 0.0
    for k in sa:
        if sa[k].is_floating_point():
            d2 += float((sb[k] - sa[k]).pow(2).sum())
            n2 += float(sa[k].pow(2).sum())
            sa[k] = (1.0 - alpha) * sa[k] + alpha * sb[k]
    print(f"{part}: A and B differ by {(d2 / max(n2, 1e-12)) ** 0.5:.4f} (relative L2); mixed at alpha {alpha:g}")
a.pop("optimizer_state_dict", None)            # a fresh optimizer for any warm start from the blend
torch.save(a, out)
print("wrote", out)

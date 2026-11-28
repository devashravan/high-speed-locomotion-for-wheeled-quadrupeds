"""A point on the straight line between two exported policies of the same network (weight-space interpolation).

    python jit_lerp.py <out_jit.pt> <a_jit.pt> <b_jit.pt> <alpha>        out = (1 - alpha) * A + alpha * B

Every floating-point tensor of the TorchScript module's state is interpolated; anything else is taken from A.
Used on 24 Nov to ask, without Mars, where between Stab2-250 (alpha 0) and the measured-law control at label 100
(alpha 1) the sideways-load roll-over starts. It is an approximation of the checkpoints in between, not the
checkpoints themselves. Checks: alpha 0 reproduces A's output, alpha 1 reproduces B's, on random observations."""
import sys

import torch

out, a_path, b_path, alpha = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
a = torch.jit.load(a_path, map_location="cpu").eval()
b = torch.jit.load(b_path, map_location="cpu").eval()
sa, sb = a.state_dict(), b.state_dict()
assert sa.keys() == sb.keys(), "different networks"
moved = sum(float((sa[k] - sb[k]).pow(2).sum()) for k in sa if sa[k].is_floating_point()) ** 0.5
norm = sum(float(sa[k].pow(2).sum()) for k in sa if sa[k].is_floating_point()) ** 0.5
mix = {k: ((1.0 - alpha) * sa[k] + alpha * sb[k]) if sa[k].is_floating_point() else sa[k].clone() for k in sa}
m = torch.jit.load(a_path, map_location="cpu").eval()
m.load_state_dict(mix)
idx = [v for k, v in sa.items() if k.endswith("mirror_obs_idx")]     # one entry per observation element
n_in = int(idx[0].numel()) if idx else max(v.shape[1] for v in sa.values() if v.dim() == 2)
torch.manual_seed(0)
x = torch.randn(8, n_in)
with torch.no_grad():
    ya, yb, ym = a(x), b(x), m(x)
da, db = float((ym - ya).abs().max()), float((ym - yb).abs().max())
torch.jit.save(m, out)
print(f"wrote {out}: alpha {alpha:g}; A and B differ by {moved / norm:.4f} (relative L2 of the weights); "
      f"max |out - A| {da:.4f}, max |out - B| {db:.4f}, max |A - B| {float((ya - yb).abs().max()):.4f}")

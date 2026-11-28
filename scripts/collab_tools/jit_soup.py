"""A weighted soup of exported policies of the same network, around a base: out = A + sum_i w_i * (B_i - A).

    python jit_soup.py <out_jit.pt> <A_jit.pt> <B1_jit.pt> <w1> [<B2_jit.pt> <w2> ...]

Every floating-point tensor of the TorchScript module's state is mixed; anything else is taken from A. Prints how far the
output policy's actions move from A on random observations (input size read from the mirror index, as jit_lerp.py)."""
import sys

import torch

out, a_path, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
assert rest and len(rest) % 2 == 0, "pairs of <policy> <weight>"
a = torch.jit.load(a_path, map_location="cpu").eval()
sa = a.state_dict()
mix = {k: v.clone() for k, v in sa.items()}
for path, w in zip(rest[0::2], rest[1::2]):
    sb = torch.jit.load(path, map_location="cpu").eval().state_dict()
    assert sb.keys() == sa.keys(), f"different networks: {path}"
    for k in sa:
        if sa[k].is_floating_point():
            mix[k] += float(w) * (sb[k] - sa[k])
m = torch.jit.load(a_path, map_location="cpu").eval()
m.load_state_dict(mix)
idx = [v for k, v in sa.items() if k.endswith("mirror_obs_idx")]
n_in = int(idx[0].numel()) if idx else max(v.shape[1] for v in sa.values() if v.dim() == 2)
torch.manual_seed(0)
x = torch.randn(8, n_in)
with torch.no_grad():
    d = float((m(x) - a(x)).abs().max())
torch.jit.save(m, out)
print(f"wrote {out}: A + " + " + ".join(f"{w} x ({p.split('/')[-1]} - A)" for p, w in zip(rest[0::2], rest[1::2]))
      + f"; max |out - A| on random observations {d:.4f}")

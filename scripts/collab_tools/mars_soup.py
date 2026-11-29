"""Mars: linear combination of exported policies (TorchScript), no training.
usage: soup.py <out_jit.pt> <w1>=<jit1> <w2>=<jit2> [...]     (weights must sum to 1; negative weights allowed, so
"s3b + 0.5 * (s3a - p2)" is 1=s3b 0.5=s3a -0.5=p2). All policies must share one architecture (same parent).
Prints how far the inputs are apart per tensor and checks the result on random observations.
"""
import sys

import torch

out, pairs = sys.argv[1], sys.argv[2:]
ws, ms = [], []
for p in pairs:
    w, path = p.split("=", 1)
    ws.append(float(w))
    ms.append(torch.jit.load(path, map_location="cpu").eval())
assert abs(sum(ws) - 1.0) < 1e-6, ws
sds = [m.state_dict() for m in ms]
keys = list(sds[0].keys())
assert len(keys) > 0, "no parameters in the TorchScript module (frozen export?)"
for sd in sds[1:]:
    assert list(sd.keys()) == keys
new = {}
for k in keys:
    t0 = sds[0][k]
    if t0.is_floating_point():
        new[k] = sum(w * sd[k].double() for w, sd in zip(ws, sds)).to(t0.dtype)
    else:
        new[k] = t0.clone()
    d = max(float((sd[k].double() - t0.double()).abs().max()) for sd in sds[1:]) if t0.numel() else 0.0
    print(f"  {k:44s} {str(tuple(t0.shape)):14s} max |diff| to first {d:.5f}")
n_in = 360                                    # actor observation: 6 frames x 60
x = torch.randn(256, n_in) * 0.5
with torch.no_grad():
    ys = [m(x).double() for m in ms]
    lin = sum(w * y for w, y in zip(ws, ys))
    ms[0].load_state_dict(new)
    y = ms[0](x).double()
print(f"soup {' '.join(pairs)}")
print(f"  output vs the same combination of the outputs: rms {float((y - lin).square().mean().sqrt()):.5f}, "
      f"inputs apart rms {float((ys[0] - ys[-1]).square().mean().sqrt()):.5f} action units (random observations)")
ms[0].save(out)
print(f"  saved {out}")

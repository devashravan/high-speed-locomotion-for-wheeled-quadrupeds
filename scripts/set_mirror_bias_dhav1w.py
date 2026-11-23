"""Copy a split-VPIES TorchScript policy with its mirror bias changed.

The split-head VPIES actor (``xterra_loco/mjlab/rl/split_vpies.py``) combines
the network output f on the state s and on its left/right mirror M_s s as

    a = (0.5 + b) f(s) + (0.5 - b) M_a f(M_s s),     b = ``mirror_bias``

Stage 1 trains with b = 0.05 so that a symmetric standing state can still pick
a first trot diagonal. At deployment that bias is a steady yaw drift: model_2300
of run 2026-11-16_19-10-23 turned 12-15 deg in 12 s on straight commands with
b = +-0.05 and < 1 deg with b = 0, at the same speed and with a clean start.

The weights are untouched; only the ``mirror_bias`` attribute of the exported
module changes, so ``deploy.yaml`` (inputs and outputs) still applies and every
eval script and sim2sim loads the copy as is. Needs the ``_jit.pt`` export, not
the raw training checkpoint::

    python scripts/set_mirror_bias_dhav1w.py run/model_2300_jit.pt
        -> run/model_2300_b0_jit.pt (b = 0)
    python scripts/set_mirror_bias_dhav1w.py run/model_2300_jit.pt --bias 0.02 --out other.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def default_out(src: Path, bias: float) -> Path:
    """``model_N_jit.pt`` -> ``model_N_b<bias>_jit.pt`` next to the source."""
    tag = f"b{bias:g}".replace("-", "m").replace(".", "p")
    stem = src.stem
    if stem.endswith("_jit"):
        return src.with_name(f"{stem[:-4]}_{tag}_jit{src.suffix}")
    return src.with_name(f"{stem}_{tag}{src.suffix}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="Split-VPIES TorchScript export (model_N_jit.pt).")
    ap.add_argument("--bias", type=float, default=0.0, help="New mirror_bias b, in [0, 0.5) (default 0).")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output file (default: model_N_b<bias>_jit.pt next to the input).")
    args = ap.parse_args()

    src = args.policy.expanduser().resolve()
    if not 0.0 <= args.bias < 0.5:
        raise SystemExit(f"--bias must be in [0, 0.5), got {args.bias}")
    out = (args.out.expanduser().resolve() if args.out is not None else default_out(src, args.bias))
    if out == src:
        raise SystemExit("--out is the input file; write the copy elsewhere")

    try:
        m = torch.jit.load(str(src), map_location="cpu")
    except RuntimeError as e:
        raise SystemExit(f"{src} is not a TorchScript export (use the _jit.pt file): {e}")
    if not hasattr(m, "mirror_bias") or not hasattr(m, "has_mirror"):
        raise SystemExit(f"{src} has no mirror_bias: not a split-VPIES export")
    if not m.has_mirror:
        raise SystemExit(f"{src} was trained without the mirror; mirror_bias has no effect")

    old = float(m.mirror_bias)
    m.mirror_bias = float(args.bias)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(m, str(out))

    # Reload and check: the copy carries the new bias and, unless the bias did
    # not change, its actions differ from the source's.
    copy = torch.jit.load(str(out), map_location="cpu")
    orig = torch.jit.load(str(src), map_location="cpu")
    # A standstill input (all zeros: no joint motion, left/right symmetric):
    # the bias is gated off while the legs move, so random inputs, whose joint
    # speeds are large, give the same actions for any bias.
    x = torch.zeros(4, int(copy.frame_index.max()) + 1)
    with torch.no_grad():
        diff = float((copy(x) - orig(x)).abs().max())
    if float(copy.mirror_bias) != float(args.bias):
        raise SystemExit(f"saved bias is {copy.mirror_bias}, expected {args.bias}")
    if old != args.bias and diff == 0.0:
        raise SystemExit("the copy's actions match the source's: the bias did not take effect")
    print(f"[mirror_bias] {src.name}: {old:g} -> {args.bias:g}")
    print(f"[mirror_bias] wrote {out}  (max action change on random inputs {diff:.4f})")


if __name__ == "__main__":
    main()

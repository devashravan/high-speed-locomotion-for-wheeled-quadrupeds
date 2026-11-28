"""Fixed-weight merge ("model soup") of DHAV-1W TorchScript policies.

    python scripts/merge_policies_dhav1w.py --out logs/him_rsl_rl/soups/m50 \
        --policy <a>_jit.pt 0.5 --policy <b>_jit.pt 0.5 [--params-from <run dir>]

Every parent must be a ``*_jit.pt`` export of the SAME actor (same parameter
and buffer names, shapes and dtypes; checked, and the merge stops on any
mismatch). Floating-point tensors become ``sum_i w_i * theta_i`` with the
weights normalised to sum to 1; integer / bool buffers (e.g. a history frame
index) are copied from the first parent and must be equal across parents.
The first parent's TorchScript module is the carrier: its code is kept and
only its tensors are replaced, so the merged file has exactly the parents'
architecture, inputs and outputs (a drop-in ``_jit.pt``).

Output: ``<out>/<name>_jit.pt`` (``name`` = basename of ``--out``), a
``merge.yaml`` with the parents and weights, and a copy of ``params/``
(``deploy.yaml``, ``agent.yaml``, ``env.yaml``) from ``--params-from`` (default:
the first parent's run folder), so the eval scripts find the deploy contract
next to the policy as they do for a training run.

Only meaningful for parents fine-tuned from a common checkpoint (linear mode
connectivity; "rewarded soups", Rame et al., NeurIPS 2023).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import yaml


def load_state(path: str) -> tuple[torch.jit.ScriptModule, dict[str, torch.Tensor]]:
    module = torch.jit.load(path, map_location="cpu")
    return module, {k: v.detach().clone() for k, v in module.state_dict().items()}


def merge_states(states: list[dict[str, torch.Tensor]], weights: list[float]) -> dict[str, torch.Tensor]:
    """Weighted average of float tensors (weights normalised to sum 1); other
    tensors are taken from the first state and must match in every state."""
    if len(states) != len(weights) or not states:
        raise ValueError("need one weight per state, at least one state")
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError(f"weights must be >= 0 with a positive sum, got {weights}")
    total = float(sum(weights))
    w = [float(x) / total for x in weights]
    ref = states[0]
    for i, s in enumerate(states[1:], start=1):
        if set(s) != set(ref):
            missing, extra = sorted(set(ref) - set(s)), sorted(set(s) - set(ref))
            raise ValueError(f"parent {i}: keys differ from parent 0 (missing {missing[:5]}, extra {extra[:5]})")
        for k, v in s.items():
            if v.shape != ref[k].shape or v.dtype != ref[k].dtype:
                raise ValueError(f"parent {i}: '{k}' is {tuple(v.shape)} {v.dtype}, "
                                 f"parent 0 has {tuple(ref[k].shape)} {ref[k].dtype}")
    out: dict[str, torch.Tensor] = {}
    for k, v0 in ref.items():
        if v0.is_floating_point():
            acc = torch.zeros_like(v0, dtype=torch.float64)
            for wi, s in zip(w, states):
                acc += wi * s[k].to(torch.float64)
            out[k] = acc.to(v0.dtype)
        else:
            for i, s in enumerate(states[1:], start=1):
                if not torch.equal(s[k], v0):
                    raise ValueError(f"parent {i}: non-float tensor '{k}' differs from parent 0")
            out[k] = v0.clone()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", nargs=2, action="append", required=True, metavar=("JIT_PT", "WEIGHT"),
                    help="a parent *_jit.pt and its weight; repeat for each parent")
    ap.add_argument("--out", required=True, help="output folder; its basename names the merged policy")
    ap.add_argument("--params-from", default=None,
                    help="run folder whose params/ is copied next to the merge (default: first parent's)")
    args = ap.parse_args()

    paths = [p for p, _ in args.policy]
    weights = [float(w) for _, w in args.policy]
    for p in paths:
        if not p.endswith("_jit.pt"):
            raise SystemExit(f"{p}: not a *_jit.pt export (merge the TorchScript files, not raw checkpoints)")
        if not Path(p).is_file():
            raise SystemExit(f"{p}: no such file")

    carrier, s0 = load_state(paths[0])
    states = [s0] + [load_state(p)[1] for p in paths[1:]]
    merged = merge_states(states, weights)
    carrier.load_state_dict(merged)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out.name
    dst = out / f"{name}_jit.pt"
    torch.jit.save(carrier, str(dst))

    # Reload and compare, so a silent no-op load cannot pass.
    check = torch.jit.load(str(dst), map_location="cpu").state_dict()
    worst = max((float((check[k].double() - merged[k].double()).abs().max()) for k in merged
                 if merged[k].is_floating_point()), default=0.0)
    if worst > 1e-6:
        raise SystemExit(f"merged file does not hold the merged weights (max diff {worst:g})")

    src = Path(args.params_from) if args.params_from else Path(paths[0]).parent
    if (src / "params").is_dir():
        shutil.copytree(src / "params", out / "params", dirs_exist_ok=True)
    else:
        print(f"[merge] WARNING: no params/ in {src}; the eval scripts need deploy.yaml next to the policy")

    total = sum(weights)
    meta = {"name": name, "parents": [{"policy": p, "weight": w / total} for p, w in zip(paths, weights)],
            "params_from": str(src), "tensors": len(merged),
            "float_tensors": sum(v.is_floating_point() for v in merged.values())}
    (out / "merge.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    print(f"[merge] {dst}  ({meta['float_tensors']} float tensors averaged)")
    for p, w in zip(paths, weights):
        print(f"         {w / total:.3f}  {p}")


if __name__ == "__main__":
    main()

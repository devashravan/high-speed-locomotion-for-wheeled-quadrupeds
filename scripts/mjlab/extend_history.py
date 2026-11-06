"""Extend a velocity-estimator checkpoint to a longer actor history, keeping the policy.

    python scripts/mjlab/extend_history.py logs/.../model_2500.pt --to 16
    # -> logs/.../model_2500_h16.pt, then:
    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3Hist-Dhav1w-Phase3 \
        --experiment_name mjlab/dhav1w_highspeed_stride3_hist --warm_start logs/.../model_2500_h16.pt ...

The actor input is TERM-MAJOR (README section 8): every term holds its own H
frames contiguously, oldest first, so going from H to H' frames moves every
column. For the actor MLP's first layer and the velocity estimator's first
layer, the trained weights of frame ``f`` (of H) are copied to frame
``f + H' - H`` (the newest H of H'), and the H' - H older frames get zero
weights: on any input whose newest H frames equal the old input, the extended
network gives exactly the old output (checked at the end, on random inputs).
The estimate's 3 columns (``v_hat``) stay last. Critic, action std and the
other layers are copied as they are; the optimizer states are dropped (a warm
start makes fresh ones anyway).

Term layout: ``xterra_loco.mjlab.rl.velocity_estimator.ACTOR_TERMS`` (60
columns a frame); the estimator sees every term except the two commands.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from xterra_loco.mjlab.rl.velocity_estimator import (
    ACTOR_TERMS,
    ESTIMATOR_EXCLUDED_TERMS,
    ESTIMATOR_OUTPUT_DIM,
    ONE_STEP_WIDTH,
)


def column_map(h_old: int, h_new: int, estimator: bool) -> tuple[list[int], int, int]:
    """(new column of every old column, old width, new width) for one term-major
    input (actor, or estimator when ``estimator``)."""
    terms = [(n, d) for n, d in ACTOR_TERMS if not (estimator and n in ESTIMATOR_EXCLUDED_TERMS)]
    shift = h_new - h_old
    mapping: list[int] = []
    off_old = off_new = 0
    for _, d in terms:
        for f in range(h_old):
            for j in range(d):
                mapping.append(off_new + (f + shift) * d + j)
        off_old += d * h_old
        off_new += d * h_new
    return mapping, off_old, off_new


def extend_first_layer(w: torch.Tensor, mapping: list[int], old_w: int, new_w: int, extra: int) -> torch.Tensor:
    """``w`` [out, old_w + extra] -> [out, new_w + extra]; the ``extra`` trailing
    columns (v_hat) are kept last."""
    assert w.shape[1] == old_w + extra, (tuple(w.shape), old_w, extra)
    out = torch.zeros(w.shape[0], new_w + extra, dtype=w.dtype)
    out[:, torch.tensor(mapping)] = w[:, :old_w]
    if extra:
        out[:, new_w:] = w[:, old_w:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--to", type=int, required=True, help="new history length (frames)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    src = Path(args.checkpoint)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = dict(ck["actor_state_dict"])
    w0 = sd["mlp.0.weight"]
    old_in = w0.shape[1] - ESTIMATOR_OUTPUT_DIM
    if old_in % ONE_STEP_WIDTH:
        raise SystemExit(f"actor input {old_in} is not a multiple of {ONE_STEP_WIDTH}")
    h_old, h_new = old_in // ONE_STEP_WIDTH, int(args.to)
    if h_new <= h_old:
        raise SystemExit(f"--to {h_new} must be longer than the checkpoint's {h_old} frames")

    amap, a_old, a_new = column_map(h_old, h_new, estimator=False)
    sd["mlp.0.weight"] = extend_first_layer(w0, amap, a_old, a_new, ESTIMATOR_OUTPUT_DIM)
    emap, e_old, e_new = column_map(h_old, h_new, estimator=True)
    sd["estimator.0.weight"] = extend_first_layer(sd["estimator.0.weight"], emap, e_old, e_new, 0)
    for k in sd:
        if "normalizer" in k and sd[k].dim() == 1 and sd[k].shape[0] == old_in:
            raise SystemExit("actor observation normaliser present: extend it too (not supported)")

    out = dict(ck)
    out["actor_state_dict"] = sd
    for k in ("optimizer_state_dict", "estimator_optimizer_state_dict"):
        out.pop(k, None)
    out["xt_history_extended"] = {"from": h_old, "to": h_new, "source": str(src)}

    # Check: same output on inputs whose newest frames match.
    torch.manual_seed(0)
    old_sd = ck["actor_state_dict"]
    x_old = torch.randn(64, a_old)
    x_new = torch.randn(64, a_new)
    for src_c, dst_c in enumerate(amap):
        x_new[:, dst_c] = x_old[:, src_c]
    est_cols_old = [c for c in range(a_old) if _is_est_col(c, h_old)]
    est_cols_new = [c for c in range(a_new) if _is_est_col(c, h_new)]

    def run(state, x, est_cols):
        e = x[:, est_cols]
        h = e
        for i in (0, 2):
            h = torch.nn.functional.elu(h @ state[f"estimator.{i}.weight"].T + state[f"estimator.{i}.bias"])
        v = h @ state["estimator.4.weight"].T + state["estimator.4.bias"]
        h = torch.cat([x, v], dim=1)
        for i in (0, 2, 4):
            h = torch.nn.functional.elu(h @ state[f"mlp.{i}.weight"].T + state[f"mlp.{i}.bias"])
        return h @ state["mlp.6.weight"].T + state["mlp.6.bias"]

    err = (run(old_sd, x_old, est_cols_old) - run(sd, x_new, est_cols_new)).abs().max().item()
    print(f"[extend_history] {h_old} -> {h_new} frames: actor input {a_old} -> {a_new}, "
          f"estimator input {e_old} -> {e_new}; max |output difference| on random inputs {err:.2e}")
    if err > 1e-4:
        raise SystemExit("[extend_history] the extended policy does not match the source")
    dst = Path(args.out) if args.out else src.with_name(f"{src.stem}_h{h_new}{src.suffix}")
    torch.save(out, dst)
    print(f"[extend_history] wrote {dst}")


def _is_est_col(col: int, hist: int) -> bool:
    off = 0
    for name, d in ACTOR_TERMS:
        if off <= col < off + d * hist:
            return name not in ESTIMATOR_EXCLUDED_TERMS
        off += d * hist
    return False


if __name__ == "__main__":
    main()

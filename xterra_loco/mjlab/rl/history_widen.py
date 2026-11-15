"""Function-preserving widening of a MoE actor checkpoint to a longer actor history.

The dhav1w actor input is term-major (``velocity_estimator.ACTOR_TERMS``): each
term holds its own H frames contiguously, oldest first. Going from H_old to
H_new > H_old frames, every input-dependent tensor of the checkpoint is widened
so that the new network computes exactly the old policy at load time:

* first layer of the gate, of every expert and of the velocity estimator: the
  old weight columns move to the NEWEST H_old frames of each term, the columns
  of the H_new - H_old added (older) frames are zero;
* the observation normaliser (if any): each added frame takes the statistics
  of the same term component's oldest old frame (with backfill on reset all
  frames share one distribution);
* the Adam moments of those first layers: first moments move like the weights
  (zero for the added columns); the second moment of an added column is that
  of the same component's oldest old frame. The parameter keeps its step count,
  so Adam's bias correction (Kingma & Ba, ICLR 2015, sec. 3) is ~1 and cannot
  undo a zero second moment: on model_33196 the added columns then moved 10x
  as far as the old ones on the first step and still ~30x after 400 steps,
  while the copied moment gives both the same step size.

Since the newest H_old frames of an H_new-frame history are the H_old-frame
history itself, and the added columns meet zero weights, the gate
probabilities, every expert's output, the velocity estimate and so the action
mean are unchanged for ANY values in the added frames. The std, the deeper
layers and the critic are untouched. Gradients reach the zero columns through
the same losses as any other weight, so training can start to use the older
frames. This is the input-widening case of Net2Net's function-preserving
transformations (Chen, Goodfellow & Shlens, ICLR 2016).
"""

from __future__ import annotations

import copy

import torch

from .velocity_estimator import ACTOR_TERMS, ESTIMATOR_OUTPUT_DIM, ONE_STEP_WIDTH, actor_layout

# First Linear layers that read the actor vector (rsl_rl MLP: Sequential, layer 0).
_HEAD_FIRST = ("mlp.gate.0.weight",)  # + mlp.experts.<i>.0.weight
_ESTIMATOR_FIRST = "estimator.0.weight"
_NORMALIZER_STATS = ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std")


def history_column_map(old_hist: int, new_hist: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Column maps between an ``old_hist``- and a ``new_hist``-frame actor vector.

    Returns ``(dest, src)``: ``dest[j]`` is the new column of old column ``j``
    (its frame moves up by ``new_hist - old_hist``), and ``src[k]`` is the old
    column whose normaliser statistics new column ``k`` takes (the column that
    maps to ``k``, or for an added frame the same component's oldest old frame).
    """
    if old_hist < 1 or new_hist < old_hist:
        raise ValueError(f"history can only grow: {old_hist} -> {new_hist}")
    add = new_hist - old_hist
    dest: list[int] = []
    src: list[int] = []
    old_off = new_off = 0
    for _name, dim in ACTOR_TERMS:
        for f in range(old_hist):
            dest.extend(new_off + (f + add) * dim + c for c in range(dim))
        for f in range(new_hist):
            src.extend(old_off + max(f - add, 0) * dim + c for c in range(dim))
        old_off += dim * old_hist
        new_off += dim * new_hist
    return torch.tensor(dest, dtype=torch.long), torch.tensor(src, dtype=torch.long)


def estimator_column_map(old_hist: int, new_hist: int) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`history_column_map` for the velocity-estimator input (the
    command-free terms of the actor vector): ``(dest, src)`` over its positions."""
    dest, src = history_column_map(old_hist, new_hist)

    def cols(hist: int) -> list[int]:
        slices, _ = actor_layout(hist * ONE_STEP_WIDTH)
        return [c for a, b in slices for c in range(a, b)]

    old_cols, new_cols = cols(old_hist), cols(new_hist)
    pos_old = {c: i for i, c in enumerate(old_cols)}
    pos_new = {c: i for i, c in enumerate(new_cols)}
    est_dest = [pos_new[int(dest[c])] for c in old_cols]
    est_src = [pos_old[int(src[c])] for c in new_cols]
    return torch.tensor(est_dest, dtype=torch.long), torch.tensor(est_src, dtype=torch.long)


def _widen_columns(w: torch.Tensor, dest: torch.Tensor, new_width: int, tail: int = 0) -> torch.Tensor:
    """``w[..., old_width + tail]`` -> ``[..., new_width + tail]``: old columns to ``dest``,
    the ``tail`` columns (the appended velocity estimate) kept last, the rest zero."""
    old_width = dest.numel()
    if w.shape[-1] != old_width + tail:
        raise ValueError(f"expected {old_width + tail} input columns, got {w.shape[-1]}")
    out = w.new_zeros(*w.shape[:-1], new_width + tail)
    out[..., dest] = w[..., :old_width]
    if tail:
        out[..., new_width:] = w[..., old_width:]
    return out


def _gather_columns(w: torch.Tensor, src: torch.Tensor, tail: int = 0) -> torch.Tensor:
    """``w[..., old_width + tail]`` -> ``[..., len(src) + tail]``: new column ``k`` is
    old column ``src[k]``, the ``tail`` columns kept last."""
    old_width = w.shape[-1] - tail
    if int(src.max()) >= old_width:
        raise ValueError(f"source column {int(src.max())} beyond {old_width} input columns")
    return torch.cat([w[..., src], w[..., old_width:]], dim=-1)


def checkpoint_history(actor_sd: dict) -> int:
    """Actor history length a MoE actor state dict was trained with."""
    w = actor_sd.get("mlp.gate.0.weight")
    if w is None:
        raise KeyError("not a MoE actor state dict (no mlp.gate.0.weight)")
    tail = ESTIMATOR_OUTPUT_DIM if _ESTIMATOR_FIRST in actor_sd else 0
    width = int(w.shape[1]) - tail
    if width % ONE_STEP_WIDTH:
        raise ValueError(f"actor input width {width} is not a multiple of the {ONE_STEP_WIDTH}-d frame")
    return width // ONE_STEP_WIDTH


def widen_actor_state_dict(actor_sd: dict, old_hist: int, new_hist: int) -> tuple[dict, dict]:
    """Widened copy of a MoE actor state dict, and ``{key: column map}`` of the
    first-layer weights it widened (for their optimizer moments)."""
    dest, src = history_column_map(old_hist, new_hist)
    new_width = new_hist * ONE_STEP_WIDTH
    has_est = _ESTIMATOR_FIRST in actor_sd
    tail = ESTIMATOR_OUTPUT_DIM if has_est else 0
    est_dest, est_src = estimator_column_map(old_hist, new_hist) if has_est else (None, None)
    est_width = sum(b - a for a, b in actor_layout(new_width)[0])

    out, widened = {}, {}
    for k, v in actor_sd.items():
        if k in _HEAD_FIRST or (k.startswith("mlp.experts.") and k.endswith(".0.weight")):
            out[k] = _widen_columns(v, dest, new_width, tail)
            widened[k] = (dest, src, new_width, tail)
        elif k == _ESTIMATOR_FIRST:
            out[k] = _widen_columns(v, est_dest, est_width)
            widened[k] = (est_dest, est_src, est_width, 0)
        elif k in _NORMALIZER_STATS:
            out[k] = v[..., src].clone()
        else:
            out[k] = v
    return out, widened


def _widen_optimizer(opt_sd: dict, keys: list[str | None], shapes: list[tuple[int, ...]], widened: dict) -> dict:
    """Widen the Adam moments of the widened weights (first moments like the
    weights, second moments gathered by ``src``); check every moment's shape.

    ``keys[i]`` / ``shapes[i]``: actor parameter name (None for others) and the
    NEW shape of the i-th parameter of the optimizer, in its param-group order.
    """
    opt_sd = copy.deepcopy(opt_sd)
    order = [pid for g in opt_sd["param_groups"] for pid in g["params"]]
    if len(order) != len(keys):
        raise ValueError(f"optimizer holds {len(order)} parameters, this network has {len(keys)}")
    for pos, pid in enumerate(order):
        st = opt_sd["state"].get(pid)
        if st is None:
            continue
        spec = widened.get(keys[pos])
        for name in ("exp_avg", "exp_avg_sq"):
            if name in st:
                if spec is not None:
                    dmap, smap, width, tail = spec
                    st[name] = (_widen_columns(st[name], dmap, width, tail) if name == "exp_avg"
                                else _gather_columns(st[name], smap, tail))
                if tuple(st[name].shape) != tuple(shapes[pos]):
                    raise ValueError(f"optimizer moment {name} of {keys[pos] or pid}: "
                                     f"{tuple(st[name].shape)} != parameter {tuple(shapes[pos])}")
    return opt_sd


def widen_moe_checkpoint(
    ckpt: dict,
    new_hist: int,
    new_actor_shapes: dict[str, tuple[int, ...]],
    optimizer_params: list[tuple[str | None, tuple[int, ...]]] | None = None,
    estimator_optimizer_params: list[tuple[str | None, tuple[int, ...]]] | None = None,
) -> dict:
    """Copy of a MoE checkpoint widened to ``new_hist`` actor frames.

    ``new_actor_shapes``: the new actor's ``{state-dict key: shape}``; the widened
    state dict must match it key for key. ``optimizer_params`` /
    ``estimator_optimizer_params``: ``(actor parameter name or None, new shape)``
    per optimizer parameter, in param-group order; their moments are widened
    and checked. Everything else (critic, iteration, curriculum, terrain and
    route state) is kept.
    """
    old_hist = checkpoint_history(ckpt["actor_state_dict"])
    actor_sd, widened = widen_actor_state_dict(ckpt["actor_state_dict"], old_hist, new_hist)
    got = {k: tuple(v.shape) for k, v in actor_sd.items()}
    want = {k: tuple(s) for k, s in new_actor_shapes.items()}
    if got != want:
        diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
        raise ValueError(f"widened actor does not match the new actor at {diff}")
    out = dict(ckpt)
    out["actor_state_dict"] = actor_sd
    for key, params in (("optimizer_state_dict", optimizer_params),
                        ("estimator_optimizer_state_dict", estimator_optimizer_params)):
        if key in ckpt and params is not None:
            names = [n for n, _ in params]
            shapes = [s for _, s in params]
            out[key] = _widen_optimizer(ckpt[key], names, shapes, widened)
    out["xt_history_widened"] = {"from": old_hist, "to": new_hist, "keys": sorted(widened)}
    return out

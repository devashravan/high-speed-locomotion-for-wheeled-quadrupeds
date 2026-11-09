"""Checkpoint soup: a weighted mean of the actor and critic weights of several checkpoints.

    python scripts/soup_checkpoints.py OUT.pt CKPT_A.pt CKPT_B.pt[@w] ...

Each input may carry a weight ``@w`` (default 1; weights are normalised). Every floating-point
tensor in ``actor_state_dict`` (estimator included) and ``critic_state_dict`` becomes the weighted
mean; everything else (optimizer, curriculum and terrain state, iteration) is copied from the
first checkpoint. The result is an ordinary checkpoint of the same architecture: put a
``params/`` folder (deploy.yaml, agent.yaml) next to it for the evaluator, export it with
``scripts/export_policy_jit.py`` for the submission.

Only average checkpoints of one training lineage (they share a basin). A soup keeps only the
skills its parents share: 13500 + 14799 + 17000 dashes in 18.25 s, faster than every parent,
but has no corridor skill because only 17000 had it (CHANGES.md, "Checkpoint soups").
"""
import sys

import torch


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, specs = sys.argv[1], sys.argv[2:]
    srcs, ws = [], []
    for s in specs:
        p, _, w = s.partition("@")
        srcs.append(p)
        ws.append(float(w) if w else 1.0)
    tot = sum(ws)
    ws = [w / tot for w in ws]
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in srcs]
    base = cks[0]
    for key in ("actor_state_dict", "critic_state_dict"):
        for k in base[key]:
            if base[key][k].is_floating_point():
                base[key][k] = sum(w * c[key][k] for w, c in zip(ws, cks))
    torch.save(base, out)
    print("wrote", out, [(p.replace("\\", "/").split("/")[-1], round(w, 2)) for p, w in zip(srcs, ws)])


if __name__ == "__main__":
    main()

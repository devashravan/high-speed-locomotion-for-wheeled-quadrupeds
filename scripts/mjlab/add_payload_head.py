"""Give a velocity-estimator checkpoint a payload head, keeping the policy.

    python scripts/mjlab/add_payload_head.py submission/final_weights.pt \\
        --out /tmp/$USER/robust3_1000_payload_head.pt
    # then:
    python scripts/mjlab/train.py \\
        --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3PayloadHead-Dhav1w-Phase3 \\
        --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head \\
        --logger tensorboard --warm_start /tmp/$USER/robust3_1000_payload_head.pt

Source: a ``VelocityEstimatorMLPModel`` checkpoint (estimator output 3, policy
MLP input ``obs_dim + 3``). Result: a ``PayloadEstimatorMLPModel`` checkpoint
(``xterra_loco/mjlab/rl/payload_estimator.py``):

* the velocity estimator's weights move to ``estimator.vel`` unchanged, and a
  fresh payload estimator (same widths, 3 outputs: mass, COM x, COM y) is
  added as ``estimator.payload``;
* the policy MLP's first layer gets 3 new input columns (the payload
  estimate, after ``v_hat``) set to ZERO, so the policy's actions do not
  depend on the new head until training moves those weights.

So the converted policy acts exactly like the source (checked at the end on
random inputs through the real model classes, mirror included). Critic and
action std are copied; the optimizer states and the anchor teacher are
dropped (a warm start makes fresh ones; the anchor's teacher becomes the
loaded policy at the first update).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Import xterra_loco from this repo (it is not an installed package), as train.py does.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rsl_rl.modules import MLP  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from xterra_loco.mjlab.rl.payload_estimator import PAYLOAD_DIM, PayloadEstimatorMLPModel  # noqa: E402
from xterra_loco.mjlab.rl.velocity_estimator import ESTIMATOR_OUTPUT_DIM, VelocityEstimatorMLPModel  # noqa: E402

_DROP = ("optimizer_state_dict", "estimator_optimizer_state_dict", "anchor_teacher_state_dict",
         "anchor_teacher_sigma", "anchor_optimizer_state_dict", "anchor_updates")


def convert(sd: dict[str, torch.Tensor], seed: int = 0) -> dict[str, torch.Tensor]:
    """Velocity-estimator actor state dict -> payload-head actor state dict."""
    if any(k.startswith("estimator.vel.") for k in sd):
        raise SystemExit("this checkpoint already has a payload head")
    est = {k: v for k, v in sd.items() if k.startswith("estimator.")}
    if not est:
        raise SystemExit("no estimator.* weights: not a velocity-estimator checkpoint")
    out = {k: v for k, v in sd.items() if not k.startswith("estimator.")}
    for k, v in est.items():                       # estimator.N.* -> estimator.vel.N.*
        out["estimator.vel." + k[len("estimator."):]] = v
    layers = sorted({int(k.split(".")[1]) for k in est if k.endswith(".weight")})
    if est[f"estimator.{layers[-1]}.weight"].shape[0] != ESTIMATOR_OUTPUT_DIM:
        raise SystemExit(f"the estimator has {est[f'estimator.{layers[-1]}.weight'].shape[0]} outputs, "
                         f"expected {ESTIMATOR_OUTPUT_DIM}")
    dims = [est[f"estimator.{layers[0]}.weight"].shape[1]] + [est[f"estimator.{i}.weight"].shape[0] for i in layers[:-1]]
    torch.manual_seed(seed)                        # fresh payload MLP, nn.Linear's own init
    fresh = MLP(dims[0], PAYLOAD_DIM, dims[1:], "elu")
    for k, v in fresh.state_dict().items():
        out["estimator.payload." + k] = v.detach().to(est[f"estimator.{layers[0]}.weight"].dtype)
    w0 = sd["mlp.0.weight"]
    out["mlp.0.weight"] = torch.cat([w0, torch.zeros(w0.shape[0], PAYLOAD_DIM, dtype=w0.dtype)], 1)
    return out


def _build(cls, sd: dict[str, torch.Tensor], mirror: bool) -> nn.Module:
    payload = cls is PayloadEstimatorMLPModel
    obs_dim = sd["mlp.0.weight"].shape[1] - ESTIMATOR_OUTPUT_DIM - (PAYLOAD_DIM if payload else 0)
    hidden = [sd[f"mlp.{i}.weight"].shape[0] for i in range(0, 100, 2) if f"mlp.{i}.weight" in sd][:-1]
    pre = "estimator.vel." if payload else "estimator."
    est_layers = sorted({int(k[len(pre):].split(".")[0]) for k in sd if k.startswith(pre) and k.endswith(".weight")})
    est_hidden = [sd[f"{pre}{i}.weight"].shape[0] for i in est_layers[:-1]]
    out_dim = sd[f"mlp.{2 * len(hidden)}.weight"].shape[0]
    model = cls(
        TensorDict({"actor": torch.zeros(1, obs_dim)}, batch_size=[1]), {"actor": ["actor"]}, "actor", out_dim,
        hidden_dims=hidden, activation="elu", estimator_hidden_dims=est_hidden, mirror=mirror,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar",
                          "std_range": (1e-6, 1.0)},
    )
    model.load_state_dict(sd, strict=True)
    return model.eval()


def check(old_sd: dict[str, torch.Tensor], new_sd: dict[str, torch.Tensor], mirror: bool, n: int = 256) -> float:
    """Max |action difference| between the source and converted policies on
    random actor inputs (deterministic mean, through the real model classes)."""
    old = _build(VelocityEstimatorMLPModel, old_sd, mirror)
    new = _build(PayloadEstimatorMLPModel, new_sd, mirror)
    torch.manual_seed(1)
    x = torch.randn(n, old.obs_dim)
    with torch.no_grad():
        a_old = old(TensorDict({"actor": x}, batch_size=[n]))
        a_new = new(TensorDict({"actor": x}, batch_size=[n]))
    return float((a_old - a_new).abs().max())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default=None, help="default: <checkpoint>_payload_head.pt next to the source")
    ap.add_argument("--no-mirror", action="store_true", help="the source actor was trained without mirror")
    ap.add_argument("--seed", type=int, default=0, help="init of the new payload estimator")
    a = ap.parse_args()

    src = Path(a.checkpoint)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    old_sd = ck["actor_state_dict"]
    new_sd = convert(old_sd, a.seed)
    err = check(old_sd, new_sd, mirror=not a.no_mirror)
    print(f"[add_payload_head] estimate {ESTIMATOR_OUTPUT_DIM} -> {ESTIMATOR_OUTPUT_DIM + PAYLOAD_DIM} values, "
          f"policy input {old_sd['mlp.0.weight'].shape[1]} -> {new_sd['mlp.0.weight'].shape[1]}; "
          f"max |action difference| on random inputs {err:.2e}")
    if err > 1e-5:
        raise SystemExit("[add_payload_head] the converted policy does not match the source")

    out = {k: v for k, v in ck.items() if k not in _DROP}
    out["actor_state_dict"] = new_sd
    out["xt_payload_head_added"] = {"source": str(src), "payload_dim": PAYLOAD_DIM, "seed": a.seed}
    dst = Path(a.out) if a.out else src.with_name(f"{src.stem}_payload_head{src.suffix}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    print(f"[add_payload_head] wrote {dst}")


if __name__ == "__main__":
    main()

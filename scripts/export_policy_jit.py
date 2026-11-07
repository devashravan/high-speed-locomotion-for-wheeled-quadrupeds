"""Export a trained checkpoint as a self-contained TorchScript policy.

    python scripts/export_policy_jit.py logs/.../model_3500.pt
    python scripts/export_policy_jit.py runs/p2_run5/model_3500.pt --submission

Why this exists: xTerra's evaluator (``scripts/sim2sim_mujoco_dhav1w.py`` ->
``_build_torch_policy`` on their main branch) rebuilds only a *plain* MLP from
an ``actor_state_dict``; any other actor -- our ``EstimatorMLPModel`` whose
first layer is 363 wide -- fails there with "policy input width 363 is not a
multiple of the deploy.yaml one-step width 60". The same loader accepts a
TorchScript file directly (``torch.jit.load``), so that is the format we
submit. The exported module takes the flat term-major actor vector exactly as
``deploy.yaml`` describes it and returns the 16 actions; the estimator, its
input slices and the wheel feed-forward constants are all inside the file.

The trainer writes ``model_<N>_jit.pt`` next to every checkpoint already
(``XTerraOnPolicyRunner.save``); this script does the same for a checkpoint
that was saved before that, and with ``--submission`` copies the result plus
the run's ``deploy.yaml`` / ``agent.yaml`` into ``submission/``. A distillation (TG student)
checkpoint, ``student_state_dict`` and no ``actor_state_dict``, is exported as the equivalent actor
checkpoint (``_as_actor_checkpoint``).

The export is checked against the eager rebuild on random inputs before it is
written anywhere; a mismatch is an error, not a warning.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim2sim_mujoco_dhav1w as drv  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_actor_checkpoint(ckpt: Path) -> Path | None:
    """A distillation checkpoint (the TG student) stores the policy under ``student_state_dict``;
    sim2sim's loader wants ``actor_state_dict``. Write a sibling copy with that key (same dir, so
    ``params/`` resolves) and return it; None when ``ckpt`` already is an actor checkpoint (or
    TorchScript). The rebuild reads the mirror / estimator flags from the ``actor`` section of the
    run's ``params/agent.yaml`` (the distillation runner writes it): a student run without it
    is refused rather than silently exported un-mirrored."""
    try:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001  (a TorchScript file: let the sim2sim loader handle it)
        return None
    if not isinstance(ck, dict) or "actor_state_dict" in ck or "student_state_dict" not in ck:
        return None
    if not drv._actor_cfg_from_run(str(ckpt)):
        raise SystemExit(f"{ckpt} is a student checkpoint but params/agent.yaml next to it has no 'actor' "
                         "section (the student cfg); the rebuild would lose the mirror flag")
    tmp = ckpt.parent / f".{ckpt.stem}_student_as_actor.pt"
    torch.save({**ck, "actor_state_dict": ck["student_state_dict"]}, tmp)
    return tmp


def export(ckpt: Path, out: Path) -> tuple[int, float]:
    """Script the rebuilt actor to ``out``; returns (input width, max |jit - eager|)."""
    tmp = _as_actor_checkpoint(ckpt)
    try:
        src = tmp or ckpt
        deploy_cfg = drv._resolve_deploy_cfg(str(src), None)
        kind, actor, n1, hist = drv._build_torch_policy(str(src), deploy_cfg=deploy_cfg)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    if kind != "mlp":
        raise SystemExit(f"{ckpt} is already a TorchScript policy (kind={kind!r}); nothing to export")
    module = actor.mlp  # _ExportEstimatorModel for our actor, nn.Sequential for a stock MLP
    module.eval()
    scripted = torch.jit.script(module)
    in_dim = n1 * hist
    x = torch.randn(64, in_dim)
    with torch.no_grad():
        diff = float((scripted(x) - module(x)).abs().max())
    if diff > 1e-5:
        raise SystemExit(f"TorchScript export disagrees with the eager model (max |diff| {diff:.2e})")
    out.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out))
    reloaded = torch.jit.load(str(out), map_location="cpu")
    reloaded.eval()
    with torch.no_grad():
        diff = max(diff, float((reloaded(x) - module(x)).abs().max()))
    return in_dim, diff


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="rsl_rl checkpoint (model_<N>.pt) with params/ next to it")
    ap.add_argument("--out", help="output path (default: <checkpoint stem>_jit.pt next to it)")
    ap.add_argument("--submission", action="store_true",
                    help="also write submission/final.pt + deploy.yaml + agent.yaml from this run")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.exists():
        raise SystemExit(f"no such checkpoint: {ckpt}")
    out = Path(args.out).resolve() if args.out else ckpt.with_name(ckpt.stem + "_jit.pt")

    in_dim, diff = export(ckpt, out)
    print(f"[export] {out}  ({in_dim}-d input -> 16 actions, max |jit - eager| = {diff:.2e})")
    print(f"[export] sha256 {_sha256(out)}")

    if args.submission:
        params = ckpt.parent / "params"
        for name in ("deploy.yaml", "agent.yaml"):
            if not (params / name).exists():
                raise SystemExit(f"{params / name} is missing; submission needs the run's own contract")
        sub = REPO / "submission"
        sub.mkdir(exist_ok=True)
        shutil.copyfile(out, sub / "final.pt")
        for name in ("deploy.yaml", "agent.yaml"):
            shutil.copyfile(params / name, sub / name)
        print("[submission] written:")
        for name in ("final.pt", "deploy.yaml", "agent.yaml"):
            p = sub / name
            print(f"  {name:12s} {os.path.getsize(p):>10d} bytes  sha256 {_sha256(p)}")
        print("[submission] now update submission/MODEL_CARD.md and run "
              "scripts/eval_hs_dhav1w.sh submission/final.pt")


if __name__ == "__main__":
    main()

"""Build submission/ from a checkpoint with an explicit full-stick speed.

    python scripts/make_submission.py --ckpt <run>/model_3999.pt --vx-max 4.0
    python scripts/make_submission.py --ckpt <run>/model_3999.pt --vx-max 4.0 --dry-run

Copies, from the checkpoint's run folder:
    model_<N>_jit.pt     -> <out>/final.pt
    params/agent.yaml    -> <out>/agent.yaml
    params/deploy.yaml   -> <out>/deploy.yaml, with twist_command.lin_vel_x[1] = --vx-max

then runs scripts/check_submission.py on <out> and exits non-zero if it fails.

--vx-max is required on purpose. The evaluator commands it as full stick on
every scene, so pick it from a sim2sim speed sweep (scripts/custom_eval_dhav1w.py
--vmax ...) with the battery's stability gate passing, not from the curriculum
ceiling. For reference, this prints the speed cap the curriculum had earned when
the checkpoint was saved, and warns if --vx-max is well above it.

MODEL_CARD.md is not touched: update it by hand (the check warns if it does
not mention the deployed bound).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_submission  # noqa: E402


def earned_cap(ckpt_path: str) -> float | None:
    """Highest forward cap in the checkpoint's saved curriculum state."""
    try:
        import torch
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] could not read curriculum state from {ckpt_path}: {e}")
        return None
    xt = ckpt.get("xt_curriculum") or {}
    caps = []
    grid = xt.get("_xt_speed_grid")
    if grid is not None:
        caps += [float(v) for v in (grid.tolist() if hasattr(grid, "tolist") else grid)]
    if xt.get("_xt_speed_cap_x") is not None:
        caps.append(float(xt["_xt_speed_cap_x"]))
    return max(caps) if caps else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="<run>/model_<N>.pt (state-dict checkpoint)")
    ap.add_argument("--vx-max", type=float, required=True,
                    help="full-stick forward command to deploy [m/s]")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--dry-run", action="store_true", help="print what would be copied")
    args = ap.parse_args()

    ckpt = os.path.abspath(args.ckpt)
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    if stem.endswith("_jit"):
        sys.exit("[ERROR] pass the state-dict checkpoint model_<N>.pt, not the _jit file")
    run = os.path.dirname(ckpt)
    jit = os.path.join(run, f"{stem}_jit.pt")
    params = os.path.join(run, "params")
    if not os.path.isdir(params):  # hand-made folders keep the yamls next to the model
        params = run
    src = {
        "final.pt": jit,
        "agent.yaml": os.path.join(params, "agent.yaml"),
        "deploy.yaml": os.path.join(params, "deploy.yaml"),
    }
    missing = [p for p in src.values() if not os.path.isfile(p)]
    if missing:
        sys.exit("[ERROR] missing: " + ", ".join(missing))

    with open(src["deploy.yaml"], encoding="utf-8") as f:
        deploy = yaml.safe_load(f)
    old = list(deploy["twist_command"]["lin_vel_x"])
    lo = min(float(old[0]), -0.5)
    deploy["twist_command"]["lin_vel_x"] = [lo, float(args.vx_max)]
    print(f"lin_vel_x: run descriptor {old} -> deployed [{lo:g}, {args.vx_max:g}]")

    cap = earned_cap(ckpt) if os.path.isfile(ckpt) else None
    if cap is not None:
        print(f"curriculum cap earned at {stem}: {cap:.2f} m/s")
        if args.vx_max > cap + 0.5:
            print(f"[WARN] --vx-max {args.vx_max:g} is more than 0.5 m/s above the earned cap: "
                  "the policy was never commanded this fast in training")

    out = args.out
    for name, p in src.items():
        print(f"  {p} -> {os.path.join(out, name)}")
    if args.dry_run:
        return
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(src["final.pt"], os.path.join(out, "final.pt"))
    shutil.copyfile(src["agent.yaml"], os.path.join(out, "agent.yaml"))
    with open(os.path.join(out, "deploy.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(deploy, f, sort_keys=False)
    print()
    ok = check_submission.check(out, expect_vx=args.vx_max, ref_deploy=src["deploy.yaml"])
    if ok:
        print(f"Update {os.path.join(out, 'MODEL_CARD.md')} with the run, checkpoint and "
              f"lin_vel_x = [{lo:g}, {args.vx_max:g}].")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

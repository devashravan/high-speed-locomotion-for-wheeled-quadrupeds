"""Pre-upload check of a submission folder. Run before EVERY upload.

    python scripts/check_submission.py                       # checks submission/
    python scripts/check_submission.py submission --expect-vx 4.0
    python scripts/check_submission.py submission --ref-deploy <run>/params/deploy.yaml

Fails (exit 1) when:
  * deploy.yaml, agent.yaml or final.pt is missing;
  * twist_command.lin_vel_x's upper bound is below --min-vx (default 1.0 m/s).
    The evaluator commands that bound as full stick: the Nov 2026 upload with
    the curriculum's starting box [-0.5, 0.5] scored 0.53 m/s;
  * --expect-vx is given and lin_vel_x[1] differs from it;
  * --ref-deploy is given and deploy.yaml differs from it anywhere except
    twist_command.lin_vel_x (wrong run's descriptor);
  * final.pt does not load, or does not map a zero actor vector of
    history_size * num_one_step_obs to len(action_joint_order) finite actions.

Warns when MODEL_CARD.md does not mention the deployed forward bound.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

import yaml

FAILS: list[str] = []
WARNS: list[str] = []


def _fail(msg: str) -> None:
    FAILS.append(msg)
    print(f"  FAIL  {msg}")


def _ok(msg: str) -> None:
    print(f"  ok    {msg}")


def _warn(msg: str) -> None:
    WARNS.append(msg)
    print(f"  WARN  {msg}")


def _diff(a, b, path: str = "") -> list[str]:
    """Paths where two YAML trees differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += _diff(a.get(k), b.get(k), f"{path}.{k}" if path else str(k))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, f"{path}[{i}]")
        return out
    if isinstance(a, float) and isinstance(b, float):
        return [] if math.isclose(a, b, rel_tol=0, abs_tol=1e-9) else [path]
    return [] if a == b else [path]


def check_deploy(deploy: dict, min_vx: float, expect_vx: float | None,
                 ref_path: str | None, card_path: str) -> None:
    if deploy.get("schema_version") != 2:
        _fail(f"deploy.yaml schema_version is {deploy.get('schema_version')!r}, expected 2")
    twist = deploy.get("twist_command") or {}
    vx = twist.get("lin_vel_x")
    if not (isinstance(vx, list) and len(vx) == 2):
        _fail(f"twist_command.lin_vel_x missing or malformed: {vx!r}")
        return
    lo, hi = float(vx[0]), float(vx[1])
    if hi < min_vx:
        _fail(f"lin_vel_x = [{lo:g}, {hi:g}]: forward bound {hi:g} < {min_vx:g} m/s. "
              "The evaluator will drive the robot at this speed.")
    else:
        _ok(f"lin_vel_x = [{lo:g}, {hi:g}] (full stick = {hi:g} m/s)")
    if lo > 0:
        _fail(f"lin_vel_x lower bound {lo:g} > 0: no stop / reverse command possible")
    if expect_vx is not None:
        if math.isclose(hi, expect_vx, abs_tol=1e-6):
            _ok(f"forward bound matches --expect-vx {expect_vx:g}")
        else:
            _fail(f"forward bound {hi:g} != --expect-vx {expect_vx:g}")
    for k in ("lin_vel_y", "ang_vel_z"):
        r = twist.get(k)
        if not (isinstance(r, list) and len(r) == 2 and float(r[1]) > 0):
            _fail(f"twist_command.{k} missing or zero: {r!r}")

    if ref_path:
        with open(ref_path, encoding="utf-8") as f:
            ref = yaml.safe_load(f)
        diffs = [d for d in _diff(deploy, ref) if not d.startswith("twist_command.lin_vel_x")]
        if diffs:
            _fail(f"deploy.yaml differs from {ref_path} at: {', '.join(diffs[:10])}"
                  + (" ..." if len(diffs) > 10 else ""))
        else:
            _ok(f"deploy.yaml matches {ref_path} except lin_vel_x")

    if os.path.isfile(card_path):
        with open(card_path, encoding="utf-8") as f:
            card = f.read()
        alts = "|".join(sorted({re.escape(f"{hi:g}"), re.escape(f"{hi:.1f}"),
                                re.escape(f"{hi:.2f}")}))
        if re.search(rf"\[\s*-?[\d.]+\s*,\s*(?:{alts})\s*\]", card):
            _ok(f"MODEL_CARD.md states lin_vel_x [.., {hi:g}]")
        else:
            _warn(f"MODEL_CARD.md does not state lin_vel_x as [lo, {hi:g}]")
    else:
        _warn("no MODEL_CARD.md")


def check_policy(policy_path: str, deploy: dict) -> None:
    try:
        import torch
    except ImportError:
        _fail("torch not importable: cannot check final.pt (use the training venv)")
        return
    n1 = int(deploy.get("num_one_step_obs") or 0)
    hist = int(deploy.get("history_size") or 1)
    n_act = len(deploy.get("action_joint_order") or deploy.get("joint_names") or []) or 16
    if n1 <= 0:
        _fail("deploy.yaml has no num_one_step_obs: cannot size the actor input")
        return
    try:
        policy = torch.jit.load(policy_path, map_location="cpu")
    except Exception as e:  # noqa: BLE001
        _fail(f"final.pt is not loadable TorchScript: {type(e).__name__}: {e}")
        return
    policy.eval()
    x = torch.zeros(1, hist * n1)
    try:
        with torch.no_grad():
            a = policy(x)
    except Exception as e:  # noqa: BLE001
        _fail(f"final.pt forward on a {hist}x{n1}={hist * n1}-d input failed: {e}")
        return
    if tuple(a.shape) != (1, n_act):
        _fail(f"final.pt output shape {tuple(a.shape)}, expected (1, {n_act})")
    elif not bool(torch.isfinite(a).all()):
        _fail("final.pt output is not finite on a zero input")
    else:
        _ok(f"final.pt: TorchScript, {hist * n1}-d input -> {n_act} finite actions")


def check(folder: str, min_vx: float = 1.0, expect_vx: float | None = None,
          ref_deploy: str | None = None) -> bool:
    FAILS.clear()
    WARNS.clear()
    print(f"Checking {folder}")
    paths = {n: os.path.join(folder, n) for n in ("deploy.yaml", "agent.yaml", "final.pt")}
    for name, p in paths.items():
        if not os.path.isfile(p):
            _fail(f"missing {name}")
    if os.path.isfile(paths["deploy.yaml"]):
        with open(paths["deploy.yaml"], encoding="utf-8") as f:
            deploy = yaml.safe_load(f)
        check_deploy(deploy, min_vx, expect_vx, ref_deploy,
                     os.path.join(folder, "MODEL_CARD.md"))
        if os.path.isfile(paths["final.pt"]):
            check_policy(paths["final.pt"], deploy)
    print()
    if FAILS:
        print(f"NOT READY: {len(FAILS)} failure(s). Do not upload.")
        return False
    print("READY" + (f" ({len(WARNS)} warning(s))" if WARNS else ""))
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", default="submission")
    ap.add_argument("--min-vx", type=float, default=1.0,
                    help="smallest acceptable lin_vel_x upper bound [m/s]")
    ap.add_argument("--expect-vx", type=float, default=None,
                    help="exact lin_vel_x upper bound you intend to submit")
    ap.add_argument("--ref-deploy", default=None,
                    help="the run's params/deploy.yaml; everything but lin_vel_x must match")
    args = ap.parse_args()
    sys.exit(0 if check(args.folder, args.min_vx, args.expect_vx, args.ref_deploy) else 1)


if __name__ == "__main__":
    main()

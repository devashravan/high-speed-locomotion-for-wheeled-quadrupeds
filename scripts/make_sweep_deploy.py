"""Write a copy of a run's ``deploy.yaml`` with the twist limits the scenario sweep should test at.

    python scripts/make_sweep_deploy.py <run>/params/deploy.yaml [--vx 6.0] [--vy 1.2] [--wz 1.5] [--vx-min -1.0] [--out FILE]

The training run writes ``params/deploy.yaml`` at startup, so its ``twist_command`` limits are the STARTING command
ranges (vx +-0.5), not where the curricula ended (README section 1 / CLAUDE.md 4.1.4). The scenario sweep takes every
"max" / "min" command from that block (``--cmd-vel max 0 0`` is vx = the upper vx limit), so a sweep run with the raw file
tests at 0.5 m/s. This copies the file and rewrites only the ``twist_command`` block (the joint order, action scales,
PD gains and clips stay byte for byte); the default output is ``deploy_vx<vx>.yaml`` next to the input, the name the
earlier sweeps used (``deploy_vx5p5.yaml``). Pass the result as ``--deploy-cfg`` (``scripts/eval_scenario_dhav1w.sh ...
-- --deploy-cfg FILE``).

Defaults (set 2026-11-25): vx [-1.0, 6.0], vy +-1.2, wz +-1.5. Earlier sweeps (M.20.2) ran with vx 5.5, vy +-0.5 and
wz +-1.0, so numbers from the new limits are not comparable with them: re-sweep the baseline (model_4400) with the same file.
The M.20 stage trains vx up to its fleet cap (6.1 m/s now), vy up to +-1.2 (the default here) and wz up to +-1.1, so wz 1.5 is an
extrapolation beyond the trained yaw range.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def block(vx_min: float, vx: float, vy: float, wz: float) -> str:
    def rng(name: str, lo: float, hi: float) -> str:
        return f"  {name}:\n  - {lo}\n  - {hi}\n"

    return ("twist_command:\n" + rng("lin_vel_x", vx_min, vx) + rng("lin_vel_y", -vy, vy) + rng("ang_vel_z", -wz, wz))


def rewrite(text: str, vx_min: float, vx: float, vy: float, wz: float) -> str:
    # the block runs from "twist_command:" to the next top-level key (a line starting with a non-space, non-dash char)
    m = re.search(r"^twist_command:\n(?:[ \t-].*\n?)*", text, flags=re.M)
    if m is None:
        raise SystemExit("[ERROR] no twist_command block in the file")
    return text[:m.start()] + block(vx_min, vx, vy, wz) + text[m.end():]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deploy", type=Path)
    ap.add_argument("--vx", type=float, default=6.0, help="upper vx limit [m/s]; the sweep's 'max' command")
    ap.add_argument("--vx-min", type=float, default=-1.0, help="lower vx limit (the sweep's 'min'; default -1.0)")
    ap.add_argument("--vy", type=float, default=1.2, help="lateral limit +-[m/s] (default 1.2, the trained maximum)")
    ap.add_argument("--wz", type=float, default=1.5, help="yaw-rate limit +-[rad/s] (default 1.5)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    text = a.deploy.read_text(encoding="utf-8")
    out = a.out or a.deploy.with_name(f"deploy_vx{str(a.vx).replace('.', 'p')}.yaml")
    out.write_text(rewrite(text, a.vx_min, a.vx, a.vy, a.wz), encoding="utf-8", newline="\n")
    print(f"wrote {out}  (vx [{a.vx_min}, {a.vx}], vy +-{a.vy}, wz +-{a.wz})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

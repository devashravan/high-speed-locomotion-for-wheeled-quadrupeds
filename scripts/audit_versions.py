"""Record the package versions a training run uses and check two fixes the report (2.1, 2.2) depends on.

    python scripts/audit_versions.py

Prints mjlab / mujoco / mujoco-warp / warp / rsl-rl-lib / torch versions and the source paths actually imported, then:

* RSL-RL issue #221: does the INSTALLED ``PPO.load`` sync ``self.learning_rate`` from the loaded optimizer? (If not, the
  repo's ``XTerraOnPolicyRunner._restore_learning_rate`` is what keeps a resume at the checkpoint's learning rate, and
  it only runs while ``alg.schedule == "adaptive"``.)
* MuJoCo Warp PR #1532 (fallback in ``_polytope4``): does the installed GJK/EPA code fall back to ``_polytope3`` when the
  4-simplex polytope fails (``pt.status == -1`` after ``_polytope4``)? A source-level marker, not proof of the commit.
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from importlib import metadata

PKGS = ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "torch", "numpy")


def main() -> int:
    for p in PKGS:
        try:
            print("%-14s %s" % (p, metadata.version(p)))
        except metadata.PackageNotFoundError:
            print("%-14s not installed" % p)
    for m in ("mjlab", "mujoco_warp", "rsl_rl"):
        try:
            print("%-14s imported from %s" % (m, importlib.import_module(m).__file__))
        except Exception as e:  # noqa: BLE001
            print("%-14s import failed: %s" % (m, e))

    print("\n-- RSL-RL #221 (learning rate after PPO.load)")
    try:
        ppo = importlib.import_module("rsl_rl.algorithms.ppo")
        synced = "learning_rate" in inspect.getsource(ppo.PPO.load)
        print("PPO.load mentions learning_rate: %s -> %s" % (
            synced, "synced in the library" if synced else "NOT synced in the library (the repo's runner restores it)"))
    except Exception as e:  # noqa: BLE001
        print("could not inspect PPO.load:", e)
    try:
        sys.path.insert(0, ".")
        runner = importlib.import_module("xterra_loco.mjlab.rl.runner")
        print("XTerraOnPolicyRunner._restore_learning_rate present:",
              hasattr(runner.XTerraOnPolicyRunner, "_restore_learning_rate"))
        mp = importlib.import_module("xterra_loco.mjlab.rl.moe_std_schedule_ppo")
        shadow = bool(re.search(r"self\.schedule\s*=", inspect.getsource(mp.MoeStdSchedulePPO)))
        print("MoeStdSchedulePPO assigns self.schedule (would shadow the adaptive-LR string):", shadow)
    except Exception as e:  # noqa: BLE001
        print("could not inspect the repo runner:", e)

    print("\n-- MuJoCo Warp PR #1532 (polytope4 fallback)")
    try:
        gjk = importlib.import_module("mujoco_warp._src.collision_gjk")
        src = inspect.getsource(gjk)
        i = src.index("_polytope4(\n      pt,")
        fallback = "pt.status == -1" in src[i:i + 1400] and "result.dim = 3" in src[i:i + 1400] and "_polytope3(" in src[i:i + 2400]
        print("fallback from _polytope4 to _polytope3 present:", fallback)
    except Exception as e:  # noqa: BLE001
        print("could not inspect mujoco_warp collision_gjk:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())

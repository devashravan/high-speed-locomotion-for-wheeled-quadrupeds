"""Wrap a TorchScript policy in the yaw-rate command correction and save it as a
new TorchScript file, so the eval scripts run the teacher unchanged.

    python scripts/make_yaw_teacher_jit.py --policy run/model_1000_jit.pt \
        --gain 4 --window 10 --max-corr 0.4 --out teacher_k4_n10_c0.4_jit.pt

See ``xterra_loco/mjlab/rl/yaw_teacher.py`` for the correction. Pass the run's
``params/deploy.yaml`` to the eval scripts with ``--deploy-cfg`` when the teacher
file is not inside the run folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xterra_loco.mjlab.rl.yaw_teacher import YawCommandCorrection, YawTeacher  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="TorchScript policy (*_jit.pt).")
    ap.add_argument("--out", required=True, help="Output TorchScript file.")
    ap.add_argument("--gain", type=float, required=True, help="Correction gain on the yaw-rate error.")
    ap.add_argument("--window", type=int, required=True, help="Frames averaged for the measured yaw rate.")
    ap.add_argument("--max-corr", type=float, required=True, help="Correction cap [rad/s].")
    ap.add_argument("--uniform", action="store_true",
                    help="One correction for all frames, from the newest --window frames only.")
    ap.add_argument("--history", type=int, default=20, help="Frames in the actor history.")
    ap.add_argument("--gyro-scale", type=float, default=0.25, help="Scale of the gyro observation term.")
    args = ap.parse_args()

    policy = torch.jit.load(args.policy, map_location="cpu").eval()
    corr = YawCommandCorrection(args.gain, args.window, args.max_corr, args.history, args.gyro_scale,
                                uniform=args.uniform)
    teacher = torch.jit.script(YawTeacher(policy, corr).eval())
    teacher.save(args.out)
    print(f"[INFO] yaw teacher (gain {args.gain}, window {args.window}, max {args.max_corr}, "
          f"uniform {args.uniform}) -> {args.out}")


if __name__ == "__main__":
    main()

"""Time one or more exported (TorchScript) DHAV-1W policies at batch 1.

Standalone: needs only torch, so it runs unchanged on the Raspberry Pi 4B.
The input width is read from the model's ``frame_index`` buffer (VPIES /
split-VPIES exports); pass ``--width`` for a model without one (plain MLP).

Two modes per model:
  - back-to-back: calls with no pause (the best case, warm caches);
  - paced (``--rate`` Hz, default 50): one call per control period with a
    sleep in between, like the robot's loop. Sleeping lets the core drop its
    clock and the caches cool, so this is the number that matters.
Reports mean, median, p99 and max per call in ms.

Examples:
    python scripts/time_policy_dhav1w.py model_200_jit.pt
    taskset -c 14 python scripts/time_policy_dhav1w.py a_jit.pt b_jit.pt --threads 1
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch


def _stats(ms: list[float]) -> str:
    s = sorted(ms)
    p99 = s[min(len(s) - 1, int(0.99 * len(s)))]
    return f"mean {statistics.fmean(s):7.3f}  median {statistics.median(s):7.3f}  p99 {p99:7.3f}  max {s[-1]:7.3f} ms"


def _width(model: torch.jit.ScriptModule, override: int | None) -> int:
    if override:
        return override
    for name, buf in model.named_buffers():
        if name == "frame_index":
            return int(buf.numel())
    raise SystemExit("model has no frame_index buffer: pass --width")


def time_model(path: str, args: argparse.Namespace) -> None:
    model = torch.jit.load(path, map_location="cpu").eval()
    width = _width(model, args.width)
    x = torch.randn(1, width)
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(x)
        ms = []
        for _ in range(args.steps):
            t0 = time.perf_counter()
            model(x)
            ms.append((time.perf_counter() - t0) * 1e3)
        print(f"{os.path.basename(path)}  (input {width})")
        print(f"  back-to-back      {_stats(ms)}")
        if args.rate > 0:
            period = 1.0 / args.rate
            ms = []
            next_t = time.perf_counter()
            for _ in range(args.steps):
                next_t += period
                t0 = time.perf_counter()
                model(x)
                ms.append((time.perf_counter() - t0) * 1e3)
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            print(f"  paced {args.rate:g} Hz      {_stats(ms)}   (budget {period * 1e3:.0f} ms per step)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="exported *_jit.pt files")
    p.add_argument("--threads", type=int, default=1, help="torch intra-op threads")
    p.add_argument("--steps", type=int, default=2000, help="timed calls per mode")
    p.add_argument("--warmup", type=int, default=200, help="untimed calls first")
    p.add_argument("--rate", type=float, default=50.0, help="paced mode rate in Hz (0 = skip)")
    p.add_argument("--width", type=int, default=None, help="input width, if the model has no frame_index")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "?"
    print(f"torch {torch.__version__}, threads {args.threads}, cpus {cpus}")
    for path in args.models:
        time_model(path, args)


if __name__ == "__main__":
    main()

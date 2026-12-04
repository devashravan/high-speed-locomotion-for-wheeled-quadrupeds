#!/usr/bin/env python3
"""Where does a training iteration's time go on this machine?

    python scripts/bench_gpu.py              # 2048 envs (the training setting)
    python scripts/bench_gpu.py --envs 2048 8192

Measures, independently of a running training job:
  1. launch latency  -- 5000 tiny back-to-back GPU ops (what a shared or
                        busy GPU slows down most);
  2. raw compute     -- a big matmul (what a shared GPU slows down least);
  3. env.step        -- the Phase3 env (XT_STAGE from the environment,
                        default 4) with zero actions, per env count.
An iteration is 24 env steps + the PPO update, so 24 x step time is the
collection part of the "Iteration time" the trainer prints.

Run it on the laptop and on the server and compare the three numbers:
launch latency far worse on the server with compute fine = GPU time-sliced
with other processes; env.step barely growing from 2048 to 8192 envs =
launch-bound, so more envs cost almost nothing per iteration.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("XT_STAGE", "4")

import torch  # noqa: E402


def launch_latency(n: int = 5000) -> float:
    x = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        x += 1.0
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def matmul_tflops(n: int = 8192, reps: int = 20) -> float:
    a = torch.randn(n, n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, n, device="cuda", dtype=torch.float32)
    a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize()
    return 2 * n**3 * reps / (time.perf_counter() - t0) / 1e12


def env_step_ms(num_envs: int, steps: int = 100) -> float:
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import (
        dhav1w_phase3_env_cfg,
        phase3_stage,
    )

    cfg = dhav1w_phase3_env_cfg(stage=phase3_stage())
    cfg.scene.num_envs = num_envs
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    act = torch.zeros(num_envs, env.action_manager.total_action_dim, device="cuda:0")
    env.reset()
    for _ in range(20):  # warm-up: kernel compile, graph capture
        env.step(act)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(act)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / steps * 1e3
    env.close()
    return ms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", type=int, nargs="+", default=[2048])
    ap.add_argument("--env-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.env_only:
        ms = env_step_ms(args.envs[0])
        print(f"env.step {args.envs[0]:5d} : {ms:7.1f} ms  -> collection ~{24 * ms / 1e3:5.1f} s per iteration")
        return
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | stage {os.environ['XT_STAGE']}")
    print(f"launch latency : {launch_latency():7.1f} us per tiny op")
    print(f"matmul compute : {matmul_tflops():7.1f} TFLOP/s (fp32)")
    if len(args.envs) == 1:
        ms = env_step_ms(args.envs[0])
        print(f"env.step {args.envs[0]:5d} : {ms:7.1f} ms  -> collection ~{24 * ms / 1e3:5.1f} s per iteration")
        return
    # One env per process: a second env in the same process fails CUDA graph capture.
    import subprocess
    import sys
    for n in args.envs:
        out = subprocess.run([sys.executable, __file__, "--envs", str(n), "--env-only"],
                             capture_output=True, text=True)
        lines = [l for l in out.stdout.splitlines() if l.startswith("env.step")]
        print(lines[-1] if lines else f"env.step {n:5d} : failed\n{out.stderr[-800:]}")


if __name__ == "__main__":
    main()

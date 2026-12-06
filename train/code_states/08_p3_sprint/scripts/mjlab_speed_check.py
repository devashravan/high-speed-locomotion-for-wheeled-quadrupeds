"""Speed of one checkpoint in mjlab (GPU), per task, on flat ground at a pinned forward command.

Parity check for the Phase3-EvalContact task: model_9799 should read ~5.8 m/s on the stock
Phase3 task (drag-free condim-3 wheels) and ~4.65 m/s on Phase3-EvalContact, matching the
evaluator (scripts/sim_gap_sweep.py: 5.79 vs 4.65). If it does, mjlab now sees what the
evaluator scores.

Uses the TG probe's harness (scripts/probe_tg_teacher.py: play cfg, plane, no pushes, twist
pinned, actuator weights only). By default the actuator delay is OFF, as in the evaluator;
``--delay`` puts the training delay (1-4 substeps) back.

    XT_STAGE=5 python scripts/mjlab_speed_check.py --ckpt runs/p3_s5b/model_9799.pt --device cuda:0
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XT_STAGE", "5")
REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO), str(REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import probe_tg_teacher as probe  # noqa: E402

TASKS = ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3",
         "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-EvalContact")


def build(task: str, ckpt: Path, cmd: float, num_envs: int, device: str, delay: bool):
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_ARTICULATION

    none = (cmd, "none", float("nan"), float("nan"), float("nan"))
    cfg = probe._build_cfg(task, cmd, 0.0, num_envs, none)  # sets the DELAYED articulation
    if not delay:
        robot = cfg.scene.entities["robot"]
        cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=DHAV1W_ARTICULATION)
    agent_cfg = load_rl_cfg(task)
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(ckpt), load_cfg=dict(probe.PROBE_LOAD_CFG), strict=True, map_location=device)
    return env, runner.get_inference_policy(device=device), none


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, default=REPO / "runs" / "p3_s5b" / "model_9799.pt")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--cmds", type=float, nargs="+", default=[5.0])
    ap.add_argument("--delay", action="store_true", help="training actuator delay on (evaluator has none)")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--warmup", type=float, default=8.0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    print(f"[speed_check] ckpt {a.ckpt}  delay {'on' if a.delay else 'off'}  stage {os.environ['XT_STAGE']}")
    rows = []
    for task in a.tasks:
        for cmd in a.cmds:
            env, policy, setting = build(task, a.ckpt, cmd, a.num_envs, a.device, a.delay)
            r = probe._run_setting(env, policy, setting, a.duration, a.warmup, probe.ROBOT_MASS_KG)
            env.close()
            rows.append((task, cmd, r))
            print(f"{task.rsplit('-', 1)[-1]:>12}  cmd {cmd:.1f}  v {r['mean_v']:.2f} (peak {r['peak_v']:.2f})  "
                  f"str {r['leg_strides_per_s']:.2f}  duty {r['duty_meas']:.2f}  fl {r['flight_frac']:.2f}  "
                  f"falls {r['falls']}", flush=True)
            del env, policy
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("[speed_check] evaluator reference (sim_gap_sweep, model_9799, cmd 5.0): 4.65 m/s as scored, "
          "5.79 m/s with drag-free condim-3 wheels")


if __name__ == "__main__":
    main()

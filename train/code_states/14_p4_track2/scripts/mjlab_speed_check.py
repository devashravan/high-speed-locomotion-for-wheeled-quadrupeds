"""Speed of one checkpoint in mjlab (GPU), per task, on flat ground at a pinned forward command.

Parity check for the Phase3-EvalContact task: model_9799 should read ~5.8 m/s on the stock
Phase3 task (drag-free condim-3 wheels) and ~4.65 m/s on Phase3-EvalContact, matching the
evaluator (scripts/sim_gap_sweep.py: 5.79 vs 4.65). If it does, mjlab now sees what the
evaluator scores.

Each task's play cfg on a flat plane: no pushes, the twist pinned to the command, policy
weights only (no curriculum state). By default the actuator delay is OFF, as in the evaluator;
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
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

TASKS = ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3",
         "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-EvalContact")
CONTACT_N = 10.0  # N, wheel loaded
MIN_UNLOADED = 2  # control steps a wheel must be unloaded before a touchdown counts
LOAD_CFG = {"actor": True, "iteration": False}


def build_cfg(task: str, cmd: float, num_envs: int, delay: bool):
    """Play cfg of ``task``: flat plane, pinned twist ``(cmd, 0, 0)``, no pushes, one endless
    episode. ``delay`` False: no actuator delay, as in the evaluator."""
    from mjlab.tasks.registry import load_env_cfg

    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
        DHAV1W_ARTICULATION,
        DHAV1W_ARTICULATION_DELAYED,
    )

    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=DHAV1W_ARTICULATION_DELAYED if delay else DHAV1W_ARTICULATION)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.events.pop("randomize_terrain", None)
    cfg.events.pop("push_robot", None)
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (cmd, cmd)
    tw.ranges.lin_vel_y = (0.0, 0.0)
    tw.ranges.ang_vel_z = (0.0, 0.0)
    if hasattr(tw.ranges, "heading"):
        tw.ranges.heading = None
    tw.heading_command = False
    tw.resampling_time_range = (1.0e9, 1.0e9)
    for fld in dir(tw):
        if fld.startswith("rel_") and isinstance(getattr(tw, fld, None), float):
            setattr(tw, fld, 0.0)
    if "reset_base" in cfg.events:
        cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.episode_length_s = 1.0e9
    return cfg


def build(task: str, ckpt: Path, cmd: float, num_envs: int, device: str, delay: bool):
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    cfg = build_cfg(task, cmd, num_envs, delay)
    agent_cfg = load_rl_cfg(task)
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(ckpt), load_cfg=dict(LOAD_CFG), strict=True, map_location=device)
    return env, runner.get_inference_policy(device=device)


def summarise(vx: torch.Tensor, found: torch.Tensor, dt: float, warmup_s: float, n_falls: int) -> dict:
    """``vx [T, B]`` forward body speed, ``found [T, B, 4]`` bool wheel loaded. After ``warmup_s``:
    mean speed, peak of the 0.5 s moving average, share of steps with all four wheels unloaded,
    touchdowns per leg per second and the loaded share of wheel-steps."""
    T = vx.shape[0]
    k0 = min(int(round(warmup_s / dt)), max(T - 1, 0))
    v = vx[k0:].float()
    k = max(1, int(round(0.5 / dt)))
    if v.shape[0] >= k:
        peak_v = float(torch.nn.functional.avg_pool1d(v.T.unsqueeze(1), k, stride=1).max())
    else:
        peak_v = float(v.max()) if v.numel() else 0.0
    f = found[k0:]
    span_s = max((f.shape[0] - 1) * dt, 1e-6)
    m = MIN_UNLOADED
    if f.shape[0] > m:  # onset after >= m unloaded steps: one-step contact chatter is not a stride
        quiet = torch.ones_like(f[m:])
        for j in range(1, m + 1):
            quiet &= ~f[m - j:-j]
        touchdowns = (f[m:] & quiet).float().sum(dim=0)
    else:
        touchdowns = torch.zeros(f.shape[1:], device=f.device)
    return {
        "mean_v": float(v.mean()),
        "peak_v": peak_v,
        "flight_frac": float((~f.any(dim=-1)).float().mean()) if f.numel() else 0.0,
        "leg_strides_per_s": float(touchdowns.mean() / span_s),
        "duty_meas": float(f.float().mean()) if f.numel() else 0.0,
        "falls": int(n_falls),
    }


def rollout(env, policy, duration: float, warmup: float) -> dict:
    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    contact = uenv.scene["wheels_ground_contact"]
    tm = uenv.termination_manager
    fall_terms = [t for t in ("fell_over", "base_contact") if t in tm.active_terms]
    dt = float(uenv.step_dt)
    vx, found, falls = [], [], 0
    # reset and the rollout share ONE inference_mode block: mjlab's actuator delay buffer raises
    # on a reset outside it once a step ran inside it.
    with torch.inference_mode():
        uenv.reset()
        obs = env.get_observations()
        for _ in range(int(round(duration / dt))):
            obs, _, _, _ = env.step(policy(obs))
            vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            found.append((contact.data.force.norm(dim=-1) > CONTACT_N).clone())
            falls += sum(int(tm.get_term(t).sum()) for t in fall_terms)
    return summarise(torch.stack(vx), torch.stack(found), dt, warmup, falls)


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
    for task in a.tasks:
        for cmd in a.cmds:
            env, policy = build(task, a.ckpt, cmd, a.num_envs, a.device, a.delay)
            r = rollout(env, policy, a.duration, a.warmup)
            env.close()
            print(f"{task.rsplit('-', 1)[-1]:>12}  cmd {cmd:.1f}  v {r['mean_v']:.2f} (peak {r['peak_v']:.2f})  "
                  f"str {r['leg_strides_per_s']:.2f}  duty {r['duty_meas']:.2f}  fl {r['flight_frac']:.2f}  "
                  f"falls {r['falls']}", flush=True)
            del env, policy
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("[speed_check] evaluator reference (sim_gap_sweep, model_9799, cmd 5.0): 4.65 m/s as scored, "
          "5.79 m/s with drag-free condim-3 wheels")


if __name__ == "__main__":
    main()

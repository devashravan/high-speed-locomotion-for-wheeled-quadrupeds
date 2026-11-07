#!/usr/bin/env python3
"""Sim-gap check: the same policy in its mjlab training env with the
training wheel contact (condim 3) vs the evaluator's wheel contact (condim 6).

Training builds the wheels from ``FULL_COLLISION`` in ``dhav1w_constants.py``:
condim 3, friction 0.6, solimp width 0.023 (sliding friction only). The
evaluator loads ``xmls/dhav1w.xml`` as written: condim 6, friction
0.8 / 0.02 / 0.01 (rolling resistance 0.01 m), solimp width 0.001.

Only the wheel contact differs between the two modes. Domain randomisation
that would blur the comparison (pushes, friction, payload / COM / inertia,
motor strength, contact softness) is removed in both.

XT_PLAY_* must be set in the shell BEFORE Python starts (play configs are
built at import):

  XT_PLAY_FLAT=1 XT_PLAY_CMD=5.0,0,0 python scripts/mjlab/condim6_speed_check.py \
      <TASK_ID> <model_N.pt> --wheel train
  XT_PLAY_FLAT=1 XT_PLAY_CMD=5.0,0,0 python scripts/mjlab/condim6_speed_check.py \
      <TASK_ID> <model_N.pt> --wheel eval

Use the raw ``model_N.pt`` (the runner rebuilds the actor), not ``_jit.pt``.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root, as in train.py

import argparse
import dataclasses
import json
import os
import re
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

WHEEL_RE = "^[FR][LR]_wheel_collision$"
EVAL_WHEEL = dict(condim=6, friction=(0.8, 0.02, 0.01), solimp=(0.9, 0.95, 0.001))
DROP_EVENTS = re.compile(r"push|friction|mass|inertia|com|payload|motor|softness|yaw_moment|wrench")


def _wheel_first(d, value):
    """Dict with the wheel regex first (first match wins), other keys after."""
    out = {WHEEL_RE: value}
    out.update({k: v for k, v in (d or {}).items() if k != WHEEL_RE})
    return out


def patch_wheels(env_cfg, mode, rolling):
    robot = env_cfg.scene.entities["robot"]
    if mode == "eval":
        fr = (EVAL_WHEEL["friction"][0], EVAL_WHEEL["friction"][1], rolling)
        cols = tuple(
            dataclasses.replace(
                c,
                condim=_wheel_first(c.condim, EVAL_WHEEL["condim"]),
                friction=_wheel_first(c.friction, fr),
                solimp=_wheel_first(c.solimp, EVAL_WHEEL["solimp"]),
            )
            for c in robot.collisions
        )
        env_cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("checkpoint", help="raw model_N.pt (not _jit.pt)")
    ap.add_argument("--wheel", choices=["train", "eval"], required=True,
                    help="train = condim 3 as trained; eval = evaluator's condim 6")
    ap.add_argument("--rolling", type=float, default=0.01, help="rolling friction [m], eval mode")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--settle", type=int, default=200, help="policy steps before measuring (50 Hz)")
    ap.add_argument("--measure", type=int, default=300)
    ap.add_argument("--keep-dr", action="store_true", help="keep all randomisation events")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()
    dev = a.device

    pinned = os.environ.get("XT_PLAY_CMD", "").strip()
    if not pinned:
        raise SystemExit("Set XT_PLAY_CMD=vx,vy,wz (and XT_PLAY_FLAT=1) in the shell before Python.")
    vx_cmd, vy_cmd, wz_cmd = (float(v) for v in pinned.split(","))

    env_cfg = load_env_cfg(a.task, play=True)
    env_cfg.scene.num_envs = a.num_envs
    patch_wheels(env_cfg, a.wheel, a.rolling)
    if not a.keep_dr:
        dropped = [k for k in list(env_cfg.events) if DROP_EVENTS.search(k)]
        for k in dropped:
            env_cfg.events.pop(k)
        print("# dropped events:", dropped)
    print("# kept events:", list(env_cfg.events))

    agent_cfg = load_rl_cfg(a.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(a.task)(env, asdict(agent_cfg), device=dev)
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    uw = env.unwrapped
    robot = uw.scene["robot"]
    cmd = uw.command_manager.get_term("twist")

    # What the compiled model actually uses for the wheel geoms.
    try:
        import mujoco
        m = uw.sim.mj_model
        for i in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if re.search(r"[FR][LR]_wheel_collision$", name):
                print(f"# {name}: condim {int(m.geom_condim[i])}  friction "
                      f"{[round(float(x), 4) for x in m.geom_friction[i]]}  "
                      f"solimp {[round(float(x), 4) for x in m.geom_solimp[i]]}")
    except Exception as e:  # noqa: BLE001
        print("# could not print compiled wheel geoms:", e)

    wheel_ids = [i for i, n in enumerate(robot.joint_names) if "wheel" in n]

    def force_cmd():
        cmd.vel_command_b[:, 0] = vx_cmd
        cmd.vel_command_b[:, 1] = vy_cmd
        cmd.vel_command_b[:, 2] = wz_cmd
        if hasattr(cmd, "is_standing_env"):
            cmd.is_standing_env[:] = False

    env.get_observations()
    uw.reset()
    n = a.num_envs
    vx_hist, wheel_hist = [], []
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    for t in range(a.settle + a.measure):
        force_cmd()
        obs = env.get_observations()
        with torch.no_grad():
            act = policy(obs)
        env.step(act)
        if t >= a.settle:
            fell |= uw.episode_length_buf < 5  # env was reset during the window
            vx_hist.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            wheel_hist.append(robot.data.joint_vel[:, wheel_ids].abs().mean(dim=1).clone())

    V = torch.stack(vx_hist)          # (T, n)
    W = torch.stack(wheel_hist)
    ok = ~fell
    Vok = V[:, ok] if ok.any() else V
    per_env = Vok.mean(dim=0)
    k = 50  # 1 s window at 50 Hz
    peak1s = Vok.unfold(0, k, 1).mean(dim=-1).max(dim=0).values if Vok.shape[0] >= k else per_env
    res = dict(
        task=a.task, checkpoint=a.checkpoint, wheel=a.wheel,
        rolling=a.rolling if a.wheel == "eval" else 0.0,
        cmd=[vx_cmd, vy_cmd, wz_cmd], num_envs=n, dr_dropped=not a.keep_dr,
        vx_mean=per_env.mean().item(),
        vx_p10=per_env.quantile(0.1).item(), vx_p50=per_env.quantile(0.5).item(),
        vx_p90=per_env.quantile(0.9).item(),
        vx_peak_1s_mean=peak1s.mean().item(),
        wheel_speed_mean=W[:, ok].mean().item() if ok.any() else W.mean().item(),
        fell_frac=fell.float().mean().item(),
    )
    print(json.dumps(res, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

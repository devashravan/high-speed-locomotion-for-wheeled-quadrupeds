#!/usr/bin/env python3
"""Teacher probe: speed, flight, stride rate and mechanical CoT per gait x frequency.

    python scripts/probe_teacher.py --ckpt <run>/model_3499.pt
    python scripts/probe_teacher.py --ckpt <run>/model_3499.pt --gaits bound gallop --freqs 3.0 3.5 --cmds 5 6
    python scripts/probe_teacher.py --ckpt <smoke>/model_9.pt --gaits bound --freqs 3.0 --cmds 5 --num-envs 8 --duration 3
    XT_STAGE=5 python scripts/probe_teacher.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 \n        --ckpt runs/p3_s5b/model_9799.pt --gaits bound --freqs 3.0 --cmds 5      # clock-free control row

Runs the clock-conditioned teacher in mjlab (not sim2sim: the teacher needs
the privileged obs and the gait clock) on FLAT ground with the forward command
pinned, every env on the same gait / frequency / duty, no pushes, no command
resampling. Per setting, after ``--warmup`` seconds:

    mean_v      mean forward body speed
    peak_v      max over envs of a 0.5 s moving average
    flight      fraction of time with all four wheels off the ground
    strides/s   front-pair touchdown onsets per second
    cot         mean(sum_j max(0, tau_j qdot_j)) / (m g mean_v)  (the PS CoT)
    lock        mean ``phase_lock`` (legs whose contact matches the clock)
    falls       fell_over + base_contact terminations over the whole run

The spec's selection rule marks one row per command with ``*``: the fastest
gait, then the lowest CoT among rows within 0.15 m/s of it (rows with falls
are excluded while any fall-free row exists). Gate for the rest of stage 5c:
mean_v > 4.65 with lock > 0.8 on some row. Table printed and written to
``<out>/summary.csv``.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
from dataclasses import asdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher"
ROBOT_MASS_KG = 22.9
SPEED_TOL = 0.15  # m/s: rows this close to the fastest compete on CoT


def analyse(
    vx: torch.Tensor,
    found: torch.Tensor,
    power: torch.Tensor,
    dt: float,
    mass: float,
    warmup_s: float = 5.0,
    n_falls: int = 0,
) -> dict:
    """Summarise one setting. ``vx [T, B]``, ``found [T, B, 4]`` bool, ``power [T, B]`` W."""
    T = vx.shape[0]
    k0 = min(int(round(warmup_s / dt)), max(T - 1, 0))
    v = vx[k0:].float()
    mean_v = float(v.mean())
    k = max(1, int(round(0.5 / dt)))
    if v.shape[0] >= k:
        ma = torch.nn.functional.avg_pool1d(v.T.unsqueeze(1), k, stride=1).squeeze(1)  # [B, T-k+1]
        peak_v = float(ma.max())
    else:
        peak_v = float(v.max()) if v.numel() else 0.0
    f = found[k0:]
    flight_frac = float((~f.any(dim=-1)).float().mean()) if f.numel() else 0.0
    front = f[..., :2].any(dim=-1)  # [T', B]
    onsets = (front[1:] & ~front[:-1]).float().sum(dim=0)  # [B]
    span_s = max((f.shape[0] - 1) * dt, 1e-6)
    strides_per_s = float(onsets.mean() / span_s)
    p = float(power[k0:].float().mean())
    cot = p / (mass * 9.81 * mean_v) if mean_v > 0.1 else float("inf")
    return {
        "mean_v": mean_v,
        "peak_v": peak_v,
        "flight_frac": flight_frac,
        "strides_per_s": strides_per_s,
        "cot": cot,
        "falls": int(n_falls),
    }


def _flat_pinned_cfg(task: str, cmd: float, num_envs: int):
    """Play cfg on flat ground only, forward command pinned, no resampling."""
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    gen = cfg.scene.terrain.terrain_generator
    flat = gen.sub_terrains["flat"]
    gen.sub_terrains = {"flat": dataclasses.replace(flat, proportion=1.0)}
    gen.curriculum = False
    tw = cfg.commands["twist"]
    tw.ranges = dataclasses.replace(tw.ranges, lin_vel_x=(cmd, cmd), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0))
    for f in dataclasses.fields(tw):
        if f.name.startswith("rel_"):
            setattr(tw, f.name, 0.0)
    tw.heading_command = False
    tw.resampling_time_range = (1e9, 1e9)
    if "gait_clock" in cfg.commands:  # a clock-free task (e.g. 9799 on ...-Phase3) is a valid control row
        cfg.commands["gait_clock"].mode = "fixed"
    return cfg


def _build(task: str, ckpt: Path, cmd: float, num_envs: int, device: str):
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    env_cfg = _flat_pinned_cfg(task, cmd, num_envs)
    agent_cfg = load_rl_cfg(task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    # "actor" for PPO runners, "student" for distillation runners (each ignores the other key)
    runner.load(str(ckpt), load_cfg={"actor": True, "student": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    return env, policy


def _run_setting(env, policy, gait: str, freq: float, duty: float, duration: float, warmup: float, mass: float) -> dict:
    uenv = env.unwrapped
    clk = uenv.command_manager.get_term("gait_clock") if "gait_clock" in uenv.command_manager.active_terms else None
    robot = uenv.scene["robot"]
    contact = uenv.scene["wheels_ground_contact"]
    tm = uenv.termination_manager
    dt = float(uenv.step_dt)
    steps = int(round(duration / dt))
    vx, found, power, lock = [], [], [], []
    falls = 0
    # The WHOLE setting runs under inference mode, reset included: mjlab's
    # sensors (and anything stepped) re-create buffers as inference tensors
    # during the rollout, and a reset outside it then raises "Inplace update to
    # inference tensor outside InferenceMode" (the training runner also resets
    # inside inference mode). The first two probe runs died here on setting 2.
    with torch.inference_mode():
        if clk is not None:
            clk.set_fixed(gait, freq, duty)
        uenv.reset()
        obs = env.get_observations()
        for _ in range(steps):
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            found.append((contact.data.found > 0).clone())
            tau = robot.data.qfrc_actuator
            w = robot.data.joint_vel
            power.append(torch.clamp(tau * w, min=0.0).sum(dim=1))
            on = clk.on if clk is not None else None
            if on is not None and bool(on.any()):
                lock.append(clk.lock_now()[on].mean())
            falls += int(tm.get_term("fell_over").sum()) + int(tm.get_term("base_contact").sum())
    r = analyse(torch.stack(vx), torch.stack(found), torch.stack(power), dt, mass, warmup, n_falls=falls)
    r["lock"] = float(torch.stack(lock).mean()) if lock else 0.0
    return r


def gate(rows: list[dict], v_min: float = 4.65, lock_min: float = 0.8) -> tuple[bool, dict | None]:
    """Spec gate: SOME fall-free row faster than ``v_min`` with lock above ``lock_min``.
    Returns (passed, the best such row or the fastest row when none passes)."""
    passing = [r for r in rows if r["falls"] == 0 and r["mean_v"] > v_min and r["lock"] > lock_min]
    if passing:
        return True, max(passing, key=lambda r: r["mean_v"])
    return False, (max(rows, key=lambda r: r["mean_v"]) if rows else None)


def _mark_picks(rows: list[dict]) -> None:
    for cmd in sorted({r["cmd"] for r in rows}):
        group = [r for r in rows if r["cmd"] == cmd]
        safe = [r for r in group if r["falls"] == 0] or group
        best_v = max(r["mean_v"] for r in safe)
        cands = [r for r in safe if r["mean_v"] >= best_v - SPEED_TOL]
        pick = min(cands, key=lambda r: r["cot"])
        for r in group:
            r["pick"] = "*" if r is pick else ""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--task", default=TASK)
    # Defaults follow the teacher's sampled library (GAIT_TABLE ranges; trot is in the
    # table but not sampled by the teacher env, pass --gaits trot ... to probe it).
    ap.add_argument("--gaits", nargs="+", default=["bound", "gallop"])
    ap.add_argument("--freqs", type=float, nargs="+", default=[3.0, 3.5, 4.0, 4.5])
    ap.add_argument("--duty", type=float, default=None, help="swing duty for every gait (default: midpoint of each gait's table range)")
    ap.add_argument("--cmds", type=float, nargs="+", default=[5.0, 6.0])
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--mass", type=float, default=ROBOT_MASS_KG)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=None)
    return ap


def main() -> None:
    # mjlab prints a box-drawn observation table; a cp1252 console (Windows, or
    # stdout redirected to a file) raised UnicodeEncodeError before any setting ran.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = build_parser().parse_args()
    if a.warmup >= a.duration:
        a.warmup = 0.5 * a.duration
    out = a.out or (REPO / "analysis" / "probe_teacher" / a.ckpt.parent.name)
    out.mkdir(parents=True, exist_ok=True)

    from xterra_loco.mjlab.tasks.velocity.mdp.commands import GAIT_TABLE

    rows: list[dict] = []
    for cmd in a.cmds:
        env, policy = _build(a.task, a.ckpt, cmd, a.num_envs, a.device)
        try:
            for gait in a.gaits:
                lo, hi = GAIT_TABLE[gait].duty
                duty = a.duty if a.duty is not None else 0.5 * (lo + hi)
                for freq in a.freqs:
                    r = _run_setting(env, policy, gait, freq, duty, a.duration, a.warmup, a.mass)
                    rows.append({"cmd": cmd, "gait": gait, "freq": freq, "duty": duty, **r})
                    print(f"cmd {cmd:.1f} {gait:6s} f {freq:4.2f} duty {duty:.2f}  v {r['mean_v']:4.2f} (peak {r['peak_v']:4.2f})  "
                          f"flight {r['flight_frac']:.2f}  strides/s {r['strides_per_s']:.2f}  cot {r['cot']:.3f}  "
                          f"lock {r['lock']:.2f}  falls {r['falls']}", flush=True)
        finally:
            env.close()
    _mark_picks(rows)
    cols = ["pick", "cmd", "gait", "freq", "duty", "mean_v", "peak_v", "flight_frac", "strides_per_s", "cot", "lock", "falls"]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({k: r[k] for k in cols} for r in rows)
    print(f"\n{'':2s}{'cmd':>4s} {'gait':6s} {'f':>5s} {'duty':>5s} {'v':>5s} {'peak':>5s} {'flight':>6s} {'str/s':>6s} {'cot':>6s} {'lock':>5s} {'falls':>5s}")
    for r in rows:
        print(f"{r['pick']:2s}{r['cmd']:4.1f} {r['gait']:6s} {r['freq']:5.2f} {r['duty']:5.2f} {r['mean_v']:5.2f} {r['peak_v']:5.2f} "
              f"{r['flight_frac']:6.2f} {r['strides_per_s']:6.2f} {r['cot']:6.3f} {r['lock']:5.2f} {r['falls']:5d}")
    ok, best = gate(rows)
    print(f"\n* = spec pick per command. Gate (some fall-free row with v > 4.65 and lock > 0.8): "
          f"{'PASS' if ok else 'not met'} ({best['gait']} f {best['freq']:.2f} cmd {best['cmd']:.1f}: "
          f"v {best['mean_v']:.2f} lock {best['lock']:.2f}). Wrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()

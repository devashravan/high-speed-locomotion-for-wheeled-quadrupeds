#!/usr/bin/env python3
"""TG teacher probe (spec 8): speed, lock, stride, duty, clamp and CoT per library cell x command x payload.

    python scripts/probe_tg_teacher.py --ckpt logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/model_<N>.pt
    python scripts/probe_tg_teacher.py --ckpt <smoke>/model_9.pt --rows trot --s 0.65 --h-s 0.04 0.06 \
        --cmds 5 --payloads 0 --num-envs 8 --duration 4
    XT_STAGE=5 python scripts/probe_tg_teacher.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 \
        --ckpt runs/p3_s5b/model_9799.pt --cmds 5 --payloads 0        # clock-free control row

The clock-conditioned teacher (privileged obs + gait clock) runs in mjlab, not sim2sim, on FLAT ground
with the training actuator delay, the forward command pinned, no pushes, no command resampling and
every env on the same library cell (row, f, s, h_s). Payload is the stage-5 payload event pinned to
0 or 10 kg of trunk mass (``alpha`` of the pseudo-inertia event, COM shift 0). A task without a gait
clock (the stage-5 control, 9799) is probed as a single clock-free setting per command.

Library v2.1 (f = 2.5 Hz everywhere): trot s in {0.65, 0.70}; bound s 0.65; gallop s in {0.70, 0.75};
h_s in {0.04, 0.06}. Gallop is only drawn at |vx| <= 5.0, so it is skipped (not run) at 5.5 / 6.0.
Rows outside the spec 3A subset are marked expected-fail (``feasible_at``): 5.5: trot 0.65-0.70 and
bound 0.65 feasible; 6.0: none.

Measured per row (after ``--warmup`` s): mean_v, peak_v (0.5 s mean), leg_strides_per_s (touchdowns/s
per leg, mean over legs), duty_meas (stance fraction per leg, mean), flight_frac (all four wheels
unloaded), lock (gait clock phase_lock_sum / cnt) and clamp (tg_clamp_frac_sum / cnt), both since the
warm-up, dp (mean |delta p| in m), cot, falls. ``pick`` (``*``) marks, per command and payload, the fastest fall-free
row and then the lowest CoT within 0.15 m/s of it. Written to
``analysis/probe_tg_teacher/<run>/summary.csv``.

Gate (relative): some fall-free row with mean_v > v_9799(cmd, payload) + 0.2 (a 9799 control row is
run through the same harness for every cmd x payload), lock >= 0.75, stride frequency within 0.3 Hz of f, duty
within 0.10 of 1 - s and clamp < 1 %.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import os
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import torch

os.environ.setdefault("XT_STAGE", "5")  # the control row builds the stage-5 task; the teacher task ignores it

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher"
CONTROL_TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3"
CONTROL_CKPT = "runs/p3_s5b/model_9799.pt"
MARGIN = 0.2  # m/s a teacher row must beat the 9799 control by
MIN_UNLOADED = 2  # control steps a wheel must be unloaded before a touchdown counts
ROBOT_MASS_KG = 22.9
TRUNK_MASS_KG = 7.312
SPEED_TOL = 0.15  # m/s: rows this close to the fastest compete on CoT
CONTACT_N = 10.0  # N, wheel loaded (same as the clock's contact_threshold)
DP_UNIT_M = 0.05  # one unit of the residual p block
PROBE_LOAD_CFG = {"actor": True, "iteration": False}
"""Actor weights only: ``iteration`` False is not a resume, so the runners restore neither the
curriculum / terrain state (``XTerraOnPolicyRunner.load``) nor the entropy switch
(``Dhav1wTGTeacherRunner.load``) into the play env."""
CLOCK_RATIOS = ("phase_lock", "tg_clamp_frac")


def ratio_since(metrics: dict, snap: dict | None, name: str) -> float:
    """``sum(<name>_sum - snap) / sum(<name>_cnt - snap)`` over envs: the clock's own episode
    accumulators since the warm-up snapshot (``snap`` None = since reset); 0 when nothing counted."""
    s, c = metrics[f"{name}_sum"], metrics[f"{name}_cnt"]
    if snap is not None:
        s, c = s - snap[f"{name}_sum"], c - snap[f"{name}_cnt"]
    n = float(c.sum())
    return float(s.sum()) / n if n > 0 else 0.0


# Library v2.1: (row, f, s) corners. h_s is crossed in.
LIBRARY = (
    ("trot", 2.5, 0.65), ("trot", 2.5, 0.70),
    ("bound", 2.5, 0.65),
    ("gallop", 2.5, 0.70), ("gallop", 2.5, 0.75),
)
H_S = (0.04, 0.06)
GALLOP_V_MAX = 5.0  # gallop is only drawn at |vx| <= this
# spec 3A feasible subset at 5.5 m/s (row, f, s); nothing is feasible at 6.0
FEASIBLE_5_5 = (("trot", 2.5, 0.65), ("trot", 2.5, 0.70), ("bound", 2.5, 0.65))


def feasible_at(row: str, f: float, s: float, v: float) -> bool:
    """False for cells the v2.1 model marks infeasible at command ``v`` (expected-fail rows)."""
    if row == "gallop" and v > GALLOP_V_MAX:
        return False
    if v > 5.5 + 1e-6:
        return False
    if v > 5.0 + 1e-6:
        return any(row == r and abs(f - ff) < 1e-6 and abs(s - ss) < 1e-6 for r, ff, ss in FEASIBLE_5_5)
    return True


def default_settings(cmds, rows=None, fs=None, ss=None, h_s=None) -> list[tuple]:
    """``(cmd, row, f, s, h_s)`` for every library cell x h_s at each command; gallop skipped above 5.0.
    ``rows`` / ``fs`` / ``ss`` filter the cells, ``h_s`` replaces the default lifts."""
    out = []
    for cmd in cmds:
        for row, f, s in LIBRARY:
            if row == "gallop" and cmd > GALLOP_V_MAX + 1e-6:
                continue
            if (rows and row not in rows) or (fs and not any(abs(f - x) < 1e-6 for x in fs)) \
                    or (ss and not any(abs(s - x) < 1e-6 for x in ss)):
                continue
            for h in (h_s or H_S):
                out.append((cmd, row, f, s, h))
    return out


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
    span_s = max((f.shape[0] - 1) * dt, 1e-6)

    def touchdowns(x: torch.Tensor) -> torch.Tensor:
        # onset after >= MIN_UNLOADED unloaded steps: a one-step contact chatter is not a stride
        m = MIN_UNLOADED
        if x.shape[0] <= m:
            return torch.zeros(x.shape[1:], device=x.device)
        quiet = torch.ones_like(x[m:])
        for j in range(1, m + 1):
            quiet &= ~x[m - j:-j]
        return (x[m:] & quiet).float().sum(dim=0)

    strides_per_s = float(touchdowns(f[..., :2].any(dim=-1)).mean() / span_s)  # front pair
    leg_on = touchdowns(f)  # [B, 4] touchdowns per leg
    leg_strides_per_s = float(leg_on.mean() / span_s)
    duty_meas = float(f.float().mean()) if f.numel() else 0.0
    p = float(power[k0:].float().mean())
    cot = p / (mass * 9.81 * mean_v) if mean_v > 0.1 else float("inf")
    return {
        "mean_v": mean_v,
        "peak_v": peak_v,
        "flight_frac": flight_frac,
        "strides_per_s": strides_per_s,
        "leg_strides_per_s": leg_strides_per_s,
        "duty_meas": duty_meas,
        "cot": cot,
        "falls": int(n_falls),
    }


def gate(
    rows: list[dict],
    control: dict,
    margin: float = MARGIN,
    lock_min: float = 0.75,
    f_tol: float = 0.3,
    duty_tol: float = 0.10,
    clamp_max: float = 0.01,
) -> tuple[bool, dict | None]:
    """Relative gate: SOME fall-free row faster than the 9799 control by ``margin`` (``control[(cmd,
    payload)]`` = control mean_v, same harness) whose gait is the clocked one: lock >= ``lock_min``,
    stride frequency within ``f_tol`` of f, duty within ``duty_tol`` of 1 - s, stance clamp fraction
    < ``clamp_max``. Returns (passed, best passing row, else the fastest row)."""
    def ok(r: dict) -> bool:
        return (r["falls"] == 0 and r["mean_v"] > control[(r["cmd"], r["payload"])] + margin
                and r["lock"] >= lock_min
                and abs(r["leg_strides_per_s"] - r["f"]) <= f_tol
                and abs(r["duty_meas"] - (1.0 - r["s"])) <= duty_tol
                and r["clamp"] < clamp_max)

    passing = [r for r in rows if ok(r)]
    if passing:
        return True, max(passing, key=lambda r: r["mean_v"])
    return False, (max(rows, key=lambda r: r["mean_v"]) if rows else None)


def _mark_picks(rows: list[dict]) -> None:
    for key in sorted({(r["payload"], r["cmd"]) for r in rows}):
        group = [r for r in rows if (r["payload"], r["cmd"]) == key]
        safe = [r for r in group if r["falls"] == 0] or group
        best_v = max(r["mean_v"] for r in safe)
        cands = [r for r in safe if r["mean_v"] >= best_v - SPEED_TOL]
        pick = min(cands, key=lambda r: r["cot"])
        for r in group:
            r["pick"] = "*" if r is pick else ""


def _build_cfg(task: str, cmd: float, payload_kg: float, num_envs: int, first: tuple,
               eval_contact: bool = False, delay: bool = True):
    """Play cfg: flat plane, training actuator delay, pinned twist, pinned payload.

    ``eval_contact``: the evaluator's contact parameters (condim-6 wheels with rolling friction,
    ``dhav1w_constants.EVAL_COLLISION``) instead of the training ones. ``delay`` False: no actuator
    delay, as in the evaluator."""
    from mjlab.tasks.registry import load_env_cfg

    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
        DHAV1W_ARTICULATION, DHAV1W_ARTICULATION_DELAYED,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import use_eval_contact

    if task == TASK:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import dhav1w_phase3_tg_teacher_env_cfg

        _, row, f, s, h = first
        cfg = dhav1w_phase3_tg_teacher_env_cfg(play=True, clock_mode="fixed", fixed=(row, f, s, h))
    else:
        cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=DHAV1W_ARTICULATION_DELAYED if delay else DHAV1W_ARTICULATION)
    if eval_contact:
        use_eval_contact(cfg)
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
    # payload: play mode drops the stage-5 `base_inertia` pseudo-inertia event, so re-add it from the
    # training cfg, pinned to +payload_kg of trunk mass (COM unshifted, fires at every reset).
    if payload_kg > 0.0:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import dhav1w_phase3_tg_teacher_env_cfg

        tmpl = dhav1w_phase3_tg_teacher_env_cfg(play=False).events["base_inertia"]
        alpha = 0.5 * math.log((TRUNK_MASS_KG + payload_kg) / TRUNK_MASS_KG)
        cfg.events["base_inertia"] = dataclasses.replace(
            tmpl, mode="reset", interval_range_s=None, is_global_time=False,
            params={**tmpl.params, "alpha_range": (alpha, alpha), "t1_range": (0.0, 0.0), "t2_range": (0.0, 0.0),
                    "t3_range": (0.0, 0.0), "zero_frac": 0.0, "fixed_zero": False})
    cfg.episode_length_s = 1.0e9
    return cfg


def _build(task: str, ckpt: Path, cmd: float, payload_kg: float, num_envs: int, device: str, first: tuple,
           eval_contact: bool = False, delay: bool = True):
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    cfg = _build_cfg(task, cmd, payload_kg, num_envs, first, eval_contact=eval_contact, delay=delay)
    agent_cfg = load_rl_cfg(task)
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(ckpt), load_cfg=dict(PROBE_LOAD_CFG), strict=True, map_location=device)
    return env, runner.get_inference_policy(device=device)


def _run_setting(env, policy, setting: tuple, duration: float, warmup: float, mass: float) -> dict:
    uenv = env.unwrapped
    _, row, f, s, h_s = setting
    clk = uenv.command_manager.get_term("gait_clock") if "gait_clock" in uenv.command_manager.active_terms else None
    tg = uenv.action_manager.get_term("tg") if "tg" in uenv.action_manager.active_terms else None
    robot = uenv.scene["robot"]
    contact = uenv.scene[clk.cfg.contact_sensor_name if clk is not None else "wheels_ground_contact"]
    tm = uenv.termination_manager
    fall_terms = [t for t in ("fell_over", "base_contact") if t in tm.active_terms]
    dt = float(uenv.step_dt)
    steps = int(round(duration / dt))
    vx, found, power, dps = [], [], [], []
    falls = 0
    k0 = min(int(round(warmup / dt)), max(steps - 1, 0))
    snap = None
    # set_fixed, reset and the rollout share ONE inference_mode block: mjlab's actuator delay buffer
    # raises on a reset outside it once a step ran inside it.
    with torch.inference_mode():
        if clk is not None:
            clk.set_fixed(row, f, s, h_s)
        uenv.reset()
        obs = env.get_observations()
        for k in range(steps):
            if clk is not None and k == k0:  # lock and clamp count from here (after the warm-up)
                snap = {f"{n}_{x}": clk.metrics[f"{n}_{x}"].clone() for n in CLOCK_RATIOS for x in ("sum", "cnt")}
            obs, _, _, _ = env.step(policy(obs))
            vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            found.append((contact.data.force.norm(dim=-1) > CONTACT_N).clone())
            power.append(torch.clamp(robot.data.qfrc_actuator * robot.data.joint_vel, min=0.0).sum(dim=1))
            if tg is not None:
                dps.append(tg.residual_action[:, 4:16].abs().mean() * DP_UNIT_M)
            falls += sum(int(tm.get_term(t).sum()) for t in fall_terms)
        # The clock's own accumulators (training convention: the lock of step k scores phi_k, the phase
        # the action was decoded from; lock_now() after env.step would score phi_{k+1}).
        lock = ratio_since(clk.metrics, snap, "phase_lock") if clk is not None else 0.0
        clamp = ratio_since(clk.metrics, snap, "tg_clamp_frac") if clk is not None else 0.0
    r = analyse(torch.stack(vx), torch.stack(found), torch.stack(power), dt, mass, warmup, n_falls=falls)
    r["lock"] = lock
    r["clamp"] = clamp
    r["dp"] = float(torch.stack(dps).mean()) if dps else 0.0
    return r


COLS = ["pick", "payload", "cmd", "row", "f", "s", "h_s", "expected_fail", "v_9799", "margin", "mean_v", "peak_v", "leg_strides_per_s",
        "duty_meas", "flight_frac", "lock", "clamp", "dp", "cot", "falls"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--control-ckpt", type=Path, default=Path(CONTROL_CKPT),
                    help="9799 control run through the same harness on the stage-5 task (default %(default)s)")
    ap.add_argument("--no-control", action="store_true", help="skip the control rows (no relative gate)")
    ap.add_argument("--rows", nargs="+", default=None, choices=["trot", "bound", "gallop"],
                    help="gait rows (default: all library rows)")
    ap.add_argument("--f", type=float, nargs="+", default=None, help="filter library f [Hz]")
    ap.add_argument("--s", type=float, nargs="+", default=None, help="filter library swing fraction")
    ap.add_argument("--h-s", type=float, nargs="+", default=None, help=f"swing lifts [m] (default {list(H_S)})")
    ap.add_argument("--cmds", type=float, nargs="+", default=[5.0, 5.5, 6.0])
    ap.add_argument("--payloads", type=float, nargs="+", default=[0.0, 10.0], help="payload [kg]")
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--mass", type=float, default=ROBOT_MASS_KG, help="robot mass for the CoT [kg] (payload added)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-contact", action="store_true",
                    help="evaluator's contact (condim-6 wheels, rolling friction) for every row, control included")
    ap.add_argument("--no-delay", action="store_true", help="no actuator delay (the evaluator has none)")
    ap.add_argument("--out", type=Path, default=None)
    return ap


def main() -> None:
    # mjlab prints a box-drawn observation table; a cp1252 console raised UnicodeEncodeError.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = build_parser().parse_args()
    if a.warmup >= a.duration:
        a.warmup = 0.5 * a.duration
    out = a.out or (REPO / "analysis" / "probe_tg_teacher" / a.ckpt.parent.name)
    out.mkdir(parents=True, exist_ok=True)

    clocked = a.task == TASK
    rows: list[dict] = []
    control: dict = {}

    def run(task, ckpt, payload, cmd, settings, is_control=False):
        env, policy = _build(task, ckpt, cmd, payload, a.num_envs, a.device, settings[0],
                             eval_contact=a.eval_contact, delay=not a.no_delay)
        try:
            for st in settings:
                r = _run_setting(env, policy, st, a.duration, a.warmup, a.mass + payload)
                _, row, f, s, h = st
                r.update(payload=payload, cmd=cmd, row=row, f=f, s=s, h_s=h, margin=MARGIN,
                         expected_fail=int(clocked and not is_control and not feasible_at(row, f, s, cmd)))
                tag = "CONTROL" if is_control else ""
                print(f"{tag:7s}pl {payload:4.1f} cmd {cmd:.1f} {row:6s} f {f:4.2f} s {s:4.2f} h {h:4.2f}"
                      f"{' [xfail]' if r['expected_fail'] else ''}  v {r['mean_v']:4.2f} (peak {r['peak_v']:4.2f})  "
                      f"str {r['leg_strides_per_s']:.2f} duty {r['duty_meas']:.2f} fl {r['flight_frac']:.2f} "
                      f"lock {r['lock']:.2f} clamp {r['clamp']:.3f} dp {r['dp']:.3f} cot {r['cot']:.3f} "
                      f"falls {r['falls']}", flush=True)
                yield r
        finally:
            env.close()

    none = lambda cmd: [(cmd, "none", float("nan"), float("nan"), float("nan"))]  # noqa: E731
    for payload in a.payloads:
        for cmd in a.cmds:
            if clocked:
                settings = default_settings([cmd], a.rows, a.f, a.s, a.h_s)
                if not settings:
                    continue
                if not a.no_control:
                    r = next(run(CONTROL_TASK, a.control_ckpt, payload, cmd, none(cmd), True))
                    control[(cmd, payload)] = r["mean_v"]
                for r in run(a.task, a.ckpt, payload, cmd, settings):
                    r["v_9799"] = control.get((cmd, payload), float("nan"))
                    rows.append(r)
            else:  # clock-free run (the control itself): one setting per command
                for r in run(a.task, a.ckpt, payload, cmd, none(cmd)):
                    r["v_9799"] = r["mean_v"]
                    rows.append(r)
    _mark_picks(rows)
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows({k: r[k] for k in COLS} for r in rows)
    print(f"\n* = pick per (payload, command). Wrote {out / 'summary.csv'}")
    if clocked and control:
        ok, best = gate(rows, control)
        print(f"Gate (fall-free, v > v_9799 + {MARGIN}, lock >= 0.75, stride +-0.3 Hz, duty +-0.10, clamp < 1 %): "
              + ("PASS" if ok else "not met")
              + (f" ({best['row']} s {best['s']:.2f} cmd {best['cmd']:.1f}: v {best['mean_v']:.2f} lock {best['lock']:.2f})"
                 if best else ""))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Payload steering test: does the policy hold a straight line under an
off-centre 10 kg payload, and does an explicit payload estimate matter?

Run 1 of the 20 Nov plan (repo ``docs/doc.md`` section 60; model:
``xterra_loco/mjlab/rl/payload_estimator.py``). In the task's play env on an
infinite flat plane, every env carries a fixed 10 kg payload (whole-robot COM
shift: none, y +7 cm, y -7 cm, corner +7 / +7 / +14 cm) and gets a straight
forward command from standing, with no heading control. For a payload-head
policy each case runs three ways, chosen per env:

* ``estimate``: the policy as trained (its own payload estimate);
* ``true``: the estimate replaced by the TRUE payload (what a perfect head gives);
* ``zero``: the estimate replaced by zero (the policy without the information).

Per case and source: mean yaw rate after the launch (settled, ``--settle-s``),
lateral distance from the start line and distance along it at the end, falls,
and (payload-head policies) the head's estimate against the truth.

How to read it (decided before the run):

* ``estimate`` ~ ``true`` ~ ``zero`` and |yaw rate| still ~0.2 rad/s: the
  policy cannot use the information: a gait (steering) problem;
* ``estimate`` and ``true`` clearly better than ``zero``: the information helps;
* only ``true`` better: the information helps, the head is not accurate enough.

A plain velocity-estimator policy (e.g. Robust3 1000) runs ``estimate`` only:
the baseline.

    python scripts/mjlab/payload_steer_test.py \\
        --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3PayloadHead-Dhav1w-Phase3 \\
        --checkpoint logs/.../model_1000.pt --out analysis/payload_steer/ph_1000 --device cuda:0
    python scripts/mjlab/payload_steer_test.py \\
        --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3-Dhav1w-Phase3 \\
        --checkpoint submission/final_weights.pt --out analysis/payload_steer/robust3_1000 --device cuda:0

Writes ``<out>/summary.md`` and ``<out>/results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

# Import xterra_loco from this repo (it is not an installed package), as train.py does.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mjlab.tasks  # noqa: F401, E402
import xterra_loco.mjlab.tasks  # noqa: F401, E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers import EventTermCfg  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

from xterra_loco.mjlab.rl.payload_estimator import (  # noqa: E402
    PAYLOAD_TARGET_SIGN,
    PayloadEstimatorMLPModel,
)
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr  # noqa: E402

POLICY_DT = 0.02
CASES = {  # name: (mass kg, whole-robot COM shift x, y, z in m)
    "none": (10.0, 0.0, 0.0, 0.0),
    "y+7": (10.0, 0.0, 0.07, 0.0),
    "y-7": (10.0, 0.0, -0.07, 0.0),
    "corner": (10.0, 0.07, 0.07, 0.14),
}
SOURCES = ("estimate", "true", "zero")
MASS_NORM, COM_NORM = 10.0, 0.07  # payload_estimator_label's normalisation


def _yaw(q: torch.Tensor) -> torch.Tensor:
    return torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def build_env_cfg(task: str, n_envs: int, table: list[tuple[float, float, float, float]], speed: float,
                  duration_s: float):
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = n_envs
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.episode_length_s = duration_s + 5.0
    # One fixed payload per env; no other trunk-mass event.
    for name in [k for k, e in cfg.events.items()
                 if e.func in (xdr.payload_whole_body_com, xdr.lane_payload, xdr.pseudo_inertia_with_zero_frac)]:
        del cfg.events[name]
    cfg.events["payload"] = EventTermCfg(
        func=xdr.payload_per_env_table, mode="reset",
        params={"table": tuple(table), "asset_cfg": SceneEntityCfg("robot", body_names=("base",))},
    )
    # A straight forward command from standing, for the whole run.
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (speed, speed)
    tw.ranges.lin_vel_y = (0.0, 0.0)
    tw.ranges.ang_vel_z = (0.0, 0.0)
    tw.ranges.heading = None
    tw.heading_command = False
    for attr, val in (("rel_heading_envs", 0.0), ("rel_world_envs", 0.0), ("rel_forward_envs", 1.0),
                      ("rel_standing_envs", 0.0), ("rel_atcap_envs", 0.0), ("rel_dash_envs", 0.0),
                      ("rel_step_envs", 0.0), ("rel_probe_envs", 0.0), ("rel_lowspeed_envs", 0.0)):
        if hasattr(tw, attr):
            setattr(tw, attr, val)
    tw.resampling_time_range = (1.0e6, 1.0e6)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--checkpoint", required=True, help="model_<N>.pt (state dict checkpoint, not _jit)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--speed", type=float, default=7.5, help="forward command, m/s (the deploy limit)")
    ap.add_argument("--duration-s", type=float, default=20.0)
    ap.add_argument("--settle-s", type=float, default=5.0, help="yaw rate is averaged after this time")
    ap.add_argument("--reps", type=int, default=4, help="envs per case and source")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = a.device
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [c.strip() for c in a.cases.split(",") if c.strip()]
    for c in cases:
        if c not in CASES:
            raise SystemExit(f"unknown case {c!r}; choose from {list(CASES)}")

    # Is it a payload-head policy? (decides the sources before the env is sized)
    rl_cfg = load_rl_cfg(a.task)
    has_head = "payload_estimator" in str(rl_cfg.actor.class_name)
    sources = list(SOURCES) if has_head else ["estimate"]
    layout = [(c, s, r) for c in cases for s in sources for r in range(a.reps)]
    n = len(layout)
    table = [CASES[c] for c, _, _ in layout]

    env_cfg = build_env_cfg(a.task, n, table, a.speed, a.duration_s)
    env_cfg.seed = a.seed
    uw = ManagerBasedRlEnv(cfg=env_cfg, device=dev, render_mode=None)
    env = RslRlVecEnvWrapper(uw, clip_actions=rl_cfg.clip_actions)
    runner = load_runner_cls(a.task)(env, asdict(rl_cfg), device=dev)
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    if has_head and not isinstance(policy, PayloadEstimatorMLPModel):
        raise SystemExit(f"expected a PayloadEstimatorMLPModel, got {type(policy).__name__}")

    src = torch.tensor([SOURCES.index(s) for _, s, _ in layout], device=dev)
    state: dict[str, torch.Tensor] = {}
    est_log = torch.zeros(n, 3, device=dev)
    if has_head:
        sign = torch.tensor(PAYLOAD_TARGET_SIGN, device=dev)
        orig_estimate = policy.estimate

        def patched_estimate(x: torch.Tensor) -> torch.Tensor:
            e = orig_estimate(x)
            if e.shape[0] not in (n, 2 * n):
                return e
            k = e.shape[0] // n
            true = state["true"] if k == 1 else torch.cat([state["true"], state["true"] * sign], 0)
            s_full = src if k == 1 else torch.cat([src, src], 0)
            p_est = e[:, 3:]
            state["est"] = p_est[:n].detach()
            p = torch.where((s_full == 1).unsqueeze(-1), true,
                            torch.where((s_full == 2).unsqueeze(-1), torch.zeros_like(p_est), p_est))
            return torch.cat([e[:, :3], p], -1)

        policy.estimate = patched_estimate

    robot = uw.scene["robot"]
    obs = env.get_observations()
    p0 = robot.data.root_link_pos_w[:, :2].clone()
    yaw0 = _yaw(robot.data.root_link_quat_w).clone()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    last_pos = p0.clone()
    wz_sum = torch.zeros(n, device=dev)
    wz_cnt = torch.zeros(n, device=dev)
    vx_sum = torch.zeros(n, device=dev)
    est_cnt = 0
    steps = int(round(a.duration_s / POLICY_DT))
    settle = int(round(a.settle_s / POLICY_DT))
    t0 = time.time()
    for step in range(steps):
        if has_head:
            state["true"] = obs["estimator_target"][:, 3:6]
        with torch.no_grad():
            act = policy(obs)
        obs, _, dones, _ = env.step(act)
        alive &= ~dones.bool()  # a reset ends the run for that env (fall)
        pos = robot.data.root_link_pos_w[:, :2]
        last_pos = torch.where(alive.unsqueeze(-1), pos, last_pos)
        if step >= settle:
            m = alive.float()
            wz_sum += robot.data.root_link_ang_vel_b[:, 2] * m
            vx_sum += robot.data.root_link_lin_vel_b[:, 0] * m
            wz_cnt += m
            if has_head and "est" in state:
                est_log += state["est"]
                est_cnt += 1

    d = last_pos - p0
    c, s = torch.cos(yaw0), torch.sin(yaw0)
    along = c * d[:, 0] + s * d[:, 1]
    lateral = -s * d[:, 0] + c * d[:, 1]
    wz = wz_sum / wz_cnt.clamp(min=1)
    vx = vx_sum / wz_cnt.clamp(min=1)
    est = est_log / max(est_cnt, 1)
    true_norm = torch.tensor([[t[0] / MASS_NORM, t[1] / COM_NORM, t[2] / COM_NORM] for t in table], device=dev)

    rows = []
    for c_name in cases:
        for s_name in sources:
            idx = torch.tensor([i for i, (cc, ss, _) in enumerate(layout) if cc == c_name and ss == s_name], device=dev)
            row = {
                "case": c_name, "source": s_name, "envs": int(idx.numel()),
                "falls": int((~alive[idx]).sum()),
                "yaw_rate_mean": float(wz[idx].mean()), "yaw_rate_abs_max": float(wz[idx].abs().max()),
                "lateral_end_abs_mean_m": float(lateral[idx].abs().mean()),
                "along_end_mean_m": float(along[idx].mean()),
                "vx_settled_mean": float(vx[idx].mean()),
            }
            if has_head:
                row["est_mass_kg"] = float(est[idx, 0].mean() * MASS_NORM)
                row["est_com_x_cm"] = float(est[idx, 1].mean() * COM_NORM * 100)
                row["est_com_y_cm"] = float(est[idx, 2].mean() * COM_NORM * 100)
                row["true_mass_kg"] = float(true_norm[idx, 0].mean() * MASS_NORM)
                row["true_com_y_cm"] = float(true_norm[idx, 2].mean() * COM_NORM * 100)
            rows.append(row)

    res = {"task": a.task, "checkpoint": a.checkpoint, "speed": a.speed, "duration_s": a.duration_s,
           "settle_s": a.settle_s, "reps": a.reps, "payload_head": has_head, "rows": rows,
           "wall_s": time.time() - t0}
    (out / "results.json").write_text(json.dumps(res, indent=2))

    L = [f"# Payload steering test: `{a.checkpoint}`", "",
         f"Task `{a.task}`; flat plane; 10 kg, whole-robot COM shift per case; straight {a.speed} m/s from "
         f"standing, no heading control; {a.duration_s:.0f} s; yaw rate averaged after {a.settle_s:.0f} s; "
         f"{a.reps} envs per row.", "",
         "| case | source | falls | yaw rate [rad/s] | max abs yaw rate | lateral at end [m] | along [m] | vx settled |"
         + (" est mass [kg] | est COM y [cm] | true COM y [cm] |" if has_head else ""),
         "|---|---|---|---|---|---|---|---|" + ("---|---|---|" if has_head else "")]
    for r in rows:
        line = (f"| {r['case']} | {r['source']} | {r['falls']}/{r['envs']} | {r['yaw_rate_mean']:+.3f} | "
                f"{r['yaw_rate_abs_max']:.3f} | {r['lateral_end_abs_mean_m']:.1f} | {r['along_end_mean_m']:.1f} | "
                f"{r['vx_settled_mean']:.2f} |")
        if has_head:
            line += f" {r['est_mass_kg']:.1f} | {r['est_com_y_cm']:+.1f} | {r['true_com_y_cm']:+.1f} |"
        L.append(line)
    L += ["", "Pass (Run 1): |yaw rate| < 0.05 rad/s on the y +-7 and corner cases with the policy's own estimate. "
          "Diagnosis: compare estimate / true / zero (module docstring)."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    env.close()
    if not all(math.isfinite(r["yaw_rate_mean"]) for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()

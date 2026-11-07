#!/usr/bin/env python3
"""TG student acceptance (spec 8): the blind student against the clocked teacher on the pinned row.

    python scripts/student_gait_acceptance.py \
        --student logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_student/model_1499.pt \
        --teacher logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/model_4999.pt --gait bound,2.5,0.65,0.05
    python scripts/student_gait_acceptance.py --student <smoke>/model_9.pt --teacher <smoke>/model_9.pt \
        --cmds 5.0 --payloads 0 --num-envs 8 --duration 4 --warmup 2          # smoke (numbers meaningless)

Both policies run in mjlab on FLAT ground with the training actuator delay, the forward command pinned, no
pushes and the gait clock fixed to ``--gait`` (the probe's harness, ``probe_tg_teacher._build_cfg``). The
student does not observe the clock, so its raw lock against the env clock reads ~0.55 for a perfect runner.
It is scored with the offset-aligned lock instead (spec 8, review S14): per env, with the measured stride
frequency f_hat and phi_ref(t) = frac(f_hat t + delta), lock_aligned = max over delta in {0, 0.01, ..}
of mean_t mean_legs[(F_i > 10 N) == planned_stance_i(phi_ref)], planned stance iff
frac(phi_ref + offset_i) < 1 - s.

Criteria (per command x payload, student vs teacher), then transitions on the student:
  speed >= teacher - 0.2 | stride within 0.3 Hz of the teacher | duty +-0.10 | flight +-0.10 |
  lock_aligned >= 0.75 | pair offset (RL - FL touchdown gap, in cycles) within 0.10 of the row's |
  0 falls in the transitions 0->5, 5->0, 5->3 m/s | no stepping (a wheel lifting > 2 cm) in a 10 s
  zero-command hold. Settle time (to within 10 % of the command, at least 0.2 m/s) is reported.

The touchdown gap RL - FL of a row is -(offset_RL - offset_FL) mod 1: a leg lands when
frac(phase + offset) wraps, so a larger offset lands EARLIER. Bound and trot read 0.5 either way.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import warnings
from dataclasses import asdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from probe_tg_teacher import CONTACT_N, MIN_UNLOADED, analyse  # noqa: E402  (sets XT_STAGE=5)

STUDENT_TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Student"
TEACHER_TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher"
STUDENT_RL_TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3"  # the student is the stage-5 actor
LIFT_M = 0.02  # a wheel rising more than this above its own resting height in the hold = stepping
SETTLE_TOL = 0.10
SETTLE_MIN_TOL = 0.2  # m/s, floor of the settle band (0 command)
SETTLE_HOLD_S = 0.5

# acceptance tolerances
SPEED_MARGIN, F_TOL, DUTY_TOL, FLIGHT_TOL, LOCK_MIN, OFFSET_TOL = 0.2, 0.3, 0.10, 0.10, 0.75, 0.10


# ---------------------------------------------------------------- pure metrics

def touchdown_times(contact: torch.Tensor, dt: float) -> torch.Tensor:
    """Debounced touchdown times [s]. ``contact [T, B, 4]`` bool -> ``[B, 4, K]``, NaN padded.
    A touchdown is a loaded step after >= MIN_UNLOADED unloaded steps (as in the probe)."""
    T, B, L = contact.shape
    m = MIN_UNLOADED
    if T <= m:
        return torch.full((B, L, 1), float("nan"))
    quiet = torch.ones_like(contact[m:])
    for j in range(1, m + 1):
        quiet &= ~contact[m - j:-j]
    onset = (contact[m:] & quiet).permute(1, 2, 0)  # [B, 4, T-m]
    idx = torch.arange(m, T, dtype=torch.float32, device=contact.device) * dt
    times = torch.where(onset, idx, torch.full_like(idx, float("inf")).expand_as(onset))
    times, _ = times.sort(dim=-1)
    k = max(int(onset.sum(dim=-1).max()), 1)
    times = times[..., :k]
    return torch.where(torch.isinf(times), torch.full_like(times, float("nan")), times)


def stride_freq(td: torch.Tensor, span_s: float) -> torch.Tensor:
    """Stride frequency per env ``[B]``: per leg (N - 1) / (t_last - t_first) over the debounced touchdowns
    (not quantised by the window length), median over the legs that landed at least twice; falls back to
    N / span_s when no leg has two touchdowns."""
    n = (~torch.isnan(td)).float().sum(dim=-1)  # [B, 4]
    first = torch.nan_to_num(td, nan=float("inf")).min(dim=-1).values
    last = torch.nan_to_num(td, nan=float("-inf")).max(dim=-1).values
    ok = n >= 2
    f_leg = torch.where(ok, (n - 1) / (last - first).clamp(min=1e-6), torch.full_like(n, float("nan")))
    f = torch.nanmedian(f_leg, dim=-1).values
    fallback = n.mean(dim=-1) / max(span_s, 1e-6)
    return torch.where(torch.isnan(f), fallback, f)


F_SEARCH_HZ, F_SEARCH_N = 0.15, 7


def aligned_lock(contact: torch.Tensor, f_hat: torch.Tensor, offsets, s: float, dt: float,
                 n_delta: int = 100) -> torch.Tensor:
    """Offset-aligned lock ``[B]`` (spec 8). ``contact [T, B, 4]`` bool, ``f_hat [B]`` Hz. The maximum is
    taken jointly over the phase offset delta and a small frequency grid f_hat +- F_SEARCH_HZ (a
    frequency error of 0.1 Hz drifts the reference by half a cycle over 5 s)."""
    T, B, _ = contact.shape
    dev = contact.device
    t = torch.arange(T, device=dev, dtype=torch.float64) * dt
    delta = torch.arange(n_delta, device=dev, dtype=torch.float64) / n_delta
    off = torch.as_tensor(offsets, device=dev, dtype=torch.float64)
    best = torch.zeros(B, device=dev)
    for df in torch.linspace(-F_SEARCH_HZ, F_SEARCH_HZ, F_SEARCH_N).tolist():
        f = (f_hat.to(dev).double() + df).clamp(min=0.0)
        phi = (f[None, :, None] * t[:, None, None] + delta[None, None, :]).remainder(1.0)
        planned = (phi[..., None] + off).remainder(1.0) < (1.0 - s)  # [T, B, D, 4]
        match = (planned == contact[:, :, None, :]).float().mean(dim=(0, 3))  # [B, D]
        best = torch.maximum(best, match.max(dim=-1).values)
    return best


def circ_mean(x: torch.Tensor) -> float:
    """Circular mean of values in cycles, in [0, 1); NaN for an empty input."""
    if x.numel() == 0:
        return float("nan")
    ang = 2.0 * torch.pi * x
    return float((torch.atan2(torch.sin(ang).mean(), torch.cos(ang).mean()) / (2.0 * torch.pi)).remainder(1.0))


def pair_offset(td: torch.Tensor, f_hat: torch.Tensor) -> torch.Tensor:
    """Hind-minus-front touchdown gap in cycles, ``[B]`` in [0, 1): ((t_td,RL - t_td,FL) f_hat) mod 1, the RL
    touchdown following each FL touchdown, circular mean over strides. NaN if a leg never lands."""
    out = torch.full((td.shape[0],), float("nan"))
    for b in range(td.shape[0]):
        fl = td[b, 0][~torch.isnan(td[b, 0])]
        rl = td[b, 2][~torch.isnan(td[b, 2])]
        if fl.numel() == 0 or rl.numel() == 0:
            continue
        j = torch.searchsorted(rl, fl)
        ok = j < rl.numel()
        if not bool(ok.any()):
            continue
        out[b] = circ_mean(((rl[j[ok]] - fl[ok]) * f_hat[b]).remainder(1.0))
    return out


def circ_dist(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def settle_time(vx: torch.Tensor, cmd: float, dt: float) -> torch.Tensor:
    """Seconds after the step until |vx - cmd| stays within the band for SETTLE_HOLD_S: ``[B]`` (inf = never).
    ``vx [T, B]`` starts at the step."""
    tol = max(SETTLE_TOL * abs(cmd), SETTLE_MIN_TOL)
    ok = ((vx - cmd).abs() <= tol).float()
    k = max(1, int(round(SETTLE_HOLD_S / dt)))
    if ok.shape[0] < k:
        return torch.full((ok.shape[1],), float("inf"))
    run = torch.nn.functional.avg_pool1d(ok.T.unsqueeze(1), k, stride=1).squeeze(1) > 0.999  # [B, T-k+1]
    t = run.float().argmax(dim=1).float() * dt
    return torch.where(run.any(dim=1), t, torch.full_like(t, float("inf")))


# ---------------------------------------------------------------- harness

def _build_student(ckpt: Path, cmd: float, payload: float, num_envs: int, device: str, first: tuple):
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    from probe_tg_teacher import _build_cfg

    cfg = _build_cfg(STUDENT_TASK, cmd, payload, num_envs, first)
    agent_cfg = load_rl_cfg(STUDENT_RL_TASK)
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(STUDENT_RL_TASK) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    sd = ck.get("student_state_dict") or ck.get("actor_state_dict")
    if sd is None:
        raise SystemExit(f"{ckpt}: neither student_state_dict nor actor_state_dict")
    with tempfile.TemporaryDirectory() as d:  # the student IS the stage-5 actor: load it as one
        tmp = Path(d) / "student_as_actor.pt"
        torch.save({"actor_state_dict": sd, "infos": None}, tmp)
        runner.load(str(tmp), load_cfg={"actor": True, "iteration": False}, strict=True, map_location=device)
    return env, runner.get_inference_policy(device=device)


def _build_teacher(ckpt: Path, cmd: float, payload: float, num_envs: int, device: str, first: tuple):
    from probe_tg_teacher import _build
    return _build(TEACHER_TASK, ckpt, cmd, payload, num_envs, device, first)


def _wheel_ids(robot) -> list[int]:
    ids = {n.split("_")[0]: i for i, n in enumerate(robot.body_names) if "wheel" in n.lower()}
    return [ids[k] for k in ("FL", "FR", "RL", "RR") if k in ids]


def fall_term_names(active_terms) -> list[str]:
    """The termination terms that count as a fall. Raises if there are none: counting would silently read 0."""
    terms = [t for t in ("fell_over", "base_contact") if t in active_terms]
    if not terms:
        raise RuntimeError("no fall termination (fell_over / base_contact) is active in this env: "
                           f"falls cannot be counted (active: {list(active_terms)})")
    return terms


def _rollout(env, policy, gait: tuple, steps: int, schedule: dict[int, float] | None = None) -> dict:
    """Reset, pin the clock to ``gait`` and run ``steps`` control steps. ``schedule`` maps a step index to a
    new forward command applied before that step. Returns vx [T,B], found [T,B,4], wheel_z [T,B,4], falls."""
    uenv = env.unwrapped
    row, f, s, h_s = gait
    clk = uenv.command_manager.get_term("gait_clock")
    twist = uenv.command_manager.get_term("twist")
    robot = uenv.scene["robot"]
    contact = uenv.scene[clk.cfg.contact_sensor_name]
    tm = uenv.termination_manager
    fall_terms = fall_term_names(tm.active_terms)
    wids = _wheel_ids(robot)
    vx, found, wz = [], [], []
    falls = 0
    with torch.inference_mode():  # set_fixed, reset and the rollout share one block (actuator delay buffer)
        clk.set_fixed(row, f, s, h_s)
        uenv.reset()
        obs = env.get_observations()
        for k in range(steps):
            if schedule and k in schedule:
                twist.vel_command_b[:, 0] = schedule[k]
                if hasattr(twist, "vel_command_w"):
                    twist.vel_command_w[:, 0] = schedule[k]
            obs, _, _, _ = env.step(policy(obs))
            vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            found.append((contact.data.force.norm(dim=-1) > CONTACT_N).clone())
            if wids:
                wz.append(robot.data.body_link_pos_w[:, wids, 2].clone())
            falls += sum(int(tm.get_term(t).sum()) for t in fall_terms)
    return {"vx": torch.stack(vx).cpu(), "found": torch.stack(found).cpu(),
            "wheel_z": torch.stack(wz).cpu() if wz else None, "falls": falls, "dt": float(uenv.step_dt)}


def cell_metrics(r: dict, offsets, s: float, warmup: float) -> dict:
    dt = r["dt"]
    a = analyse(r["vx"], r["found"], torch.zeros_like(r["vx"]), dt, 1.0, warmup, n_falls=r["falls"])
    k0 = min(int(round(warmup / dt)), max(r["vx"].shape[0] - 1, 0))
    found = r["found"][k0:]
    td = touchdown_times(found, dt)
    f_hat = stride_freq(td, (found.shape[0] - 1) * dt)
    lock = aligned_lock(found, f_hat, offsets, s, dt)
    off = pair_offset(td, f_hat)
    return {"v": a["mean_v"], "stride": a["leg_strides_per_s"], "duty": a["duty_meas"],
            "flight": a["flight_frac"], "lock_al": float(lock.mean()),
            "pair": circ_mean(off[~torch.isnan(off)]), "falls": a["falls"]}


def run_transitions(env, policy, gait) -> list[dict]:
    """0->5, 5->0, 5->3 on the student; then the 10 s zero-command hold."""
    dt = float(env.unwrapped.step_dt)
    out = []
    for c0, c1 in ((0.0, 5.0), (5.0, 0.0), (5.0, 3.0)):
        pre = int(round((2.0 if c0 == 0.0 else 6.0) / dt))
        post = int(round(8.0 / dt))
        r = _rollout(env, policy, gait, pre + post, {0: c0, pre: c1})
        st = settle_time(r["vx"][pre:], c1, dt)
        fin = st[torch.isfinite(st)]
        out.append({"name": f"{c0:g}->{c1:g}", "falls": r["falls"],
                    "settle_s": float(fin.median()) if fin.numel() else float("inf"),
                    "settled_frac": float(torch.isfinite(st).float().mean())})
        print(f"transition {out[-1]['name']:>5s}: falls {r['falls']} settle {out[-1]['settle_s']:.2f} s "
              f"({out[-1]['settled_frac'] * 100:.0f} % of envs settled)", flush=True)
    r = _rollout(env, policy, gait, int(round(10.0 / dt)), {0: 0.0})
    lift = float("nan")
    if r["wheel_z"] is not None:
        z = r["wheel_z"][int(round(2.0 / dt)):]  # [T, B, 4], after 2 s
        lift = float((z.max(dim=0).values - z.min(dim=0).values).max())
    stepping = (lift > LIFT_M) if lift == lift else bool((~r["found"].all(dim=-1)).float().mean() > 0.02)
    out.append({"name": "hold", "falls": r["falls"], "lift_m": lift, "stepping": stepping})
    print(f"hold 10 s: falls {r['falls']} max wheel lift {lift * 100:.1f} cm -> "
          f"{'STEPPING' if stepping else 'still'}", flush=True)
    return out


def evaluate(st: dict, te: dict, row_offsets) -> dict[str, bool]:
    """The per-cell criteria. ``st`` / ``te``: cell_metrics of student / teacher."""
    want = (row_offsets[0] - row_offsets[2]) % 1.0  # touchdown gap RL - FL
    return {
        "speed": st["v"] >= te["v"] - SPEED_MARGIN,
        "stride": abs(st["stride"] - te["stride"]) <= F_TOL,
        "duty": abs(st["duty"] - te["duty"]) <= DUTY_TOL,
        "flight": abs(st["flight"] - te["flight"]) <= FLIGHT_TOL,
        "lock": st["lock_al"] >= LOCK_MIN,
        "pair": st["pair"] == st["pair"] and circ_dist(st["pair"], want) <= OFFSET_TOL,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--gait", default="bound,2.5,0.65,0.05", help="row,f,s,h_s")
    ap.add_argument("--cmds", type=float, nargs="+", default=[5.0, 5.5])
    ap.add_argument("--payloads", type=float, nargs="+", default=[0.0, 10.0])
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = build_parser().parse_args()
    if a.warmup >= a.duration:
        a.warmup = 0.5 * a.duration
    os.environ["XT_STUDENT_GAIT"] = a.gait  # read when the student task registers
    p = a.gait.split(",")
    gait = (p[0], float(p[1]), float(p[2]), float(p[3]))
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import GAIT_TABLE
    offsets = GAIT_TABLE[gait[0]].offsets

    rows, ok_all = [], True
    for payload in a.payloads:
        for cmd in a.cmds:
            res = {}
            for who, build, ck in (("student", _build_student, a.student), ("teacher", _build_teacher, a.teacher)):
                env, policy = build(ck, cmd, payload, a.num_envs, a.device, (cmd, *gait))
                try:
                    r = _rollout(env, policy, gait, int(round(a.duration / float(env.unwrapped.step_dt))))
                finally:
                    env.close()
                res[who] = cell_metrics(r, offsets, gait[2], a.warmup)
            crit = evaluate(res["student"], res["teacher"], offsets)
            rows.append((payload, cmd, res, crit))
            ok_all &= all(crit.values())

    print(f"\nAcceptance, gait {a.gait}, offsets {offsets}, {a.num_envs} envs, {a.duration:g} s (warmup {a.warmup:g} s)")
    print(f"{'pl':>4s} {'cmd':>4s} {'who':>8s} {'v':>5s} {'stride':>6s} {'duty':>5s} {'flight':>6s} "
          f"{'lock_al':>7s} {'pair':>5s} {'falls':>5s}  criteria")
    for payload, cmd, res, crit in rows:
        for who in ("teacher", "student"):
            m = res[who]
            tail = ("  " + " ".join(f"{k}:{'ok' if v else 'FAIL'}" for k, v in crit.items())) if who == "student" else ""
            print(f"{payload:4.0f} {cmd:4.1f} {who:>8s} {m['v']:5.2f} {m['stride']:6.2f} {m['duty']:5.2f} "
                  f"{m['flight']:6.2f} {m['lock_al']:7.2f} {m['pair']:5.2f} {m['falls']:5d}{tail}")

    env, policy = _build_student(a.student, 0.0, 0.0, a.num_envs, a.device, (0.0, *gait))
    try:
        trans = run_transitions(env, policy, gait)
    finally:
        env.close()
    t_ok = all(t["falls"] == 0 for t in trans) and not trans[-1]["stepping"]
    ok_all &= t_ok
    print(f"\nTransitions: falls {sum(t['falls'] for t in trans)} (need 0), hold stepping "
          f"{trans[-1]['stepping']} (need False) -> {'ok' if t_ok else 'FAIL'}")
    print("ACCEPTANCE: " + ("PASS" if ok_all else "FAIL"))


if __name__ == "__main__":
    main()

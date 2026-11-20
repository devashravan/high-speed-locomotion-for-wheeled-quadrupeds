"""How much of each motor's torque, speed and power a policy uses, in MuJoCo through the leaderboard harness.

    python scripts/motor_usage_dhav1w.py --policy logs/.../model_700_jit.pt --label s2_700
    python scripts/motor_usage_dhav1w.py --policy ... --v 7 8 --payload 10

Rollouts run through ``leaderboard_eval_dhav1w.run`` unchanged (same loader,
observation builder, DC-motor clip from ``deploy.yaml``, PD gains, latency
model and fall rule). A physics-rate hook on ``mujoco.mj_step`` records, for
all 16 joints, the joint speed and the torque actually applied
(``qfrc_actuator``), plus wheel ground contact.

Each run is a 100 m dash from standing at a forward command ``v``. Two windows:

* ``steady``: from 1 s after vx first reaches 95 % of the cruise speed
  (98th percentile of vx) to the end;
* ``launch``: from the go signal until vx first reaches 90 % of cruise.

Per motor group (hip, thigh, calf, wheel; leg groups also split into stance =
own wheel on the ground and swing), averaged over the four legs:

* speed: mean and 95th percentile of |omega| / no-load speed, and the share of
  time above 90 % of no-load (the reserve line the speed probe penalises);
* torque: mean and 95th percentile of |tau| / stall torque;
* on the curve: share of time the applied torque sits on the torque-speed
  limit (the motor gives everything it has at that speed);
* power: mean positive mechanical power (motor driving), mean negative
  (motor braking), 95th percentile of positive power, all in W and as a share
  of the motor's peak power (stall torque x no-load speed / 4).

Robot totals: positive power of all 16 motors and the mechanical cost of
transport P+ / (m g v).

Writes ``analysis/motor_usage/<label>/usage.json`` and ``usage.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import leaderboard_eval_dhav1w as lb  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

GROUPS = ("hip", "thigh", "calf", "wheel")
LEGS = ("FL", "FR", "RL", "RR")
MASS_KG = 22.914
G = 9.81


def _group(name: str) -> str:
    for g in GROUPS:
        if f"_{g}_joint" in name:
            return g
    raise ValueError(name)


class _Recorder:
    """Physics-rate log: time, base vx, wheel contact, joint speed and applied torque (policy joint order)."""

    def __init__(self):
        self.model = None
        self.rows: list[np.ndarray] = []

    def _bind(self, model):
        self.model = model
        n = lambda t, s: mujoco.mj_name2id(model, t, s)  # noqa: E731
        self.base = n(mujoco.mjtObj.mjOBJ_BODY, "base")
        self.dof = np.array([int(model.jnt_dofadr[n(mujoco.mjtObj.mjOBJ_JOINT, j)])
                             for j in drv.POLICY_JOINT_NAMES])
        self.geom_to_wheel = {n(mujoco.mjtObj.mjOBJ_GEOM, g): i for i, g in enumerate(drv.FOOT_GEOM_NAMES)}
        self.rows = []

    def __call__(self, model, data):
        if model is not self.model:
            self._bind(model)
        rot = drv._rot_from_quat(data.xquat[self.base])
        vx = float(drv.root_link_lin_vel_b(data, self.base, rot)[0])
        con = np.zeros(4)
        for c in range(data.ncon):
            ct = data.contact[c]
            for g, other in ((ct.geom1, ct.geom2), (ct.geom2, ct.geom1)):
                i = self.geom_to_wheel.get(int(g))
                if i is not None and model.geom_bodyid[other] == 0:
                    con[i] = 1.0
        self.rows.append(np.concatenate(([data.time, vx], con, data.qvel[self.dof], data.qfrc_actuator[self.dof])))

    def frame(self) -> dict:
        a = np.asarray(self.rows)
        nj = len(drv.POLICY_JOINT_NAMES)
        return {"t": a[:, 0], "vx": a[:, 1], "con": a[:, 2:6], "dq": a[:, 6:6 + nj], "tau": a[:, 6 + nj:6 + 2 * nj]}


class _MujocoProxy:
    """``mujoco`` module stand-in whose ``mj_step`` also calls the recorder."""

    def __init__(self, rec: _Recorder):
        self._rec = rec

    def __getattr__(self, name):
        return getattr(mujoco, name)

    def mj_step(self, model, data, *a, **k):
        mujoco.mj_step(model, data, *a, **k)
        self._rec(model, data)


def _limits(act, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised ``ActuatorModel.limits`` over time: (lo, hi), each (T, 16)."""
    eff = act.effort[None, :]
    hi = np.broadcast_to(eff, dq.shape).copy()
    lo = -hi
    a = act.active
    if a.any():
        v = np.clip(dq[:, a], -act.v_corner[a], act.v_corner[a])
        hi[:, a] = np.minimum(act.sat[a] * (1.0 - v / act.v_nl[a]), act.effort[a])
        lo[:, a] = np.maximum(act.sat[a] * (-1.0 - v / act.v_nl[a]), -act.effort[a])
    return lo, hi


def usage(F: dict, act, win: np.ndarray) -> dict:
    names = list(drv.POLICY_JOINT_NAMES)
    dq, tau = F["dq"][win], F["tau"][win]
    con = F["con"][win]
    lo, hi = _limits(act, dq)
    sat, vnl = act.sat, act.v_nl
    p_peak = sat * vnl / 4.0
    pw = tau * dq
    on_curve = (tau >= hi - 0.02 * sat) | (tau <= lo + 0.02 * sat)
    out = {}
    for g in GROUPS:
        cols = [i for i, n in enumerate(names) if _group(n) == g]
        leg_of = [LEGS.index(names[i][:2]) for i in cols]
        phases = {"all": np.ones((dq.shape[0], len(cols)), bool)}
        if g != "wheel":
            st = con[:, leg_of] > 0.5
            phases["stance"], phases["swing"] = st, ~st
        res = {"stall_Nm": float(sat[cols[0]]), "no_load_rad_s": float(vnl[cols[0]]),
               "peak_power_W": float(p_peak[cols[0]])}
        for ph, m in phases.items():
            if not m.any():
                continue
            w = np.abs(dq[:, cols]) / vnl[cols]
            t = np.abs(tau[:, cols]) / sat[cols]
            p = pw[:, cols]
            res[ph] = {
                "share_of_time": float(m.mean()),
                "speed_mean": float(w[m].mean()), "speed_p95": float(np.percentile(w[m], 95)),
                "above_90pct_speed": float((w[m] > 0.9).mean()),
                "torque_mean": float(t[m].mean()), "torque_p95": float(np.percentile(t[m], 95)),
                "on_curve": float(on_curve[:, cols][m].mean()),
                "power_pos_W": float(np.clip(p, 0, None)[m].mean()),
                "power_neg_W": float(np.clip(p, None, 0)[m].mean()),
                "power_pos_p95_W": float(np.percentile(np.clip(p, 0, None)[m], 95)),
            }
            res[ph]["power_pos_of_peak"] = res[ph]["power_pos_W"] / res["peak_power_W"]
            res[ph]["power_p95_of_peak"] = res[ph]["power_pos_p95_W"] / res["peak_power_W"]
        out[g] = res
    v = float(F["vx"][win].mean())
    p_pos = float(np.clip(pw, 0, None).sum(axis=1).mean())
    out["robot"] = {"vx_mean": v, "power_pos_W": p_pos,
                    "power_neg_W": float(np.clip(pw, None, 0).sum(axis=1).mean()),
                    "cot_mech": p_pos / (MASS_KG * G * max(v, 0.1)),
                    "all_wheels_down": float((con.sum(1) == 4).mean()),
                    "no_wheel_down": float((con.sum(1) == 0).mean()),
                    "mean_wheels_down": float(con.sum(1).mean())}
    return out


def _pct(x):
    return f"{100 * x:.0f} %"


def write_md(path: Path, res: dict) -> None:
    L = [f"# Motor usage: {res['label']}", "", f"Policy `{res['policy']}`.", ""]
    for key, r in res["runs"].items():
        L += [f"## {key}: {'FELL ' + str(r.get('fall_reason')) if r['fell'] else 'ok'}"
              + (f", 100 m in {r['finish_s']:.2f} s" if r.get("finish_s") else ""), ""]
        for wname in ("steady", "launch"):
            u = r.get(wname)
            if not u:
                continue
            rb = u["robot"]
            L += [f"### {wname} (vx {rb['vx_mean']:.2f} m/s, {r[wname + '_s']:.1f} s): "
                  f"P+ {rb['power_pos_W']:.0f} W, P- {rb['power_neg_W']:.0f} W, mech CoT {rb['cot_mech']:.2f}, "
                  f"wheels down {rb['mean_wheels_down']:.2f} (all 4: {_pct(rb['all_wheels_down'])}, "
                  f"none: {_pct(rb['no_wheel_down'])})", "",
                  "| motor | phase | time | speed mean / p95 | >90 % speed | torque mean / p95 | on curve "
                  "| P+ mean (of peak) | P+ p95 (of peak) | P- mean |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for g in GROUPS:
                gr = u[g]
                for ph in ("all", "stance", "swing"):
                    s = gr.get(ph)
                    if not s:
                        continue
                    L.append(f"| {g} | {ph} | {_pct(s['share_of_time'])} | {_pct(s['speed_mean'])} / "
                             f"{_pct(s['speed_p95'])} | {_pct(s['above_90pct_speed'])} | {_pct(s['torque_mean'])} / "
                             f"{_pct(s['torque_p95'])} | {_pct(s['on_curve'])} | {s['power_pos_W']:.0f} W "
                             f"({_pct(s['power_pos_of_peak'])}) | {s['power_pos_p95_W']:.0f} W "
                             f"({_pct(s['power_p95_of_peak'])}) | {s['power_neg_W']:.0f} W |")
            L.append("")
    L += ["Speed and torque are shares of each motor's no-load speed and stall torque; power is per motor "
          "(average of the four), peak = stall x no-load / 4. 'On curve' = applied torque on the torque-speed "
          "limit. Stance / swing: the leg's own wheel on / off the ground.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--v", type=float, nargs="+", default=[4.0, 6.0, 7.0, 8.0], help="dash commands [m/s]")
    ap.add_argument("--payload", type=float, default=0.0, help="also run each v with this payload [kg] (0 = off)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rec = _Recorder()
    lb.mujoco = _MujocoProxy(rec)
    lb._worker_init(args.policy, "auto")
    rt = lb._RT
    act = rt.actuator
    assert list(act.names) == list(drv.POLICY_JOINT_NAMES), "actuator order differs from the policy joint order"
    lim = lb.deploy_limits(args.policy, argparse.Namespace(vmax=max(args.v)))
    limits = {"vx_max": max(args.v), "vy_max": lim["vy_max"], "wz_max": lim["wz_max"], "source": "motor_usage"}
    out_dir = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "motor_usage" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {"label": args.label, "policy": args.policy, "runs": {}}
    cases = [(f"v{v:g}", v, 0.0) for v in args.v]
    if args.payload > 0:
        cases += [(f"v{v:g}_pl{args.payload:g}", v, args.payload) for v in args.v]
    for key, v, pl in cases:
        sc = lb.Scenario(key, "diag", program="dash", program_args={"v": v}, duration=40.0,
                         payload_kg=pl, stop_at_distance=100.0)
        rec.model = None
        log = lb.run(sc, rt, limits)
        F = rec.frame()
        F["t"] = F["t"] - sc.settle
        run_m = F["t"] >= 0
        r = {"fell": bool(log["fell"]), "fall_reason": log["fall_reason"], "finish_s": log["finish_t"]}
        cruise = float(np.percentile(F["vx"][run_m], 98))
        k95 = np.flatnonzero(run_m & (F["vx"] >= 0.95 * cruise))
        k90 = np.flatnonzero(run_m & (F["vx"] >= 0.90 * cruise))
        if k95.size:
            win = run_m & (F["t"] >= F["t"][k95[0]] + 1.0)
            if win.sum() > 50:
                r["steady"] = usage(F, act, win)
                r["steady_s"] = float(win.sum() * np.median(np.diff(F["t"])))
        if k90.size:
            win = run_m & (F["t"] <= F["t"][k90[0]])
            if win.sum() > 50:
                r["launch"] = usage(F, act, win)
                r["launch_s"] = float(F["t"][k90[0]])
        res["runs"][key] = r
        st = r.get("steady")
        msg = f"  {key:10s} {'FELL ' + str(r['fall_reason']) if r['fell'] else 'ok'}"
        if st:
            msg += (f"  steady vx {st['robot']['vx_mean']:.2f}, P+ {st['robot']['power_pos_W']:.0f} W  |  "
                    + "  ".join(f"{g}: spd {_pct(st[g]['all']['speed_mean'])} curve {_pct(st[g]['all']['on_curve'])}"
                                f" P {_pct(st[g]['all']['power_pos_of_peak'])}" for g in GROUPS))
        print(msg, flush=True)
        (out_dir / "usage.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    write_md(out_dir / "usage.md", res)
    print(f"[usage] wrote {out_dir / 'usage.md'}")


if __name__ == "__main__":
    main()

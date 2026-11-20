"""How close DHAV-1W's same-side legs come to touching during a dash, in MuJoCo through the leaderboard harness.

    python scripts/self_clearance_dhav1w.py --policy logs/.../model_1500_jit.pt --label p2_1500
    python scripts/self_clearance_dhav1w.py --policy ... --v 4 5 6 --payload 10

Same-side wheels run in one line on DHAV-1W (both tracks 0.395 m), and the
knees point backward, so a longer stroke can bring a front wheel or front
calf / thigh against the rear wheel of the same side. This measures the
margin before any training changes the stroke.

Rollouts run through ``leaderboard_eval_dhav1w.run`` unchanged (same loader,
observation builder, DC-motor clip from ``deploy.yaml``, PD gains, latency
and fall rule), as ``motor_usage_dhav1w.py``. A hook on ``mujoco.mj_step``
computes, every ``--every`` physics steps, the signed distance
(``mj_geomDistance``, negative = penetration) between the collision geoms of
each pair, per side:

* ``wheel-wheel``: front wheel vs rear wheel;
* ``fcalf-rwheel``: front calf (min over its three geoms) vs rear wheel;
* ``fthigh-rwheel``: front thigh (min over its two geoms) vs rear wheel.

Each run is a 100 m dash from standing at forward command ``v``. Reported
per pair (min over both sides): the minimum, 1st and 5th percentiles over the
run, and the share of samples under 3 cm. Writes
``analysis/self_clearance/<label>/clearance.json`` and ``clearance.md``.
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

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SIDES = (("FL", "RL"), ("FR", "RR"))
PAIRS = ("wheel-wheel", "fcalf-rwheel", "fthigh-rwheel")
DIST_MAX = 0.5  # m: mj_geomDistance search radius
NEAR = 0.03  # m


class _Recorder:
    """Every ``every`` physics steps: [time, min distance of each pair over both sides]."""

    def __init__(self, every: int):
        self.every = max(1, int(every))
        self.model = None
        self.rows: list[list[float]] = []
        self._k = 0

    def _bind(self, model):
        self.model = model
        g = lambda s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, s)  # noqa: E731
        self.sets = []
        for front, rear in SIDES:
            rw = g(f"{rear}_wheel_collision")
            self.sets.append({
                "wheel-wheel": [(g(f"{front}_wheel_collision"), rw)],
                "fcalf-rwheel": [(g(f"{front}_calf_collision{i}"), rw) for i in (1, 2, 3)],
                "fthigh-rwheel": [(g(f"{front}_thigh_collision{i}"), rw) for i in (1, 2)],
            })
        for s in self.sets:
            for pair in s.values():
                assert all(a >= 0 and b >= 0 for a, b in pair), "collision geom names not found in the model"
        self.fromto = np.zeros(6)
        self.rows, self._k = [], 0

    def __call__(self, model, data):
        if model is not self.model:
            self._bind(model)
        self._k += 1
        if self._k % self.every:
            return
        row = [float(data.time)]
        for name in PAIRS:
            d = min(
                mujoco.mj_geomDistance(model, data, a, b, DIST_MAX, self.fromto)
                for s in self.sets for a, b in s[name]
            )
            row.append(float(d))
        self.rows.append(row)


class _MujocoProxy:
    """``mujoco`` module stand-in whose ``mj_step`` also calls the recorder."""

    def __init__(self, rec: _Recorder):
        self._rec = rec

    def __getattr__(self, name):
        return getattr(mujoco, name)

    def mj_step(self, model, data, *a, **k):
        mujoco.mj_step(model, data, *a, **k)
        self._rec(model, data)


def _stats(d: np.ndarray) -> dict:
    return {
        "min_m": float(d.min()),
        "p1_m": float(np.percentile(d, 1)),
        "p5_m": float(np.percentile(d, 5)),
        "near_frac": float((d < NEAR).mean()),
    }


def write_md(path: Path, res: dict) -> None:
    lines = [f"# Same-side clearance: {res['label']}", "", f"Policy: `{res['policy']}`", "",
             "Signed geom distance, min over both sides (negative = contact). "
             f"`near` = share of samples under {NEAR * 100:.0f} cm.", "",
             "| run | result | " + " | ".join(f"{p} min / p1 / p5 (cm), near" for p in PAIRS) + " |",
             "|---|---|" + "---|" * len(PAIRS)]
    for key, r in res["runs"].items():
        cells = []
        for p in PAIRS:
            s = r.get(p)
            cells.append("-" if s is None else
                         f"{s['min_m'] * 100:.1f} / {s['p1_m'] * 100:.1f} / {s['p5_m'] * 100:.1f}, {s['near_frac'] * 100:.1f} %")
        res_txt = f"FELL ({r['fall_reason']})" if r["fell"] else "ok"
        lines.append(f"| {key} | {res_txt} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--v", type=float, nargs="+", default=[4.0, 5.0, 6.0], help="dash commands [m/s]")
    ap.add_argument("--payload", type=float, default=0.0, help="also run each v with this payload [kg] (0 = off)")
    ap.add_argument("--every", type=int, default=5, help="sample every N physics steps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rec = _Recorder(args.every)
    lb.mujoco = _MujocoProxy(rec)
    lb._worker_init(args.policy, "auto")
    rt = lb._RT
    lim = lb.deploy_limits(args.policy, argparse.Namespace(vmax=max(args.v)))
    limits = {"vx_max": max(args.v), "vy_max": lim["vy_max"], "wz_max": lim["wz_max"], "source": "self_clearance"}
    out_dir = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "self_clearance" / args.label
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
        a = np.asarray(rec.rows)
        r = {"fell": bool(log["fell"]), "fall_reason": log["fall_reason"], "finish_s": log["finish_t"]}
        if a.size:
            run_m = (a[:, 0] - sc.settle) >= 0
            if run_m.any():
                for i, p in enumerate(PAIRS):
                    r[p] = _stats(a[run_m, 1 + i])
        res["runs"][key] = r
        msg = f"  {key:10s} {'FELL ' + str(r['fall_reason']) if r['fell'] else 'ok'}  " + "  ".join(
            f"{p} min {r[p]['min_m'] * 100:.1f} cm" for p in PAIRS if p in r)
        print(msg, flush=True)
        (out_dir / "clearance.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    write_md(out_dir / "clearance.md", res)
    print(f"[clearance] wrote {out_dir / 'clearance.md'}")


if __name__ == "__main__":
    main()

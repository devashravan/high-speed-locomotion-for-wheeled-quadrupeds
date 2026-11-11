#!/usr/bin/env python3
"""Stall guard for leaderboard-proxy results: does the robot actually follow
the forward command everywhere, not only in the dash?

The stability gate counts falls, so a policy that stands still passes it
(``highspeed_stride3_gait_eval`` model_1900: 23/23 while 2.0-3.5 m/s commands
left it at 0.02-0.13 m/s; CHANGES sec. 9). This reads one or more
``analysis/leaderboard/<label>/`` folders (v3 ``results.json``; v1 folders
still work) and checks:

* every forward scenario (``ladder_*``, ``sweep_vx_*``, ``yaw_*``, ``slalom``,
  ``terrain_*``, ``payload_*``, ``friction_*``, moving ``push_*``):
  ``vx_mean >= ratio * min(cmd_vx, cap)``. ``cap`` defaults to the policy's
  own dash top speed (a rung above what it can reach is not a stall), else
  the RC limit; ``--vx-cap`` fixes it;
* every ``dash100*`` finished (no DNF), and after the stick is released at
  100 m (``dash100_stop``) the robot actually stops;
* no falls anywhere (each fall is printed with its forensic narrative);
* the stability gate's own failures (near-falls, progress, curbs, self-contacts);
* joint-stop margin >= 0 (warning only).

  python scripts/stall_guard.py analysis/leaderboard/<label> [<label2> ...]
  python scripts/stall_guard.py analysis/leaderboard/<label> --ratio 0.9 --vx-cap 6.0

Exit code 1 if any folder fails, so it can gate a checkpoint loop.
"""
import argparse
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

CHECKED = ("ladder_", "sweep_vx_", "yaw_", "slalom", "terrain_", "payload_", "friction_", "push_")


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def check(folder: Path, ratio: float, vx_cap: float | None, quiet: bool = False) -> bool:
    res = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    rows = res["scenarios"]
    S = res["score"]
    lb = S["leaderboard"]
    limits = res.get("limits", {})
    by = {r["name"]: r for r in rows}
    dash_top = _num((by.get("dash100") or {}).get("top_speed_1s"), 0.0)
    cap = vx_cap if vx_cap is not None else (dash_top if dash_top > 0 else _num(limits.get("vx_max"), 4.5))
    print(f"\n== {folder.name}: top {_num(lb.get('top_speed_mps'), float('nan')):.2f} m/s | 100 m "
          f"{lb.get('dash_100m_s')} s | gate {lb['gate_passed']} | stall cap {cap:.2f} m/s, ratio {ratio:g}")
    ok = True
    bad, warn = [], []
    for r in rows:
        name = r["name"]
        if r.get("fell"):
            ok = False
            fr = r.get("forensics") or {}
            bad.append(f"  FELL   {name:30s} {fr.get('narrative', r.get('fall_reason'))}")
            continue
        if name.startswith("dash100") and r.get("dnf"):
            ok = False
            bad.append(f"  DNF    {name:30s} did not reach 100 m (x {r.get('x_final_m')} m)")
        if name == "dash100_stop" and _num(r.get("residual_vx"), 0.0) > 0.3:
            ok = False
            bad.append(f"  NOSTOP {name:30s} still at {_num(r.get('residual_vx')):.2f} m/s after the stick was released")
        if not name.startswith(CHECKED) or (name.startswith("push_") and name.endswith("_v0")):
            continue
        cmd = _num(r.get("cmd_vx"))
        if name.startswith("ladder_") and r.get("ladder_v") is not None:
            cmd = _num(r.get("ladder_v"))
        vx = _num(r.get("vx_mean"))
        need = ratio * min(cmd, cap)
        if cmd > 0.3 and vx < need:
            ok = False
            bad.append(f"  STALL  {name:30s} cmd {cmd:4.2f}  vx {vx:5.2f}  (< {need:.2f})")
    for g in S.get("gate_failures", []):
        if isinstance(g, dict):
            reasons = [x for x in g.get("reasons", []) if not x.startswith("no fall")]
            if reasons and not by.get(g["scenario"], {}).get("fell"):
                ok = False
                bad.append(f"  GATE   {g['scenario']:30s} {'; '.join(reasons[:2])}")
        elif not by.get(g, {}).get("fell"):          # v1: a list of names
            ok = False
            bad.append(f"  GATE   {g}")
    for x in S.get("self_contact_runs", []):
        if not by.get(x["scenario"], {}).get("gate"):
            warn.append(f"  SELF   {x['scenario']:30s} {x['samples']} self-contact samples ({x['pair']})")
    margins = [_num(r.get("joint_margin_min_rad"), 9.0) for r in rows
               if r.get("joint_margin_min_rad") is not None and r.get("group") not in ("mc", "series", "stress")]
    m = min(margins) if margins else float("nan")
    print("\n".join(bad) if bad else "  all forward scenarios follow the command; no falls, DNFs or gate failures")
    if warn and not quiet:
        print("\n".join(warn))
    for wname, ls in (S.get("ladder") or {}).items():
        if ls:
            print(f"  ladder {wname}: stable to {ls.get('stable_up_to')}, clean to {ls.get('clean_up_to')}, "
                  f"tracks to {ls.get('tracks_up_to')}, reaches {ls.get('top_achieved')} m/s")
    print(f"  min joint margin {m:+.3f} rad{'  (WARNING: < 0, past the real stop)' if m < 0 else ''}")
    print(f"  RESULT: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--vx-cap", type=float, default=None,
                    help="cap on the commanded speed the policy must reach (default: its own dash top speed)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    results = [check(Path(f), a.ratio, a.vx_cap, a.quiet) for f in a.folders]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

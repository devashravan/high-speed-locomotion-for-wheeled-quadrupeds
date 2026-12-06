"""Side-by-side comparison of finished battery labels (5-6 Dec 2026). Reads only metrics.json / timeseries.npz that the
battery runners wrote; runs nothing.

    python eval_critic/compare_policies.py d1b_199 r46f6_d1b199_299 m38a_7595 [--names d1b,F6,m38a] [--parts all]

Parts: plants (100 m on the four 33-35 rad/s wheel plants, run_sim2real w_ / wt_), core (run_limits delay sweep,
payload, stops, the 120 random robots), launch (launch pitch / crouch / time to speed from the kept delay traces),
axes (every run_limits axis: falls / contacts / mean time), gate (run_gate flip), grass, multiseed, slope.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_limits as RL  # noqa: E402

ROOT = HERE.parent / "analysis"


def _m(path):
    p = Path(path) / "metrics.json"
    return json.loads(p.read_text())["metrics"] if p.exists() else None


def plants(labs, names):
    print("### 100 m on the 33-35 rad/s wheel plants (2 seeds): t100 s, F fall, S self-contact")
    cols = [(p, l) for p in ("D33", "D35", "N33", "N35") for l in (0, 15, 20)]
    print("| policy | " + " | ".join(f"{p} {l}" for p, l in cols) + " | 30 ms D33 / N35 |")
    print("|" + "---|" * (len(cols) + 2))
    for lab, nm in zip(labs, names):
        row = []
        for p, l in cols:
            v = [x for x in (_m(ROOT / "sim2real" / lab / f"w_{p}_dash_lat{l}_s{s}") for s in (0, 1)) if x]
            row.append(f"{np.mean([x['dash_time_s'] or 99 for x in v]):.2f}" + ("F" if any(x["fell"] for x in v) else "")
                       + ("S" if any(x["self_collision"] for x in v) else "") if v else "-")
        w30 = []
        for p in ("D33", "N35"):
            v = [x for x in (_m(ROOT / "sim2real" / lab / f"wt_{p}_dash_lat30_s{s}") for s in (0, 1)) if x]
            w30.append(f"{np.mean([x['dash_time_s'] or 99 for x in v]):.2f}" + ("S" if any(x["self_collision"] for x in v) else "")
                       if v else "-")
        print(f"| {nm} | " + " | ".join(row) + f" | {' / '.join(w30)} |")


def _groups(seeds=(0, 1)):
    RL.SEEDS = seeds
    g = {}
    for grp, lv, n, a, ts in RL.cases():
        g.setdefault(grp, {}).setdefault(lv, []).append(n)
    return g


def core(labs, names):
    g = _groups()
    print("\n### Core (run_limits; D33 + N35, 2 seeds; random robots = the fixed 120 draws)")
    print("| policy | 100 m at 0 / 10 / 15 / 20 ms | contacts 0-20 ms | contacts 25 / 30 ms | payload 2.5-12.5 kg mean t100 at 0 / 20 ms "
          "| stop falls | random robots unloaded: held / mean100 / falls / contacts | loaded: held / falls / contacts |")
    print("|---|---|---|---|---|---|---|---|")
    draws = RL.mc_draws()
    for lab, nm in zip(labs, names):
        L = RL.OUT / lab
        t, c020 = [], 0
        for lv in ("0", "10", "15", "20"):
            ms = [x for x in (_m(L / n) for n in g["lat"][lv]) if x]
            t.append(np.mean([x["dash_time_s"] for x in ms if x["completed"] and not x["fell"]]) if ms else np.nan)
            c020 += sum(bool(x["self_collision"] or x["body_contact"] or x["fell"]) for x in ms)
        c2530 = sum(bool(x["self_collision"] or x["fell"]) for lv in ("25", "30") for x in (_m(L / n) for n in g["lat"][lv]) if x)
        pl = []
        for gg in ("pl@0", "pl@20"):
            ms = [x for x in (_m(L / n) for lv in g[gg] for n in g[gg][lv]) if x]
            pl.append(np.mean([x["dash_time_s"] for x in ms if x["completed"] and not x["fell"]]) if ms else np.nan)
        stf = sum(bool(x["fell"]) for gg in ("stop@0", "stop@20") for lv in g[gg] for x in (_m(L / n) for n in g[gg][lv]) if x)
        U, D = [], []
        for i, d in enumerate(draws):
            x = _m(L / f"mc{i:03d}")
            if x:
                (U if d["pl"] == 0 else D).append(x)
        ok = lambda ms: [x for x in ms if x["completed"] and not x["fell"]]  # noqa: E731
        f = lambda ms: sum(bool(x["fell"]) for x in ms)  # noqa: E731
        c = lambda ms: sum(bool(x["self_collision"] or x["body_contact"]) for x in ms)  # noqa: E731
        uh = np.median([x["vx_held"] for x in ok(U)]) if U else np.nan
        um = np.median([100 / x["dash_time_s"] for x in ok(U) if x["dash_time_s"]]) if U else np.nan
        lh = np.median([x["vx_held"] for x in ok(D)]) if D else np.nan
        print(f"| {nm} | {' / '.join(f'{v:.2f}' for v in t)} | {c020} | {c2530} | {pl[0]:.2f} / {pl[1]:.2f} | {stf} | "
              f"{uh:.2f} / {um:.2f} / {f(U)} / {c(U)} | {lh:.2f} / {f(D)} / {c(D)} |")


def launch(labs, names):
    print("\n### Launch (delay-sweep traces kept by run_limits; D33 + N35; step to 7 at t = 0 from a settled stand)")
    print("| policy | delay | stand pitch | peak nose-down above stand | crouch cm | time to 2.4 / 4 / 5 m/s | launch loss s (t100 - 100/held) |")
    print("|---|---|---|---|---|---|---|")
    for lab, nm in zip(labs, names):
        for lat in ("0", "20"):
            rows = []
            for f in glob.glob(str(RL.OUT / lab / f"lat{lat}_*_s*" / "timeseries.npz")):
                z = np.load(f)
                x = json.loads((Path(f).parent / "metrics.json").read_text())["metrics"]
                t = z["t"] - 1.0
                p = np.degrees(z["pitch"])
                h = z["height"]
                v = z["vx"]
                st, la, s = t < 0, (t >= 0) & (t < 3.5), t >= 0

                def tt(q):
                    i = np.where(s & (v >= q))[0]
                    return t[i[0]] if len(i) else np.nan
                loss = (x["dash_time_s"] - 100.0 / x["vx_held"]) if x["dash_time_s"] and x["vx_held"] else np.nan
                rows.append((p[st].mean(), p[la].max() - p[st].mean(), 100 * (h[st].mean() - h[la].min()),
                             tt(2.4), tt(4.0), tt(5.0), loss))
            if rows:
                a = np.nanmean(np.array(rows), 0)
                print(f"| {nm} | {lat} ms | {a[0]:.2f} | {a[1]:.2f} | {a[2]:.1f} | {a[3]:.2f} / {a[4]:.2f} / {a[5]:.2f} | {a[6]:.2f} |")


def axes(labs, names):
    g = _groups()
    keep = [k for k in g if k not in ("mc", "mc2")]
    print("\n### Every run_limits axis: falls F / contacts C / mean t100 (t) or held speed (v) over the axis levels")
    print("| axis | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for k in keep:
        row = []
        for lab in labs:
            ms = [x for x in (_m(RL.OUT / lab / n) for lv in g[k] for n in g[k][lv]) if x]
            if not ms:
                row.append("-")
                continue
            ok = [x for x in ms if x["completed"] and not x["fell"]]
            tv = [x["dash_time_s"] for x in ok if x.get("dash_time_s")]
            vv = [x["vx_held"] for x in ok if x.get("vx_held") is not None]
            sp = f"t{np.mean(tv):.2f}" if tv else (f"v{np.mean(vv):.2f}" if vv else "-")
            row.append(f"{sum(bool(x['fell']) for x in ms)}F {sum(bool(x['self_collision'] or x['body_contact']) for x in ms)}C {sp}")
        print(f"| {k} | " + " | ".join(row) + " |")


def _run(*a):
    return subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=HERE.parent).stdout


def gate(labs, names):
    out = _run("eval_critic/run_gate.py", "--summary", *labs)
    rows = [x.split("|")[1:-1] for x in out.splitlines() if x.startswith("|")]
    if not rows:
        return
    h = [c.strip() for c in rows[0]]
    keep = ("dash", "gain", "mid", "launch", "slope", "lat", "obst", "push", "payload", "stand", "mid_rms_0", "mid_rms_20",
            "stand_leg_rms", "stand_creep_m")
    nm = dict(zip(labs, names))
    print("\n### Gate (flip law, nominal wheel)")
    print("| policy | " + " | ".join(keep) + " |")
    print("|" + "---|" * (len(keep) + 1))
    for r in rows[2:]:
        d = dict(zip(h, [c.strip() for c in r]))
        if d.get("law") != "flip" or d.get("dash") == "0/0":
            continue
        print(f"| {nm.get(d['policy'], d['policy'])} | " + " | ".join(d.get(k, "") for k in keep) + " |")


def grass_ms(labs, names):
    print("\n### Grass (96 runs at 15 / 20 ms) and multi-seed")
    for lab, nm in zip(labs, names):
        tot = [x.strip() for x in _run("eval_critic/run_grass_battery.py", "--summary", lab).splitlines() if "TOTAL" in x]
        print(f"- **{nm}**: grass {tot[0] if tot else '-'}")
        for x in _run("eval_critic/run_multiseed.py", "--mid", "--summary", lab).strip().splitlines():
            print(f"  - {x.split(' flip ', 1)[-1]}")


def slope(labs, names):
    out = _run("eval_critic/slopelegs.py", "table", *labs)
    agg, hdr = {}, None
    for line in out.splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[0] == "label":
            hdr = c
            continue
        d = dict(zip(hdr, c))
        try:
            k = (d["label"], d["grade"])
            a = agg.setdefault(k, [0, 0, []])
            a[0] += int(float(d["n"]))
            a[1] += int(float(d["ok"]))
            if d.get("asc_v") not in ("", "nan", None):
                a[2].append(float(d["asc_v"]))
        except (KeyError, ValueError):
            continue
    nm = dict(zip(labs, names))
    print("\n### Slope battery (screen set): ok / n, mean climb speed m/s")
    for (lab, gr), (n, ok, v) in sorted(agg.items()):
        print(f"- {nm.get(lab, lab)} {gr}°: {ok}/{n}, climb {np.mean(v) if v else float('nan'):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--names", default=None)
    ap.add_argument("--parts", default="all")
    a = ap.parse_args()
    names = a.names.split(",") if a.names else a.labels
    parts = ("plants", "core", "launch", "axes", "gate", "grass", "slope") if a.parts == "all" else tuple(a.parts.split(","))
    os.chdir(HERE.parent)
    for p, fn in (("plants", plants), ("core", core), ("launch", launch), ("axes", axes), ("gate", gate),
                  ("grass", grass_ms), ("slope", slope)):
        if p in parts:
            fn(a.labels, names)


if __name__ == "__main__":
    main()

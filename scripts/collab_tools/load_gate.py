"""Codex r35 / r37 load gate: compare a candidate's load_gate.sh output with the base's (Stab2-250).

    python load_gate.py <base_dir> <cand_dir>

Failed run (r37) = fell, self-contact or incomplete. Sideways drift is reported separately: with no heading
control every loaded run leaves a 2 m lane, base included. Pass needs ALL of:
  1. every record present in both (holes 7 speeds x 2 placements x 10 seeds, bumps 3 x 2 x 10);
  2. candidate x+7 bumps-only falls at 4.5 m/s <= 5/10;
  3. candidate pothole-deck falls (all speeds, both placements) < base;
  4. PER CELL (deck x placement x speed): candidate falls, self-contacts and incomplete runs each <= base;
  5. median paired track-axis speed loss over progress 20-60 m (distance over elapsed time, interpolated
     crossings; pairs where both completed without a fall) <= 0.25 m/s on BOTH decks.
Also prints signed pitch (positive = nose down) mean / peak and peak |pitch rate| before and after x = 20 m.
"""
import json
import os
import sys

import numpy as np

DECKS = {"holes": [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0], "bumps": [3.0, 4.5, 6.0]}
SEEDS = range(200, 210)


def load(root, deck, place, v, s):
    d = os.path.join(root, deck, f"{place}_v{v:.1f}_s{s}")
    try:
        m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    except Exception:
        return None
    rec = {"fell": bool(m.get("fell")), "self": bool(m.get("self_collision")),
           "done": bool(m.get("completed", False)), "lat": abs(m.get("lateral_peak_m") or 0.0)}
    rec["failed"] = rec["fell"] or rec["self"] or not rec["done"]
    rec["trace"] = False
    try:
        z = np.load(os.path.join(d, "timeseries.npz"))
        # r39: ``progress`` (distance along the track from the start), not the absolute ``px``
        t, px, vx, p = z["t"], z["progress"], z["vx"], np.degrees(z["pitch"])
        rec["trace"] = bool(len(t) > 10 and len(px) == len(t) == len(p) and np.all(np.diff(t) > 0)
                            and np.all(np.isfinite(t)) and np.all(np.isfinite(px)) and np.all(np.isfinite(p)))
        q = np.gradient(p, t) if len(t) > 2 else np.zeros_like(p)
        a, b = px < 20.0, (px >= 20.0) & (px <= 60.0)
        # track-axis speed over progress 20 -> 60 m: distance over elapsed time, interpolated crossings (r38)
        rec["v_after"] = float("nan")
        if rec["trace"] and px[0] < 20.0 and px.max() >= 60.0:      # BOTH crossings, interpolated
            i0 = int(np.argmax(px >= 20.0))
            i1 = int(np.argmax(px >= 60.0))
            t0 = float(np.interp(20.0, px[i0 - 1:i0 + 1], t[i0 - 1:i0 + 1]))
            t1 = float(np.interp(60.0, px[i1 - 1:i1 + 1], t[i1 - 1:i1 + 1]))
            if t1 > t0:
                rec["v_after"] = float(40.0 / (t1 - t0))
        for k, w in (("pre", a), ("post", b)):
            rec[f"pmean_{k}"] = float(p[w].mean()) if w.any() else float("nan")
            rec[f"pmax_{k}"] = float(p[w].max()) if w.any() else float("nan")
            rec[f"qmax_{k}"] = float(np.abs(q[w]).max()) if w.any() else float("nan")
    except Exception:
        rec["v_after"] = float("nan")
    return rec


def main(base, cand):
    ok = True
    missing = 0
    tot = {r: {d: [0, 0] for d in DECKS} for r in ("base", "cand")}     # [falls, failed]
    speed_loss = {d: [] for d in DECKS}
    worse_cells = []
    bad_trace = 0
    drift = {r: {d: [] for d in DECKS} for r in ("base", "cand")}
    stats = {r: {} for r in ("base", "cand")}
    print(f"{'deck':5s} {'place':5s} {'v':>4s} | base falls/failed | cand falls/failed")
    for deck, speeds in DECKS.items():
        for place in ("payC", "payF"):
            for v in speeds:
                row = {}
                for tag, root in (("base", base), ("cand", cand)):
                    recs = [load(root, deck, place, v, s) for s in SEEDS]
                    missing += sum(r is None for r in recs)
                    recs = [r for r in recs if r is not None]
                    f, fl = sum(r["fell"] for r in recs), sum(r["failed"] for r in recs)
                    tot[tag][deck][0] += f
                    tot[tag][deck][1] += fl
                    row[tag] = (f, fl, len(recs), {"fell": f, "self": sum(r["self"] for r in recs),
                                                   "incomplete": sum(not r["done"] for r in recs)})
                    drift[tag][deck].extend(r["lat"] for r in recs if r["done"] and not r["fell"])
                    for k in ("pmean_pre", "pmax_pre", "qmax_pre", "pmean_post", "pmax_post", "qmax_post"):
                        stats[tag].setdefault((deck, place, k), []).extend(r.get(k, float("nan")) for r in recs)
                for s in SEEDS:
                    rb, rc = load(base, deck, place, v, s), load(cand, deck, place, v, s)
                    if rb and rc and rb["done"] and rc["done"] and not rb["fell"] and not rc["fell"]:
                        if (rb["trace"] and rc["trace"] and np.isfinite(rb["v_after"])
                                and np.isfinite(rc["v_after"])):
                            speed_loss[deck].append(rb["v_after"] - rc["v_after"])
                        else:
                            bad_trace += 1          # a completed pair needs two valid traces
                for kind in ("fell", "self", "incomplete"):          # each count on its own (r38)
                    nb, nc = row["base"][3][kind], row["cand"][3][kind]
                    if nc > nb:
                        worse_cells.append(f"{deck} {place} {v:.1f} {kind} {nc} vs {nb}")
                print(f"{deck:5s} {place:5s} {v:4.1f} | {row['base'][0]:2d} / {row['base'][1]:2d} (n {row['base'][2]:2d})"
                      f"      | {row['cand'][0]:2d} / {row['cand'][1]:2d} (n {row['cand'][2]:2d})")
    print("\nsigned pitch [deg] (+ = nose down), median over runs: mean / peak, and peak |pitch rate| [deg/s]")
    for deck in DECKS:
        for place in ("payC", "payF"):
            line = f"{deck:5s} {place:5s}"
            for tag in ("base", "cand"):
                g = lambda k: float(np.nanmedian(stats[tag][(deck, place, k)])) if stats[tag].get((deck, place, k)) else float("nan")
                line += (f" | {tag} pre {g('pmean_pre'):5.1f}/{g('pmax_pre'):5.1f}/{g('qmax_pre'):5.0f}"
                         f" post {g('pmean_post'):5.1f}/{g('pmax_post'):5.1f}/{g('qmax_post'):5.0f}")
            print(line)
    c1 = missing == 0 and bad_trace == 0
    fx = load_count = 0
    for s in SEEDS:
        r = load(cand, "bumps", "payF", 4.5, s)
        if r is not None:
            load_count += 1
            fx += r["fell"]
    c2 = load_count == 10 and fx <= 5
    c3 = tot["cand"]["holes"][0] < tot["base"]["holes"][0]
    c4 = not worse_cells
    med = {d: (float(np.median(v)) if v else float("nan")) for d, v in speed_loss.items()}
    c5 = all(len(speed_loss[d]) > 0 and med[d] <= 0.25 for d in DECKS)
    print(f"\n1 records complete: {c1} (missing {missing}, completed pairs without two valid traces {bad_trace})")
    print(f"2 x+7 bumps 4.5 falls {fx}/10 <= 5: {c2}")
    print(f"3 pothole falls cand {tot['cand']['holes'][0]} < base {tot['base']['holes'][0]}: {c3}")
    print(f"4 per-cell failed runs (fall / self-contact / incomplete) never above base: {c4}"
          + (f"  worse in: {'; '.join(worse_cells)}" if worse_cells else "")
          + f"  [totals cand holes {tot['cand']['holes'][1]} / bumps {tot['cand']['bumps'][1]} vs base "
          f"{tot['base']['holes'][1]} / {tot['base']['bumps'][1]}]")
    md = lambda x: float(np.median(x)) if x else float("nan")   # noqa: E731
    print(f"  drift (median |lateral peak| of finished runs, m): holes base {md(drift['base']['holes']):.1f} cand "
          f"{md(drift['cand']['holes']):.1f}; bumps base {md(drift['base']['bumps']):.1f} cand {md(drift['cand']['bumps']):.1f}")
    print("5 median paired track-axis speed loss over progress 20-60 m <= 0.25 m/s on both decks: "
          + ", ".join(f"{d} {med[d]:+.3f} ({len(speed_loss[d])} pairs)" for d in DECKS) + f": {c5}")
    ok = c1 and c2 and c3 and c4 and c5
    print("LOAD GATE", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

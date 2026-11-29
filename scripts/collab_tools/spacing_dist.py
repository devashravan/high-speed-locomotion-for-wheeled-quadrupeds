"""Paired noisy group-E wheel-spacing gate (ChatGPT round 29; the team lead's "never closer than the parent" rule).
For each policy label: per E case (terrain x terrain seed, 18), the minimum same-side wheel-centre distance (FK, mm) over
the three noise seeds; then the median of the 18 case minima, the mean of the 3 lowest case minima, the global minimum,
falls and self-contacts over all 54 runs. Verdict vs the parent: median and lowest-3 mean must be >= parent; global min
>= parent -> PASS; global min down 0-8 mm with the aggregates held -> INCONCLUSIVE (more seeds); down > 8 mm, or both
aggregates worse -> FAIL.
Usage: spacing_dist.py <parent label> <label> [label ...]   (dirs: speed/deva_sweep/nEd_<label>_k{0,1,2}_measured/E)"""
import glob
import json
import os
import sys

import mujoco
import numpy as np

H = os.path.expanduser("~/claude_stab")
XML = f"{H}/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
LEGS, PARTS = ("FL", "FR", "RL", "RR"), ("hip", "thigh", "calf", "wheel")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in PARTS]
wid = {l: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS}


def run_min(case):
    q = np.load(os.path.join(case, "timeseries.npz"))["jpos"]
    best = np.inf
    for row in q:
        d.qpos[:] = m.qpos0
        d.qpos[adr] = row
        mujoco.mj_kinematics(m, d)
        x = {l: d.xpos[wid[l]] for l in LEGS}
        best = min(best, np.linalg.norm(x["FL"] - x["RL"]), np.linalg.norm(x["FR"] - x["RR"]))
    return 1000.0 * best


def summary(label):
    per_case, falls, selfc, n = {}, 0, 0, 0
    for k in (0, 1, 2):
        for case in sorted(glob.glob(f"{H}/speed/deva_sweep/nEd_{label}_k{k}_measured/E/*/")):
            case = case.rstrip("/")
            name = os.path.basename(case)
            try:
                met = json.load(open(os.path.join(case, "metrics.json")))["metrics"]
                v = run_min(case)
            except (OSError, KeyError, ValueError):
                continue
            n += 1
            falls += bool(met["fell"])
            selfc += bool(met["self_collision"])
            per_case[name] = min(per_case.get(name, np.inf), v)
    mins = np.array(sorted(per_case.values()))
    if mins.size == 0:
        return None
    return {"runs": n, "cases": len(mins), "median": float(np.median(mins)), "low3": float(mins[:3].mean()),
            "global": float(mins[0]), "falls": falls, "self": selfc,
            "worst_cases": sorted(per_case.items(), key=lambda kv: kv[1])[:3]}


par = summary(sys.argv[1])
print(f"{'label':22s} runs cases  median   low3  global  falls self   verdict")
for lab in sys.argv[1:]:
    s = summary(lab)
    if s is None:
        print(f"{lab:22s} (no runs)")
        continue
    if lab == sys.argv[1]:
        v = "parent"
    else:
        agg_ok = s["median"] >= par["median"] and s["low3"] >= par["low3"]
        both_bad = s["median"] < par["median"] and s["low3"] < par["low3"]
        drop = par["global"] - s["global"]
        v = ("FAIL" if (drop > 8.0 or both_bad) else "PASS" if (agg_ok and drop <= 0.0)
             else "INCONCLUSIVE" if agg_ok else "FAIL-aggregate")
    worst = ", ".join(f"{c} {x:.1f}" for c, x in s["worst_cases"])
    print(f"{lab:22s} {s['runs']:4d} {s['cases']:5d}  {s['median']:6.1f} {s['low3']:6.1f} {s['global']:6.1f}  "
          f"{s['falls']:5d} {s['self']:4d}   {v}   worst: {worst}")

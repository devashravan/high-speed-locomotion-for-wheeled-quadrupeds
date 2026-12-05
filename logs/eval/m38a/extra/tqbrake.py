"""m36b vs m38 vs m38a on 20 suite cases with randomised leg peak torque (x U[0.75, 1.0]) and braking law (mirror /
plateau), identical draws for every model. Run from suite3303/: python tqbrake.py run|report"""
import json, os, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
CASES = ["FB-NOM-s01", "FB-BRAKE-s01", "FB-YAW-L-s01", "FB-MUSTRIP-s01", "CMD-STAND", "CMD-V4", "CMD-V6", "CMD-STOP-4",
         "CMD-FWD-REV", "CMD-TURN4-L", "CMD-HS-STEER-6", "CMD-STOPGO", "TER-UNEVEN6-V4-s01", "SLP-UP15-V2", "SLP-STOP15",
         "PAY-C-V4", "PAY-HIGH-STOP4", "PSH-CRUISE-L-V6", "PSH-STOP-L", "S2H-A-D20"]
H = "/home2/home/narmety_vamshi/rith_wheeltest"
MODELS = {"m36b": (f"{H}/m36b/model_6997_jit.pt", f"{H}/m36b/deploy.yaml"), "m38": (f"{H}/m38/final.pt", f"{H}/m38/deploy.yaml"),
          "m38a": (f"{H}/m38a/pkg/final.pt", f"{H}/m38a/pkg/deploy.yaml")}
OUT = f"{H}/tqbrake"
rng = np.random.default_rng(2027)
DRAW = {c: (round(float(rng.uniform(0.75, 1.0)), 3), str(rng.choice(["mirror", "plateau"]))) for c in CASES}
P = json.load(open("analysis/plan19_m36b/plan_dryrun.json")); E = {e["id"]: e for e in P["entries"]}


def argv(c, m):
    a = list(E[c]["argv"]); pol, dep = MODELS[m]; ts, law = DRAW[c]
    a[a.index("--policy") + 1] = pol; a[a.index("--deploy-cfg") + 1] = dep
    a[a.index("--leg-brake") + 1] = law
    a[a.index("--out") + 1] = f"{OUT}/{m}/{c}"
    return a + ["--leg-torque-scale", str(ts)]


def run1(job):
    c, m = job; o = f"{OUT}/{m}/{c}"; os.makedirs(o, exist_ok=True)
    if os.path.exists(f"{o}/metrics.json"): return
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    with open(f"{o}/run.log", "w") as f:
        subprocess.run(argv(c, m), stdout=f, stderr=subprocess.STDOUT, env=env)


def outcome(c, m):
    p = f"{OUT}/{m}/{c}/metrics.json"
    if not os.path.exists(p): return "error", {}
    mm = json.load(open(p))["metrics"]
    dist = E[c]["argv"][E[c]["argv"].index("--distance") + 1] if "--distance" in E[c]["argv"] else None
    if mm.get("fell"): o = "FALL"
    elif mm.get("self_collision"): o = "self-contact"
    elif mm.get("end_reason") == "stuck": o = "stall"
    elif dist and not mm.get("completed"): o = "timeout"
    else: o = "pass"
    return o, mm


if sys.argv[1] == "run":
    jobs = [(c, m) for c in CASES for m in MODELS]
    with ThreadPoolExecutor(60) as ex: list(ex.map(run1, jobs))
    print("done", len(jobs))
else:
    print("| case | torque scale | braking | m36b | m38 | m38a |"); print("|---|---|---|---|---|---|")
    tot = {m: 0 for m in MODELS}
    for c in CASES:
        row = []
        for m in MODELS:
            o, mm = outcome(c, m); tot[m] += o == "pass"
            extra = f" {mm['dash_time_s']:.2f} s" if mm.get("dash_time_s") else (f" stop {mm['stop_dist_m']:.1f} m" if mm.get("stop_dist_m") else "")
            row.append(o + (extra if o == "pass" else ""))
        print(f"| {c} | {DRAW[c][0]:.3f} | {DRAW[c][1]} | " + " | ".join(row) + " |")
    print("| **passes** | | | " + " | ".join(f"**{tot[m]} / 20**" for m in MODELS) + " |")
    # nominal reference: same cases, seed 0, torque 1.0, mirror braking (from the 1348 runs)
    ref = {"m36b": "c10_m36b_k0", "m38": "c10_m38_k0", "m38a": "m38a_k0"}
    nom = {}
    for m, lab in ref.items():
        R = {r["id"]: r for r in json.load(open(f"analysis/eval_suite/{lab}/results.json"))}
        nom[m] = sum(R[c]["clean"] for c in CASES)
    print("nominal (torque 1.0, mirror braking, same seed):", nom)
    print("draws: plateau", sum(d[1] == "plateau" for d in DRAW.values()), "mirror", sum(d[1] == "mirror" for d in DRAW.values()),
          "torque scale min %.2f mean %.2f" % (min(d[0] for d in DRAW.values()), np.mean([d[0] for d in DRAW.values()])))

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
OUT = f"{H}/moon05_10s"
rng = np.random.default_rng(2027)
DRAW = {c: (round(float(rng.uniform(0.75, 1.0)), 3), str(rng.choice(["mirror", "plateau"]))) for c in CASES}
P = json.load(open("analysis/plan19_m36b/plan_dryrun.json")); E = {e["id"]: e for e in P["entries"]}


def argv(c, m, k=0):
    a = list(E[c]["argv"]); pol, dep = MODELS[m]; ts, law = DRAW[c]
    for fl in ("--seed",):
        i = a.index(fl); a[i + 1] = str(int(a[i + 1]) + 1000 * k)
    a[a.index("--policy") + 1] = pol; a[a.index("--deploy-cfg") + 1] = dep
    a[a.index("--out") + 1] = f"{OUT}/k{k}/{m}/{c}"
    a[1] = "/home2/home/narmety_vamshi/rith_wheeltest/video/eval_scenario_video.py"
    return a


def run1(job):
    c, m, k = job; o = f"{OUT}/k{k}/{m}/{c}"; os.makedirs(o, exist_ok=True)
    if os.path.exists(f"{o}/metrics.json"): return
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", XT_GRAVITY_SCALE="0.5")
    with open(f"{o}/run.log", "w") as f:
        subprocess.run(argv(c, m, k), stdout=f, stderr=subprocess.STDOUT, env=env)


def outcome(c, m, k=0):
    p = f"{OUT}/k{k}/{m}/{c}/metrics.json"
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
    jobs = [(c, m, k) for k in range(10) for c in CASES for m in MODELS]
    with ThreadPoolExecutor(150) as ex: list(ex.map(run1, jobs))
    print("done", len(jobs))
else:
    import statistics as stt
    print("| case | m36b | m38 | m38a | main failure |"); print("|---|---|---|---|---|")
    tot = {m: [0] * 10 for m in MODELS}; ftype = {m: {} for m in MODELS}; dash = {m: [] for m in MODELS}
    for c in CASES:
        row, why = [], {}
        for m in MODELS:
            n = 0
            for k in range(10):
                o, mm = outcome(c, m, k)
                if o == "pass":
                    n += 1; tot[m][k] += 1
                    if c == "FB-NOM-s01" and mm.get("dash_time_s"): dash[m].append(mm["dash_time_s"])
                else:
                    why[o] = why.get(o, 0) + 1; ftype[m][o] = ftype[m].get(o, 0) + 1
            row.append(f"{n}/10")
        print(f"| {c} | " + " | ".join(row) + " | " + ", ".join(f"{a} {b}" for a, b in sorted(why.items(), key=lambda x: -x[1])) + " |")
    print("| **passes (of 200)** | " + " | ".join(f"**{sum(tot[m])}**" for m in MODELS) + " | |")
    for m in MODELS:
        print(f"{m}: per seed {tot[m]}  mean {stt.mean(tot[m]):.1f} / 20, sd {stt.pstdev(tot[m]):.1f}; failures {ftype[m]}; "
              f"100 m football dash {stt.mean(dash[m]):.2f} s (n {len(dash[m])})" if dash[m] else m)

"""Drift fix step 1 (4 Dec): scripted delay-jump replay. 100 m dash at command 7, delay 3 ms except 20 ms for 200 ms
from onset t0 (profile time); t0 swept over one stride in 20 ms steps in two top-speed windows (7.00-7.28 s, 11.00-11.28 s);
sham = constant 3 ms on the same seed (identical until t0). Seeds 0-2 (noise seed = course seed). Per run: minimum
same-side front-rear wheel-centre distance (FK on the logged joints, every 20 ms tick) in [t0, t0 + 0.3 s], self-contact
in that window, peak speed. Traces are deleted after the numbers are taken.
Env: R_PY, R_EV (tree with scripts/eval_obj4.py incl. XT_LAT_SCRIPT), R_XML, R_JOBS.
Usage: python replay.py run label=pkg [...] | report label [...]"""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = os.environ.get("R_PY", r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe")
EV = os.environ.get("R_EV", r"D:\inter iit\rith-eval-local")
XML = os.environ.get("R_XML", os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
JOBS = int(os.environ.get("R_JOBS", "2"))
HERE = os.path.dirname(os.path.abspath(__file__))
SETTLE = 1.0
SEEDS = (0, 1, 2)
T0S = [round(a + 0.02 * k, 2) for a in (7.0, 11.0) for k in range(15)]
_fk = None


def gaps(q):
    global _fk
    if _fk is None:
        import mujoco
        m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
        L = ("FL", "FR", "RL", "RR")
        adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in L for p in ("hip", "thigh", "calf", "wheel")]
        wid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in L]
        _fk = (m, d, adr, wid)
    m, d, adr, wid = _fk
    import mujoco
    out = np.zeros(len(q))
    for i, row in enumerate(q):
        d.qpos[:] = m.qpos0; d.qpos[adr] = row; mujoco.mj_kinematics(m, d)
        out[i] = 1000 * min(np.linalg.norm(d.xpos[wid[0]] - d.xpos[wid[2]]), np.linalg.norm(d.xpos[wid[1]] - d.xpos[wid[3]]))
    return out


def _run(job):
    lab, pkg, t0, seed = job                     # t0 None = sham
    tag = "sham" if t0 is None else f"t{t0:.2f}"
    out = os.path.join(HERE, "rp_runs", lab, f"{tag}_s{seed}")
    res = os.path.join(out, "res.json")
    if os.path.exists(res):
        return json.load(open(res))
    env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
           "XT_LAT_SCRIPT": "3,3,0,0" if t0 is None else f"3,20,{t0},0.2"}
    orc = os.environ.get("R_ORACLE", "")            # "dxf_mm,dxr_mm,delay_s,dur_s": oracle stance shift timed from the jump
    if orc and t0 is not None:
        f_, r_, dl, du = (float(v) for v in orc.split(","))
        env["XT_ORACLE"] = f"{f_},{r_},{t0 + dl},{du}"
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
           os.path.join(pkg, "deploy.yaml"), "--name", "rp", "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", out, "--cmd-vel", "7", "0", "0", "--distance", "100",
           "--heading-hold", "line", "--latency-ms", "3"]
    r = subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        return dict(t0=t0, seed=seed, err=(r.stderr or r.stdout)[-300:])
    z = dict(np.load(f[0])); t = z["t"] - SETTLE
    g = gaps(z["jpos"]); sc = z["self_contacts"] > 0
    m = json.load(open(glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)[0]))["metrics"]
    win = {}
    for w0 in (T0S if t0 is None else [t0]):
        k = (t >= w0) & (t < w0 + 0.3)
        win[f"{w0:.2f}"] = [float(g[k].min()) if k.any() else float("nan"), bool(sc[k].any())]
    d = dict(t0=t0, seed=seed, win=win, peak=float(m["speed_peak"]), time=float(m.get("dash_time_s") or np.nan),
             selfc=bool(m["self_collision"]), lat_check=float(np.max(z["latency_ms"])))
    json.dump(d, open(res, "w"))
    for e in os.listdir(out):
        if e != "res.json":
            pth = os.path.join(out, e)
            shutil.rmtree(pth, ignore_errors=True) if os.path.isdir(pth) else os.remove(pth)
    return d


def run(pk):
    jobs = [(l, p, None, s) for l, p in pk for s in SEEDS] + [(l, p, t0, s) for l, p in pk for t0 in T0S for s in SEEDS]
    if os.environ.get("R_ORACLE"):                   # oracle variants: the sham is the parent's (same seeds, no oracle)
        jobs = [(l, p, t0, s) for l, p in pk for t0 in T0S for s in SEEDS]
    with ThreadPoolExecutor(JOBS) as ex:
        R = list(ex.map(_run, jobs))
    for l, p in pk:
        json.dump([r for j, r in zip(jobs, R) if j[0] == l], open(os.path.join(HERE, f"replay_{l}.json"), "w"))
    print("REPLAY_DONE errors", sum("err" in r for r in R), flush=True)


def report(labels):
    for l in labels:
        R = [r for r in json.load(open(os.path.join(HERE, f"replay_{l}.json"))) if "err" not in r]
        sham = {r["seed"]: r for r in R if r["t0"] is None}
        if not sham:                                  # oracle variant: borrow the sham of the label before "_or"
            base = json.load(open(os.path.join(HERE, f"replay_{l.split('_or')[0]}.json")))
            sham = {r["seed"]: r for r in base if r["t0"] is None and "err" not in r}
        print(f"\n== {l}: minimum same-side wheel distance (mm) in the 0.3 s after onset; jump vs sham (same seed, same window); "
              f"wheels touch at 172 mm")
        print("  t0 (s) | jump min (seeds 0 1 2)  | sham min (seeds)       | paired diff mean | contacts jump / sham")
        allj, alls, nj, ns = [], [], 0, 0
        for t0 in T0S:
            key = f"{t0:.2f}"
            jr = [r for r in R if r["t0"] == t0]
            jm = [r["win"][key][0] for r in sorted(jr, key=lambda r: r["seed"])]
            sm = [sham[r["seed"]]["win"][key][0] for r in sorted(jr, key=lambda r: r["seed"])]
            cj = sum(r["win"][key][1] for r in jr); cs = sum(sham[r["seed"]]["win"][key][1] for r in jr)
            nj += cj; ns += cs; allj += jm; alls += sm
            print(f"  {t0:6.2f} | {' '.join(f'{x:6.0f}' for x in jm)} | {' '.join(f'{x:6.0f}' for x in sm)} | "
                  f"{np.mean(np.array(jm) - np.array(sm)):+8.1f} | {cj} / {cs}")
        allj, alls = np.array(allj), np.array(alls)
        print(f"  ALL: mean paired diff {np.mean(allj - alls):+.1f} mm; windows below 220 mm jump {int((allj < 220).sum())} / sham "
              f"{int((alls < 220).sum())} of {len(allj)}; below 190 mm {int((allj < 190).sum())} / {int((alls < 190).sum())}; "
              f"contacts in window {nj} / {ns}; lowest jump {allj.min():.0f} vs sham {alls.min():.0f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run([tuple(a.split("=", 1)) for a in sys.argv[2:]])
    else:
        report(sys.argv[2:])

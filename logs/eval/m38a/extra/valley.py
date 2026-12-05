"""Valley test: 0.50 m road (robot 0.449 m wide) between two 15 deg slopes; paired swerves (vx 1.5-4 m/s, yaw +-0.4-0.8 rad/s
then the opposite turn, 30 s); training noise + IMU vibration 0.2 rad/s; delay drifting 0-20 ms (OU); 2 % packet loss.
10 seeds x m36b / m38 / m38a, identical draws per seed.  python valley.py run|report|video"""
import json, os, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
H = "/home2/home/narmety_vamshi/rith_wheeltest"; EV = f"{H}/video/eval_scenario_video.py"; OUT = f"{H}/valley"
MODELS = {"m36b": (f"{H}/m36b/model_6997_jit.pt", f"{H}/m36b/deploy.yaml"), "m38": (f"{H}/m38/final.pt", f"{H}/m38/deploy.yaml"),
          "m38a": (f"{H}/m38a/pkg/final.pt", f"{H}/m38a/pkg/deploy.yaml")}
PY = "/home2/home/narmety_vamshi/.conda/envs/dhav/bin/python"


def sched(k):
    """Forward speed 1.5-4 m/s, a new value every 2-4 s (the stick); no yaw on the stick: the driver steers."""
    r = np.random.default_rng(500 + k); t, out = 0.0, []
    while t < 30.0:
        out.append(f"{round(t, 2):g}:{round(float(r.uniform(1.5, 4.0)), 2):g},0,0"); t += float(r.uniform(2.0, 4.0))
    return out


def targets(k):
    """Sideways target of the driver: a new one every 2-4 s, 0 (the road) 30 % of the time, else U(-3, 3) m up a slope."""
    r = np.random.default_rng(900 + k); t, out = 0.0, []
    while t < 30.0:
        y = 0.0 if r.random() < 0.3 else round(float(r.uniform(-3.0, 3.0)), 2)
        out.append(f"{round(t, 2):g}:{y:g}"); t += float(r.uniform(2.0, 4.0))
    return ",".join(out)


def argv(m, k, video=False):
    pol, dep = MODELS[m]; o = f"{OUT}/{'video' if video else 'k%d' % k}/{m}"
    a = [PY, "-W", "ignore", EV, "--policy", pol, "--deploy-cfg", dep, "--name", f"valley_{m}_k{k}", "--seed", str(1 + 1000 * k),
         "--out", o, "--leg-curve", "measured", "--leg-brake", "mirror", "--actuator-model", "auto", "--fall-tilt-deg", "70",
         "--no-plot", "--settle-s", "1", "--stuck-s", "5", "--cmd-schedule", *sched(k), "--duration", "30",
         "--heading-hold", "line", "--heading-wz-max", "1.0", "--lookahead", "2.0",
         "--terrain", "flat", "--track-len", "140", "--runup", "3", "--wheel-w", "34",
         "--obs-noise", "1", "--gyro-vib", "0.2", "--latency-ms", "0", "20", "--latency-profile", "ou", "--latency-ou-tau", "0.5",
         "--miss-tick", "0.02"]
    if video:
        a += ["--video", "--video-width", "640", "--video-height", "540"]
    return a, o


def run1(job):
    m, k, video = job; a, o = argv(m, k, video); os.makedirs(o, exist_ok=True)
    if os.path.exists(f"{o}/metrics.json"): return
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", XT_VALLEY="15,0.50,160", XT_CAM="4.5,-28,180",
               XT_VALLEY_TARGETS=targets(k),
               MUJOCO_GL="egl")
    with open(f"{o}/run.log", "w") as f:
        subprocess.run(a, stdout=f, stderr=subprocess.STDOUT, env=env)


def result(m, k, sub=None):
    o = f"{OUT}/{sub or 'k%d' % k}/{m}"
    mm = json.load(open(f"{o}/metrics.json"))["metrics"]; z = np.load(f"{o}/timeseries.npz")
    py = z["py"]; t = z["t"]; on = np.abs(py) > 0.30
    left = bool((np.abs(py) > 4.5).any())   # off the 4 m slopes onto the shelf: the course, not the policy
    oc = ("left valley " if left else "") + ("FALL" if mm.get("fell") else ("self-contact" if mm.get("self_collision") else ("stall" if mm.get("end_reason") == "stuck" else "pass")))
    return oc, dict(slope=float(on.mean()), ymax=float(np.abs(py).max()), roll=float(np.degrees(np.abs(z["roll"]).max())),
                    run=float(mm.get("run_time_s") or 0), path=float(mm.get("path_len_m") or mm.get("distance_m") or 0),
                    cause=mm.get("fall_cause"), t_fall=mm.get("fall_time_s"))


if sys.argv[1] == "run":
    with ThreadPoolExecutor(30) as ex: list(ex.map(run1, [(m, k, False) for k in range(10) for m in MODELS]))
    print("done")
elif sys.argv[1] == "video":
    with ThreadPoolExecutor(3) as ex: list(ex.map(run1, [(m, int(sys.argv[2]), True) for m in MODELS]))
    print("video runs done")
else:
    print("| seed | " + " | ".join(MODELS) + " |"); print("|---|---|---|---|")
    tot = {m: 0 for m in MODELS}; agg = {m: [] for m in MODELS}; fails = {m: {} for m in MODELS}
    for k in range(10):
        row = []
        for m in MODELS:
            oc, d = result(m, k); agg[m].append(d); tot[m] += oc == "pass"
            if oc != "pass": fails[m][oc] = fails[m].get(oc, 0) + 1
            row.append(oc + ("" if oc == "pass" else f" @{d['t_fall'] or 0:.1f}s") + f" (slope {100*d['slope']:.0f}%, roll {d['roll']:.0f}°)")
        print(f"| {k} | " + " | ".join(row) + " |")
    print("| **passes** | " + " | ".join(f"**{tot[m]} / 10**" for m in MODELS) + " |")
    for m in MODELS:
        a = agg[m]
        print(f"{m}: time on the slopes {100*np.mean([x['slope'] for x in a]):.0f}%, highest lateral offset {max(x['ymax'] for x in a):.2f} m, "
              f"max roll {max(x['roll'] for x in a):.0f}° (mean of per-run max {np.mean([x['roll'] for x in a]):.0f}°), failures {fails[m]}")

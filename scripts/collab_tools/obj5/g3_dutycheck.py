"""Mars: per-joint >= 95 % share (dash window) for m36b alone vs the m36b pattern takeover (same metric as g3_cma)."""
import glob, json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.expanduser("~/claude_stab/obj5"))
import g3_cma as G
NM = ["FL_hip", "FL_thigh", "FL_knee", "FL_wheel", "FR_hip", "FR_thigh", "FR_knee", "FR_wheel",
      "RL_hip", "RL_thigh", "RL_knee", "RL_wheel", "RR_hip", "RR_thigh", "RR_knee", "RR_wheel"]
def run(cfg, seed, lat=0):
    d = tempfile.mkdtemp(prefix="g3d_", dir=os.path.join(G.H, "obj5", "g3", "tmp"))
    cp = os.path.join(d, "cfg.json"); json.dump(cfg, open(cp, "w"))
    env = dict(os.environ, XT_G3=cp, XT_WHEEL_W="34", XT_LEG_BRAKE="mirror", XT_EVAL_DUTY="1", MUJOCO_GL="egl",
               OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=G.EV)
    cmd = [G.PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(G.PK, "final.pt"), "--deploy-cfg",
           os.path.join(G.PK, "deploy.yaml"), "--name", "g3", "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", d, "--cmd-vel", "7", "0", "0", "--distance", "100",
           "--heading-hold", "line", "--latency-ms", str(lat)]
    subprocess.run(cmd, cwd=G.EV, env=env, capture_output=True, text=True)
    ts = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
    z = np.load(glob.glob(os.path.join(d, "**", "duty.npz"), recursive=True)[0])
    t = ts["t"]; c95 = z["c95"].astype(float); dec = int(z["decimation"])
    t0 = float(t[np.argmax(ts["cmd_vx"] > 0.1)]); n = min(len(c95), len(t)); mm = t[:n] >= t0
    sh = c95[:n][mm].sum(0) / (mm.sum() * dec)
    late = t[:n] >= 7.0
    shl = c95[:n][late].sum(0) / (late.sum() * dec)
    subprocess.run(["rm", "-rf", d])
    return sh, shl
cfg = G.decode(np.zeros(20), "A", 0.57)
for lab, c in (("m36b alone", dict(cfg, v_on=99.0)), ("pattern takeover", cfg)):
    for s in (0, 1):
        sh, shl = run(c, s)
        print(f"{lab} seed {s}: dash " + " ".join(f"{NM[i]} {100 * sh[i]:.0f}" for i in range(16)))
        print(f"{'':>18} after 7 s: " + " ".join(f"{NM[i]} {100 * shl[i]:.0f}" for i in range(16)))

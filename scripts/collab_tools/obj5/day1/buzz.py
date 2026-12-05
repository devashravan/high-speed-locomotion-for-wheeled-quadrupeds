"""Buzz / chatter risk (5 Dec, sim2real gap list): per model, run nominal cmd-7 dashes and steady cmd-3 runs (W34,
measured legs, mirrored braking, obs noise 1) keeping the time series, then report per joint group:
  r1  = lag-1 autocorrelation of the action STEP (a_t - a_{t-1}); strongly negative (~-0.5 or below) = the target
        alternates every tick ("Nyquist buzz", Go2 report: -0.70 buzzed on hardware, +0.4 after the fix)
  dA  = RMS action step (action units) and the share of steps that reverse sign.
Usage (Mars): python buzz.py pkg_a pkg_b ..."""
import glob, json, os, subprocess, sys, tempfile
import numpy as np

H = os.path.expanduser("~/claude_stab")
EV = os.path.join(H, "rith_hw"); PY = os.path.expanduser("~/venvs/dhav/bin/python")
GROUPS = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "knee": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}
CASES = {"dash7": ["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"],
         "cmd3": ["--cmd-vel", "3", "0", "0", "--duration", "10", "--heading-hold", "line"]}


def run(pkg, case, seed):
    d = tempfile.mkdtemp(prefix="buzz_")
    env = dict(os.environ, XT_WHEEL_W="34", XT_LEG_BRAKE="mirror", MUJOCO_GL="egl", OMP_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=EV)
    P = os.path.join(H, "ckpt", pkg)
    subprocess.run([PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", f"{P}/final.pt", "--deploy-cfg", f"{P}/deploy.yaml",
                    "--name", case, "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1", "--leg-curve",
                    "measured", "--no-plot", "--out", d] + CASES[case], cwd=EV, env=env, capture_output=True)
    z = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
    a, t = z["actions"], z["t"]
    subprocess.run(["rm", "-rf", d])
    k = t > (t[0] + 3.0)                     # skip the launch
    return a[k]


def stats(A):
    da = np.diff(A, axis=0)
    out = {}
    for g, cols in GROUPS.items():
        x = da[:, cols]
        r1 = np.mean([np.corrcoef(x[1:, j], x[:-1, j])[0, 1] for j in range(x.shape[1])])
        rev = np.mean(np.sign(x[1:]) != np.sign(x[:-1]))
        out[g] = (r1, float(np.sqrt((x ** 2).mean())), rev)
    return out


if __name__ == "__main__":
    for pkg in sys.argv[1:]:
        for case in CASES:
            S = [stats(run(pkg, case, s)) for s in range(3)]
            line = "  ".join(f"{g} r1 {np.mean([s[g][0] for s in S]):+.2f} dA {np.mean([s[g][1] for s in S]):.3f} "
                             f"rev {np.mean([s[g][2] for s in S]):.2f}" for g in GROUPS)
            print(f"{pkg:14s} {case:5s} | {line}", flush=True)

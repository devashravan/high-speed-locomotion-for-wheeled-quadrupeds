"""Gear-3 CMA-ES search inside the judge-style evaluator (Mars CPU, 4 Dec; plan step 4).
m36b launches; at 6.1 m/s the scripted pattern (g3_takeover.py) takes over and morphs its leg timing from m36b's
(FR 0.50 / RL 0.57 / RR 0.07 behind FL) to the chain's target over OFF_MORPH s. CMA-ES tunes 20 numbers: stride period,
thigh / calf amplitude and offset per leg type, wheel offset, and IMU feedback gains (pitch -> thigh / calf, roll -> calf
/ hip, yaw -> wheels). Physics = the evaluator's (measured leg curve, mirrored braking, W damping, delay, contacts).
Score per dash (one seed per candidate, seeds rotate per generation; finalists are re-checked on many seeds later):
  fell: -20 + 2 x seconds survived after takeover
  else: mean vx after the morph (+1 s) + 0.3 x (peak - mean) in that window
  minus: gate gap < 285 mm: (285 - gap) / 20 ; self-contact: 3 ; airborne share (50 Hz ticks with zero ground force)
  above AIR_MAX: (air - AIR_MAX) x 20 ; worst joint's share at >= 95 % torque over the dash above 0.353: (s - 0.353) x 20
Usage (Mars): python g3_cma.py <tag> <family A|B> <lag> [gens 40] [lam 18] [lat 0]
Writes g3/<tag>.log, g3/<tag>.json (best x, decoded cfg, score history)."""
import json, math, os, subprocess, sys, tempfile, time
import multiprocessing as mp
import numpy as np

H = os.path.expanduser("~/claude_stab")
EV = os.path.join(H, "rith_g3")
PY = os.path.expanduser("~/venvs/dhav/bin/python")
PK = os.path.join(H, "ckpt", "pkg_m36b_6997")
PAT = os.path.join(H, "obj5", "g3", "m36b_w34.json")
OFF_MORPH, AIR_MAX, W = 2.0, 0.40, 34
DUTY_BASE = np.array([0, 20, 20, 6.5, 0, 20.5, 20, 6.5, 0, 5, 49.5, 26, 0, 5, 49.5, 26]) / 100.0
NAMES = ["T_scale", "th_amp_f", "th_amp_r", "th_bias_f", "th_bias_r", "kn_amp_f", "kn_amp_r", "kn_bias_f", "kn_bias_r",
         "wh_add", "ptp", "ptd", "pkp", "pkd", "rkp", "rkd", "rhp", "rhd", "ywp", "ywd"]
X0 = np.array([1.0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], float)
SC = np.array([0.05, 0.1, 0.1, 0.05, 0.05, 0.1, 0.1, 0.05, 0.05, 2.0, 0.15, 0.03, 0.15, 0.03, 0.15, 0.03, 0.15, 0.03, 1.0, 0.3])
LO = np.array([0.8, 0.6, 0.6, -0.3, -0.3, 0.6, 0.6, -0.3, -0.3, -10, -1, -.2, -1, -.2, -1, -.2, -1, -.2, -8, -3])
HI = np.array([1.25, 1.6, 1.6, 0.3, 0.3, 1.5, 1.5, 0.3, 0.3, 10, 1, .2, 1, .2, 1, .2, 1, .2, 8, 3])


def decode(u, fam, lag):
    x = np.clip(X0 + SC * u, LO, HI)
    kn = {k: float(v) for k, v in zip(NAMES[:10], x[:10])}
    if fam == "A":
        kn.update(off_FR=0.5, off_RL=lag, off_RR=(lag + 0.5) % 1.0)
    else:
        kn.update(off_FR=0.0, off_RL=lag, off_RR=lag)
    ptp, ptd, pkp, pkd, rkp, rkd, rhp, rhd, ywp, ywd = x[10:]
    fb = [ptp, ptd, pkp, pkd, rkp, rkd, rhp, rhd, 0.0, 0.0, ywp, ywd, 0.0, 0.0, 0.0]
    return {"pattern": json.load(open(PAT)), "knobs": kn, "fb": [float(v) for v in fb], "v_on": float(os.environ.get("G3_VON", "6.1")), "t0": float(os.environ.get("G3_T0", "5.0")),
            "morph_s": 0.0, "off_morph_s": OFF_MORPH}


def evaluate(args):
    cfg, seed, lat = args
    d = tempfile.mkdtemp(prefix="g3_", dir=os.path.join(H, "obj5", "g3", "tmp"))
    cp = os.path.join(d, "cfg.json")
    json.dump(cfg, open(cp, "w"))
    env = dict(os.environ, XT_G3=cp, XT_WHEEL_W=str(W), XT_LEG_BRAKE="mirror", XT_EVAL_DUTY="1", MUJOCO_GL="egl",
               PYTHONUTF8="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=EV)
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(PK, "final.pt"), "--deploy-cfg",
           os.path.join(PK, "deploy.yaml"), "--name", "g3", "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", d, "--cmd-vel", "7", "0", "0", "--distance", "100",
           "--heading-hold", "line", "--latency-ms", str(lat)]
    try:
        r = subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, timeout=900)
        return score_dir(d, r.stdout, lat)
    except Exception as e:  # noqa: BLE001
        return {"score": -50.0, "err": str(e)[:200]}
    finally:
        subprocess.run(["rm", "-rf", d])


def score_dir(d, stdout, lat=0):
    import glob
    mj = glob.glob(os.path.join(d, "**", "metrics.json"), recursive=True)
    if not mj:
        return {"score": -50.0, "err": "no metrics " + stdout[-300:]}
    m = json.load(open(mj[0]))
    mt = m["metrics"]
    ts = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
    t, vx, grf = ts["t"], ts["vx"], ts["grf_total"]
    t_on = None
    for line in stdout.splitlines():
        if "[g3] takeover at t" in line:
            t_on = float(line.split("takeover at t")[1].split()[0])
    out = {"fell": bool(mt.get("fell")), "gap": float(mt.get("wheel_gap_min_mm", 0) or 0)}
    selfc = len(m.get("contacts", {}).get("self_pairs", {}) or {}) > 0
    out["selfc"] = selfc
    if t_on is None:
        out["score"] = -40.0
        return out
    if out["fell"]:
        out["score"] = -30.0 + 2.0 * min(t[-1] - t_on, 10.0)    # always below any finished run (fixed 4 Dec 20:10)
        out["surv"] = float(t[-1] - t_on)
        return out
    w = t >= t_on + OFF_MORPH + 1.0
    if w.sum() < 20:
        out["score"] = -10.0
        return out
    vm, vp = float(vx[w].mean()), float(vx[w].max())
    air = float((grf[w] < 1.0).mean())
    sc = vm + 0.3 * (vp - vm)
    pen = 0.0
    # G3_GAPMIN = "293" or per delay "0:293,20:260" (m36b's own 12-seed minima: wheels never closer than the parent)
    gspec = os.environ.get("G3_GAPMIN", "285")
    gmin = float(dict(kv.split(":") for kv in gspec.split(",")).get(str(lat), 285)) if ":" in gspec else float(gspec)
    if out["gap"] < gmin:
        pen += (gmin - out["gap"]) / 10.0
    if selfc:
        pen += 3.0
    if air > AIR_MAX:
        pen += (air - AIR_MAX) * 20.0
    dz = glob.glob(os.path.join(d, "**", "duty.npz"), recursive=True)
    worst = float("nan")
    if dz:
        z = np.load(dz[0])
        c95 = z["c95"].astype(float); dec = int(z["decimation"])
        t0 = float(t[np.argmax(ts["cmd_vx"] > 0.1)])
        n = min(len(c95), len(t))
        mm = t[:n] >= t0
        share = c95[:n][mm].sum(0) / (mm.sum() * dec)
        # this evaluator's duty metric counts REQUESTED torque >= 95 % (past no-load the limit is ~0, so it reads higher
        # than rt_rules' applied-torque metric: m36b rear knee 0.50 here vs 0.34-0.35 there). Rule here: no joint above
        # max(0.353, m36b's own share + 0.01) (m36b per joint, Mars g3_dutycheck.py, seeds 0-1).
        ex = share - np.maximum(0.353, DUTY_BASE + 0.01)
        worst = float(ex.max())
        if worst > 0:
            pen += worst * 20.0
    out.update(score=sc - pen, v_mean=vm, v_peak=vp, air=air, duty_worst=worst, t100=mt.get("dash_time_s"))
    return out


def main():
    tag, fam, lag = sys.argv[1], sys.argv[2], float(sys.argv[3])
    gens = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    lam = int(sys.argv[5]) if len(sys.argv) > 5 else 18
    lats = [int(v) for v in (sys.argv[6] if len(sys.argv) > 6 else "0").split(",")]
    lat = lats[0]
    os.makedirs(os.path.join(H, "obj5", "g3", "tmp"), exist_ok=True)
    logf = open(os.path.join(H, "obj5", "g3", f"{tag}.log"), "a")
    def log(s):
        logf.write(s + "\n"); logf.flush()
    n = len(X0); mu = lam // 2
    wts = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); wts /= wts.sum(); mueff = 1 / np.sum(wts ** 2)
    cc, cs = 4 / (n + 4), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, sigma = np.zeros(n), 0.5
    pc, ps, C = np.zeros(n), np.zeros(n), np.eye(n)
    best = (-1e9, None, None)
    rng = np.random.default_rng(int(1000 * lag) + (0 if fam == "A" else 7))
    pool = mp.Pool(lam * len(lats))
    log(f"start {time.strftime('%H:%M')} fam {fam} lag {lag} gens {gens} lam {lam} lat {lat}")
    # generation 0 also scores the unchanged centre (control)
    for g in range(gens):
        Bm, D = np.linalg.eigh(C)[1], np.sqrt(np.maximum(np.linalg.eigh(C)[0], 1e-20))
        Z = rng.standard_normal((lam, n))
        Y = Z @ np.diag(D) @ Bm.T
        X = m + sigma * Y
        if g == 0:
            X[0] = m
        seed = g % 12
        raw = pool.map(evaluate, [(decode(x, fam, lag), seed, L) for x in X for L in lats])
        res = []
        for i in range(lam):
            rr = raw[i * len(lats):(i + 1) * len(lats)]
            r = dict(rr[0]); r["score"] = float(np.mean([q["score"] for q in rr]))
            r["fell"] = any(q.get("fell", True) for q in rr); r["gap"] = min(q.get("gap", 0.0) for q in rr)
            r["selfc"] = any(q.get("selfc", False) for q in rr)
            if len(rr) > 1:
                r["by_lat"] = {str(L): {k: q.get(k) for k in ("v_mean", "v_peak", "t100", "air", "gap", "fell")} for L, q in zip(lats, rr)}
                if any("v_mean" not in q for q in rr):
                    r.pop("v_mean", None)
            res.append(r)
        f = np.array([r["score"] for r in res])
        idx = np.argsort(-f)
        if f[idx[0]] > best[0]:
            best = (float(f[idx[0]]), X[idx[0]].copy(), res[idx[0]])
        log(f"gen {g:3d} seed {seed} best {f[idx[0]]:+.3f} median {np.median(f):+.3f} sigma {sigma:.3f} | top: "
            + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[idx[0]].items()}))
        with open(os.path.join(H, "obj5", "g3", f"{tag}_all.jsonl"), "a") as fa:     # every finished candidate
            for x, r in zip(X, res):
                if not r.get("fell", True) and "v_mean" in r:
                    fa.write(json.dumps({"gen": g, "seed": seed, "u": x.tolist(), **r}) + "\n")
        xold = m.copy()
        m = X[idx[:mu]].T @ wts
        y = (m - xold) / sigma
        Cinvsqrt = Bm @ np.diag(1 / D) @ Bm.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (Cinvsqrt @ y)
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * y
        Yk = (X[idx[:mu]] - xold) / sigma
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (not hs) * cc * (2 - cc) * C) + cmu * (Yk.T @ np.diag(wts) @ Yk)
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        json.dump({"tag": tag, "fam": fam, "lag": lag, "gen": g, "best_score": best[0], "best_res": best[2],
                   "best_u": best[1].tolist(), "best_cfg": decode(best[1], fam, lag), "mean_u": m.tolist(),
                   "mean_cfg": decode(m, fam, lag)}, open(os.path.join(H, "obj5", "g3", f"{tag}.json"), "w"), indent=1)
    log(f"done {time.strftime('%H:%M')} best {best[0]:+.3f}")
    pool.close()


if __name__ == "__main__":
    main()

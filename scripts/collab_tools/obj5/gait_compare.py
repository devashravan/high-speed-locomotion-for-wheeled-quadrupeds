"""Gait on 10 cm blocks: Robust3 vs m35 @6500 (laptop physics-rate logs rt_runs/<arm>/subon_w34_l0_s<seed>_blk).
Per run (t > 3 s, before any fall): mean forward speed, body height mean / std, pitch and roll std, airborne share
(total ground force < 20 N), stride frequency (FFT of the front-left thigh), calf / thigh swing range (p5-p95), wheel
speed mean, self-contact time."""
import os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
J = [f"{l}_{j}" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
for arm in ("robust3", "m35_6500", "rt3r15", "rt3r25"):
    for s in (2, 4):
        d = os.path.join(H, "rt_runs", arm, f"subon_w34_l0_s{s}_blk")
        f = os.path.join(d, "timeseries.npz")
        if not os.path.exists(f):
            print(arm, s, "missing"); continue
        z = np.load(f)
        t = z["t"]; m = t > 3.0
        if not m.any():
            print(arm, s, "too short"); continue
        dt = np.median(np.diff(t))
        vx = z["vx"][m]; hgt = z["height"][m] if "height" in z.files else z["pz"][m]
        grf = z["grf_total"][m]
        jp = z["jpos"][m]
        th = jp[:, 1] - jp[:, 1].mean()
        fr = np.fft.rfftfreq(len(th), dt); sp = np.abs(np.fft.rfft(th)); band = (fr > 0.8) & (fr < 8)
        fstr = fr[band][np.argmax(sp[band])] if band.any() else np.nan
        rng = lambda c: np.percentile(jp[:, c], 95) - np.percentile(jp[:, c], 5)
        wheel = np.abs(z["jvel"][m][:, [3, 7, 11, 15]]).mean()
        sc = z["self_contacts"][m] if "self_contacts" in z.files else np.zeros_like(vx)
        print(f"{arm:9s} s{s}: T {t[-1]:5.1f}s  vx {vx.mean():.2f}  height {hgt.mean():.3f}+-{hgt.std():.3f}  pitch sd "
              f"{np.degrees(z['pitch'][m]).std():4.1f}  roll sd {np.degrees(z['roll'][m]).std():4.1f} deg  airborne "
              f"{100 * (grf < 20).mean():4.1f} %  stride {fstr:.2f} Hz  range thigh F/R {rng(1):.2f}/{rng(9):.2f}  calf F/R "
              f"{rng(2):.2f}/{rng(10):.2f} rad  wheel |w| {wheel:.1f}  self-contact steps {int((np.asarray(sc) > 0).sum())}")

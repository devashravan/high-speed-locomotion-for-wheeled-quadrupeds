"""Flat-to-blocks entry (rt_runs/<arm>/subon_w34_l0_s<seed>_fb): speed on the flat run-up end and on the block section
(x = 33..103 m incl. the 3 m start), airborne share and stride frequency on the blocks, fall / self-contact."""
import glob, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
for d in sorted(glob.glob(os.path.join(H, "rt_runs", "*", "subon_w34_l0_s*_fb"))):
    f = os.path.join(d, "timeseries.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f)
    t, x, vx = z["t"], z["px"] - z["px"][0], z["vx"]
    dt = np.median(np.diff(t))
    flat = (x > 20) & (x < 30)
    blk = (x > 33.5) & (x < 103)
    blk1 = (x > 33.5) & (x < 45)
    if blk.sum() < 10:
        print(os.path.relpath(d, H), "did not reach the blocks; x_end %.1f" % x[-1]); continue
    tb = t[blk][-1] - t[blk][0]
    jp = z["jpos"][blk]; th = jp[:, 1] - jp[:, 1].mean()
    fr = np.fft.rfftfreq(len(th), dt); sp = np.abs(np.fft.rfft(th)); band = (fr > 0.8) & (fr < 8)
    print(f"{os.path.relpath(d, os.path.join(H, 'rt_runs')):30s} flat 20-30 m {vx[flat].mean():.2f} | blocks first 11 m {vx[blk1].mean():.2f}"
          f" | blocks section {(x[blk][-1] - x[blk][0]) / max(tb, 1e-6):.2f} m/s over {x[blk][-1] - x[blk][0]:.0f} m | airborne "
          f"{100 * (z['grf_total'][blk] < 20).mean():4.1f} % | stride {fr[band][np.argmax(sp[band])]:.2f} Hz | thigh swing "
          f"{np.percentile(jp[:, 1], 95) - np.percentile(jp[:, 1], 5):.2f} rad | end x {x[-1]:.0f} m t {t[-1]:.1f} s")

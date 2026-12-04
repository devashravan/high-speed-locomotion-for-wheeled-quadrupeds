"""Leg phase offsets from the joint motion (not contacts, which chatter on the rear wheels): fundamental-harmonic phase of
each thigh angle and each axle's fore-aft position relative to its hip, at the stride frequency (FFT peak of FL thigh),
sprint only (t >= T0). Offsets are 'how far behind FL' in stride fractions (0.5 = opposite).
Usage: python g3_phase.py <run dir> [...] [--t0 6]"""
import os, sys
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith("--")]
T0 = float(sys.argv[sys.argv.index("--t0") + 1]) if "--t0" in sys.argv else 6.0
for d in args:
    z = np.load(os.path.join(d, "sub.npz"), allow_pickle=True)
    t = z["t"]; m = t >= t[0] + T0; t = t[m]; q = z["q"][m]; ap = z["axle_p"][m]; hp = z["hip_p"][m]; R = z["base_R"][m]
    dt = float(np.median(np.diff(t)))
    x = q[:, 1] - q[:, 1].mean()
    fr = np.fft.rfftfreq(len(x), dt); sp = np.abs(np.fft.rfft(x)); bd = (fr > 1) & (fr < 8)
    f0 = fr[bd][np.argmax(sp[bd])]
    e = np.exp(-2j * np.pi * f0 * (t - t[0]))
    def ph(sig):
        return np.angle(np.sum((sig - sig.mean()) * e))
    out = []
    for name, sigs in (("thigh", [q[:, 1 + 4 * i] for i in range(4)]),
                       ("axle x", [np.einsum("ij,ij->i", ap[:, i] - hp[:, i], R[:, :, 0]) for i in range(4)])):
        p = [ph(s) for s in sigs]
        off = [((p[0] - pi) / (2 * np.pi)) % 1.0 for pi in p]
        out.append(f"{name}: FR {off[1]:.2f} RL {off[2]:.2f} RR {off[3]:.2f}")
    print(f"{os.path.relpath(d)}  stride {1000 / f0:.0f} ms | " + " | ".join(out))

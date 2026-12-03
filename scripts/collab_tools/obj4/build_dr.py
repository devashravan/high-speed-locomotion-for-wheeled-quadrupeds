"""Detector rule, step 3 (4 Dec): build the rule variants and check them.
1. Builds dr/off.pt (0 mm shift), dr/r85.pt (thr 0.85, width 0.10), dr/r95.pt (thr 0.95, width 0.04); 60 mm front forward,
   rear back.
2. Identity: off.pt vs the parent on random and on real inputs (must be exactly equal).
3. Alignment (needs a dump: python build_dr.py align <timeseries.npz with net_in>): the features the wrapper cuts from
   the policy input vs the features det_train.py built from the logged joints; and the wrapper's probability vs the
   latency trace.
Usage: python build_dr.py build | python build_dr.py align <npz>"""
import os, sys
import numpy as np
import torch
import detrule
import det_train as T

H = os.path.dirname(os.path.abspath(__file__))
PARENT = r"D:\inter iit\collab\sub_m22\m22_5342\final.pt"
DET = os.path.join(H, "det_model.pt")
VAR = {"off": (0.0, 0.0, 0.85, 0.10), "r85": (60.0, -60.0, 0.85, 0.10), "r95": (60.0, -60.0, 0.95, 0.04)}


def build():
    os.makedirs(os.path.join(H, "dr"), exist_ok=True)
    for k, (f, r, thr, w) in VAR.items():
        detrule.build(PARENT, DET, os.path.join(H, "dr", f"{k}.pt"), f, r, thr, w)
    base = torch.jit.load(PARENT, map_location="cpu")
    off = torch.jit.load(os.path.join(H, "dr", "off.pt"), map_location="cpu")
    r85 = torch.jit.load(os.path.join(H, "dr", "r85.pt"), map_location="cpu")
    torch.manual_seed(0)
    x = torch.randn(512, 360) * 0.5
    x[:, :18] = 0.0
    x[:, 15] = 6.0                                     # newest command vx = 6 (gate open)
    with torch.no_grad():
        d0 = (off(x) - base(x)).abs().max().item()
        p = r85.prob(x)
        d1 = (r85(x) - base(x)).abs().max().item()
    print(f"identity off vs parent: max |diff| {d0:.3e}; r85 on random inputs: max |diff| {d1:.3f}, "
          f"p > 0.85 on {int((p > 0.85).sum())}/512 random rows")
    print("off-vector (r85):", [round(v, 3) for v in r85.off.tolist()])


def align(npz):
    z = dict(np.load(npz))
    X = torch.tensor(z["net_in"])
    m = torch.jit.load(os.path.join(H, "dr", "r85.pt"), map_location="cpu")
    h = X.shape[1] // 60
    n = X.shape[0]
    jp = X[:, 9 * h:25 * h].reshape(n, h, 16)[:, -1].numpy()
    jv = X[:, 25 * h:41 * h].reshape(n, h, 16)[:, -1].numpy()
    la = X[:, 41 * h:57 * h].reshape(n, h, 16)[:, -1].numpy()
    c = X[:, 3 * (h - 1):3 * h].numpy()
    jp_log = z["jpos"] - T.DEF
    la_log = np.concatenate([np.zeros((1, 16)), z["actions"][:-1]], 0)
    legs = T.LEGS
    print(f"frames {n}, history {h}")
    print(f"newest cmd vs logged cmd: max |diff| {np.abs(c[:, 0] - z['cmd_vx']).max():.3f}")
    print(f"joint_pos (legs) newest frame vs log: mean |diff| {np.abs(jp[:, legs] - jp_log[:, legs]).mean():.4f} "
          f"(noise + encoder bias expected <= ~0.025)")
    print(f"joint_vel newest frame vs log x0.05: mean |diff| {np.abs(jv - z['jvel'] * 0.05).mean():.4f} (noise <= 0.025)")
    print(f"last_action newest frame vs previous logged action: max |diff| {np.abs(la - la_log).max():.4f}")
    jp_old = X[:, 9 * h:25 * h].reshape(n, h, 16)[:, 0].numpy()
    print(f"oldest frame joint_pos vs log 5 ticks back: mean |diff| {np.abs(jp_old[5:, legs] - jp_log[:-5, legs]).mean():.4f}")
    with torch.no_grad():
        p = m.prob(X).numpy()
    lat = np.concatenate([[z["latency_ms"][0]], z["latency_ms"][:-1]])
    rises = T.rises(z["latency_ms"])
    hit = sum(any(p[t:t + 15] > 0.85) for t in rises)
    print(f"wrapper p > 0.85: {int((p > 0.85).sum())} ticks; rises {len(rises)}, detected within 15 ticks {hit}")
    gap = T.D.gaps(z["jpos"]).min(1)
    print(f"min wheel gap {gap.min() * 1000 if gap.max() < 5 else gap.min():.0f}; ticks with gap < 220: {int((gap < (0.22 if gap.max() < 5 else 220)).sum())}")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else align(sys.argv[2])

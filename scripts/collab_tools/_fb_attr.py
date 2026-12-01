"""Laptop (1 Dec): why does m14 hold back on the football pitch? Recorded policy inputs (XT_DUMP_OBS=1) of a pitch run and
a flat run. (1) the policy's own speed estimate against the true speed; (2) input-swap test: pitch frames while the robot
rolls at 3.3-3.9 m/s, one input group at a time replaced by the same group of flat-run frames at the same true speed;
how much do the wheel targets and the thigh targets move towards what the policy asks on flat?
Layout (6 frames x 60, term-major, oldest first): commands 0:3h, gyro 3h:6h, gravity 6h:9h, joint pos 9h:25h,
joint vel 25h:41h, last action 41h:57h, pose 57h:60h."""
import glob

import numpy as np
import torch

POL = r"D:\inter iit\collab\sub_m14\c3289\final.pt"
pol = torch.jit.load(POL, map_location="cpu").eval()
eb = pol
for _ in range(8):
    if hasattr(eb, "estimator"):
        break
    eb = eb.base
sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])


def load(name):
    z = np.load(glob.glob(rf"D:\inter iit\rith-eval-local\out\{name}\**\timeseries.npz", recursive=True)[0])
    k0 = int(np.argmax(z["cmd_vx"] > 0.1))
    n = min(len(z["net_in"]), len(z["vx"]))
    return z["net_in"][:n], z["vx"][:n], z["t"][:n] - z["t"][k0], z["actions"][:n]


with torch.no_grad():
    data = {}
    for nm in ("fbdump_pitch", "fbdump_flat"):
        x, vx, t, act = load(nm)
        X = torch.from_numpy(x)
        vh = eb.estimator(X.index_select(1, sl))[:, 0].numpy()
        data[nm] = (X, vx, t, vh)
        print(f"== {nm}: speed estimate of the policy vs true speed")
        for a, b in ((0.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 5), (5, 9.5)):
            m = (t >= a) & (t < b)
            print(f"   t {a:3.1f}-{b:3.1f} s: true vx {vx[m].mean():5.2f}  estimate {vh[m].mean():5.2f}  (estimate - true {np.mean(vh[m] - vx[m]):+.2f}, std {np.std(vh[m] - vx[m]):.2f})")
    Xp, vp, tp, _ = data["fbdump_pitch"]
    Xf, vf, tf, _ = data["fbdump_flat"]
    h = 6
    groups = {"gyro": (3 * h, 6 * h), "gravity": (6 * h, 9 * h), "joint pos": (9 * h, 25 * h), "joint vel": (25 * h, 41 * h),
              "last action": (41 * h, 57 * h), "pose": (57 * h, 60 * h)}
    W, TH, KN = [3, 7, 11, 15], [1, 5, 9, 13], [2, 6, 10, 14]
    ip = np.where((tp > 2.0) & (vp > 3.3) & (vp < 3.9))[0]
    # flat frames at the same true speed (the launch passes 3.3-3.9 once)
    jf = np.where((tf > 0.5) & (vf > 3.3) & (vf < 3.9))[0]
    print(f"\npitch frames {len(ip)} (rolling at 3.3-3.9 m/s), flat frames at the same speed {len(jf)}")
    rng = np.random.default_rng(0)
    pick = torch.from_numpy(rng.choice(jf, size=len(ip)))
    A_p, A_f = pol(Xp[ip]), pol(Xf[jf])
    print(f"policy on pitch frames: wheel target {5 * A_p[:, W].mean():5.1f} rad/s, |thigh action| {A_p[:, TH].abs().mean():.3f}, thigh std {A_p[:, TH].std():.3f}")
    print(f"policy on flat  frames: wheel target {5 * A_f[:, W].mean():5.1f} rad/s, |thigh action| {A_f[:, TH].abs().mean():.3f}, thigh std {A_f[:, TH].std():.3f}")
    print("swap ONE group of the pitch frames for the flat frames' group:")
    for g, (a, b) in groups.items():
        Xs = Xp[ip].clone()
        Xs[:, a:b] = Xf[pick][:, a:b]
        As = pol(Xs)
        print(f"   {g:12s}: wheel target {5 * As[:, W].mean():5.1f} rad/s, |thigh action| {As[:, TH].abs().mean():.3f}, thigh std {As[:, TH].std():.3f}")
    print("swap everything EXCEPT one group (flat frames with the pitch's group):")
    for g, (a, b) in groups.items():
        Xs = Xf[pick].clone()
        Xs[:, a:b] = Xp[ip][:, a:b]
        As = pol(Xs)
        print(f"   {g:12s}: wheel target {5 * As[:, W].mean():5.1f} rad/s, |thigh action| {As[:, TH].abs().mean():.3f}, thigh std {As[:, TH].std():.3f}")
    # per-group statistics of the two sets
    print("input statistics (newest frame), pitch | flat:")
    def st(X, a, b, sub=None):
        blk = X[:, a:b].reshape(X.shape[0], h, -1)[:, -1]
        if sub is not None:
            blk = blk[:, sub]
        return float(blk.abs().mean()), float(blk.std())
    for nm, a, b, sub, sc in (("gyro roll/pitch rad/s", 3 * h, 6 * h, [0, 1], 0.25), ("gyro yaw rad/s", 3 * h, 6 * h, [2], 0.25),
                              ("gravity x,y", 6 * h, 9 * h, [0, 1], 1.0), ("wheel vel rad/s", 25 * h, 41 * h, W, 0.05),
                              ("thigh vel rad/s", 25 * h, 41 * h, TH, 0.05), ("knee vel rad/s", 25 * h, 41 * h, KN, 0.05)):
        p, f = st(Xp[ip], a, b, sub), st(Xf[jf], a, b, sub)
        print(f"   {nm:22s}: mean |x| {p[0] / sc:6.2f} | {f[0] / sc:6.2f}   std {p[1] / sc:6.2f} | {f[1] / sc:6.2f}")

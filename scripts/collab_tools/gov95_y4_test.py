"""Unit checks (assert-based, Codex review 105 / 106) for the Y4 step-1 options in gov95.py: wheel speed fade,
calf cap, 'none' mode. Signed wheel speeds, all four wheels and legs. Run: python gov95_y4_test.py <ys3_jit> <tmp_dir>"""
import os
import subprocess
import sys

import torch

BASE, TMP = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(TMP, exist_ok=True)
W, CALF = [3, 7, 11, 15], [2, 6, 10, 14]
OTHER = [i for i in range(16) if i not in CALF]
LEGS = [i for i in range(16) if i not in W]
CALF_DEF = torch.tensor([-1.440000057220459, -1.440000057220459, -1.3752800226211548, -1.3752800226211548])


def build(name, *args):
    out = os.path.join(TMP, name + ".pt")
    subprocess.run([sys.executable, os.path.join(HERE, "gov95.py"), BASE, out, *args], check=True,
                   stdout=subprocess.DEVNULL)
    return torch.jit.load(out)


base = torch.jit.load(BASE)
torch.manual_seed(0)
N, H = 1024, 6
jv0 = H * (3 + 3 + 3 + 16) + 16 * (H - 1)


def obs(sign):
    x = torch.randn(N, 60 * H) * 0.3
    for k, j in enumerate(W):                       # distinct speeds per wheel, 30..43 rad/s, signed
        x[:, jv0 + j] = sign * (torch.linspace(30.0, 43.0, N) + 0.1 * k).roll(37 * k) * 0.05
    return x


with torch.no_grad():
    for sign in (1.0, -1.0):
        x = obs(sign)
        w = x[:, [jv0 + j for j in W]] / 0.05
        a0 = base(x)
        # 'none' = identity; 'none' + calf cap touches only calves and is an exact min
        assert torch.equal(build("none", "0.10", "measured", "none")(x), a0), "none mode must be identity"
        for q in (-0.94, -0.98, -1.02):
            a = build("k", "0.10", "measured", "none", "0", str(q))(x)
            cap = (q - CALF_DEF) / 0.25
            assert torch.allclose(a[:, CALF], torch.minimum(a0[:, CALF], cap), atol=1e-6), "calf cap is not min()"
            assert torch.equal(a[:, OTHER], a0[:, OTHER]), "calf cap changed another joint"
            assert float((CALF_DEF + 0.25 * a[:, CALF]).max()) <= q + 1e-5
        b0 = build("w0", "0.10", "measured", "wheels")(x)
        assert torch.equal(b0[:, LEGS], a0[:, LEGS]), "wheels mode changed a leg"
        for f0 in (39.0, 38.5):
            b1 = build("w1", "0.10", "measured", "wheels", str(f0))(x)
            assert torch.equal(b1[:, LEGS], a0[:, LEGS])
            t0, t1 = 5.0 * b0[:, W], 5.0 * b1[:, W]
            g = ((39.8 - w.abs()) / (39.8 - f0)).clamp(0.0, 1.0)
            # expected: motoring bound scaled by g, braking side untouched. tau0 = kd (t0 - w)
            tau0, tau1 = 0.5 * (t0 - w), 0.5 * (t1 - w)
            motoring0 = (tau0 * sign) > 0
            lim = 0.9 * 14.0 * (1.0 - w.abs() / 45.0)             # 90 % of the DC motoring line
            exp = torch.where(motoring0, sign * torch.minimum((tau0 * sign), g * lim), tau0)
            assert torch.allclose(tau1, exp, atol=2e-3), f"fade torque mismatch (sign {sign}, f0 {f0})"
            assert bool(((tau1 * sign) <= (tau0 * sign) + 1e-4).all()), "fade increased motoring torque"
            assert bool((tau1[~motoring0] == tau0[~motoring0]).all()), "fade changed braking"
            assert bool(((tau1 * sign)[w.abs() >= 39.8] <= 1e-4).all()), "motoring left above 39.8"
            assert torch.equal(t1[w.abs() < f0 - 1e-3], t0[w.abs() < f0 - 1e-3]), "fade active below f0"
        c = build("w1k2", "0.10", "measured", "wheels", "39.0", "-0.98")(x)
        b1 = build("w1", "0.10", "measured", "wheels", "39.0")(x)
        assert torch.equal(c[:, W], b1[:, W]) and float((CALF_DEF + 0.25 * c[:, CALF]).max()) <= -0.98 + 1e-5
# soft knee guard: extension torque bound as a function of the predicted margin to the straight stop
jp0 = H * (3 + 3 + 3) + 16 * (H - 1)
with torch.no_grad():
    x = torch.randn(N, 60 * H) * 0.3
    for k, j in enumerate(CALF):                       # calf angles from deep flexion to past the stop, speeds +-8 rad/s
        qabs = torch.linspace(-1.6, -0.80, N).roll(53 * k)
        x[:, jp0 + j] = qabs - CALF_DEF[k]
        x[:, jv0 + j] = (torch.rand(N) * 16.0 - 8.0) * 0.05
    a0 = base(x)
    for m0, m1, m2, tp, gb in ((0.05, 0.15, 0.30, 0.04, 40.0), (0.03, 0.10, 0.20, 0.0, 0.0)):
        a = build("g", "0.10", "measured", "none", "0", "0", f"{m0},{m1},{m2},{tp},{gb}")(x)
        assert torch.equal(a[:, OTHER], a0[:, OTHER]), "guard changed a non-calf joint"
        assert bool((a[:, CALF] <= a0[:, CALF] + 1e-6).all()), "guard raised a calf target"
        qrel = x[:, [jp0 + j for j in CALF]]
        dqc = x[:, [jv0 + j for j in CALF]] / 0.05
        marg = (-0.86 - CALF_DEF) - (qrel + dqc * tp)
        tau = 40.0 * (0.25 * a[:, CALF] - qrel) - 1.0 * dqc
        tau0 = 40.0 * (0.25 * a0[:, CALF] - qrel) - 1.0 * dqc
        bound = (77.42 * ((marg - m1) / (m2 - m1)).clamp(0.0, 1.0)
                 - gb * ((m1 - marg) / (m1 - m0)).clamp(0.0, 1.0))
        assert torch.allclose(tau, torch.minimum(tau0, bound), atol=2e-3), "guard torque bound mismatch"
        assert bool((tau[marg <= m0] <= -gb + 1e-3).all()), "braking demand not met inside m0"
        far = marg >= m2
        assert torch.equal(a[:, CALF][far & (tau0 <= 77.42)], a0[:, CALF][far & (tau0 <= 77.42)]), "guard active far away"
    c = build("gw", "0.10", "measured", "wheels", "0", "0", "0.05,0.15,0.30,0.04,40")(x)
    assert torch.equal(c[:, W], build("w0", "0.10", "measured", "wheels")(x)[:, W]), "guard changed the wheels"
for bad in (("39.9", "0"), ("-1", "0"), ("0", "-0.5"), ("0", "-3.0")):
    r = subprocess.run([sys.executable, os.path.join(HERE, "gov95.py"), BASE, os.path.join(TMP, "bad.pt"), "0.10",
                        "measured", "wheels", *bad], capture_output=True)
    assert r.returncode != 0, f"invalid args {bad} were accepted"
print("ALL Y4 WRAPPER CHECKS PASSED")

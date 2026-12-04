"""Re-measure m22's sprint motor use at physics-step resolution (sub logger, measured leg curve + mirrored braking,
old wheel W 40). Sprint window: trunk vx > 6.3 m/s. Stance per leg: wheel normal force > 10 N.
Per joint group: share of time the requested torque is >= 95 % of the law's limit (signed), split stance / swing and
pushing (power > 0) / braking (power < 0); mean power of legs and wheels, positive and negative. Usage: python m22_true_use.py"""
import numpy as np

GR = {"front thigh": [1, 5], "rear thigh": [9, 13], "front knee": [2, 6], "rear knee": [10, 14], "hip side": [0, 4, 8, 12]}
LEGI = {1: 0, 5: 1, 9: 2, 13: 3, 2: 0, 6: 1, 10: 2, 14: 3, 0: 0, 4: 1, 8: 2, 12: 3}
for s in (0, 1):
    z = np.load(rf"D:\inter iit\collab\obj5\sub_m22_s{s}.npz")
    k = z["base_v"][:, 0] > 6.3
    dq, tau, td, lo, hi = (z[n][k] for n in ("dq", "tau", "tau_des", "tau_lo", "tau_hi"))
    Fn = np.linalg.norm(z["F"][k], axis=2)
    stance = Fn > 10.0
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(td >= 0, np.where(hi > 1e-9, td / hi, 10.0 * (td > 1e-9)), np.where(lo < -1e-9, td / lo, 10.0 * (td < -1e-9)))
    at = u >= 0.95
    p = tau * dq
    print(f"== m22 seed {s}: sprint {k.sum() * float(z['sim_dt']):.2f} s at vx > 6.3 (mean {z['base_v'][k, 0].mean():.2f} m/s)")
    print("   group         at >=95 %: all  | stance-push  stance-brake  swing  | stance share")
    for nm, cols in GR.items():
        a = at[:, cols]
        st = np.stack([stance[:, LEGI[c]] for c in cols], 1)
        pp = p[:, cols]
        f = lambda m: 100.0 * a[m].mean() if m.any() else float("nan")
        print(f"   {nm:12s}  {100 * a.mean():5.1f} %      |  {f(st & (pp > 0)):5.1f} %      {f(st & (pp < 0)):5.1f} %     {f(~st):5.1f} %  |  {100 * st.mean():4.0f} %")
    legs = [i for i in range(16) if i % 4 != 3]
    wh = [3, 7, 11, 15]
    print(f"   power legs +{np.clip(p[:, legs], 0, None).sum(1).mean():.0f} W / {np.clip(p[:, legs], None, 0).sum(1).mean():.0f} W ; "
          f"wheels +{np.clip(p[:, wh], 0, None).sum(1).mean():.0f} W / {np.clip(p[:, wh], None, 0).sum(1).mean():.0f} W ; "
          f"legs net {p[:, legs].sum(1).mean():+.0f} W")

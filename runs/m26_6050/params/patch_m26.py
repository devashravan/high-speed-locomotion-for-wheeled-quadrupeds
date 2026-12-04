"""m26 (objective 5, 4 Dec): two switches on top of the m24 patch, both off by default.
Env: XT_W5_OUT="frac,w_lo,w_hi": at every reset a share `frac` of envs gets W = w_lo or w_hi (half each) instead of the
     scheduled range (held-out-style cohort so the trigger cannot key on one wheel limit).
TrackBC: XT_W6_SLOPE_TEACH=1 adds climbing rows (incline above XT_D2_SLOPE_BC_SIN, command vx > 2.5) to the rows that
     get the teacher's labels (until now only flat, unloaded, straight rows did).
Usage: python patch_m26.py <env_src> <env_dst> <bc_src> <bc_dst>"""
import sys

env_src, env_dst, bc_src, bc_dst = sys.argv[1:5]
s = open(env_src, encoding="utf-8").read()
reps = [
    ('W5_EDGE = float(os.environ.get("XT_W5_EDGE", "0"))\n',
     'W5_EDGE = float(os.environ.get("XT_W5_EDGE", "0"))\n'
     'W5_OUT = tuple(float(v) for v in os.environ.get("XT_W5_OUT", "").split(",") if v)   # m26: frac, w_lo, w_hi\n'),
    ('    env._xt_w5[env_ids] = w\n',
     '    if W5_OUT:\n'
     '        o = torch.rand(k, device=dev) < W5_OUT[0]\n'
     '        pick = torch.where(torch.rand(k, device=dev) < 0.5, torch.full_like(w, W5_OUT[1]), torch.full_like(w, W5_OUT[2]))\n'
     '        w = torch.where(o, pick, w)\n'
     '    env._xt_w5[env_ids] = w\n'),
]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:50], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)

s = open(bc_src, encoding="utf-8").read()
a = '''                flat = obs["xt_flat"].reshape(-1).bool()
                if self._s3_all:
                    flat = torch.ones_like(flat)
'''
b = '''                flat = obs["xt_flat"].reshape(-1).bool()
                if self._s3_all:
                    flat = torch.ones_like(flat)
                if os.environ.get("XT_W6_SLOPE_TEACH", "0") == "1":    # m26: climbing rows also get the teacher's labels
                    inc6 = -a[:, 6 * hh + 3 * (hh - 1)]
                    flat = flat | ((inc6 > float(os.environ.get("XT_D2_SLOPE_BC_SIN", "0.17"))) & (a[:, 3 * (hh - 1)] > 2.5))
'''
assert s.count(a) == 1, ("bc anchor", s.count(a))
s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

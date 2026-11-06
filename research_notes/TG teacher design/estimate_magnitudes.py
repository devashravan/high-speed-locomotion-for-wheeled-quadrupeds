"""Throwaway: per-step magnitudes for the TG-teacher reward table (no sim).

Run:  PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/estimate_magnitudes.py"
"""
import math
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
XML = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
G = 9.81
R = 0.086          # wheel radius
W_MAX = 40.0       # practical wheel speed (rad/s)
W_NL = 45.0        # no-load (brake past this)
V_ROLL = W_MAX * R  # 3.44 m/s
L1, L2 = 0.25, 0.22088353     # thigh, calf->axle (sagittal)
LAT = 0.09815 + 0.04596966    # abduction lever arm hip joint -> axle (m)
DT = 0.02
MASS = 22.914


def Phi(x, k=0.07):  # Normal CDF, sigma=kappa
    return 0.5 * (1.0 + math.erf(x / (k * math.sqrt(2.0))))


def C_wtw(t, k=0.07):  # WTW desired-contact prob, t in [0,1), stance warped onto [0,0.5)
    return Phi(t, k) * (1 - Phi(t - 0.5, k)) + Phi(t - 1, k) * (1 - Phi(t - 1.5, k))


print("=== A. leg geometry (MJCF) ===")
txt = XML.read_text(encoding="utf-8")
for cls in ("abduction", "hip", "knee"):
    m = re.search(r'<default class="%s">.*?<joint[^>]*range="([^"]+)"' % cls, txt, re.S)
    print(f"joint class {cls:10s} range = {m.group(1) if m else 'n/a'}")


def fk(th, cf):
    x = L1 * math.sin(th) + L2 * math.sin(th + cf)
    z = -(L1 * math.cos(th) + L2 * math.cos(th + cf))
    return x, z


for name, th, cf in (("front", 0.65, -1.44), ("rear", 0.87, -1.37528)):
    x, z = fk(th, cf)
    print(f"{name}: axle rel hip x={x:+.3f} z={z:.3f} m; hip height above ground {-z + R:.3f} m")
reach = L1 + L2
h = 0.354
print(f"max planar reach {reach:.3f} m; at hip height {h:.3f} the fore-aft reach is +-{math.sqrt(reach**2 - h**2):.3f} m (joint limits ignored)")
# knee-limit-aware reach: knee in [-2.80, -0.86]*0.9 soft; at knee=-0.86 the leg is nearly straight
for knee in (-0.86, -1.0, -1.2):
    l_eff = math.sqrt(L1**2 + L2**2 + 2 * L1 * L2 * math.cos(knee))
    print(f"knee {knee:+.2f}: effective leg length {l_eff:.3f} m -> fore-aft reach at h 0.354: +-{math.sqrt(max(l_eff**2 - h**2, 0)):.3f} m")
print(f"abduction lever arm hip->axle {LAT:.4f} m; half track 0.0535+{LAT:.4f} = {0.0535 + LAT:.4f} m (cfg half_track 0.1976)")
print("Froude v^2/(g l), l=0.354: " + ", ".join(f"{v}->{v * v / (G * 0.354):.1f}" for v in (3.44, 4.0, 4.6, 5.0, 5.5)))

print("\n=== B. stride kinematics for 2-beat gaits (pair offset 0.5) ===")
print("v    f    sw    T_st   L_cyc  flight  t_fl/each  vz_to  apex   sweep_locked  sweep_roll  v_retract")
for v in (4.0, 4.6, 5.0, 5.5):
    for f in (3.0, 3.5, 4.0):
        for sw in (0.55, 0.60, 0.65, 0.70):
            T = 1.0 / f
            t_st = (1 - sw) * T
            L = v * T
            fl = max(0.0, 2 * sw - 1)       # flight fraction of the cycle (2-beat)
            t_fl_each = max(0.0, (sw - 0.5) * T)  # two flights per cycle
            vz = G * t_fl_each / 2
            apex = G * t_fl_each**2 / 8
            v_ret = max(0.0, v - V_ROLL)
            print(f"{v:.1f} {f:.1f} {sw:.2f} {t_st * 1000:5.0f}ms {L:5.2f} {fl:5.2f} {t_fl_each * 1000:6.0f}ms {vz:6.2f} {apex * 100:5.1f}cm "
                  f"{v * t_st:9.3f} {v_ret * t_st:9.3f} {v_ret:8.2f}")

print("\n=== C. contact window, kappa (WTW 0.07), f=3.5 Hz ===")
for k in (0.05, 0.07, 0.10):
    w = 2 * 1.2816 * k   # 10-90% edge width in cycle fraction
    print(f"kappa {k}: 10-90% edge width {w:.3f} cycle = {w / 3.5 * 1000:.0f} ms at 3.5 Hz = {w / 3.5 / DT:.1f} policy steps")
random.seed(0)
N = 20000
viol_skate = 0.0
for i in range(N):
    t = random.random()
    c = C_wtw(t)
    loaded = random.random() < 0.5
    viol_skate += (1 - c) * (1.0 if loaded else 0.0)
print(f"swing-force term, leg loaded at random 50% (skating): E[(1-C)*1(loaded)] = {viol_skate / N:.3f} per leg; locked gait ~0")
stance_frac = sum(C_wtw(i / 1000) for i in range(1000)) / 1000
print(f"mean C over a cycle (duty-warped) = {stance_frac:.3f}")

print("\n=== D. per-step magnitudes at the sprint operating point (cmd 5.0, v 4.7) ===")
cmd, v = 5.0, 4.7
std_x = min(max(0.4 * cmd, 0.1), 0.4 * 6.0)
e = cmd - v
print(f"track_lin_vel_x (percmd exp, std={std_x:.2f}): err {e:.1f} -> {math.exp(-(e / std_x)**2):.3f}; err 1.3 -> {math.exp(-(1.3 / std_x)**2):.3f}  (w 1.0)")
print(f"track_lin_vel_x_lin (scale 5): err {e:.1f} -> {max(0, 1 - e / 5):.3f} (w 0.3 -> {0.3 * max(0, 1 - e / 5):.3f})")
print(f"directional_progress: rate=min(v, 1.05*cmd, 6) = {min(v, 1.05 * cmd, 6):.2f}/step at w 1.0")
print(f"sprint_speed: (v-3) = {v - 3:.2f}/step at w 1.0 (cmd>=3.5)")
print(f"track_avg_lin_vel_xy std_max {0.27 * 6:.2f}: err {e:.1f} -> {math.exp(-(e / (0.27 * 6))**2):.3f} (w 0.5)")
speed_total = (1.0 * math.exp(-(e / std_x)**2) + 0.3 * max(0, 1 - e / 5) + min(v, 1.05 * cmd, 6) + (v - 3)
               + 0.5 * math.exp(-(e / (0.27 * 6))**2))
skate = (1.0 * math.exp(-(1.3 / std_x)**2) + 0.3 * (1 - 1.3 / 5) + 3.7 + 0.7 + 0.5 * math.exp(-(1.3 / 1.62)**2))
print(f"SPEED STACK (stage-5 weights) ~ {speed_total:.2f}/step at 4.7 m/s; ~{skate:.2f}/step at 3.7 m/s (skating)")
print(f"HOUND-style tracking: 6*exp(-(0.3)^2) = {6 * math.exp(-0.09):.2f}; 2601: 2*exp(-4*0.09) = {2 * math.exp(-0.36):.2f}")
F = MASS * G / 4
print(f"static load per wheel {F:.1f} N; 1-exp(-F^2/100) = {1 - math.exp(-F * F / 100):.3f} (WTW sigma_f=100 N^2: saturated); "
      f"1-min(F/100,1) = {1 - min(F / 100, 1):.2f}; 1-exp(-F^2/25^2) = {1 - math.exp(-F * F / 625):.3f}; 1-exp(-F^2/60^2) = {1 - math.exp(-F * F / 3600):.3f}")
for hs in (0.06, 0.08, 0.10):
    print(f"clearance h_s {hs}: grounded at mid-swing err {hs:.2f} m -> err^2 {hs**2:.4f} (x30 = {30 * hs**2:.3f}); linear 1-min(err/0.10,1) = {1 - min(hs / 0.10, 1):.2f}")
print(f"stance slip at the CONTACT POINT: pure rolling 0; skid 0.5 m/s -> 1-exp(-0.25/10) = {1 - math.exp(-0.025):.3f} (WTW sigma_v 10 m^2/s^2 is flat); "
      f"sigma 0.5 -> {1 - math.exp(-0.25 / 0.5):.3f}; |slip| clamp 1 -> 0.5")
vz = 0.28
print(f"lin_vel_z at vz {vz} (bound takeoff): vz^2 = {vz * vz:.3f} -> x(-2)x(1-0.9g) = {-2 * 0.1 * vz * vz:.4f}/step; unrelaxed {-2 * vz * vz:.3f}")

print("\n=== E. residual penalties (2601: -0.3 ||a_t||) ===")
for name, n, scale, std in (("dphi", 4, 0.05, 0.5), ("dp", 12, 0.05, 0.5), ("dv", 4, 2.0, 0.5)):
    print(f"{name}: {n} dims, decode scale {scale}, raw std {std}: E||a_raw|| ~ {std * math.sqrt(n):.2f} -> -0.3||a|| = {-0.3 * std * math.sqrt(n):.2f}/step from NOISE alone")
print("retraction at 5 m/s is 0.178 m over 0.114 s; if the TG does NOT retract the residual must be +-0.09 m = |a_raw| 1.8 at scale 0.05 -> -0.3||a|| charges 0.54/step: the TG must own the retraction")

print("\n=== F. Episode_Reward/<term> semantics (mjlab reward_manager.reset) ===")
for ep_len, max_len in ((30.0, 30.0), (12.0, 30.0)):
    print(f"episode {ep_len:.0f} s of max {max_len:.0f} s: Episode_Reward = sum_t(value*w*dt)/max_len = (mean per-step value*w) x {ep_len / max_len:.2f}")
print("a term paying +2.0/step on 19% of envs (sprint lane) over full 30 s episodes reads ~0.38; a fall at 12 s reads ~0.15")

print("\n=== G. PPO sample budgets ===")
for envs, steps, iters in ((4096, 24, 4000), (4096, 24, 6000), (2048, 24, 4000), (2048, 100, 2000)):
    print(f"{envs} envs x {steps} steps x {iters} it = {envs * steps * iters / 1e6:.0f} M samples")
print("Rapid Locomotion 4000x24x4000 = 384 M (<3 h RTX 3090); WTW 2.58 B; 2601 ~393 M (3 h RTX 4090)")

print("\n=== H. hub-speed wheel command ===")
for v in (3.0, 3.44, 4.0, 4.6, 5.0, 5.5):
    v_roll = min(v, V_ROLL)
    print(f"v_cmd {v:.2f}: v_roll {v_roll:.2f} -> omega_n {v_roll / R:5.1f} rad/s (2601 Eq.3 asks {v / R:5.1f}; brake above {W_NL}); retraction {max(0, v - V_ROLL):.2f} m/s")

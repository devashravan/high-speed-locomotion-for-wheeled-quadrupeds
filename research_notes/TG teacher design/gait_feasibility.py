"""Running-gait feasibility for the DHAV-1W wheeled quadruped.

Throwaway analysis script (not part of the package). Prints markdown tables
that are pasted into gait_feasibility.md in this folder.

All geometry/actuator numbers are copied from
  xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml   (bodies lines 106-125)
  xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py (lines 24-63, 118-139)
  .venv/.../mjlab/actuator/dc_actuator.py dc_motor_clip (lines 25-50)
and from a MuJoCo FK / mass-matrix pass on the compiled model at the default
pose (see gait_feasibility.md, "Verified inputs").

Run:  PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/gait_feasibility.py"
"""
from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------------
# Verified inputs
# ----------------------------------------------------------------------------
M_BODY = 22.914          # kg, MJCF subtree mass 22.91382
G = 9.81
L1 = 0.25                # thigh_link -> calf_link, MJCF calf body pos (0,0,-0.25)
L2 = 0.22088353          # calf_link -> axle, in-plane (x,z); 3-D length 0.22562
H_HIP = 0.44049          # thigh joint height at default stance (MJCF header)
R_W = 0.086              # wheel radius
Z_AXLE = -(H_HIP - R_W)  # axle z relative to thigh joint at stance: -0.35449
L_LEG = -Z_AXLE          # 0.35449 m nominal leg length (hip to axle, vertical)
X_FRONT_HIP = 0.2235 + 0.0306   # front thigh joints ahead of CoM (CoM 0.0306 behind base origin)
X_REAR_HIP = 0.2235 - 0.0306    # rear thigh joints behind CoM
I_PITCH_COM = 1.3753     # kg m^2, mj_fullM free-joint yy about CoM at default pose
V_RIM = 40.0 * R_W       # 3.44 m/s rolling ceiling (WHEEL_MAX_SPEED x radius)

# joint limits (MJCF classes hip / knee), soft factor 0.9 (dhav1w_constants line 159)
THIGH_RANGE = (-1.7169, 2.5758)
CALF_RANGE = (-2.80, -0.86)
SOFT = 0.9


def soft_range(r):
    c = 0.5 * (r[0] + r[1])
    h = 0.5 * (r[1] - r[0]) * SOFT
    return (c - h, c + h)


# actuators (DcMotorActuatorCfg): tau_max(w) = T_s * (1 - w / w_nl), clipped at force_limit
T_S_THIGH, W_NL_THIGH = 40.0, 19.0315
T_S_KNEE, W_NL_KNEE = 80.0, 9.51575
KP, KD = 40.0, 1.0
B_JOINT, F_JOINT = 0.1, 0.2          # MJCF joint damping / frictionloss (leg)
M_THIGH_FRONT, M_THIGH_REAR = 0.16793, 0.17472   # mass-matrix diagonal incl armature
M_CALF = 0.05766
G_TORQUE_MARGIN = 2.0                # N.m, static gravity torque at default pose is 1.0-2.3

# wheel
T_S_W, W_NL_W, W_MAX_W = 14.0, 45.0, 40.0
B_W, F_W = 0.03388889, 0.2
I_W = 0.0112                          # 0.0012 + armature 0.01
KD_W = 0.5

DT = 0.02                             # 50 Hz policy

DEFAULT_POSE = {"front": (0.65, -1.44), "rear": (0.87, -1.37528)}


# ----------------------------------------------------------------------------
# Planar two-link leg (rotation about +y, links along -z)
# ----------------------------------------------------------------------------
def fk(t1, t2):
    x = -L1 * math.sin(t1) - L2 * math.sin(t1 + t2)
    z = -L1 * math.cos(t1) - L2 * math.cos(t1 + t2)
    return x, z


def ik(x, z):
    """Knee-backward solution (calf angle negative), matching the default pose."""
    L2d = x * x + z * z
    c2 = (L2d - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    c2 = max(-1.0, min(1.0, c2))
    gamma = math.acos(c2)            # knee bend, >= 0
    t2 = -gamma
    phi = math.atan2(-x, -z)         # chord angle from straight-down
    beta = math.atan2(L2 * math.sin(gamma), L1 + L2 * math.cos(gamma))
    t1 = phi + beta
    return t1, t2


# sanity: default front pose -> axle (0.0056, -0.3545) as MuJoCo FK gave
_x, _z = fk(*DEFAULT_POSE["front"])
assert abs(_x - 0.0056) < 1e-3 and abs(_z + 0.3545) < 1e-3, (_x, _z)
_t = ik(_x, _z)
assert abs(_t[0] - 0.65) < 1e-6 and abs(_t[1] + 1.44) < 1e-6, _t


def tau_max(T_s, w_nl, w, tau_sign):
    """Available motor torque at joint speed w for a torque of sign tau_sign.
    dc_motor_clip: driving quadrant falls linearly to 0 at w_nl; braking quadrant
    is clamped at force_limit (= T_s here)."""
    if tau_sign * w <= 0:
        return T_s
    return max(0.0, T_s * (1.0 - abs(w) / w_nl))


# ----------------------------------------------------------------------------
# Gait library: phase offsets in (FR, FL, RR, RL) order (2601 repo order)
# ----------------------------------------------------------------------------
GAITS = {
    "running trot": (0.0, 0.5, 0.5, 0.0),
    "bound": (0.0, 0.0, 0.5, 0.5),
    "rotary gallop d=0.1": (0.6, 0.5, 0.0, 0.1),
    "rotary gallop d=0.2 (HOUND)": (0.7, 0.5, 0.0, 0.2),
}


def flight_stats(offsets, s, n=4000):
    """Numerically: fraction of the cycle with no leg in stance, number of
    flight phases, longest single flight (fraction of cycle)."""
    phi = np.arange(n) / n
    in_stance = np.zeros(n, dtype=bool)
    for off in offsets:
        local = (phi - off) % 1.0
        in_stance |= local < (1.0 - s)          # stance occupies [0, 1-s) of the leg clock
    flight = ~in_stance
    frac = flight.mean()
    d = np.diff(np.concatenate([flight[-1:], flight]).astype(int))
    n_phases = int((d == 1).sum())
    if flight.all():
        longest = 1.0
    elif not flight.any():
        longest = 0.0
    else:
        k = int(np.argmin(flight))  # a stance sample
        rolled = np.roll(flight, -k)
        best = cur = 0
        for v in rolled:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        longest = best / n
    return frac, n_phases, longest


# ----------------------------------------------------------------------------
# Swing trajectory and joint-rate / torque check
# ----------------------------------------------------------------------------
def hermite_z(psi):
    """2601 Eq. 2 swing z-curve, two cubic Hermite segments, zero end slopes."""
    if psi < 0.5:
        return -16 * psi**3 + 12 * psi**2
    return 16 * psi**3 - 36 * psi**2 + 24 * psi - 4


def swing_x(tau, sweep, t_sw, v_ret, profile):
    """Body-frame x of the axle during swing, from -sweep/2 to +sweep/2.

    rest    : rest-to-rest cosine (ignores the retraction velocity; optimistic
              and physically wrong at touchdown: the wheel would have to spin
              at (v - 0)/r > 40 rad/s to roll without slip).
    hermite : cubic Hermite with boundary velocity -v_ret at both ends
              (velocity-matched, smooth; peak accel 6 (S + v_ret t_sw) / t_sw^2
              at the ends).
    bangbang: velocity-matched with piecewise-constant acceleration +a then -a
              (minimum possible peak acceleration 4 (S + v_ret t_sw) / t_sw^2).
    """
    S = sweep
    if profile == "rest":
        return -S / 2 + S * (1 - np.cos(math.pi * tau)) / 2
    if profile == "hermite":
        m = -v_ret * t_sw
        h00 = 2 * tau**3 - 3 * tau**2 + 1
        h10 = tau**3 - 2 * tau**2 + tau
        h01 = -2 * tau**3 + 3 * tau**2
        h11 = tau**3 - tau**2
        return (-S / 2) * h00 + m * h10 + (S / 2) * h01 + m * h11
    if profile == "bangbang":
        a = 4 * (S + v_ret * t_sw) / t_sw**2
        t = tau * t_sw
        x = np.where(
            t < t_sw / 2,
            -S / 2 - v_ret * t + 0.5 * a * t**2,
            -S / 2 - v_ret * (t_sw / 2) + 0.5 * a * (t_sw / 2) ** 2
            + (-v_ret + a * t_sw / 2) * (t - t_sw / 2) - 0.5 * a * (t - t_sw / 2) ** 2,
        )
        return x
    raise ValueError(profile)


def swing_check(sweep, h_s, t_sw, v_ret, profile="bangbang", leg="front", n=400):
    """Sample the swing in the body frame, run IK, differentiate, and compare
    the required motor torque with the DcMotor curve. Returns per joint
    (0 thigh, 1 knee): peak rate, peak torque, max utilisation, phase of the
    max, PD position lead, joint range, mean knee speed bound 2*range/t_sw."""
    tau = np.linspace(0, 1, n)
    x = swing_x(tau, sweep, t_sw, v_ret, profile)
    z = Z_AXLE + h_s * np.array([hermite_z(p) for p in tau])
    q = np.array([ik(xi, zi) for xi, zi in zip(x, z)])
    dt = t_sw / (n - 1)
    qd = np.gradient(q, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    M1 = M_THIGH_FRONT if leg == "front" else M_THIGH_REAR
    out = {}
    for j, (M, T_s, w_nl) in enumerate([(M1, T_S_THIGH, W_NL_THIGH), (M_CALF, T_S_KNEE, W_NL_KNEE)]):
        w = qd[:, j]
        a = qdd[:, j]
        req = M * a + B_JOINT * w + F_JOINT * np.sign(w) + G_TORQUE_MARGIN * np.sign(a + 1e-9)
        util = np.array([abs(r) / max(tau_max(T_s, w_nl, wi, math.copysign(1, r)), 1e-9)
                         for r, wi in zip(req, w)])
        lead = (req + KD * w) / KP
        out[j] = dict(w_pk=float(np.abs(w).max()), tau_pk=float(np.abs(req).max()),
                      util=float(util.max()), util_at=float(tau[int(np.argmax(util))]),
                      lead=float(np.abs(lead).max()),
                      q_min=float(q[:, j].min()), q_max=float(q[:, j].max()),
                      w_mean=float(2 * (q[:, j].max() - q[:, j].min()) / t_sw),
                      x_pk=float(np.abs(np.gradient(x, dt)).max()),
                      a_pk=float(np.abs(np.gradient(np.gradient(x, dt), dt)).max()))
    return out


def fmt_util(u):
    return "inf" if u > 50 else f"{u:.2f}"


def thigh_tmin(S, w0, M=M_THIGH_FRONT, L=L_LEG, dt=5e-5):
    """Time-optimal velocity-matched swing of the thigh alone (foot x = -L q,
    knee frozen, no lift): start retracting at joint rate w0 = v_ret/L, end
    retracting at w0, net foot displacement S forward. Bang-bang on the
    DcMotor curve: braking quadrant gets the full 40 N.m, driving quadrant
    40 (1 - |w|/19.03); losses 0.1 w + 0.2 sign(w) + 2 N.m gravity margin
    always oppose the applied torque. Returns (t_min, peak joint rate)."""
    target = S / L

    def avail(ud, sign):
        if sign * ud <= 0:
            return T_S_THIGH
        return max(0.0, T_S_THIGH * (1 - abs(ud) / W_NL_THIGH))

    def step(u, ud, sign):
        tau = sign * avail(ud, sign) - B_JOINT * ud - F_JOINT * np.sign(ud) - G_TORQUE_MARGIN * sign
        ud += tau / M * dt
        u += ud * dt
        return u, ud

    def simulate(t1):
        u, ud, t, pk = 0.0, -w0, 0.0, w0
        while t < t1:
            u, ud = step(u, ud, +1)
            t += dt
            pk = max(pk, abs(ud))
        while ud > -w0 and t < 2.0:
            u, ud = step(u, ud, -1)
            t += dt
        return u, t, pk

    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        u, t, pk = simulate(mid)
        if u < target:
            lo = mid
        else:
            hi = mid
    u, t, pk = simulate(0.5 * (lo + hi))
    return t, pk


def max_vret_for(f, s, v_hub_dummy=None):
    """Largest v_ret for which the time-optimal thigh swing fits in t_sw."""
    t_sw = s / f
    t_st = (1 - s) / f
    lo, hi = 0.0, 4.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        t, _ = thigh_tmin(mid * t_st, mid / L_LEG, dt=2e-4)
        if t <= t_sw:
            lo = mid
        else:
            hi = mid
    return lo


def stance_check(sweep, t_st, F_pk, n=400):
    """Straight-line stance sweep at constant hip height, half-sine vertical
    GRF. Returns the max over the stance of |J^T F| for thigh and knee, the
    joint rates, and the available (derated) torque at those rates."""
    tau = np.linspace(0, 1, n)
    x = sweep / 2 - sweep * tau          # touchdown ahead, liftoff behind
    z = np.full(n, Z_AXLE)
    q = np.array([ik(xi, zi) for xi, zi in zip(x, z)])
    dt = t_st / (n - 1)
    qd = np.gradient(q, dt, axis=0)
    F = F_pk * np.sin(math.pi * tau)
    x_knee = -L1 * np.sin(q[:, 0])
    tau_thigh = np.abs(x * F)                  # lever = foot x from hip
    tau_knee = np.abs((x - x_knee) * F)        # lever = foot x from knee
    i1, i2 = int(np.argmax(tau_thigh)), int(np.argmax(tau_knee))
    avail1 = T_S_THIGH * (1 - abs(qd[i1, 0]) / W_NL_THIGH)
    avail2 = T_S_KNEE * (1 - abs(qd[i2, 1]) / W_NL_KNEE)
    return dict(tau_thigh=float(tau_thigh[i1]), tau_knee=float(tau_knee[i2]),
                tau_knee_mid=float(tau_knee[n // 2]),
                w_thigh=float(np.abs(qd[:, 0]).max()), w_knee=float(np.abs(qd[:, 1]).max()),
                avail_thigh=avail1, avail_knee=avail2,
                q_min=q.min(axis=0), q_max=q.max(axis=0),
                knee_at_td=float(q[0, 1]))


def com_dip(t_st, t_f, n=2000):
    """Vertical CoM excursion during one pair-stance, half-sine total force whose
    impulse m g (t_st + t_f) reverses the ballistic v_z = g t_f / 2."""
    t = np.linspace(0, t_st, n)
    F = (math.pi / 2) * M_BODY * G * (t_st + t_f) / t_st * np.sin(math.pi * t / t_st)
    a = F / M_BODY - G
    v = -G * t_f / 2 + np.cumsum(a) * (t_st / (n - 1))
    z = np.cumsum(v) * (t_st / (n - 1))
    return float(-z.min())


def wheel_spinup(w0, w_target, t, n=2000):
    """Velocity-controlled wheel (Kd 0.5, target clipped to 45) under the DC
    curve and passive losses; returns omega after time t."""
    w = w0
    dt = t / n
    for _ in range(n):
        cmd = KD_W * (w_target - w)
        lim = T_S_W * (1 - w / W_NL_W)
        tau = max(min(cmd, lim), -T_S_W)
        tau -= F_W * math.copysign(1, w) if abs(w) > 1e-6 else 0.0
        tau -= B_W * w
        w += tau / I_W * dt
    return w


def wheel_net_torque(w):
    """Net ground-torque available at wheel speed w (motor curve minus losses)."""
    return T_S_W * (1 - w / W_NL_W) - F_W - B_W * w


# ----------------------------------------------------------------------------
# Main tables
# ----------------------------------------------------------------------------
SPEEDS = [4.0, 4.5, 5.0, 5.5]
FREQS = [3.0, 3.5, 4.0]
FREQS_EXT = [2.0, 2.5, 3.0, 3.5, 4.0]
SWINGS = [0.55, 0.60, 0.65, 0.70]
HEIGHTS = [0.03, 0.05, 0.08, 0.10]


def sep(hdr):
    return "|" + "---|" * (hdr.count("|") - 1)


def table_A():
    print("## Table A. Two-beat gaits (running trot, bound): timing, retraction, impulse, stance torque")
    print()
    print("Assumptions: hub rolls at the 3.44 m/s ceiling for the whole stance; constant hip height in stance; "
          "half-sine vertical GRF; equal share per leg of each pair (see text for the 57/43 rear/front static split); "
          "front-leg inertia; stance torque = max over the stance of |J^T F| with F vertical; "
          "'simple' = F_pk x sweep/2 as specified in the task (product of maxima, upper bound). "
          "2.5 Hz rows are outside the requested grid and added because the swing analysis favours them.")
    print()
    hdr = ("| v | f | s | T | t_st | t_sw | fl.frac | t_f | steps st/sw/fl | v_ret | sweep | thigh w_st | F_pk/leg | F_pk/BW "
           "| tau_th,max | tau_kn,mid | tau_kn,max | avail th/kn | simple | apex | v_z,td | dip |")
    print(hdr)
    print(sep(hdr))
    for v in SPEEDS:
        for f in [2.5] + FREQS:
            for s in SWINGS:
                T = 1 / f
                t_st = (1 - s) * T
                t_sw = s * T
                fl = max(0.0, 2 * s - 1)
                t_f = (s - 0.5) * T if s > 0.5 else 0.0
                v_ret = v - V_RIM
                sweep = v_ret * t_st
                w_st = v_ret / L_LEG
                F_mean = M_BODY * G / (4 * (1 - s))
                F_pk = math.pi / 2 * F_mean
                st = stance_check(sweep, t_st, F_pk)
                apex = G * t_f**2 / 8
                vz = G * t_f / 2
                dip = com_dip(t_st, t_f)
                simple = F_pk * sweep / 2
                print(f"| {v:.1f} | {f:.1f} | {s:.2f} | {T*1000:.0f} ms | {t_st*1000:.0f} ms | {t_sw*1000:.0f} ms | {fl:.2f} | "
                      f"{t_f*1000:.0f} ms | {t_st/DT:.1f}/{t_sw/DT:.1f}/{t_f/DT:.2f} | {v_ret:.2f} | {sweep*100:.1f} cm | "
                      f"{w_st:.1f} | {F_pk:.0f} N | {F_pk/(M_BODY*G):.2f} | {st['tau_thigh']:.1f} | {st['tau_knee_mid']:.1f} | "
                      f"{st['tau_knee']:.1f} | {st['avail_thigh']:.0f}/{st['avail_knee']:.0f} | {simple:.1f} | "
                      f"{apex*1000:.1f} mm | {vz:.2f} | {dip*1000:.1f} mm |")
    print()


def table_B(v, v_hub):
    v_ret = v - v_hub
    print(f"## Table B (v = {v:.1f} m/s, hub {v_hub:.2f} m/s, v_ret {v_ret:.2f} m/s). "
          "Swing joint rates and DC-curve utilisation vs swing height")
    print()
    print("Swing = body-frame recovery of the stance sweep S = v_ret t_st. The foot leaves the ground retracting "
          "at v_ret and must touch down retracting at v_ret (velocity-matched) so the pre-spun wheel rolls "
          "without slip. x profile 'hm' = cubic Hermite with boundary velocity -v_ret (smooth; acceleration "
          "6 (S + v_ret t_sw)/t_sw^2 concentrated at the low-speed ends, which suits a DC curve); 'rest' = "
          "rest-to-rest cosine that ignores the boundary velocity (physically wrong at touchdown, shown as the "
          "optimistic reference). z: 2601 Hermite lift of h_s. Rates from IK of the sampled path; required "
          "torque = M q.. + 0.1 q. + 0.2 sign + 2 N.m gravity margin, no Coriolis/coupling; util = max over "
          "the swing of required / available on the DcMotor curve (>1 infeasible, inf = joint speed above "
          "no-load); (@) = swing phase of the max; lead = max PD position error (tau + Kd q.)/Kp the joint "
          "target must carry (hm); knee mean = 2 x knee range / t_sw, a profile-independent lower bound on the "
          "knee peak speed (no-load 9.52). X marks rows where knee util > 1 or thigh util (hm) > 1.")
    print()
    hdr = ("| f | s | t_sw | sweep | h_s | foot v_pk hm | foot a_pk hm | thigh w_pk hm | thigh util hm (@) | "
           "thigh util rest | knee w_pk | knee mean | knee util | knee tau_pk | lead th/kn | knee range | thigh range |")
    print(hdr)
    print(sep(hdr))
    for f in FREQS_EXT:
        for s in SWINGS:
            T = 1 / f
            t_st = (1 - s) * T
            t_sw = s * T
            sweep = v_ret * t_st
            for h in HEIGHTS:
                hm = swing_check(sweep, h, t_sw, v_ret, "hermite")
                rs = swing_check(sweep, h, t_sw, v_ret, "rest")
                th, kn = hm[0], hm[1]
                ok = kn["util"] <= 1 and kn["w_pk"] < W_NL_KNEE and th["util"] <= 1
                flag = "" if ok else " **X**"
                print(f"| {f:.1f} | {s:.2f} | {t_sw*1000:.0f} ms | {sweep*100:.1f} cm | {h*100:.0f} cm | "
                      f"{th['x_pk']:.2f} m/s | {th['a_pk']:.0f} m/s2 | {th['w_pk']:.1f} | {fmt_util(th['util'])} ({th['util_at']:.2f}) | "
                      f"{fmt_util(rs[0]['util'])} | {kn['w_pk']:.1f} | {kn['w_mean']:.1f} | {fmt_util(kn['util'])}{flag} | "
                      f"{kn['tau_pk']:.1f} | {th['lead']:.2f}/{kn['lead']:.2f} rad | "
                      f"[{kn['q_min']:.2f}, {kn['q_max']:.2f}] | [{th['q_min']:.2f}, {th['q_max']:.2f}] |")
    print()


def table_B3():
    print("## Table B3. Time-optimal velocity-matched thigh swing: minimum swing time vs available t_sw")
    print()
    print("Thigh alone (knee frozen, no lift, foot x = -L q with L = 0.3545, M = 0.168 kg m^2): starts "
          "retracting at v_ret, ends retracting at v_ret, net forward displacement S = v_ret t_st. Bang-bang on "
          "the DcMotor curve: full 40 N.m when braking, 40 (1 - |w|/19.03) when driving, losses 0.1 w + 0.2 + 2 "
          "N.m. No trajectory can beat t_min, so t_min / t_sw > 1 is infeasible for any TG profile and > 0.8 "
          "leaves no room for the lift. 'v_max' is the body speed at which t_min = t_sw for that (f, s), for "
          "hub 3.44 and hub 3.0 m/s.")
    print()
    hdr = ("| f | s | t_sw | v=5.0 hub 3.44: S | t_min | t_min/t_sw | w_pk | v=5.0 hub 3.0: S | t_min | t_min/t_sw | "
           "v=4.5 hub 3.44: t_min/t_sw | v=4.0 hub 3.44: t_min/t_sw | v_max (hub 3.44) | v_max (hub 3.0) |")
    print(hdr)
    print(sep(hdr))
    for f in FREQS_EXT:
        for s in SWINGS:
            t_sw = s / f
            t_st = (1 - s) / f
            cells = []
            for v, v_hub in [(5.0, 3.44), (5.0, 3.0)]:
                v_ret = v - v_hub
                S = v_ret * t_st
                t, pk = thigh_tmin(S, v_ret / L_LEG)
                cells.append((S, t, pk))
            r45 = thigh_tmin((4.5 - V_RIM) * t_st, (4.5 - V_RIM) / L_LEG)[0] / t_sw
            r40 = thigh_tmin((4.0 - V_RIM) * t_st, (4.0 - V_RIM) / L_LEG)[0] / t_sw
            vr_max = max_vret_for(f, s)
            print(f"| {f:.1f} | {s:.2f} | {t_sw*1000:.0f} ms | {cells[0][0]*100:.1f} cm | {cells[0][1]*1000:.0f} ms | "
                  f"{cells[0][1]/t_sw:.2f} | {cells[0][2]:.1f} rad/s | {cells[1][0]*100:.1f} cm | {cells[1][1]*1000:.0f} ms | "
                  f"{cells[1][1]/t_sw:.2f} | {r45:.2f} | {r40:.2f} | {vr_max + V_RIM:.2f} m/s | {vr_max + 3.0:.2f} m/s |")
    print()


def table_B2(v):
    print(f"## Table B2 (v = {v:.1f} m/s). Largest swing height with knee AND thigh utilisation <= 1.0 / <= 0.8")
    print()
    print("Velocity-matched Hermite x profile ('hm') and the rest-to-rest cosine reference ('rest', ignores the "
          "boundary velocity, optimistic). Two retraction designs: hub at the 3.44 m/s ceiling (zero thrust) and "
          "hub at 3.0 m/s (+20 N thrust per stance wheel, Table E). 'binding' names the joint that first exceeds "
          "util 1 as h_s grows (thigh@0.99 = at touchdown, the velocity reversal); 0.0 cm means infeasible even "
          "with no lift.")
    print()
    hdr = ("| f | s | t_sw | hub | sweep | hm: h_s max (<=1) | h_s max (<=0.8) | binding | "
           "rest: h_s max (<=1) | h_s max (<=0.8) | binding |")
    print(hdr)
    print(sep(hdr))
    for f in FREQS_EXT:
        for s in SWINGS:
            T = 1 / f
            t_st = (1 - s) * T
            t_sw = s * T
            for v_hub in [3.44, 3.0]:
                v_ret = v - v_hub
                sweep = v_ret * t_st
                cells = []
                for profile in ["hermite", "rest"]:
                    best1 = best08 = 0.0
                    binding = "-"
                    for h in np.arange(0.0, 0.30, 0.005):
                        sw = swing_check(sweep, h, t_sw, v_ret, profile, n=200)
                        th, kn = sw[0], sw[1]
                        knee_bad = kn["util"] > 1.0 or kn["w_pk"] >= W_NL_KNEE
                        thigh_bad = th["util"] > 1.0
                        if not knee_bad and not thigh_bad:
                            best1 = h
                            if kn["util"] <= 0.8 and th["util"] <= 0.8:
                                best08 = h
                        else:
                            if knee_bad and thigh_bad:
                                binding = "both"
                            elif knee_bad:
                                binding = "knee"
                            else:
                                binding = f"thigh@{th['util_at']:.2f}"
                            break
                    if binding == "-":
                        binding = "none<30cm"
                    cells.append(f"{best1*100:.1f} cm | {best08*100:.1f} cm | {binding}")
                print(f"| {f:.1f} | {s:.2f} | {t_sw*1000:.0f} ms | {v_hub:.2f} | {sweep*100:.1f} cm | {cells[0]} | {cells[1]} |")
    print()


def table_C():
    print("## Table C. Flight fraction by gait and swing fraction (numeric union of the four stance windows)")
    print()
    hdr = "| gait (FR,FL,RR,RL offsets) | s | flight frac | # flights/cycle | longest flight (frac) | longest flight at 2.5 / 3 / 3.5 / 4 Hz |"
    print(hdr)
    print(sep(hdr))
    for name, offs in GAITS.items():
        for s in SWINGS + [0.75, 0.80, 0.85]:
            frac, nph, longest = flight_stats(offs, s)
            print(f"| {name} {offs} | {s:.2f} | {frac:.2f} | {nph} | {longest:.3f} | "
                  f"{longest/2.5*1000:.0f} / {longest/3*1000:.0f} / {longest/3.5*1000:.0f} / {longest/4*1000:.0f} ms |")
    print()


def table_D():
    print("## Table D. Pitch excitation of bound / gallop (inferred, rigid-body estimate)")
    print()
    print("Angular impulse of one pair stance = x_hip * m g T / 2 about the CoM (front hips 0.254 m ahead, "
          "rear 0.193 m behind); pitch-rate swing = impulse / I_pitch (1.375 kg m^2); pitch amplitude ~ "
          "swing * T / 16 (alternating front/rear impulses); hip vertical excursion = amplitude * x_hip. "
          "A trot has no first-order pitch impulse (diagonal pair straddles the CoM).")
    print()
    hdr = "| f | T | pair impulse | front ang. impulse | rear ang. impulse | pitch-rate swing (front) | pitch amp | front hip dz |"
    print(hdr)
    print(sep(hdr))
    for f in FREQS_EXT:
        T = 1 / f
        J = M_BODY * G * T / 2
        Hf = X_FRONT_HIP * J
        Hr = X_REAR_HIP * J
        dw = Hf / I_PITCH_COM
        amp = dw * T / 16
        print(f"| {f:.1f} | {T*1000:.0f} ms | {J:.1f} N s | {Hf:.2f} N m s | {Hr:.2f} N m s | {dw:.1f} rad/s | "
              f"{amp:.3f} rad ({math.degrees(amp):.1f} deg) | {amp*X_FRONT_HIP*100:.1f} cm |")
    print()


def table_E():
    print("## Table E. Wheel at touchdown: pre-spin and thrust margin vs hub speed")
    print()
    tau_c = I_W / (T_S_W / W_NL_W + B_W)
    print(f"Wheel: tau_net(w) = 14 (1 - w/45) - 0.2 - 0.0339 w  (zero at 40 rad/s); I = {I_W} kg m^2; "
          f"spin-up time constant I/(14/45 + 0.0339) = {tau_c*1000:.1f} ms. Required touchdown wheel speed "
          "w_td = v_hub / r; required retraction v_ret = v - v_hub.")
    print()
    hdr = ("| hub speed | w_td | tau_net | thrust/wheel | v_ret at 4.0/4.5/5.0/5.5 | sweep at 5.0, f=3, s=0.6 | "
           "spin-up 0->w_td | spin-up 30->w_td |")
    print(hdr)
    print(sep(hdr))
    for v_hub in [3.44, 3.2, 3.0, 2.8, 2.5]:
        w = v_hub / R_W
        tn = wheel_net_torque(w)
        vr = [v - v_hub for v in SPEEDS]
        sweep = (5.0 - v_hub) * (0.4 / 3.0)
        if w < W_MAX_W:
            t95 = -tau_c * math.log(1 - w / W_MAX_W)
            t30 = -tau_c * math.log(max(1e-9, (W_MAX_W - w) / (W_MAX_W - 30))) if w > 30 else 0.0
            t95s = f"{t95*1000:.0f} ms"
            t30s = f"{t30*1000:.0f} ms"
        else:
            t95s = f"never (95% of 40 in {-tau_c*math.log(0.05)*1000:.0f} ms)"
            t30s = "never (asymptote)"
        print(f"| {v_hub:.2f} m/s | {w:.1f} rad/s | {tn:.2f} N m | {tn/R_W:.1f} N | "
              f"{vr[0]:.2f}/{vr[1]:.2f}/{vr[2]:.2f}/{vr[3]:.2f} | {sweep*100:.1f} cm | {t95s} | {t30s} |")
    print()
    print("Numeric spin-up with Kd 0.5 velocity control, target 45 rad/s (clip), from 0: "
          f"after 50 ms {wheel_spinup(0, 45, 0.05):.1f} rad/s, 100 ms {wheel_spinup(0, 45, 0.10):.1f}, "
          f"150 ms {wheel_spinup(0, 45, 0.15):.1f}, 200 ms {wheel_spinup(0, 45, 0.20):.1f}.")
    print()


def table_G():
    print("## Table G. PD tracking bandwidth (Kp 40, Kd 1, joint damping 0.1) vs gait frequency")
    print()
    print("Linear second-order model M q.. + (Kd + b) q. + Kp q = Kp q_cmd per joint at the default pose. "
          "abs(H) and lag are the steady-state response to a sinusoidal target at the given frequency; the thigh "
          "moves once per cycle (content at f), the knee lifts and lowers inside the swing (dominant content "
          "near 1/t_sw = f/s, listed as 'knee content').")
    print()
    hdr = "| joint | M | w_n | f_n | zeta | 2.5 Hz: abs(H), lag | 3 Hz | 3.5 Hz | 4 Hz | knee content 5 / 6 / 7 Hz |"
    print(hdr)
    print(sep(hdr))
    for name, M in [("thigh (front)", M_THIGH_FRONT), ("knee", M_CALF)]:
        wn = math.sqrt(KP / M)
        zeta = (KD + B_JOINT) / (2 * math.sqrt(KP * M))

        def resp(fz, wn=wn, zeta=zeta):
            r = 2 * math.pi * fz / wn
            H = 1 / math.sqrt((1 - r * r) ** 2 + (2 * zeta * r) ** 2)
            lag = math.degrees(math.atan2(2 * zeta * r, 1 - r * r))
            return f"{H:.2f}, {lag:.0f} deg"
        print(f"| {name} | {M:.3f} | {wn:.1f} rad/s | {wn/2/math.pi:.2f} Hz | {zeta:.2f} | {resp(2.5)} | {resp(3)} | "
              f"{resp(3.5)} | {resp(4)} | {resp(5)} / {resp(6)} / {resp(7)} |")
    print()


def table_H():
    print("## Table H. Froude numbers")
    print()
    hdr = "| v | Fr on L = 0.3545 (hip-axle) | Fr on L = 0.30 (report) | leg-relative speed v_ret (hub 3.44) | Fr of v_ret on 0.3545 |"
    print(hdr)
    print(sep(hdr))
    for v in SPEEDS:
        vr = v - V_RIM
        print(f"| {v:.1f} | {v*v/(G*L_LEG):.1f} | {v*v/(G*0.30):.1f} | {vr:.2f} m/s | {vr*vr/(G*L_LEG):.2f} |")
    print()


def table_F():
    print("## Table F. Leg geometry envelope")
    print()
    sr_t = soft_range(THIGH_RANGE)
    sr_c = soft_range(CALF_RANGE)
    Lmax_hard = math.sqrt(L1**2 + L2**2 + 2 * L1 * L2 * math.cos(-CALF_RANGE[1]))
    Lmax_soft = math.sqrt(L1**2 + L2**2 + 2 * L1 * L2 * math.cos(-sr_c[1]))
    Lmin_soft = math.sqrt(L1**2 + L2**2 + 2 * L1 * L2 * math.cos(-sr_c[0]))
    print(f"- thigh soft range {sr_t[0]:.3f}..{sr_t[1]:.3f} rad; calf soft range {sr_c[0]:.3f}..{sr_c[1]:.3f} rad")
    print(f"- leg length (hip->axle): nominal {L_LEG:.4f} m; max at hard knee limit {Lmax_hard:.3f} m, "
          f"at soft limit {Lmax_soft:.3f} m; min at soft limit {Lmin_soft:.3f} m")
    hh = math.sqrt(Lmax_soft**2 - L_LEG**2)
    print(f"- max half-sweep at nominal hip height within the soft knee limit: {hh:.3f} m (sweep {2*hh:.2f} m)")
    print(f"- max swing height (leg fully folded to the soft limit): {L_LEG - Lmin_soft:.3f} m")
    for h in HEIGHTS + [0.15]:
        t1, t2 = ik(0.0, Z_AXLE + h)
        print(f"- h_s = {h*100:.0f} cm at x=0: thigh {t1:.3f}, calf {t2:.3f} rad "
              f"(default front 0.65/-1.44, knee delta {t2+1.44:+.3f} rad)")
    for half in [0.05, 0.08, 0.10, 0.12, 0.15]:
        t1a, t2a = ik(+half, Z_AXLE)
        t1b, t2b = ik(-half, Z_AXLE)
        print(f"- half-sweep {half*100:.0f} cm at stance height: touchdown thigh {t1a:.3f}/calf {t2a:.3f}; "
              f"liftoff thigh {t1b:.3f}/calf {t2b:.3f} (thigh delta {t1a-t1b:+.3f} rad)")
    print()


def main():
    table_A()
    table_B(5.0, 3.44)
    table_B2(5.0)
    table_B3()
    table_C()
    table_D()
    table_E()
    table_G()
    table_H()
    table_F()


if __name__ == "__main__":
    main()

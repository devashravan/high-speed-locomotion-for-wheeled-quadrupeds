"""The TG teacher's trajectory generator + IK + position lead + wheel feed-forward (batched torch).

Spec ``docs/superpowers/specs/2026-11-07-tg-teacher-design.md`` section 3B, steps 1-10 (step 7 is
v2.1, changed by the pre-flight gate; steps 2, 5, 7 and the switch-on ramp are v2.2, changed after
the Task 6 review). Used with identical inputs by the teacher's action term and by the distillation
labeller, so the decoder is a STATELESS function of

    clock      the ``gait_clock`` command term, or any object with its attributes ``phase`` [B],
               ``freq`` [B], ``swing`` [B], ``h_s`` [B], ``offsets`` [B, 4], ``time_on`` [B],
               ``on`` [B] (bool); no clock method is called
    twist      [B, 3] commanded (vx, vy, wz)
    gravity_b  [B, 3] the robot's TRUE unit projected gravity (``robot.data.projected_gravity_b``)
    residual   [B, 20] policy output, raw units: dphi 4 | dp 12 (leg-major x, y, z) | dv 4
    vx_body    [B] the robot's TRUE forward base velocity (``robot.data.root_link_lin_vel_b[:, 0]``)

It holds only constant, non-persistent buffers (no parameters, empty ``state_dict``).

Pipeline (leg order FL, FR, RL, RR; joint order hip, thigh, calf):

1.  phi'_i = frac(phase + offset_i + clamp(dphi_i, +-0.10)).
2.  ``tg_speeds`` (v2.2, achieved-speed reference): v_ref = clamp(vx_cmd, vx_body - 1, vx_body + 1);
    v_hub = clamp(v_ref, +-3.44) (the 40 rad/s rim), v_ret = |v_ref| - |v_hub|,
    sweep L = v_ret (1 - s) / f; v_ret = L = 0 while the clock is off (driving row). The clock
    (on / off, row draw) still follows the COMMAND.
3.  Centre: driving row = FK(q_default) (the default-pose axle, = ``X_C_DEFAULT`` / ``Z_C`` to 1e-4 m
    and exact, so the driving-row parity holds to 1e-9); running rows (0, Y_C, Z_C). Switch-on ramp
    alpha = clamp(time_on / 0.2 s, 0, 1) (0 while off): the centre moves from the driving to the
    running value, and (v2.2) the sweep L, the lift h_s and the step-7 lead are scaled by alpha.
4.  Nominal axle target in the BODY-FIXED hip frame ``p_n``: stance x = c + L stance_x(u),
    swing x = c + L swing_x(psi), z = c + h_s hermite_lift(psi); the sweep carries the sign of
    v_ref (a backwards sprint mirrors it in x). Driving row: the centre.
5.  p_des = p_n + clamp(dp, +-0.15) (v2.2: no roll / pitch retargeting, the targets tilt with the
    body); reach clamp: radius 0.17-0.45 m from the hip and thigh-plane reach <= 0.428 m, applied
    in the thigh plane (|p|^2 = rho^2 + L_Y^2, the hip angle is kept, so the clamped point stays on
    the IK's reachable set).
6.  Closed-form IK of the clamped target -> q_IK, and (v2.2) of the UNCLAMPED target -> q_free.
7.  Position lead: steps 4-6 are evaluated at the half-step-advanced phase
    phi'' = phi' + f step_dt / 2 (the target is held for one control step); q._nom / q.._nom are
    central differences of q_free (v2.2: the reach-clamp kink cannot enter them) in phi
    (dphi 1e-3) scaled by f and f^2. v2.2 split by the planned contact at phi'':
    swing legs  q_des = q_IK + alpha leg_lead(q_IK, q._nom, q.._nom, gravity_b)
                (``tg.dynamics``: full 3-D inverse dynamics, PD damping fed forward, no friction);
    stance legs q_des = q_IK + alpha Kd q._nom / Kp (velocity feed-forward only: the airborne ID
                and gravity lead is wrong for a loaded leg).
    Identically zero on the driving row.
8.  Clamp q_des to the soft joint limits.
9.  ``wheel_nominal``: paper Eq. 3 per wheel, w_i = (v_hub - y_i wz) / R, plus the loss
    feed-forward w_n = w_i + (F_W tanh w_i + B_W w_i) / Kd_W (free-spin equilibrium exactly w_i);
    w_des = clamp(w_n + clamp(dv, +-8), +-45).
10. raw-16 in the stock deploy order [hip, thigh, calf, wheel] x (FL, FR, RL, RR): legs
    (q_des - q_default) / scale, wheels w_des / 5 (scales from the stock action cfg constants).

Clamp metric: ``n_clamped`` counts planned-STANCE legs (at phi'') whose target moved > 1 mm by the
reach clamp (step 5) or > 1e-3 rad on any joint by the soft-limit clamp (step 8); swing legs are
not counted (the swing reach exceeds 0.428 m at 6 m/s by design). ``n_stance`` counts the planned
stance legs (all four on the driving row). The action term passes both to
``clock.add_clamp_count``.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, NamedTuple

import torch

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tg.dynamics import KD, KP, leg_lead
from xterra_loco.mjlab.tg.kinematics import HIP_POS_B, L_Y, SIDE, SOFT_HI, SOFT_LO, Y_C, Z_C, leg_fk, leg_ik
from xterra_loco.mjlab.tg.profiles import (
    DEFAULT_TABLE_PATH, SwingTable, hermite_lift, stance_x, swing_x,
)

LEGS = ("FL", "FR", "RL", "RR")
DEPLOY_JOINT_NAMES = tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf", "wheel"))
LEG_COLS = tuple(4 * i + j for i in range(4) for j in range(3))
WHEEL_COLS = tuple(4 * i + 3 for i in range(4))

V_RIM = C.WHEEL_MAX_SPEED * C.DHAV1W_WHEEL_RADIUS   # 3.44 m/s: the hub speed the wheel reaches
STEP_DT = 0.02                                       # control step [s]
RAMP_S = 0.2                                         # switch-on ramp (x_c, L, h_s, lead) [s]
V_REF_BAND = 1.0                                     # |v_ref - vx_body| bound [m/s]
D_PHI = 1e-3                                         # finite-difference step in phase [cycle]

DPHI_SCALE, DPHI_CLIP = 0.02, 0.10                   # raw -> cycle
DP_SCALE, DP_CLIP = 0.05, 0.15                       # raw -> m
DV_SCALE, DV_CLIP = 2.0, 8.0                         # raw -> rad/s

R_MIN, R_MAX = 0.17, 0.45                            # axle radius from the hip [m]
REACH_MAX = 0.428                                    # thigh-plane reach [m]
CLAMP_TOL = 1e-3                                     # m (reach) / rad (soft limits)

# Signed lateral position of each axle from the base (left +): hip offset + leg offset, the
# d_base of Eq. 3 (0.1976 m).
WHEEL_Y = HIP_POS_B[:, 1] + Y_C


# ---------------------------------------------------------------------------------------------
# Deploy layout helpers
# ---------------------------------------------------------------------------------------------

def _lookup(table: dict[str, float], name: str) -> float:
    for pattern, value in table.items():
        if re.fullmatch(pattern, name):
            return float(value)
    raise KeyError(f"{name} matches no key of {list(table)}")


def default_q16(dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu") -> torch.Tensor:
    """[16] default joint positions (``INIT_STATE``) in the deploy order ``DEPLOY_JOINT_NAMES``."""
    return torch.tensor([_lookup(C.INIT_STATE.joint_pos, n) for n in DEPLOY_JOINT_NAMES],
                        dtype=dtype, device=device)


def action_scale16(dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu") -> torch.Tensor:
    """[16] stock action scales (``DHAV1W_ACTION_SCALE`` / ``DHAV1W_WHEEL_ACTION_SCALE``) in the
    deploy order."""
    table = {**C.DHAV1W_ACTION_SCALE, **C.DHAV1W_WHEEL_ACTION_SCALE}
    return torch.tensor([_lookup(table, n) for n in DEPLOY_JOINT_NAMES], dtype=dtype, device=device)


# ---------------------------------------------------------------------------------------------
# Shared stateless pieces
# ---------------------------------------------------------------------------------------------

def decode_residual(residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[B, 20] raw residual -> dphi [B, 4] cycle, dp [B, 4, 3] m (body-fixed hip frame, v2.2),
    dv [B, 4] rad/s, each scaled and clipped."""
    dphi = (DPHI_SCALE * residual[:, 0:4]).clamp(-DPHI_CLIP, DPHI_CLIP)
    dp = (DP_SCALE * residual[:, 4:16]).clamp(-DP_CLIP, DP_CLIP).reshape(-1, 4, 3)
    dv = (DV_SCALE * residual[:, 16:20]).clamp(-DV_CLIP, DV_CLIP)
    return dphi, dp, dv


def speed_reference(vx_cmd: torch.Tensor, vx_body: torch.Tensor, band: float = V_REF_BAND) -> torch.Tensor:
    """[B] v_ref = clamp(vx_cmd, vx_body - band, vx_body + band): the command, but never more than
    ``band`` m/s away from the TRUE forward base velocity (spec 3B step 2, v2.2)."""
    vb = torch.as_tensor(vx_body, device=vx_cmd.device).to(vx_cmd.dtype)
    return torch.maximum(torch.minimum(vx_cmd, vb + band), vb - band)


def tg_speeds(vx_cmd: torch.Tensor, clock_on: torch.Tensor, swing: torch.Tensor, freq: torch.Tensor,
              vx_body: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[B] each -> (v_hub, v_ret, sweep) [B], from v_ref = ``speed_reference(vx_cmd, vx_body)``.
    v_hub = clamp(v_ref, +-3.44) keeps its sign; v_ret = |v_ref| - |v_hub| >= 0 and sweep
    L = v_ret T_st >= 0 (T_st = (1 - s) / f) are zero while the clock is off. Finite for any clock
    state (an unset clock has s = f = 0)."""
    on = clock_on.bool()
    v_ref = speed_reference(vx_cmd, vx_body)
    v_hub = v_ref.clamp(-V_RIM, V_RIM)
    zero = torch.zeros_like(vx_cmd)
    v_ret = torch.where(on, v_ref.abs() - v_hub.abs(), zero)
    s = torch.where(on, swing.to(vx_cmd), torch.full_like(vx_cmd, 0.5)).clamp(1e-3, 1.0 - 1e-3)
    f = torch.where(on, freq.to(vx_cmd), torch.ones_like(vx_cmd)).clamp_min(1e-3)
    sweep = torch.where(on, v_ret * (1.0 - s) / f, zero)
    return v_hub, v_ret, sweep


def wheel_nominal(v_hub: torch.Tensor, vy_cmd: torch.Tensor, wz_cmd: torch.Tensor) -> torch.Tensor:
    """[B] each -> nominal wheel speeds [B, 4] (FL, FR, RL, RR) [rad/s]. Paper Eq. 3 per wheel,
    w_i = (v_hub - y_i wz) / R (y_i = ``WHEEL_Y``, left +), then the loss feed-forward
    w_i + (F_W tanh w_i + B_W w_i) / Kd_W whose free-spin equilibrium is exactly w_i (43.11 rad/s
    at the 3.44 m/s rim). ``vy_cmd`` does not enter: the wheels roll along body x."""
    del vy_cmd
    w = (v_hub[:, None] - WHEEL_Y.to(v_hub) * wz_cmd.to(v_hub)[:, None]) / C.DHAV1W_WHEEL_RADIUS
    loss = C.WHEEL_JOINT_FRICTIONLOSS * torch.tanh(w) + C.WHEEL_JOINT_DAMPING * w
    return w + loss / C.WHEEL_DAMPING


def phase_stencil(phi: torch.Tensor, dphi: float = D_PHI) -> torch.Tensor:
    """[...] phases -> [3, ...] = frac(phi - dphi), phi, frac(phi + dphi)."""
    return torch.stack([(phi - dphi).remainder(1.0), phi, (phi + dphi).remainder(1.0)])


def stencil_derivatives(q3: torch.Tensor, f: torch.Tensor, dphi: float = D_PHI
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[3, B, ...] path at the ``phase_stencil`` points, f [B] Hz -> (q, q., q..) [B, ...] by
    central differences in phase, scaled by f and f^2."""
    qm, q0, qp = q3.unbind(0)
    fb = f.reshape(f.shape + (1,) * (q0.dim() - 1))
    return q0, (qp - qm) * (fb / (2.0 * dphi)), (qp - 2.0 * q0 + qm) * (fb * fb / (dphi * dphi))


def phase_derivatives(fn: Callable[[torch.Tensor], torch.Tensor], phi: torch.Tensor, f: torch.Tensor,
                      dphi: float = D_PHI) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(q, q., q..) of the periodic path ``fn`` (phase [3, B, ...] -> q [3, B, ...]) at ``phi``
    [B, ...], for a clock at f [B] Hz. The decoder's step 7 differentiator."""
    return stencil_derivatives(fn(phase_stencil(phi, dphi)), f, dphi)


def _reach_clamp(p: torch.Tensor) -> torch.Tensor:
    """Body-fixed hip-frame axle targets [..., 4, 3] -> clamped to radius [R_MIN, R_MAX] and
    thigh-plane reach <= REACH_MAX. Done on the thigh-plane radius rho = sqrt(x^2 + z'^2)
    (|p|^2 = rho^2 + L_Y^2) with the hip angle kept; untouched points are returned bit-exact."""
    px, py, pz = p.unbind(-1)
    yp = SIDE.to(p) * L_Y
    zp = -torch.sqrt((py * py + pz * pz - yp * yp).clamp_min(1e-8))
    rho = torch.sqrt(px * px + zp * zp)
    rho_lo = math.sqrt(R_MIN ** 2 - L_Y ** 2)
    rho_hi = min(math.sqrt(R_MAX ** 2 - L_Y ** 2), REACH_MAX)
    k = rho.clamp(rho_lo, rho_hi) / rho.clamp_min(1e-9)
    th1 = torch.atan2(pz, py) - torch.atan2(zp, yp)
    c, s = torch.cos(th1), torch.sin(th1)
    zk = k * zp
    rebuilt = torch.stack([k * px, c * yp - s * zk, s * yp + c * zk], dim=-1)
    return torch.where((k != 1.0)[..., None], rebuilt, p)


# ---------------------------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------------------------

class TGOut(NamedTuple):
    q_des: torch.Tensor       # [B, 12] leg joint targets, leg-major (hip, thigh, calf) x 4
    w_des: torch.Tensor       # [B, 4] wheel velocity targets [rad/s]
    p_n: torch.Tensor         # [B, 4, 3] nominal axle targets, body-fixed hip frame (at phi'')
    raw16: torch.Tensor       # [B, 16] decoded action in deploy units / order
    n_clamped: torch.Tensor   # [B] planned-stance legs moved > 1 mm / 1e-3 rad by a clamp
    n_stance: torch.Tensor    # [B] planned-stance legs


class TGContext(NamedTuple):
    """Per-env quantities of one decoder call (all derived from the inputs)."""
    on: torch.Tensor          # [B, 1] bool
    phi: torch.Tensor         # [B, 4] phi'' = frac(phase + offset + dphi + f step_dt / 2)
    s: torch.Tensor           # [B, 1] swing fraction (safe value while off)
    f: torch.Tensor           # [B] Hz (0 while off)
    h: torch.Tensor           # [B, 1] lift [m] x ramp (0 while off)
    v_hub: torch.Tensor       # [B]
    v_ret: torch.Tensor       # [B, 1]
    sweep: torch.Tensor       # [B, 1] signed sweep (sign of v_ref) x ramp, 0 while off
    ramp: torch.Tensor        # [B] switch-on ramp alpha in [0, 1] (0 while off)
    centre: torch.Tensor      # [B, 4, 3]
    dp: torch.Tensor          # [B, 4, 3]
    dv: torch.Tensor          # [B, 4]
    gravity: torch.Tensor     # [B, 3] unit (used by the swing-leg lead only)


class TGPath(NamedTuple):
    p_n: torch.Tensor         # [K, B, 4, 3] nominal, body-fixed hip frame
    q: torch.Tensor           # [K, B, 4, 3] IK joints of the reach-clamped target
    q_free: torch.Tensor      # [K, B, 4, 3] IK joints of the unclamped target (lead derivatives)
    moved: torch.Tensor       # [K, B, 4] reach-clamp displacement [m]
    stance: torch.Tensor      # [K, B, 4] bool, planned stance (always on the driving row)


class TGNominal(NamedTuple):
    q: torch.Tensor           # [B, 4, 3] q_IK at phi''
    qd: torch.Tensor          # [B, 4, 3] of q_free
    qdd: torch.Tensor         # [B, 4, 3] of q_free
    p_n: torch.Tensor         # [B, 4, 3]
    moved: torch.Tensor       # [B, 4]
    stance: torch.Tensor      # [B, 4]


class GaitTGDecoder(torch.nn.Module):
    """Stateless TG decoder (spec 3B). ``q_default`` [16] is in the deploy order
    (``DEPLOY_JOINT_NAMES``, see ``default_q16``). Outputs are in ``dtype`` (default
    ``q_default.dtype``); internally everything runs in ``compute_dtype`` (float64): the step-7
    central difference at dphi 1e-3 turns float32 IK round-off (~1e-7 rad) into ~10 rad/s^2 of
    q.. noise, i.e. ~0.02 rad of lead. The tensors are [B, 4, 3]-sized, so the cost is launch-bound.
    ``soft_limits`` [12, 2] (leg-major, e.g. the entity's ``soft_joint_pos_limits`` rows of the leg
    joints) defaults to ``kinematics.SOFT_LO / SOFT_HI``. ``num_envs`` is informational: forward
    accepts any batch size."""

    def __init__(self, num_envs: int, device: str | torch.device, q_default: torch.Tensor,
                 table_path: str | Path = DEFAULT_TABLE_PATH, *, step_dt: float = STEP_DT,
                 soft_limits: torch.Tensor | None = None, dtype: torch.dtype | None = None,
                 compute_dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        self.out_dtype = dtype or (q_default.dtype if q_default.is_floating_point() else torch.float32)
        kw = dict(device=device, dtype=compute_dtype)

        def buf(name: str, t: torch.Tensor) -> None:
            self.register_buffer(name, t, persistent=False)

        q16 = torch.as_tensor(q_default).to(**kw).reshape(16).clone()
        buf("q_default16", q16)
        buf("leg_cols", torch.tensor(LEG_COLS, dtype=torch.long, device=device))
        buf("wheel_cols", torch.tensor(WHEEL_COLS, dtype=torch.long, device=device))
        q_legs = q16[list(LEG_COLS)].reshape(4, 3)
        buf("q_default_legs", q_legs)
        buf("p_driving", leg_fk(q_legs[None])[0])
        running = torch.stack([torch.zeros(4), Y_C, torch.full((4,), Z_C)], dim=-1)
        buf("p_running", running.to(**kw))
        scale = action_scale16(**kw)
        buf("scale_legs", scale[list(LEG_COLS)])
        buf("scale_wheels", scale[list(WHEEL_COLS)])
        if soft_limits is None:
            lo, hi = SOFT_LO.expand(4, 3), SOFT_HI.expand(4, 3)
        else:
            lim = torch.as_tensor(soft_limits).reshape(4, 3, 2)
            lo, hi = lim[..., 0], lim[..., 1]
        buf("q_lo", lo.to(**kw).clone())
        buf("q_hi", hi.to(**kw).clone())
        table = SwingTable.load(table_path, device=device).to(**kw)   # cast once, here
        buf("tab_v_ret", table.v_ret)
        buf("tab_k", table.k)
        buf("tab_psi", table.psi)
        buf("tab_X", table.X.contiguous())
        buf("tab_dX", table.dX.contiguous())
        self._table_meta = table.meta

    @property
    def table(self) -> SwingTable:
        """The swing table on the decoder's device / dtype (views of the buffers, no copy)."""
        return SwingTable(self.tab_v_ret, self.tab_k, self.tab_psi, self.tab_X, self.tab_dX,
                          self._table_meta)

    # -- steps 1-3 ---------------------------------------------------------------------------

    def context(self, clock, twist: torch.Tensor, gravity_b: torch.Tensor, residual: torch.Tensor,
                vx_body: torch.Tensor) -> TGContext:
        ref = self.q_default16
        cast = lambda t: torch.as_tensor(t, device=ref.device).to(ref.dtype)  # noqa: E731
        twist, residual = cast(twist), cast(residual)
        on = torch.as_tensor(clock.on, device=ref.device).bool()
        vx = twist[:, 0]
        swing, freq = cast(clock.swing), cast(clock.freq)
        v_hub, v_ret, sweep = tg_speeds(vx, on, swing, freq, cast(vx_body))
        alpha = torch.where(on, (cast(clock.time_on) / RAMP_S).clamp(0.0, 1.0), torch.zeros_like(freq))
        s = torch.where(on, swing, torch.full_like(swing, 0.5)).clamp(1e-3, 1.0 - 1e-3)
        f = torch.where(on, freq, torch.zeros_like(freq))
        h = torch.where(on, cast(clock.h_s), torch.zeros_like(freq)) * alpha
        sweep = torch.where(v_hub < 0, -sweep, sweep) * alpha
        dphi, dp, dv = decode_residual(residual)
        phase = cast(clock.phase)
        phi = (phase[:, None] + cast(clock.offsets) + dphi + (f * (0.5 * self.step_dt))[:, None]).remainder(1.0)
        centre = self.p_driving + alpha[:, None, None] * (self.p_running - self.p_driving)
        g = torch.nn.functional.normalize(cast(gravity_b), dim=-1)
        return TGContext(on=on[:, None], phi=phi, s=s[:, None], f=f, h=h[:, None], v_hub=v_hub,
                         v_ret=v_ret[:, None], sweep=sweep[:, None], ramp=alpha, centre=centre, dp=dp,
                         dv=dv, gravity=g)

    # -- steps 4-6 ---------------------------------------------------------------------------

    def path(self, ctx: TGContext, phi: torch.Tensor) -> TGPath:
        """Steps 4-6 at leg phases ``phi`` [K, B, 4] (K stencil points)."""
        s, on = ctx.s, ctx.on
        stance_ph = phi < 1.0 - s
        u = (phi / (1.0 - s)).clamp(0.0, 1.0)
        psi = ((phi - (1.0 - s)) / s).clamp(0.0, 1.0)
        x_unit = torch.where(stance_ph, stance_x(u), swing_x(psi, s, ctx.v_ret, self.table))
        zero = torch.zeros_like(phi)
        x_off = torch.where(on, ctx.sweep * x_unit, zero)
        z_off = torch.where(on & ~stance_ph, ctx.h * hermite_lift(psi), zero)
        p_n = ctx.centre + torch.stack([x_off, zero, z_off], dim=-1)
        p_b = p_n + ctx.dp                                   # body-fixed hip frame, no retargeting
        p_c = _reach_clamp(p_b)
        q = leg_ik(p_c)
        q_free = leg_ik(p_b)
        moved = (p_c - p_b).norm(dim=-1)
        return TGPath(p_n=p_n, q=q, q_free=q_free, moved=moved, stance=stance_ph | ~on)

    def nominal(self, clock, twist: torch.Tensor, gravity_b: torch.Tensor, residual: torch.Tensor,
                vx_body: torch.Tensor) -> TGNominal:
        return self._nominal(self.context(clock, twist, gravity_b, residual, vx_body))

    def _nominal(self, ctx: TGContext) -> TGNominal:
        pth = self.path(ctx, phase_stencil(ctx.phi))
        _, qd, qdd = stencil_derivatives(pth.q_free, ctx.f)
        return TGNominal(q=pth.q[1], qd=qd, qdd=qdd, p_n=pth.p_n[1], moved=pth.moved[1],
                         stance=pth.stance[1])

    def lead(self, nom: TGNominal, ctx: TGContext) -> torch.Tensor:
        """[B, 4, 3] step-7 position lead: the full ID lead on planned-swing legs, Kd q._nom / Kp on
        planned-stance legs, times the switch-on ramp; exactly 0 on the driving row."""
        full = leg_lead(nom.q, nom.qd, nom.qdd, gravity_b=ctx.gravity)
        vel = nom.qd * (KD / KP).to(nom.qd)
        lead = torch.where(nom.stance[..., None], vel, full) * ctx.ramp[:, None, None]
        return torch.where(ctx.on[..., None], lead, torch.zeros_like(lead))

    # -- steps 7-10 --------------------------------------------------------------------------

    def forward(self, clock, twist: torch.Tensor, gravity_b: torch.Tensor, residual: torch.Tensor,
                vx_body: torch.Tensor) -> TGOut:
        ctx = self.context(clock, twist, gravity_b, residual, vx_body)
        nom = self._nominal(ctx)
        B = nom.q.shape[0]
        q_raw = nom.q + self.lead(nom, ctx)                                         # step 7
        q_des = torch.maximum(torch.minimum(q_raw, self.q_hi), self.q_lo)          # step 8
        clamped = (nom.moved > CLAMP_TOL) | ((q_des - q_raw).abs().amax(-1) > CLAMP_TOL)
        n_clamped = (clamped & nom.stance).sum(-1).to(q_des.dtype)
        n_stance = nom.stance.sum(-1).to(q_des.dtype)
        twist_c = torch.as_tensor(twist, device=q_des.device).to(q_des.dtype)
        w_n = wheel_nominal(ctx.v_hub, twist_c[:, 1], twist_c[:, 2])               # step 9
        lim = C.DHAV1W_WHEEL_VEL_LIMIT
        w_des = (w_n + ctx.dv).clamp(-lim, lim)
        q_flat = q_des.reshape(B, 12)
        raw16 = torch.empty(B, 16, dtype=q_des.dtype, device=q_des.device)          # step 10
        raw16[:, self.leg_cols] = (q_flat - self.q_default16[self.leg_cols]) / self.scale_legs
        raw16[:, self.wheel_cols] = w_des / self.scale_wheels
        out = TGOut(q_des=q_flat, w_des=w_des, p_n=nom.p_n, raw16=raw16, n_clamped=n_clamped,
                    n_stance=n_stance)
        return TGOut(*(t.to(self.out_dtype) for t in out))

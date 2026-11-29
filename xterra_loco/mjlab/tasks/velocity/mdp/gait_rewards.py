"""Phase4-Gait terms: a long-stroke, short-flight diagonal trot, scored from the wheels' own contact events, and
a standing-launch pitch term (Claude + Codex rounds 40-45, 23-24 Nov; chosen by the team lead).

Target at 6.0 m/s on the measured leg curve (``analysis/speed_limit/gentle_gait.py``, the least-flight trot of the
equation model): stride 298 ms (3.36 per second), 125 ms on the ground per wheel, 24 ms with no wheel down per
exchange, the wheel landing 16 cm ahead of the hip and leaving 11 cm behind (27 cm stroke), about 0.9 robot
weights per wheel. Stab2-250 in the training sim (``scripts/gait_train_probe.py``): a diagonal trot of 250-280 ms
whose "stances" are 45 ms of chattering contact (longest unbroken support 30 ms), starting 1 cm ahead of the hip,
1.3 (worst 3.2) robot weights; the teammate's Robust3 on the evaluator: 38 ms stances, 107 ms flights, 3.8 robot
weights.

How it is scored (no clock: the policy has none and must not get a new observation; Codex round 42):
- ``GaitTracker`` reads, for every PHYSICS substep, each wheel's contact force and where its axle is relative to
  its hip (``sensor/axle_hip.py`` buffers that next to the force, so both belong to the same substep; Codex rounds
  43-45). A STRIDE of a wheel runs from the first contact after a real swing to the real lift-off, an air run
  that reaches ``bounce_s``. Inside a stride a gap of ``chatter_s`` up to ``bounce_s`` is a BOUNCE (counted and
  charged), a shorter one is chatter (counted only). A wheel is SUPPORTING when the ground pushes it UP by more
  than ``contact_n``.
- The STANCE of a stride is its longest continuous SUPPORT RUN: loaded samples with at most one bridged
  single-substep dropout (Codex round 44). A run LONGER than ``tap_run_s`` makes the stride a TOUCHDOWN, dated at
  the run's first sample: only touchdowns clear "overdue" and enter the pair timing, so taps cannot.
- A finished stride is PUBLISHED once its timing window has closed (``timing_wait_s`` after its touchdown, so a
  partner that landed late is already known and both wheels of a pair get the same credit; Codex round 45). Its
  QUALITIES (0..1): the run's duration against the stance target; where the axle was when the run began; the axle
  travel over the run (it must end behind the hip); the interval since the previous touchdown against the stride
  target; whether the diagonal partner touched down within ``sync_tol_s``; whether BOTH wheels of the other pair
  touched down half a stride away. The first three are scaled by the stance run, the timing three by the run that
  gave the touchdown its time stamp: nothing up to ``tap_run_s``, everything from ``min_run_s`` (Claude: with a
  hard 60 ms rule every stride of Stab2-250 is worth exactly zero and the policy has nothing to climb). A stride
  without a touchdown publishes zeros. A published stride is paid for ``credit_s``, then nothing.
- Two DENSE terms (Claude + Codex round 46) pay per substep instead of per finished stride, because the stride
  terms alone did not move the gait (GaitFast against its control at update 100: the same 30 ms runs): every
  supporting substep of a stride earns in proportion to how long the support has lasted without a break (full at
  ``stance_s``, gone ``dense_tail`` later, so a planted wheel is not paid for staying), and the rearward axle
  travel made in that substep earns with the same factor (a sweep, not a hold); both fade out below
  ``load_cap_bw``. Twice the unbroken support is about four times the pay. The target trot earns 1.
- The quality terms PAY the mean quality every step, times the BONUS GATE. After the launch it is the tracking
  gate: a straight forward dash command on the flat column, full only while the speed along the heading is within
  ``tol_full`` of the commanded speed and nothing beyond ``tol_zero`` on either side, so neither slowing down nor
  overspeed collects it (the measured-law controls lost 0.5-1.0 s over 100 m in 75-150 updates). In the first
  ``launch_pay_s`` after a NEW COMMAND it also opens with the forward speed, from ``launch_v0`` to ``launch_v1``
  (Claude + Codex round 45): a launch trace of Stab2-250 shows the wheels tapping in no order from 0.8 s
  (2.5 m/s) to 1.9 s (3.6 m/s), the trot only forming after 2 s, and 2.5 -> 5 m/s taking 1.7 s; a bonus that
  waits for the target speed would never see the launch. Bounded in time, and a standing robot gets nothing.
- The costs (bounces, flight beyond ``flight_max_s``, wheel load above ``load_cap_bw`` robot weights, wheels
  overdue) are gated by the command and the terrain alone, so slowing down does not shed them. "Overdue" starts
  ``overdue_grace_s`` after a new command (Codex round 44).
- Two clocks (Codex round 45). The COMMAND clock restarts at an episode reset or when the commanded speed moves by
  ``retarget``; it alone opens the launch window and the overdue grace, so weaving across the flat column cannot
  reopen them. The wheel HISTORY is wiped before the next samples on a new command AND whenever the sprint mask
  flips (the robot left or entered the flat column); a wheel is never more overdue than its history is old.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

LEG_ORDER = ("FL", "FR", "RL", "RR")            # the wheels_ground_contact sensor's wheel order
DIAGONAL = (3, 2, 1, 0)                         # FL <-> RR, FR <-> RL
OTHER_PAIR = ((1, 2), (0, 3), (0, 3), (1, 2))   # the two wheels of the other diagonal pair
SCORES = ("stance", "place", "stroke", "period", "sync", "alt")
TIMING = ("period", "sync", "alt")              # scaled by the touchdown's own run; the others by the stance run
DENSE = ("support", "sweep")                    # per-substep terms, paid like the qualities
PENALTIES = ("bounce", "overdue", "flight", "load")
ROBOT_MASS_KG = 22.914
AXLE_SENSOR = "axle_hip_x"
AXLE_SITES = tuple(f"{leg}_axle" for leg in LEG_ORDER)
HIP_BODIES = tuple(f"{leg}_thigh_link" for leg in LEG_ORDER)      # their origins are the hip pitch axes


@dataclass(frozen=True)
class GaitSpec:
    stance_s: float = 0.125        # duration of the support run
    stride_s: float = 0.298        # touchdown-to-touchdown interval of one wheel
    tap_run_s: float = 0.020       # a support run LONGER than this is a touchdown; up to here it earns nothing
    min_run_s: float = 0.060       # ... and from here its stride qualities count in full
    td_ahead_m: float = 0.12       # axle this far AHEAD of the hip when the run begins = full credit (model: 0.16)
    td_scale_m: float = 0.26       # ... falling to none this much further back
    stroke_m: float = 0.20         # axle travel over the support run for full credit
    sync_tol_s: float = 0.02       # diagonal partners within this = together; other pair within this of half a stride
    sync_scale_s: float = 0.06     # ... no credit this much further off
    timing_wait_s: float = 0.105   # a stride is scored this long after its touchdown at the earliest:
    #                                sync_tol + sync_scale + the 25 ms a late partner needs to count
    chatter_s: float = 0.010       # a gap shorter than this is contact chatter
    bounce_s: float = 0.04         # an air run shorter than this is a bounce, not a swing
    credit_s: float = 0.36         # a published stride is paid for this long
    overdue_s: float = 0.32        # no touchdown for this long: the wheel is overdue
    overdue_scale_s: float = 0.10
    overdue_grace_s: float = 1.25  # ... charged from this long after a new command
    flight_max_s: float = 0.04     # no wheel giving support for longer than this is charged
    load_cap_bw: float = 2.0       # wheel load above this many robot weights is charged
    dense_fade_bw: float = 0.5     # the dense terms fade out over this many robot weights below the cap
    dense_tail: float = 0.2        # ... and over this fraction of stance_s once the support is longer than it
    stroke_ref_m: float = 0.27     # axle travel of the model's stance (normalises the sweep term)
    cmd_min: float = 5.5           # sprint = straight forward target of at least this [m/s]
    tol_full: float = 0.15         # the bonus is full within this of the target speed [m/s]
    tol_zero: float = 0.45         # ... and zero beyond this
    launch_pay_s: float = 3.0      # the launch window after a new command, in which the bonus also opens ...
    launch_v0: float = 1.0         # ... from this forward speed [m/s]
    launch_v1: float = 2.5         # ... to full at this one
    retarget: float = 0.30         # the commanded speed moving this far from the command's first value = a new command
    weight_n: float = ROBOT_MASS_KG * 9.81
    contact_n: float = 5.0         # upward contact force threshold [N]
    sensor_name: str = "wheels_ground_contact"
    axle_sensor_name: str = AXLE_SENSOR


GAIT_SPEC = GaitSpec()

# telemetry sums: per robot-step (the qualities and costs under their own names) and per published stride ("ev_"
# prefix: "stroke" and "period" are both a quality and a raw stride value)
_STAT_SUMS = ("gate", "gate_full", "speed", "gated_q", "launch_extra", *SCORES, *DENSE, *PENALTIES)
_EVENT_SUMS = ("ev_dur", "ev_loaded", "ev_x_td", "ev_stroke", "ev_valid", "ev_touchdown", "ev_period")
assert not set(_STAT_SUMS) & set(_EVENT_SUMS)


class GaitTracker:
    """Per-wheel strides at physics-substep resolution; see the module docstring."""

    def __init__(self, num_envs: int, device, spec: GaitSpec) -> None:
        self.spec = spec
        n, dev = num_envs, device
        z = lambda: torch.zeros(n, 4, device=dev)   # noqa: E731
        b = lambda v: torch.full((n, 4), v, dtype=torch.bool, device=dev)   # noqa: E731
        self.prev_c, self.prev2_c = b(True), b(True)   # the robot starts standing on its wheels
        self.in_stride = b(False)             # between the first contact after a swing and the real lift-off
        self.committed = b(False)             # the running stride has a touchdown
        self.had_td = b(False)
        self.p_has = b(False)                 # the last touchdown has a previous one to time itself from
        self.run_commit = b(False)            # the running support run is the one that gave the touchdown
        self.gap, self.loaded_t, self.p_period = z(), z(), z()
        self.run_t, self.run_gaps, self.run_since, self.run_x0 = z(), z(), z(), z()
        self.best_t, self.best_x0, self.best_x1, self.commit_t = z(), z(), z(), z()
        self.since_td = torch.full((n, 4), 10.0, device=dev)      # since the last TOUCHDOWN (its run's first sample)
        self.since_pub = torch.full((n, 4), 10.0, device=dev)     # since the last published stride
        # a finished stride waiting for its timing window to close
        self.pend, self.fin_td, self.fin_has_p = b(False), b(False), b(False)
        self.fin_since, self.fin_best_t, self.fin_x0, self.fin_x1 = z(), z(), z(), z()
        self.fin_loaded, self.fin_commit_t, self.fin_period = z(), z(), z()
        self.flight_run = torch.zeros(n, device=dev)
        self.x_sub = z()                                           # the axle on the previous substep
        self.hist_t = torch.zeros(n, device=dev)                   # age of the wheel histories
        self.q = {k: z() for k in SCORES}
        # raw values of each wheel's last published stride, for telemetry: support run [s], all loaded samples [s],
        # touchdown interval [s], axle x at the run's start [m], axle travel over the run [m]
        self.ev = {k: z() for k in ("dur", "loaded", "period", "x_td", "stroke")}
        self.valid_last = b(False)            # ... its run reached min_run_s
        self.td_last = b(False)               # ... it had a touchdown
        self.ev_has_p = b(False)              # ... and an interval
        self.published = b(False)             # wheels that published during the last control step
        self.bounce_total, self.chatter_total = z(), z()
        # the command
        self.seg_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.seg_mask = torch.zeros(n, dtype=torch.bool, device=dev)
        self.seg_cmd = torch.zeros(n, device=dev)
        self.cmd_t = torch.zeros(n, device=dev)                    # since the command began
        self.mask = torch.zeros(n, dtype=torch.bool, device=dev)   # this step's sprint mask and bonus gate
        self.gate = torch.zeros(n, device=dev)
        self.last_step = -1
        self.out: dict[str, torch.Tensor] = {}
        self.acc = {k: torch.zeros((), device=dev) for k in
                    ("steps", "robots", "ev", "evp", *_STAT_SUMS, *_EVENT_SUMS)}

    def wipe(self, env_ids=None) -> None:
        """Forget these robots' wheel histories and cached outputs (the command clock runs on)."""
        i = slice(None) if env_ids is None else env_ids
        self.prev_c[i] = True
        self.prev2_c[i] = True
        for t in (self.in_stride, self.committed, self.had_td, self.p_has, self.run_commit, self.pend, self.fin_td,
                  self.fin_has_p, self.published, self.valid_last, self.td_last, self.ev_has_p):
            t[i] = False
        for t in (self.gap, self.loaded_t, self.p_period, self.run_t, self.run_gaps, self.run_since, self.run_x0,
                  self.best_t, self.best_x0, self.best_x1, self.commit_t, self.fin_since, self.fin_best_t,
                  self.fin_x0, self.fin_x1, self.fin_loaded, self.fin_commit_t, self.fin_period,
                  self.bounce_total, self.chatter_total, self.flight_run, self.hist_t, self.x_sub,
                  *self.q.values(), *self.ev.values(), *self.out.values()):
            t[i] = 0.0
        self.since_td[i] = 10.0
        self.since_pub[i] = 10.0

    def reset(self, env_ids=None) -> None:
        """Episode reset: the wheel histories go, and the next command is a new command."""
        self.wipe(env_ids)
        self.seg_valid[slice(None) if env_ids is None else env_ids] = False

    def begin_step(self, mask: torch.Tensor, cmd_x: torch.Tensor, step_dt: float) -> None:
        """Call BEFORE ``advance`` with this step's sprint mask [N] bool and commanded forward speed [N] (the
        command the policy sees). New command (after a reset, or the speed ``retarget`` away from the command's
        first value): the command clock restarts. New command or mask flip: the wheel histories are wiped before
        this step's samples are read."""
        new = ~self.seg_valid | ((cmd_x - self.seg_cmd).abs() >= self.spec.retarget)
        wipe = new | (mask != self.seg_mask)
        if bool(wipe.any()):
            self.wipe(wipe.nonzero(as_tuple=False).flatten())
        self.cmd_t = torch.where(new, torch.zeros_like(self.cmd_t), self.cmd_t + step_dt)
        self.seg_cmd = torch.where(new, cmd_x.to(self.seg_cmd.dtype), self.seg_cmd)
        self.seg_mask = mask.clone()
        self.seg_valid = torch.ones_like(self.seg_valid)
        self.mask = mask.clone()

    def bonus_gate(self, track: torch.Tensor, speed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """[N] 0..1 gate of the stride bonus under the sprint mask: the tracking gate ``track``; in the launch
        window (``launch_pay_s`` after a new command) at least the forward-speed ramp ``launch_v0 .. launch_v1``,
        which fades like the tracking gate when the robot is faster than its target."""
        sp = self.spec
        ramp = ((speed - sp.launch_v0) / (sp.launch_v1 - sp.launch_v0)).clamp(0.0, 1.0)
        over = ((sp.tol_zero - (speed - target)) / (sp.tol_zero - sp.tol_full)).clamp(0.0, 1.0)
        launch = self.cmd_t < sp.launch_pay_s - 1e-4
        g = torch.where(launch, torch.maximum(track, ramp * over), track)
        return g * self.mask.to(g.dtype)

    def _publish(self, ready: torch.Tensor) -> None:
        """Score the finished strides in ``ready`` [N, 4] from their stashed values and the touchdown times."""
        sp = self.spec
        f = self.gap.dtype
        dev = self.gap.device
        diag = torch.tensor(DIAGONAL, device=dev)
        other = torch.tensor(OTHER_PAIR, device=dev)
        ramp = lambda t: ((t - sp.tap_run_s) / (sp.min_run_s - sp.tap_run_s)).clamp(0.0, 1.0)   # noqa: E731
        ok = (ready & self.fin_td).to(f)
        scale = {k: ok * ramp(self.fin_commit_t if k in TIMING else self.fin_best_t) for k in SCORES}
        stroke = self.fin_x0 - self.fin_x1
        # every wheel's last two touchdowns as "seconds ago"; mine was fin_since ago. The nearest of a partner's
        # two is the one that belongs to my stride, whichever of us landed first.
        ago1 = self.since_td
        ago2 = torch.where(self.p_has, self.since_td + self.p_period, torch.full_like(self.since_td, 1e3))
        me = self.fin_since
        d = torch.minimum((me - ago1[:, diag]).abs(), (me - ago2[:, diag]).abs())
        mo = me.unsqueeze(-1)
        half = 0.5 * sp.stride_s
        err = torch.minimum(((mo - ago1[:, other]).abs() - half).abs(), ((mo - ago2[:, other]).abs() - half).abs())
        new = {
            "stance": 1.0 - ((self.fin_best_t - sp.stance_s).abs() / sp.stance_s).clamp(0.0, 1.0),
            "place": ((self.fin_x0 - (sp.td_ahead_m - sp.td_scale_m)) / sp.td_scale_m).clamp(0.0, 1.0),
            "stroke": (stroke / sp.stroke_m).clamp(0.0, 1.0) * (self.fin_x1 < 0.0).to(f),
            "period": (1.0 - ((self.fin_period - sp.stride_s).abs() / sp.stride_s).clamp(0.0, 1.0))
            * self.fin_has_p.to(f),
            "sync": 1.0 - ((d - sp.sync_tol_s) / sp.sync_scale_s).clamp(0.0, 1.0),
            "alt": (1.0 - ((err - sp.sync_tol_s) / sp.sync_scale_s).clamp(0.0, 1.0)).amin(dim=-1),
        }
        for name, val in new.items():
            self.q[name] = torch.where(ready, val * scale[name], self.q[name])
        self.ev["dur"] = torch.where(ready, self.fin_best_t, self.ev["dur"])
        self.ev["loaded"] = torch.where(ready, self.fin_loaded, self.ev["loaded"])
        self.ev["period"] = torch.where(ready, self.fin_period, self.ev["period"])
        self.ev["x_td"] = torch.where(ready, self.fin_x0, self.ev["x_td"])
        self.ev["stroke"] = torch.where(ready, stroke, self.ev["stroke"])
        self.valid_last = torch.where(ready, self.fin_best_t >= sp.min_run_s - 1e-6, self.valid_last)
        self.td_last = torch.where(ready, self.fin_td, self.td_last)
        self.ev_has_p = torch.where(ready, self.fin_td & self.fin_has_p, self.ev_has_p)
        self.since_pub = torch.where(ready, torch.zeros_like(self.since_pub), self.since_pub)
        self.published = self.published | ready
        self.pend = self.pend & ~ready

    def advance(self, contact: torch.Tensor, load: torch.Tensor, x: torch.Tensor, dt: float,
                weight: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """One control step. ``contact`` (bool: the ground pushes the wheel up), ``load`` (contact force [N]) and
        ``x`` (axle ahead of the hip along the heading [m]): [N, 4, H], one sample per physics substep, oldest
        first. ``weight`` [N]: robot weight [N] for the load cap (default: the bare robot). Returns per-env [N]
        values: the mean stride qualities (``SCORES``) and the cost magnitudes (``PENALTIES``)."""
        sp = self.spec
        h = contact.shape[-1]
        eps = 1e-6
        f = x.dtype
        zero = torch.zeros_like(self.gap)
        bounces = torch.zeros_like(self.gap)
        self.published = torch.zeros_like(self.prev_c)
        flight = torch.zeros_like(self.flight_run)
        paid_support, paid_sweep = torch.zeros_like(self.flight_run), torch.zeros_like(self.flight_run)
        wn = sp.weight_n if weight is None else weight.unsqueeze(1)
        for k in range(h):
            c, x_k = contact[:, :, k], x[:, :, k]
            # ---- flight, one substep behind: sample k-1 is SUPPORT only if its neighbour k-2 or k is loaded too,
            # so a lone 5 ms tap does not end a flight (Codex round 44); charged on every substep it lasts too long
            support = (self.prev_c & (self.prev2_c | c)).any(dim=1)
            self.flight_run = torch.where(support, torch.zeros_like(self.flight_run), self.flight_run + dt)
            flight = flight + ((self.flight_run - sp.flight_max_s) / sp.flight_max_s).clamp(0.0, 1.0) / h
            self.hist_t = self.hist_t + dt
            gap_prev = self.gap
            self.gap = torch.where(c, zero, gap_prev + dt)
            self.since_td = self.since_td + dt
            self.since_pub = self.since_pub + dt
            self.run_since = self.run_since + dt
            self.fin_since = self.fin_since + dt
            # ---- contact begins: a new stride after a real swing (or the first of the episode), else a re-contact
            touch = c & ~self.prev_c
            start = touch & ~self.in_stride
            re = touch & self.in_stride
            bounce = re & (gap_prev >= sp.chatter_s - eps)
            chat = re & ~bounce
            bounces = bounces + bounce.to(f)
            self.bounce_total = self.bounce_total + bounce.to(f)
            self.chatter_total = self.chatter_total + chat.to(f)
            self.in_stride = self.in_stride | start
            self.committed = self.committed & ~start
            self.loaded_t = torch.where(start, zero, self.loaded_t)
            self.best_t = torch.where(start, zero, self.best_t)
            self.commit_t = torch.where(start, zero, self.commit_t)
            # ---- the support run: consecutive loaded samples, plus at most one bridged chatter gap
            live = c & self.in_stride
            cont = live & ~start & ((gap_prev < eps) | (chat & (self.run_gaps < 0.5)))
            new_run = live & ~cont
            self.run_gaps = torch.where(new_run, zero, torch.where(cont & chat, self.run_gaps + 1.0, self.run_gaps))
            self.run_t = torch.where(new_run, zero + dt, torch.where(cont, self.run_t + dt, self.run_t))
            self.run_x0 = torch.where(new_run, x_k, self.run_x0)
            self.run_since = torch.where(new_run, zero, self.run_since)
            self.run_commit = self.run_commit & ~new_run
            self.loaded_t = torch.where(live, self.loaded_t + dt, self.loaded_t)
            # ---- the dense terms: this supporting substep, weighted by how long the support has lasted unbroken
            r = self.run_t / sp.stance_s
            lasting = r.clamp(0.0, 1.0) * ((1.0 + sp.dense_tail - r) / sp.dense_tail).clamp(0.0, 1.0)
            light = ((sp.load_cap_bw - load[:, :, k] / wn) / sp.dense_fade_bw).clamp(0.0, 1.0)
            credit = live.to(f) * lasting * light
            paid_support = paid_support + credit.mean(dim=1) / h
            paid_sweep = paid_sweep + ((self.x_sub - x_k).clamp_min(0.0) * cont.to(f) * credit).mean(dim=1)
            self.x_sub = x_k.clone()
            # the stride's longest run so far (the first wins a tie); while it grows, every sample moves its end
            better = live & (self.run_t > self.best_t + eps)
            self.best_x0 = torch.where(better, self.run_x0, self.best_x0)
            self.best_x1 = torch.where(better, x_k, self.best_x1)
            self.best_t = torch.where(better, self.run_t, self.best_t)
            # ---- touchdown: the run becomes LONGER than tap_run_s; dated at the run's first sample
            commit = live & ~self.committed & (self.run_t > sp.tap_run_s + eps)
            self.p_period = torch.where(commit, self.since_td - self.run_since, self.p_period)
            self.p_has = torch.where(commit, self.had_td, self.p_has)
            self.since_td = torch.where(commit, self.run_since, self.since_td)
            self.had_td = self.had_td | commit
            self.committed = self.committed | commit
            self.run_commit = self.run_commit | commit
            self.commit_t = torch.where(live & self.run_commit, self.run_t, self.commit_t)
            # ---- real lift-off: the air run reaches bounce_s; the stride is complete and waits for its window
            lo = self.in_stride & (self.gap >= sp.bounce_s - eps)
            if bool(lo.any()):
                if bool((lo & self.pend).any()):                      # (cannot happen while timing_wait_s < 110 ms)
                    self._publish(lo & self.pend)
                self.fin_td = torch.where(lo, self.committed, self.fin_td)
                self.fin_has_p = torch.where(lo, self.p_has, self.fin_has_p)
                self.fin_since = torch.where(lo, self.since_td, self.fin_since)
                self.fin_best_t = torch.where(lo, self.best_t, self.fin_best_t)
                self.fin_x0 = torch.where(lo, self.best_x0, self.fin_x0)
                self.fin_x1 = torch.where(lo, self.best_x1, self.fin_x1)
                self.fin_loaded = torch.where(lo, self.loaded_t, self.fin_loaded)
                self.fin_commit_t = torch.where(lo, self.commit_t, self.fin_commit_t)
                self.fin_period = torch.where(lo, self.p_period, self.fin_period)
                self.pend = self.pend | lo
                self.in_stride = self.in_stride & ~lo
                self.committed = self.committed & ~lo
            # ---- publish the finished strides whose timing window has closed (or that had no touchdown)
            ready = self.pend & (~self.fin_td | (self.fin_since >= sp.timing_wait_s - eps))
            if bool(ready.any()):
                self._publish(ready)
            self.prev2_c = self.prev_c
            self.prev_c = c.clone()
        paid = (self.since_pub <= sp.credit_s + eps).to(f)
        out = {name: (self.q[name] * paid).mean(dim=1) for name in SCORES}
        out["bounce"] = bounces.sum(dim=1)
        age = torch.minimum(self.since_td, self.hist_t.unsqueeze(1))   # never more overdue than the history is old
        out["overdue"] = ((age - sp.overdue_s) / sp.overdue_scale_s).clamp(0.0, 1.0).mean(dim=1)
        out["flight"] = flight
        out["load"] = (load.amax(dim=-1) / wn - sp.load_cap_bw).clamp(0.0, 2.0).sum(dim=1)
        # the target trot: support ramps to 1 over stance_s once per stride_s; its axle sweeps stroke_ref_m meanwhile
        out["support"] = paid_support / (0.5 * sp.stance_s / sp.stride_s)
        out["sweep"] = paid_sweep / (h * dt) / (0.5 * sp.stroke_ref_m / sp.stride_s)
        self.out = out
        return out

    # ---- telemetry: sums over robot-steps and over published strides, read and cleared by ``report``
    def accumulate(self, gate: torch.Tensor, speed: torch.Tensor, track: torch.Tensor | None = None) -> None:
        a, f = self.acc, gate.dtype
        self.gate = gate
        m = self.mask.to(f)
        # Codex round 46: what is actually paid (gate x quality), and how much of the gate is the launch window
        a["gated_q"] += (gate * torch.stack([self.out[k] for k in SCORES]).mean(dim=0) * m).sum()
        if track is not None:
            a["launch_extra"] += ((gate - track).clamp_min(0.0) * m).sum()
        a["robots"] += float(m.numel())
        a["steps"] += m.sum()
        a["gate"] += (gate * m).sum()
        a["gate_full"] += ((gate > 0.99).to(f) * m).sum()
        a["speed"] += (speed * m).sum()
        for k in SCORES + DENSE + PENALTIES:
            a[k] += (self.out[k] * m).sum()
        ev = (self.published & self.mask.unsqueeze(1)).to(f)
        a["ev"] += ev.sum()
        for k in ("dur", "loaded", "x_td", "stroke"):
            a[f"ev_{k}"] += (self.ev[k] * ev).sum()
        a["ev_valid"] += (self.valid_last.to(f) * ev).sum()
        a["ev_touchdown"] += (self.td_last.to(f) * ev).sum()
        evp = ev * self.ev_has_p.to(f)
        a["evp"] += evp.sum()
        a["ev_period"] += (self.ev["period"] * evp).sum()

    def report(self, step_dt: float) -> dict[str, torch.Tensor]:
        a = self.acc
        n, ne, nep = a["steps"].clamp_min(1.0), a["ev"].clamp_min(1.0), a["evp"].clamp_min(1.0)
        res = {"sprint_share": a["steps"] / a["robots"].clamp_min(1.0), "gate_mean": a["gate"] / n,
               "gate_full_share": a["gate_full"] / n, "sprint_speed": a["speed"] / n}
        for k in SCORES + DENSE:
            res[f"q_{k}"] = a[k] / n
        res["gated_q_mean"] = a["gated_q"] / n
        res["launch_gate_extra"] = a["launch_extra"] / n
        for k, name in (("bounce", "bounces_per_step"), ("load", "load_excess"), ("flight", "flight_excess"),
                        ("overdue", "overdue")):
            res[name] = a[k] / n
        res["strides_per_wheel_s"] = a["ev"] / n / 4.0 / step_dt
        res["stance_ms"] = a["ev_dur"] / ne * 1e3
        res["loaded_ms"] = a["ev_loaded"] / ne * 1e3
        res["td_ahead_cm"] = a["ev_x_td"] / ne * 1e2
        res["stroke_cm"] = a["ev_stroke"] / ne * 1e2
        res["valid_share"] = a["ev_valid"] / ne
        res["touchdown_share"] = a["ev_touchdown"] / ne
        res["stride_ms"] = a["ev_period"] / nep * 1e3
        res = {k: v.clone() for k, v in res.items()}
        for v in a.values():
            v.zero_()
        return res


# ------------------------------------------------------------------------------------------ reading the env
def heading_speed(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """[N] horizontal speed along the robot's heading (not the body x axis, which pitches with the trunk)."""
    d = env.scene[asset_cfg.name].data
    yaw = d.heading_w
    v = d.root_link_lin_vel_w
    return v[:, 0] * torch.cos(yaw) + v[:, 1] * torch.sin(yaw)


def read_wheels(env, spec: GaitSpec = GAIT_SPEC):
    """(contact [N, 4, H] bool, load [N, 4, H], axle ahead of the hip [N, 4, H], substep dt), oldest sample first.
    The wheel sensor reduces to the net force in the WORLD frame, as the wheel pushes on the terrain: support is
    the ground pushing the wheel UP, ``-F_z`` (Codex round 45); the load for the impact cap is the force norm.
    The axle sensor buffers the positions of the same substeps."""
    fh = env.scene[spec.sensor_name].data.force_history          # [N, 4, H, 3], newest first
    x = env.scene[spec.axle_sensor_name].data                    # [N, 4, H], newest first
    assert fh.shape[:3] == x.shape, (tuple(fh.shape), tuple(x.shape))
    up = (-fh[..., 2]).flip(dims=(-1,))
    load = torch.linalg.norm(fh, dim=-1).flip(dims=(-1,))
    return up > spec.contact_n, load, x.flip(dims=(-1,)), float(env.step_dt) / fh.shape[2]


def robot_mass(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """[N] the robot's LIVE total mass [kg]: every randomisation and payload event writes ``model.body_mass``, so
    this cannot go stale the way a payload tag can (Codex round 44)."""
    asset = env.scene[asset_cfg.name]
    m = env.sim.model.body_mass[..., asset.indexing.body_ids].sum(dim=-1).reshape(-1)
    return m if m.shape[0] == env.num_envs else m[:1].expand(env.num_envs)


def on_flat(env, command_name: str, flat_name: str | None) -> torch.Tensor | None:
    """[N] bool: the robot is on a tile of the ``flat_name`` terrain column or on the flat border around the
    grid (a finite position off the grid); None when there is no curriculum grid to ask (plane terrain, or a fake
    env in the unit tests). The border counts (Claude, against Codex round 45 #4): in the Fast env 44 % of the
    robot-steps under a sprint command are there, trunk 0.41-0.48 m above the same flat ground; the flat column
    is the outermost one and a dash leaves it within a second or two."""
    get_term = getattr(env.command_manager, "get_term", None)
    if flat_name is None or get_term is None:
        return None
    term = get_term(command_name)
    tiles = term.current_tiles() if hasattr(term, "current_tiles") else None
    if tiles is None:
        return None
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    finite = torch.isfinite(env.scene["robot"].data.root_link_pos_w).all(dim=-1)
    return (tiles[1] == names.index(flat_name)) | ((tiles[1] < 0) & finite)


def sprint_mask(env, command_name: str = "twist_target", cmd_min: float = GAIT_SPEC.cmd_min, tol: float = 0.05,
                flat_name: str | None = "flat") -> torch.Tensor:
    """[N] bool, from the COMMAND and the TERRAIN alone: a straight forward target of at least ``cmd_min`` m/s (no
    sideways or yaw command beyond ``tol``) on the ``flat_name`` column."""
    cmd = env.command_manager.get_command(command_name)
    m = (cmd[:, 0] >= cmd_min - 1e-4) & (cmd[:, 1].abs() <= tol) & (cmd[:, 2].abs() <= tol)
    flat = on_flat(env, command_name, flat_name)
    return m if flat is None else m & flat


def track_gate(env, command_name: str = "twist_target", cmd_min: float = GAIT_SPEC.cmd_min,
               tol_full: float = GAIT_SPEC.tol_full, tol_zero: float = GAIT_SPEC.tol_zero,
               flat_name: str | None = "flat", mask: torch.Tensor | None = None) -> torch.Tensor:
    """[N] 0..1: ``sprint_mask`` times how close the speed along the heading is to the commanded speed: 1 within
    ``tol_full`` m/s, 0 beyond ``tol_zero`` m/s, on both sides (Codex round 43)."""
    cmd = env.command_manager.get_command(command_name)
    err = (heading_speed(env) - cmd[:, 0]).abs()
    g = ((tol_zero - err) / (tol_zero - tol_full)).clamp(0.0, 1.0)
    if mask is None:
        mask = sprint_mask(env, command_name, cmd_min, flat_name=flat_name)
    return g * mask.to(g.dtype)


def gait_tracker(env, spec: GaitSpec = GAIT_SPEC) -> GaitTracker:
    tr = getattr(env, "_xt_gait_tracker", None)
    if tr is None or tr.prev_c.shape[0] != env.num_envs:
        tr = env._xt_gait_tracker = GaitTracker(env.num_envs, env.device, spec)
    assert tr.spec == spec, "all gait terms of one env must share one GaitSpec"
    return tr


def gait_state(env, spec: GaitSpec = GAIT_SPEC, command_name: str = "twist_target", emitted_name: str = "twist",
               flat_name: str | None = "flat") -> GaitTracker:
    """The tracker, advanced to this control step (once per step, whichever reward term asks first): the command
    first, then the wheels, then the gate and the telemetry sums. Reward terms run after the physics and before
    the resets and the next command, so the samples and the command belong together. ``command_name`` is the
    target the rewards track (capped per terrain), ``emitted_name`` the command the policy sees."""
    tr = gait_tracker(env, spec)
    step = int(env.common_step_counter)
    if tr.last_step != step:
        mask = sprint_mask(env, command_name, spec.cmd_min, flat_name=flat_name)
        tr.begin_step(mask, env.command_manager.get_command(emitted_name)[:, 0], float(env.step_dt))
        contact, load, x, dt = read_wheels(env, spec)
        tr.advance(contact, load, x, dt, robot_mass(env) * 9.81)
        speed = heading_speed(env)
        track = track_gate(env, command_name, tol_full=spec.tol_full, tol_zero=spec.tol_zero, mask=mask)
        tr.accumulate(tr.bonus_gate(track, speed, env.command_manager.get_command(command_name)[:, 0]), speed, track)
        tr.last_step = step
    return tr


class gait_score(ManagerTermBase):
    """One component of the tracker: ``key`` in ``SCORES`` or ``DENSE`` (pay it: times the bonus gate) or in ``PENALTIES``
    (charge it: under the sprint mask; ``overdue`` from ``overdue_grace_s`` after a new command)."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._spec = (getattr(cfg, "params", None) or {}).get("spec", GAIT_SPEC)

    def reset(self, env_ids=None):
        gait_tracker(self._env, self._spec).reset(env_ids)

    def __call__(self, env, key: str, command_name: str = "twist_target", emitted_name: str = "twist",
                 spec: GaitSpec = GAIT_SPEC, flat_name: str | None = "flat"):
        tr = gait_state(env, spec, command_name, emitted_name, flat_name)
        if key in SCORES or key in DENSE:
            return tr.gate * tr.out[key]
        g = tr.mask
        if key == "overdue":
            g = g & (tr.cmd_t >= spec.overdue_grace_s - 1e-6)
        return g.to(tr.out[key].dtype) * tr.out[key]


def gait_stats(env, env_ids, spec: GaitSpec = GAIT_SPEC) -> dict[str, torch.Tensor]:
    """Telemetry, read-only (Codex round 44): the tracker sums every control step where the rewards are computed;
    this curriculum hook, which mjlab calls at resets, only reports the means since its last call and clears the
    sums. Over robot-steps under a sprint command: the paid stride qualities, the cost magnitudes, the mean bonus
    gate, the share at full gate, the speed along the heading. Over the strides they published (each once): the
    support run [ms], all loaded samples [ms], touchdown interval [ms], axle at the run's start [cm], axle travel
    over the run [cm], the share with a touchdown and the share with a full 60 ms run."""
    return gait_tracker(env, spec).report(float(env.step_dt))


# ------------------------------------------------------------------------------------------ the launch
def launch_snapshot(env, env_ids) -> None:
    """Step-mode event (it changes nothing): keep the speed along the heading as it is AFTER this step's resets
    and command update, i.e. before the next step's physics, for ``standing_launch_pitch`` (Codex round 45)."""
    env._xt_launch_snap = (heading_speed(env).clone(), int(env.common_step_counter))


class standing_launch_pitch(ManagerTermBase):
    """``clip((nose-down pitch - free_deg) / norm_deg, 0, 1)^2`` for the whole first ``window_s`` of a STANDING
    start on flat ground (Codex round 43): latched when a straight forward command rises by at least ``min_step``
    m/s in one step while the robot stood (speed along the heading at most ``v_stand`` before that step's
    physics, from ``launch_snapshot``); cancelled by a superseding command or by leaving the flat column. Charged
    for the full window: catching up early does not end it. Positive pitch = nose down = ``asin(g_x)``.

    Stab2-250 on the evaluator, measured leg law, 6 m/s step: 3.0 m/s after 1.0 s, 3.1 m/s after 1.5 s, with the
    nose going down to 13.8 deg at 1.22 s and the trunk 5 cm lower, then 5 m/s at 3.04 s. The window therefore
    has to reach past that; the teammate's Robust3 peaks at 6.6 deg."""

    def __init__(self, cfg, env):
        super().__init__(env)
        n, dev = env.num_envs, env.device
        self.timer = torch.full((n,), float("inf"), device=dev)
        self.prev_goal = torch.zeros(n, device=dev)
        self.goal0 = torch.zeros(n, device=dev)
        self.prev_v = torch.zeros(n, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)       # no speed sample of this episode yet
        self._step = None
        self._value = None

    def reset(self, env_ids=None):
        i = slice(None) if env_ids is None else env_ids
        self.timer[i] = float("inf")
        self.prev_goal[i] = 0.0
        self.goal0[i] = 0.0
        self.prev_v[i] = 0.0
        self.fresh[i] = True

    def __call__(self, env, command_name: str = "twist", free_deg: float = 6.0, norm_deg: float = 10.0,
                 window_s: float = 2.5, v_stand: float = 0.25, min_step: float = 0.3, tol: float = 0.05,
                 flat_name: str | None = "flat", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        step = getattr(env, "common_step_counter", None)
        if step is not None and self._step == int(step):                # one latch update per control step
            return self._value
        cmd = env.command_manager.get_command(command_name)
        goal = cmd[:, 0]
        v = heading_speed(env, asset_cfg)
        snap = getattr(env, "_xt_launch_snap", None)
        if snap is not None and step is not None and snap[1] == int(step) - 1:
            standing = snap[0].abs() <= v_stand                         # the speed before this step's physics
        else:
            # no snapshot (the very first step of a run, or a unit test without the event): the sample kept from
            # the previous call; an episode's first step has none, there its own speed stands in with twice the
            # allowance (20 ms after a standing reset the robot is still settling from its 1-5 cm drop)
            standing = torch.where(self.fresh, v.abs() <= 2.0 * v_stand, self.prev_v.abs() <= v_stand)
        ok = (cmd[:, 1].abs() <= tol) & (cmd[:, 2].abs() <= tol)
        flat = on_flat(env, command_name, flat_name)
        if flat is not None:
            ok = ok & flat
        start = ((goal - self.prev_goal) >= min_step) & ok & standing
        self.timer = torch.where(start, torch.zeros_like(self.timer), self.timer + env.step_dt)
        self.goal0 = torch.where(start, goal, self.goal0)
        cancel = (self.timer < window_s) & (((goal - self.goal0).abs() >= min_step) | ~ok)
        self.timer = torch.where(cancel, torch.full_like(self.timer, float("inf")), self.timer)
        self.prev_goal = goal.clone()
        self.prev_v = v.clone()
        self.fresh = torch.zeros_like(self.fresh)
        g_x = env.scene[asset_cfg.name].data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)
        e = ((torch.rad2deg(torch.asin(g_x)) - free_deg) / norm_deg).clamp(0.0, 1.0)
        self._value = e ** 2 * (self.timer < window_s)
        self._step = None if step is None else int(step)
        return self._value

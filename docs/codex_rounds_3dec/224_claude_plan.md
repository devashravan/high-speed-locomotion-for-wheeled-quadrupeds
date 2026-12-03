# 224 — Claude's independent plan for objective 3 (stance geometry and efficiency)

Written before reading `224_codex_plan.md`. Base: m18v @4724 (+ the objective-2 smoothing rule once qualified).

## 0. New measurement that shapes the plan (offline, from the baseline runs; `collab/obj3/runs/m18v`)
Energy split by joint group in steady running (t >= 4 s, seeds 0-1). "Copper proxy" = sum (tau / tau_limit)^2, i.e.
I^2 R with every motor weighted alike (a placeholder until we have motor constants). "Holding" = share of the leg
copper proxy spent while the joint is nearly still (|dq| < 0.5 rad/s).

| scenario | mech power W | mech share hip / thigh / calf / wheel % | copper-proxy share hip / thigh / calf / wheel % | leg copper spent holding |
|---|---|---|---|---|
| vx 1 | 60 | 1 / 2 / 5 / **92** | **27 / 27 / 19** / 28 | 100 % |
| vx 3 | 291 | 0 / 0 / 1 / **98** | **21** / 7 / 16 / 56 | 99 % |
| vx 5 | 695 | 1 / 27 / 31 / 41 | 3 / **74** / 14 / 9 | 13 % |
| vx 7 | 1249 | 1 / 33 / 41 / 24 | 4 / **76** / 14 / 6 | 6 % |
| yaw 1 | 75 | 7 / 30 / 55 / 8 | 9 / 57 / 25 / 9 | 35 % |
| vy 0.5 | 100 | 23 / 25 / 41 / 11 | 19 / 47 / 18 / 17 | 32 % |

Reading: two regimes. **Up to ~4 m/s the robot rolls**: mechanical work is almost all wheel, and all leg electrical
loss is static holding torque, a fifth to a quarter of it in the hips. Here stance geometry (hip angle, lever arm
between wheel and hip / knee) directly sets battery CoT, and mechanical CoT cannot see it (holding does no work).
**At 5-7 m/s the gait strides**: thighs carry ~75 % of the copper loss and it is motion, not holding; stance
geometry matters little there, the gait does (and objective 2's smoothing already touches it).
So xTerra's two remarks are cruise remarks, and the gain, if any, is at 1-4 m/s and standing.

## 1. Interpretation as measurable targets
- **Hip at 0** = in straight running (|vy cmd| <= 0.1, |wz cmd| <= 0.1) each leg's hip side angle has a steady mean
  within +-1 deg and p95 |angle| <= 2.5 deg, per speed band (1, 3, 5, 7); launch (first 2 s) p95 <= 3 deg; turning and
  sideways exempt. Today: 3-5 m/s means are 2-3 deg tucked IN (track 395 -> 359-372 mm), 7 m/s p95 5.5 deg.
  Consistent with stability: tucking in narrows the support; hip 0 restores the 395 mm default track.
  Consistent with "widening raises CoT": hip angle tilts the wheel (camber) and needs hip holding torque.
- **Wheels under the front of the body**, read physically: wheel contact close below the hip / knee in x, so that
  gravity's lever arm on the thigh and knee is small and holding torque (copper loss) drops; plus fore-aft load share.
  Measure: per-leg horizontal offset wheel-centre to hip axis, and front / rear normal-load share. Today the rear
  wheels sit 15-100 mm further back than the default pose at every speed (up to -375 mm from the COM vs -277).
- Possible conflicts: hip 0 vs roll balance (hips are the roll actuators, so only the mean should go to 0, not the
  excursion); moving rear wheels forward shortens the same-side wheel gap (min 309 mm at 7 m/s; rule: never below the
  parent's) and moves support under the COM, which could hurt pitch stability at launch / braking and with a front
  payload; slopes want the wheels spread fore-aft.

## 2. Efficiency measure
- Electrical proxy per joint: P = max(tau w, 0) + eta_regen x min(tau w, 0) + k_j tau^2, k_j = R / (Kt N)^2 (winding
  resistance, torque constant, gear ratio) per motor type (hip / thigh / calf / wheel), plus a constant driver idle.
  Ask the team lead for the motor datasheets (they have the hardware list). Until then: report with k scaled x0.5 /
  x1 / x2 around a nominal and eta_regen 0 / 0.5, and accept a stance change only if it wins at all of them.
- Numbers to compare: steady CoT at vx 1 / 3 / 5 / 7; standing power (pure holding); 100 m dash energy; one mixed
  mission (0 -> 3 -> 6 -> 2 -> turn 3 m/s at 0.5 rad/s -> stop) energy per metre. Mechanical CoT reported alongside.

## 3. Method (SSD, same pipeline as objectives 2 / slopes)
Operators on the parent's action (stateless TorchScript wrapper, identity at knob 0, smooth gates):
- **H, hip centring**: a_hip' = a_hip - kappa x g_s x clip(a_hip - a_ref, +-c), a_ref = 0; knobs kappa (0-1), c
  (cap, rad), g_s = straight gate (ramps on |vy cmd|, |wz cmd|) x speed gate (on from v_on). Shrinks the mean while
  leaving room for roll corrections (cap).
- **X, fore-aft wheel placement**: thigh / calf offsets from the default-pose leg Jacobian so the wheel moves dx_f
  (front pair) / dx_r (rear pair) along body x at constant height; gated by a speed band (cruise vs sprint knobs
  separate: dx_r_cruise, dx_r_sprint).
- Box: kappa 0-1, c 0.03-0.12 rad, v_on 0.5-3 m/s, dx_f -40..+40 mm, dx_r_cruise 0..+90 mm, dx_r_sprint 0..+60 mm.
- Panel (each knob excited): straight 1 / 3 / 5 / 7 steady (CoT proxy, hip stats, track, lever arms, standing power),
  dash 100 m at 0 / 20 ms, mixed mission, turn (3, 0, 0.5) and yaw in place, sideways 0.5, slope 15 / 25 deg,
  friction 0.4 start (the old splay), 10 kg payload front / rear offset at 3 m/s, braking 7 -> 0, push at top speed.
  Margins: all objective-2 margins + smoothness must not regress + same-side wheel gap >= parent + tracking.
- Stages: noise (2 seeds parent + hand point) -> one-knob edge probes (new Stage 1 check) -> Morris on the box ->
  grid / surface on the 2-3 knobs that matter -> fresh-seed confirm -> battery qualification -> distil.
- **One student for both objectives**: teacher = stance rule composed after the smoothing rule (smooth last, so its
  limits hold), one copy stage from m18v (310 updates, lambda 1000), retention checks on every objective-2 and
  slope number. A reward change (hip penalty, tau^2 energy term) is the fallback only: earlier PPO fine-tunes on
  this line drifted the gait or were cancelled by the copy anchors.

## 4. Gates (relative to the parent on the same seeds)
- Hip: straight steady mean |.| <= 1 deg and p95 <= 2.5 deg at every band; launch p95 <= 3 deg; friction-0.4 start
  splay <= 2 deg.
- CoT: electrical proxy lower by >= 5 % at 1 and 3 m/s and standing at every (k, eta) setting; not higher beyond
  noise at 5 / 7 m/s or on the mission; mechanical CoT not higher.
- Unchanged: peak >= parent - 0.05 m/s, 100 m time <= parent + 0.1 s at 0 and 20 ms; turning / sideways tracking;
  slope uphill speed; payload falls; wheel gap >= parent; clearance; smoothness.
- Stop and report "not achievable without losing speed / stability" if the one-knob probes give no proxy gain beyond
  2 sd of seed noise at any knob value inside the speed margin.

## 5. Cheapest first step
(a) Done above: the energy split says cruise holding torque is the target. (b) Next: two one-knob probes on m18v,
2 seeds, straight 1 / 3 / 5 / 7 + standing + friction-0.4 start: H alone (kappa 1, c 0.1) and X alone (dx_r +60 mm
at cruise). If neither moves the holding-copper proxy by >= 5 % without hurting the dash, stop the objective early.

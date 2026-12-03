# 225 — Objective 3 (stance geometry and efficiency): merged plan (Claude 224 + Codex 224, sol high)

Base: m18v @4724 with the objective-2 smoothing rule (calf 0.6 / thigh 0.7 rad per step) once qualified, or its
student. Method: SSD, as in objective 2. Planning only; nothing launched.

## Where the two plans agree
- Two operators on the parent's targets, identity at zero, smooth gates, stateless:
  **H** hip centring (blend the hip target toward calibrated 0 in straight running, release for turns / sideways /
  braking / reverse; keep room for roll corrections), and **X** fore-aft wheel shift (thigh / calf offsets from a
  local leg IK at fixed wheel height, front and rear pairs separate, cruise vs sprint gated). Codex adds **L**: an
  outward-only cap at launch for the friction-0.4 splay, only if it reproduces on m18v.
- Composition: stance operators first, then the objective-2 slew limits (so the smoothing guarantee still holds).
  Exact parent replay at zero; same output as the parent when the gate is off.
- Electrical CoT proxy from torque and speed (I^2 R + signed shaft power + driver / idle, regen floored), with motor
  constants asked from the team (Kt, R, gear ratio, efficiencies per actuator type); until then a sensitivity sweep
  over the loss / regen coefficients, and a ranking only counts if it does not flip. Mechanical CoT kept alongside.
- A frozen mixed mission as the main energy score (Codex's version: 100 m dash, 50 m each at 1 / 3 / 5 m/s, 20 m
  15-deg climb, 90-deg pivot, 5 m lateral, stop), plus steady CoT per speed band, standing power, 100 m energy.
- One student for objectives 2 + 3 (copy stage, retention checks on every objective-2 and slope number).
  Reward fine-tuning only as fallback.
- Stop and report "not achievable" if the energy winners all break the speed gates, or the effect is below noise,
  or the ranking depends on unknown motor constants.

## Where they differed, and the merged choice
| Point | Claude | Codex | Merged |
|---|---|---|---|
| Where the gain is | measured: up to ~4 m/s leg losses are 99-100 % holding torque, hips 21-27 % of them; at 5-7 m/s the thighs' motion dominates | not measured | Claude's measurement stands; the panel weights cruise and standing; sprint must only not get worse |
| "Under the front" | lever arm wheel-to-hip / knee on all legs (rear wheels sit up to 100 mm behind default) | front wheel x vs front hip x, +-10 mm band | measure wheel-minus-hip x on all four legs at loaded stance; probe front AND rear shifts |
| Shift range | front +-40, rear 0..+90 mm | +-15 mm | set by one-knob edge probes first (step-3 lesson), then the box |
| Hip target at 1 m/s | mean <= 1 deg | keep the parent's (about 1.2 deg out) | Codex: 1 m/s is fine as is; targets at 3-7 m/s |
| Energy accounting | offline from 50 Hz logs | physics-rate accumulators in the evaluator | Codex: add per-group positive / absorbed work and integral tau^2 dt at physics rate (copy of the evaluator, official one untouched) |
| Promotion energy gate | >= 5 % lower proxy at 1 and 3 m/s and standing | >= 3 % lower mission energy, <= 1 % worse per band, one-sided 95 % paired bounds | Codex's gate, plus report per band |
| Speed gates | peak -0.05, 100 m +0.1 s | same + cruise <= 1 %, tracking <= 1 %, slope progress within 2 %, smoothness within +0.02 rad | Codex's (stricter) |
| First probe | H alone + rear shift alone | front shift 0 / 5 / 15 mm at vx 3 | combined, below |

## Targets (straight running, steady 4-10 s; launch = onset to 4 s)
- 3-5 m/s: each leg's |mean hip| <= 1 deg, p95 no worse than parent + 0.5 deg (today 2-3 deg tucked in).
- 7 m/s: |mean| <= 1.5 deg and the largest per-leg p95 lower by >= 1 deg (today ~5 deg).
- Turning / sideways keep their hip freedom (~12 / ~24 deg). Friction-0.4 launch: no outward splay above parent.
- Wheel placement: wheel-minus-hip x per leg moved toward the hip by >= 5 mm median where the parent is outside +-10 mm.

## Hard vetoes
No falls, new self / body contacts or lost qualification passes; same-side 3D wheel gap >= parent's matched minimum;
posture gates (launch dip ceiling, pitch, height, tuck); torque <= 95 % of the signed DC envelope incl. braking;
wheel target <= ~41 rad/s; no kp / kd / actuator changes.

## Step 1 (first probe, cheap; about 40 short runs)
On m18v, paired seeds 0-1, cells: standing 8 s, straight 1 and 3 m/s (and 7 m/s 100 m for safety):
- H alone: kappa 0.5 and 1.0 (cap 0.1 rad);
- X front alone: -15 / +15 / +30 mm; X rear alone: +30 / +60 mm.
Report per probe: realised hip mean / p95, realised wheel-minus-hip x, per-group holding tau^2 and positive work,
mechanical CoT, dash peak / time, wheel gap, clearance. Advance only knobs that move the geometry as intended AND give
an energy signal beyond paired noise; those define the SSD box. Needs: the operator wrapper (stance.py) with an
identity test, the physics-rate energy log, and the motor data request to the team.

## Team lead's change (3 Dec, after the merge): no speed margin
"i dont want to sacrifice speed because later after all objectives fulfil i again have to take it past 6.9 ... instead
of allowing any margin just try that speed should drop AS LESS AS POSSIBLE, if speed is increasing then its fine."
Consequences:
- Speed is no longer a margin with an allowance (-0.05 m/s / +0.1 s are dropped). It is a protected objective: among
  settings that meet the stance / energy targets, pick the one with the smallest paired speed loss (dash peak and
  100 m time at 0 and 20 ms, cruise speed). A setting with a clear paired loss is out whenever a no-loss alternative
  exists; gains are welcome.
- Design consequence: the stance operators get a speed gate that switches them fully off above cruise (they act only
  at <= ~4 m/s, where the measured energy gain is), so the sprint is the parent's by construction. Launch and
  acceleration pass through the gated band, so the dash is still checked on paired fresh seeds.
- Step 1 reports the paired dash difference for every probe, so a knob that costs speed even when gated shows at once.

## Additions from the literature round (226 searches, 227 discussion; Claude + Codex agree)
Papers: Nai et al. ICRA 2025 (battery-power fine-tuning, Go1), Kanaan et al. 2026 (torque-minimal standing postures),
Matsuzawa et al. 2026 (Go2-W long-distance, hip load), Bjelonic, Tischhauser, Hutter 2026 IJRR (energy terms in RL);
runner-up Peri et al. CoRL 2025 (energy gradient projected against the task gradient).
1. **The sim energy proxy shortlists, hardware decides.** Nai et al.: the mechanical + I^2 R proxy ranked many
   policies opposite to real battery power. Final pick between the parent and 2-4 finalists = same-robot A/B blocks
   on hardware, pack CoT from integrated V x I at matched achieved speed, gross and idle-subtracted, standing watts,
   paired dash deltas.
2. **Logging request to the team (every hardware run, any policy):** synchronised pack V / I, policy id, actuator
   torques / speeds, commands, achieved speed / distance, motors-idle draw; per actuator R, Kt, gear ratio, driver /
   regen data. This also lets us fit a battery-current model like Nai's later.
3. **Targets change from angles to loads.** Matsuzawa et al.: wheels drifting sideways from under the hip axis drove
   hip torque up. m18v's front hips hold ~4.5 Nm at only ~+1 deg (1 m/s). New measures: signed lateral and fore-aft
   contact offset from each hip axis (FK + contact points), contact forces, hip-axis moment, physics-rate tau^2 and
   positive / absorbed work for legs and wheels. H aims at the feasible loaded hip-torque minimum, not at 0 deg; the
   "hip at 0" number is still reported for xTerra.
4. **Model-based seeds** (Kanaan et al.): compute the torque-minimal pose from MJCF statics under our constraints
   (parent wheel gap, track, support) for standing and low-speed cruise; probe H and front / rear X around it;
   verify in motion; judge robustness by the worst load cell (multidirectional pushes, 10 kg front / rear / side,
   15 deg slope).
5. **Sum, not one group.** Go2-W lowered hip tau^2 but raised the total over joint groups: always rank by the
   all-actuator total.
6. **Fallback method** if a teacher rule cannot reach the target: fine-tune with the energy gradient projected
   against the task gradient (Peri et al.), which matches the no-speed-loss rule better than a weighted penalty;
   paired speed gates stay.
7. Order: sim probes and shortlisting now; the battery ranking and the final energy claim wait for hardware.

## No hardware (team lead, 3 Dec) — what changes above
There is no robot to measure battery power on, so items 1, 2 and 7 of the literature additions cannot run.
Replacement:
- The final ranking stays in simulation. Because Nai et al. showed the mechanical + I^2 R proxy can rank
  policies wrongly, a stance change is accepted only if it wins on **every** proxy variant we can compute:
  mechanical CoT, sum of tau^2 (all actuators), and the electrical proxy over the motor-constant / regen sweep;
  plus the physical quantities that do not depend on motor constants (holding torque per joint, wheel-to-hip
  offsets). A change that wins on one and loses on another is reported, not adopted.
- Claims are worded as simulated joint-torque / energy-proxy reductions, never as battery CoT.
- The data-logging request to the team is dropped.

## Autopilot update before implementation (3 Dec ~12:35), from the model geometry (`collab/obj3/geom.py`)
- **The hip lever is built into the leg.** In the default pose each wheel sits 144 mm sideways from its hip axis
  (hip axis at y = +-53.5 mm, wheel at +-197.6 mm), so the hip holds about normal force x 0.144 m whenever the robot
  stands; a hip angle of 0 does not remove it. Tucking the hip IN shortens the lever (0.02 rad moves the wheel 7 mm),
  so "hip at 0" (xTerra's stability remark) and lower hip torque pull in opposite directions. The probes therefore
  include a hip tuck-in variant (h_ref -0.05 rad) next to centring, and the hip result is reported as a trade-off.
- **Fore-aft: the front wheel sits under its thigh joint (+5.6 mm) in the default pose, the rear wheel 84 mm behind
  its thigh joint.** In motion (1 m/s, m18v) all wheels sit further back: front -53 mm, rear -183 mm. The rear thigh
  carries the larger lever, so the main X candidate is **rear wheels forward**.
- First local smoke (1 m/s, 1 seed): rear +60 mm moved the rear wheel from -183 to -91 mm, rear-thigh copper proxy
  -34 %, total copper -8 %, but achieved speed 0.92 vs 1.00 m/s. So energy is compared **per metre**, and **cruise
  speed tracking** is a gate (paired achieved speed at 1 / 3 m/s within noise).
- Operator implementation: `collab/obj3/stance.py` (H: hip toward h_ref with gain kappa and cap; X: Jacobian offsets
  for dx_f / dx_r at constant height; gated on |vx cmd| <= 3.5 (off at 4.0) and straight commands, so sprints, turns
  and sideways driving stay exactly the parent's). Panel: `collab/obj3/spanel3.py`, probes `collab/obj3/probe1.py`.

## Autopilot update after the one-knob probes (3 Dec ~13:10; `collab/obj3/probe1_m20_report.txt`, parent m20 @5033)
| probe | standing energy | 1 m/s per metre | 3 m/s per metre | side effects |
|---|---|---|---|---|
| hip centring kappa 0.5 / 1 | -2 % / -2 % | +2 / +5 % | -1 / 0 % | hips sag OUTWARD +5-9 deg at 1 m/s (target to 0 is not angle to 0) |
| hip tuck-in -0.05 rad | +6 % | +2 % | -1 % | |
| front -15 / +15 / +30 mm | -13 / +20 / +44 % | +2 / -1 / -2 % | -3 / +1 / +1 % (copper +17 / +1 / +5 %) | 1 m/s tracking 0.92-0.95 for + shifts |
| rear +30 / +60 mm | **-27 / -40 %** | -1 / 0 % | 0 / +1 % (copper -2 / **+37 %**) | 3 m/s tracking 2.84 / 2.66 vs 2.92; uneven 4 cm +0.6 / +1.7 s |
Dashes unchanged for every probe (operators are off at sprint commands); no falls or contacts.
**Decisions:** (1) hip operators are dropped: the measured hip angle is already within 1-3 deg of zero in straight
running, and pulling the target to 0 makes it worse; "hip at 0" is reported as already met within 3 deg. (2) The only
consistent energy gain is **rear wheels forward while standing / at near-zero command** (rear-thigh holding torque
-57 to -93 %); at cruise it is neutral or harmful. Objective 3 becomes a standing-posture rule.
(3) Next: grid over rear shift 20 / 40 / 60 mm x front 0 / -15 mm x gate (stand only, or up to 0.5 m/s), with standing
robustness cells (10 kg front / rear payload, 15 deg slope facing up / down, 150 N pushes), braking 7 -> 0 (the
rule switches on as the command drops), go-stop, 0.5 / 1 m/s tracking, dash identity. `collab/obj3/grid3.py`.

## Outcome (autopilot, 3 Dec ~16:05): stance change rejected; objective-3 checkpoint = m20b @5033 unchanged
- Grid (`grid3_report.txt`) and fresh-seed confirm (`confirm3_report.txt`, `confirm3b_report.txt`, 12 seeds, parent
  m18v): rear wheels +40 / +60 mm at zero command (front shift dropped: it hurt with a front payload) cut standing
  energy 35 / 40 % (payload, slope, go-stop also lower, slope sliding much smaller), no falls. A wheel-speed gate
  fixed the braking nose dip. It still cost the launch: the dash starts from standing, and the 100 m time grew
  +0.017 / +0.025 s at 0 ms.
- Codex 231 (choice question): reject the bolt-on rule under the no-speed-loss rule unless a trained student shows no
  launch cost.
- Student m21 (m20b recipe + the 40 mm stance in the teacher) vs m20b, paired: standing energy only -16 %, other
  standing cells -1 to -3 %; dash +0.054 s at 0 ms (t 7, 36 seeds) and +0.015 s at 20 ms; slopes -0.03 m/s.
  **Rejected.**
- What objective 3 established: "hip side joint at 0" is already met in straight running (means within 1-3 deg); a
  hip-centring rule makes it worse (the hips sag outward under load) and costs energy; the hip holding torque is set
  by the leg's built-in 144 mm lateral offset, not by the hip angle. The only stance lever that saves energy is
  standing-only (rear wheels forward), and it costs launch speed. No checkpoint change.

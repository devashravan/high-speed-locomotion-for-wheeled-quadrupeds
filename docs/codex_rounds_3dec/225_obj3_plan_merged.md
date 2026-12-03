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

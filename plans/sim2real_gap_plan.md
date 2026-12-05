# Sim-to-real gap plan for m36b (5 Dec) — Claude merge of Codex 262 + two literature searches, revised by Codex 263.

## Codex 263 revisions (supersede the draft below where they differ; full text collab/263_codex_reply.md)
- Phase 0 is a blocking 50 Hz contract audit of the exact package (raw sensors -> 360 inputs -> normalised input -> 16
  outputs -> targets -> PD request -> applied torque, from reset through history fill), golden inputs with tolerances.
- Order: target-delivery / timing model and the frozen m36b screen first (strongest local failure evidence), motor-law
  screen beside it at zero delay; gains next. The literature speed-retention numbers justify checking the motor law but
  do not rank it above timing.
- Motor-law screen keeps the official mirrored curve exact as nominal; alternatives: requested-brake (existing mode),
  requested-brake + overspeed braking floor B = a min(B_cap, s max(0, |w| - w0)), a = 0.5 / 1, and a full
  voltage-law sensitivity (current-clipped secant s ~2.69 N m/(rad/s) hip/thigh, knee ~10.7 joint side; crossed bounds
  above ~19.4 rad/s knee need an explicit fallback). Do NOT interpolate mirror -> voltage law (changes motoring too).
- x0.9 / x0.8 limit scaling = sensitivity points, separate torque-cap, voltage headroom and braking capacity; reproduce
  the old weak-battery cell first. Wheel loop (target clip, kd 0.5, overrun, slip) is its own speed check.
- Speed: held speed = 50 / (t75 - t25) on straight full-stick 100 m; >= 5.5 target per core cell, >= 5.0 floor; report
  10 m splits and the perturbed / nominal ratio; flat and 4 cm uneven reported separately. 5.5 needs ~88-89 % of the
  nominal held 6.17-6.23 (the 86 % figure used the peak).
- Training (only if the frozen screen leaves a gap): start 75 / 20 / 5 rehearsal / isolated / mixed, move toward
  55 / 25 / 20 only if checks support it; exact mirrored law on protected nominal rows; detector dropped this round.
- Declared max tie-break: if 6.5 and 7.0 are indistinguishable, keep 7.0.
- Two-day schedule: day 1 contract audit + timing trace fixture + Mars screen (96 nominal + 144 timing episodes); day 2
  motor-law screen (<= 192 episodes), kp cliff, two mixed cells, W 33 / 35, decision table. ~2-5 Mars CPU core-hours,
  0 GPU hours.
- Verdict: 5.5 held is plausible but low-confidence for frozen m36b (weak-battery cell already 5.15); 6.0 needs
  ~96-97 % retention. Most important single item: verified target hold / age model + clearance and held pace under it.

Sources: `D:\inter iit\collab\262_codex_reply.md` (Codex own plan), `research_notes\Sim2real gaps 5 Dec\` (A-F: latency,
gains / motor models, fine-tuning without forgetting, IMU, commands, high-speed reports), `research_notes\First deployment
pitfalls 5 Dec\` (1-4: first-run failures, pre-run checks, speed retention, cheap sim actions), and our own sweeps.

## Goal
On the real DHAV-Hy, full stick (declared max 6.5 or 7.0) must run stably and keep as much of the ~6.4 m/s sim peak as
possible; target >= 5.5 m/s held (stretch 6.0). No hardware; no "ask the organisers"; unknown values = conservative
assumed ranges tested in sim. kp / kd / actuator values / interface never change.

## What the evidence says (why this order)
- Speed kept on hardware by fast RL policies: 49-70 % when motor torque-speed limits were not modelled (Mini Cheetah
  2.49 / 3.81 of 5.07-5.46; Go1 HACL 4.1 of 6.7; Hound 4.5 of 6.5). 91-100 % when they were (Hound with its motor
  operating region 6.5 treadmill / 5.9 outdoor; BP2 11.65 of 12.4 with torque-speed + voltage limits; Spot 3.7 -> 5.2 after
  fitting friction and per-direction torque-speed limits; its pre-fit swing "struggled to produce negative torque").
  -> The motor law is the biggest speed lever; ours has zero torque above no-load and the rear knee runs there every swing.
- First-run failures are mostly interface / contract mismatches (joint order, signs, normaliser, gravity sign, scaling),
  then too-generous motor limits, then latency / timing, then buzz from noise / low damping, battery, terrain.
- No paper models drifting delay with ~100 ms dwell or a held 40 ms missed tick; per-step / per-episode / piecewise
  delay with 0-25 / 0-50 ms ranges are common. Delay randomisation costs agility when too wide (one paper: push survival
  10 -> 3 %), matching our failed drift-only fine-tunes m22b / m23 / m23b.
- Fine-tuning without forgetting: replay the parent's actions on the parent's state distribution, keep old tasks and add
  the new ones as a small share (ANYmal parkour: 3 % of samples, low initial std, critic warm-up), widen randomisation
  only while success holds (ADR / DORAEMON).
- Gains: x0.7-1.3 per joint is a common training range; stiffer gains are the known failure direction.

## Phase 0 — contract and parity audit (cheap, first)
1. Exported final.pt vs the training env: observation order (term-major history), normaliser inside the export,
   joint order / signs / default pose, action scale and offsets, projected-gravity sign and freshness, wheel units;
   golden input -> output test; refuse NaN / constant output. Also at policy rate 45 / 55 Hz (a real loop is not exactly 50).
2. Motor-law sanity per joint: knee gear (x2 torque, /2 speed) applied once, solver velocity caps, wheel velocity loop.
3. Buzz check in sim: lag-1 autocorrelation of actions, touchdown chatter at kp 40 / kd 1, training noise vs plausible
   sensor noise (a Go2 case had 25x too much joint-velocity noise in training).

## Phase 1 — make the evaluator model the gaps (Codex 262 section 1, merged)
1. Timing with explicit target ages: fresh targets applied in order, last complete 16-vector held through a miss,
   driver PD on fresh joint state every substep; cells: 0 ms sham, 6-12 ms routine, fixed 20 / 30 / 40 ms, jitter 0-20,
   drift 0-20 (holds 100 / 500 ms), rise-hold-fall 3->20->3 ms, Bernoulli misses 2 / 5 / 10 %, scripted single and double
   misses at launch / cruise / push / brake across stride phases, stale sensor frames 10 / 20 ms.
2. Motor above no-load (largest speed lever): voltage-limit law tau_max = Kt/R (V - Ke w), tau_min = Kt/R (-V - Ke w)
   in joint units fitted to the measured curve (zero at 24.3 / 12.16 rad/s), so braking grows past no-load; brackets 0 /
   half / full strength (0 = organisers' mirrored reference); plus a tightened-limits variant (torque and no-load speed
   x0.9 and x0.8) as the "real motor weaker than sim" margin. Apply to every leg joint with its own curve.
3. Gain spread: kp x1.05 / 1.10 / 1.15 / 1.20 cliff at 6.5 / 7, crossed with kd x0.8 / 1.2; common mode + per-leg +-5 %.
4. IMU: 500 Hz source, low-pass 0 / 5 / 10 / 20 (30 stress) ms, mounting tilt +-2 deg, a complementary-filter gravity
   estimate that errs under launch / brake acceleration.
5. Operator commands: ramps 0.1 / 0.25 / 0.5 / 1 s, step boundary, full forward + yaw / lateral at 25-100 %, release,
   full -> moderate -> full, reverse; commands at the declared limits.

## Phase 2 — qualify frozen m36b (6.5 and 7.0, W 33 / 34 / 35)
One-factor screens at 12 matched seeds, then mandatory interaction cells (Codex 262 table: drift + stiff kp; stale timing
+ un4; misses around push / brake; braking motor + timing; stale IMU + brake; ramp into combined stick on uneven).
Gates: 0 falls / self-contacts / trunk strikes / unfinished; signed same-side clearance > 10 mm; brake = real stop;
pitch / roll <= 10 deg cruise p99, <= 20 deg transients; speed gate: in the realistic envelope (6-12 ms + 2 % misses +
kp x1.1 + half-strength braking motor + tightened limits x0.9) the p5 middle-50 m mean >= 5.5 m/s (worst realistic
corner >= 5.0). Report speed as the ratio to nominal.

## Phase 3 — one combined, anchored fine-tune from m36b (only for gaps Phase 2 leaves open)
- Rows: ~55 % original-recipe rehearsal with m36b copy targets (parent action replay on parent-like states), ~25 %
  isolated new physics (motor law brackets, misses, gain spread, IMU filter), ~20 % mixed; widen the mixed ranges from
  moderate to endpoint over the first 25-50 updates only while the targeted cells keep succeeding (ADR-style).
- Copy disabled inside perturbation windows (PPO decides recovery there), restored outside; existing teacher routing
  kept on rough / climb / hold rows; actor LR 1e-5, short critic warm-up, low initial std.
- Rear knee: first via the braking motor law; only if still needed a small rear-only extension cost above no-load.
- Detector rule only as a vetted label source if it shows >= 40 ms lead without false triggers.
- Controls: frozen m36b and an equal-budget m36b continuation. Checks at 25 / 50 / 100 updates; stop on any nominal
  regression; at most one targeted follow-up.
- Not doing: more drift-only variants, blanket wheel-gap penalties, larger history / recurrence, command remaps,
  gain or interface changes, thermal work.

## Phase 4 — holdout and the declared max
Fresh seeds, 60 runs per release-critical cell (0 / 60 = upper bound ~4.9 % per cell), 30 per other cell, full old
battery vs m36b. Keep 7.0 only if it passes every gate with a reproducible speed advantage; else 6.5 if it passes.

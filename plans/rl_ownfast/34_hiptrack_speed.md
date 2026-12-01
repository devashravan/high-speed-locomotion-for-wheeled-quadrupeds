# 34: hip-track teacher (robustness) + speed arm, r11 (1 Dec 2026, 18:20)

Owner: r9tb is better than r7t2; reduce its self-contacts; robust on a football ground; raise peak / held / mean speed
by 0.2-0.3 m/s without changing stability, gait, pushes, obstacles, friction, payload, self-contacts. Plan with Codex,
then train. ("Yes, go ahead": a robustness stage that distills the best probe + a parallel speed arm with relaxed BC.)

## What is known (all flip law, measured leg curve, sensor noise, 15 / 20 ms unless said)
- Thigh use (corrected torque-speed envelope): r9tb's front thighs reach the limit 55 % of the time but almost only
  while BRAKING the swing (driving at the limit 1-5 %), max 13 rad/s; Robust3 @1000 drives at the limit 11-17 %, swings
  to 20-24 rad/s, runs 6.9-7.1 m/s at 0-15 ms but self-collides in 8 / 8 delayed runs and stalls at command 7 (20 ms).
  Robust3 takes a 12-frame (720) input: it cannot be blended with or wrapped around r9tb.
- Every speed lever on r9tb stops at the same-side wheel gap: rear lead stacked (clearance 0.050-0.051), front stroke
  +10 % (0.052, obstacles 9/18), thigh drive (contacts in every delayed dash), front-thigh lead (no gain).
- Grass: r9tb's turf wheel-wheel contacts come from a front-knee whip at touchdown (99 % of near-contacts); r10 / r10b
  (field cohort + turf knee-overspeed penalty, BC release on front calves) did not reduce them (r10h 46, r10r 38 vs 44 /
  96) and lost 0.05-0.1 s flat. Closed.
- Hip-track offset (front hips out, rear in, so same-side wheels run in different tracks; tyre 0.054 m wide) removes
  the contacts: probe table on r9tb (wrapper, gate cmd 5.5:6.5, offset also gated by mean wheel speed 30:36):
| | r9tb | HF (fh 0.08 / rh -0.08) | HC (HF + rear lead 0.3 + front stroke +10 %) | HD (HC, stroke +15 %) | HE (fh 0.10 / rh -0.05, as HD) |
|---|---|---|---|---|---|
| 100 m 15 / 20 ms | 16.59 / 16.68 | 16.79 / 16.91 | 16.51 / 16.57 | 16.54 / 16.79 | 16.53 / 16.69 |
| held 15 / 20 | 6.54 / 6.48 | 6.44 / 6.37 | 6.57 / 6.54 | 6.56 / 6.50 | 6.57 / 6.51 |
| flat clearance min | 0.053 | 0.061 | 0.060 | 0.040 | 0.041 |
| turf wheel-wheel (32) | 21 | 0 | 0 | 3 | 3 |
| obstacles / pushes | 12/18, 17/17 | 15/18, 17/17 | 15/18, 17/17 | 11/18, 17/17 | 14/18, 17/17 |
| flat dashes clean | 24/24 | 24/24 | 23/24 | 23/24 | 22/24 |
| launch mu 0.2 height / hip | 0.390 / 12 | 0.391 / 18 | 0.365 / 20 | 0.362 / 26 | 0.353 / 27 |
  With the tracks offset, stronger levers bring the clearance back to 0.040 and add no speed: the hand-made gait
  saturates near 6.55-6.6 m/s held at 15-20 ms. No probe reaches +0.2-0.3 m/s.

## Claude proposal: r11 (base = anchor = r9tb @89; r7t2's trainer chain: r5 mid + r6 lateral teachers; r10's env =
## 25 % field cohort, no knee penalty)
- Arm D (GPU 0, robustness): HC wrapper (on r9tb) as the label on every clean, straight sprint row (all six commands
  >= 6.5, turf cohort included), weight 3 (it replaces r10b's anchor hold), 30-update blend, 90 updates.
- Arm S (GPU 3, speed): the same teacher and rows, but after the blend the leg BC weight on those sprint rows x 0.3
  (wheels kept), so PPO's existing speed rewards (tracking at command 6.5-7.2, progress) can move the sprint beyond the
  teacher. Everything else anchored.
- Screens 20 / 30 / 60 / 89: flat gate groups + grass turf subset; early stop at 20 / 30 (new falls, flat dash contacts,
  clearance < 0.050, launch mu 0.2 height < 0.360).
- Acceptance vs r9tb @89 (matched seeds): flat 100 m <= 16.59 / 16.68 (arm S target <= 16.45 / 16.55 and held +0.15),
  0 flat-dash contacts, clearance >= 0.052; grass v2 wheel-contact runs <= 22 / 96 (half of 44) with 0 falls and the
  paired grass time rule; obstacles >= 12/18 and multi-seed obstacles / payload not worse; pushes 17/17; launch mu 0.2
  height >= 0.385 and hip <= 15 deg (the probe's 0.365 / 20 is the main risk); mid rms <= r9tb + 0.005.
Questions: agree? In particular: (1) the 0.3 leg BC on sprint rows for the speed arm (vs a teacher-only arm),
(2) whether the launch posture needs the offset gated harder (e.g. wheel speed 34:38) before training.

## Codex round 1 (18:35) and Claude
Codex CHANGE: keep two arms, base / anchor r9tb, cohort, mid / lateral teachers. (1) Speed arm: after the blend ramp
the BC to 0.5x on THIGH and CALF outputs only (hips, wheels keep the teacher weight; the hip offset is what keeps the
wheels apart); compare at 30 / 60; +0.15 m/s held is the speed-arm target. (2) Re-probe HC before distilling: smooth
34-38 rad/s wheel gate on all edits; training labels keep r9tb's targets on launch rows; launch only a variant that
passes the low-friction launch, flat dash across delays and paired turf screens; at 20 / 30 stop on launch mu 0.2
< 0.385 m or > 15 deg (not 0.360).
Claude: accepted. The wrapper returns the base exactly where its gates are off, so launch rows keep r9tb's targets
by construction. On mu 0.2 the wheels spin up fast while the body is slow, so a wheel-speed gate cannot tell a
slipping launch from a sprint; probe round 3 adds r9tb's own speed estimate as a gate (pwrap ev=4.5:5.5, evo=1) next
to Codex's 34:38 wheel gate, and offsets alone with that gate (Codex's fallback).

## Probe rounds 3-5 (19:20; flip, 15 / 20 ms; turf = grass v2 turf / long subset, 32 runs; check = r9s_check 0.050 m,
## launch mu 0.2 >= 0.385 m and <= 15 deg)
| | 100 m 15 / 20 | held 15 / 20 | turf w-w | obst / push | launch mu 0.2 | min clearance (cmd 7 / 6.5 @20) | check |
|---|---|---|---|---|---|---|---|
| r9tb @89 | 16.59 / 16.68 | 6.54 / 6.48 | 21 | 12 / 17 | 0.390 / 12 | 0.053 / 0.058 | - |
| HC-W (wheel gate 34:38) | 16.47 / 16.48 | 6.62 / 6.60 | 7 | 11 / 17 | 0.381 / 16 | 0.054 / - | launch (4 mm, 1 deg) |
| HC-E (estimator 4.5:5.5 on all) | 16.52 / 16.56 | 6.57 / 6.55 | 6 | 13 / 17 | 0.373 / 18 | 0.055 / 0.044 | launch, clearance |
| HF-E (offsets only, est. 4.5:5.5) | 16.79 / 16.89 | 6.44 / 6.37 | 3 | 12 / 17 | 0.389 / 14 | 0.055 / - | passes (slow) |
| HS1 (all behind est. 5.5:6.2) | 16.48 / 16.46 | 6.61 / 6.60 | 19 | 12 / 17 | 0.390 / 12 | 0.054 / - | passes (turf not fixed) |
| HT = offsets (est. 4.5:5.5) over levers (est. 5.5:6.2) | 16.54 / 16.59 | 6.56 / 6.54 | 4 | 12 / 17 | 0.389 / 15 | 0.055 / 0.044-0.048 | clearance at cmd 6.5 / 20 ms (no contact) |
Launch regression comes from the speed levers on a slipping launch (the wheels spin, the estimate reads part of it);
the late estimator gate fixes it, but one gate on both parts also switches the offsets off on turf (HS1).
Question to Codex: which teacher for r11 (or what change), given that HT is the only one passing launch + turf but
sits at 0.044-0.048 m at command 6.5 / 20 ms (cmd 7 is 0.055), and HC-W is the fastest but misses the launch by 4 mm / 1 deg?

## Codex round 2 (19:30): one final probe, then train or hold
HT with the speed levers tapered by command (0 at 6.5 -> full at 7.0); offsets and both estimator gates as in HT.
Pass rule: 0 flat-dash contacts; clearance >= 0.052 at commands 6.5 and 7, 15 and 20 ms; launch mu 0.2 >= 0.385 m,
<= 15 deg; obstacles >= 12/18, pushes 17/17; turf wheel contacts <= 7 / 32, 0 falls, paired time rule; command-7 100 m
<= 16.59 / 16.68 s, no loss at 6.5. Pass -> r11 D (teacher w 3) and S (+ thigh / calf BC 0.5x after the blend); stop
at 20 / 30 on any flat-dash contact or clearance < 0.052 in a matched 6.5 or 7 dash at 15 / 20 ms. Fail -> hold r9tb.
Built as hip_probe6.sh (mix_wrap gate 6.5:7.0 between r9tb and HT's lever wrapper; offsets on top).

## Final probe result (19:50) -> FAIL, hold r9tb (agreed rule)
HU (HT, levers tapered 6.5 -> 7.0): flat dashes 24/24 + 12/12 clean; clearance 0.055 / 0.056 (cmd 7), 0.060 / 0.059
(cmd 6.5) PASS; launch mu 0.2 0.389 / 15 PASS; obstacles 12/18, pushes 17/17 PASS; turf wheel contacts 5 / 32 (r9tb
21), 0 falls PASS; command-7 100 m 16.55 / 16.58 (r9tb 16.59 / 16.68) PASS.
FAIL: command 6.5 100 m 17.19 / 17.30 vs 16.96 / 17.00 (+0.23 / +0.30 s: at 6.5 the levers are off and the offsets
alone cost speed); paired turf time +0.046 / +0.072 s with dry_turf_bumpy +0.21 / +0.37 s (limit +0.05 mean, +0.15).
Per the agreed rule r11 is not trained; r9tb @89 stays the candidate. Decision for the owner: the trade-off (contacts
on turf 21 -> 5 of 32 and a slightly faster command-7 dash, against a slower 6.5 and turf-bumpy dash).

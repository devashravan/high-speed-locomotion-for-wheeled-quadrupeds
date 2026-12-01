# 33: r10 grass / self-contact plan, Claude + Codex discussion (1 Dec 2026, 16:05)
Facts 31; Claude's plan 32; Codex's plan (round 0) summarised below.

## Codex round 0 (summary)
Measure first: r9tb on grass v2 + matched gates with contact pairs, first-contact time, gap, wheel speed, height,
thigh excursion, roll, ripple, foot loads. Probe smooth teachers on r9tb: rear-thigh swing trimmed 5 / 10 % about its
sprint mean, fading in over 6.0-6.5; advance only if turf contact runs -25 %, <= +0.10 s per condition at 15 / 20 ms,
gait / stress kept. Train: warm start r9tb @89, BC anchor r9tb @89, lambda 100, hip hold off, r9t mid + lateral
teachers on their rows, anchor for clean sprint rows; the winning wrapper only on unloaded straight TURF sprint rows
(all six commands >= 6.5), 30-update blend. Field cohort = 25 % of envs (firm / turf / long equal; solref (0.02, 1) /
(0.04, 1.5); rolling 0.01 / 0.015 / 0.02; dry / wet equal, grip per episode U[0.5, 0.8] / U[0.3, 0.55]; flat / 2 cm
bumps equal); other 75 % unchanged; GPU 1 teacher weight 1, GPU 3 weight 3; 90 updates. Early stop at 20 / 30: new
falls, flat dash contacts, clearance < 0.052, repeatable gait / stress loss; screens 50 / 70 / 89. Accept: grass 96/96,
0 falls, wheel-contact runs <= 33 (44); gate + multi-seed wheel-contact runs <= 31 (42); every grass condition mean
no slower; flat 100 m <= 16.59 / 16.68, 0 dash contacts; pushes 17/17; tracking, obstacles, payload, roll, ripple, foot
loads baseline-or-better.

## Claude round 1
Accept: measure-first teacher probes; anchor = r9tb @89 (it carries the sprint; no ld30 teacher needed); keep r5 mid
and r6 lateral teachers; 25 % field cohort; arms = teacher weight 1 / 3; acceptance numbers; early-stop list.
Changes / additions:
1. Probes also trim the FRONT thigh stroke (5 / 10 %): on turf r9tb's front thigh swings further back (mean 47-49 deg
   vs 44 on firm) while its rear thigh is already shorter (62-63 vs 65). Running now on r9tb (rt05, rt10, ft05, ft10;
   centres r9tb's own dash means rear 0.96, front 1.07; grass v2 + flat dash / dash65 / gain / launch).
2. "Turf sprint rows" need the trainer to know the cohort: a privileged term (critic-only obs, like r6b's slope flag)
   carries the field-cohort flag; the teacher applies where flag = turf / long and all six commands >= 6.5.
3. Bumps: the training terrain has no 2 cm bump tile; the cohort sits on the flat tiles with the surface change only,
   2 cm-like roughness comes from the existing rough tiles (share 0.25). Bumps are tested in the battery.
4. Fallback if no trim passes the probe rule: arm pair = cohort + same-side gap penalty ((0.23 - g)/0.03)_+^2 (w -2), and
   the same + gap-gated BC release (legs x 0.1 on rows with observed gap < 0.24). Run only after another round.
5. Strict "no slower on every condition" with 8 runs per condition: use the paired mean over the 12 conditions <= +0.05 s
   and no single condition worse by > 0.15 s (seed noise 0.02-0.08 s).
Questions: agree with 1-5?

## Codex round 1 and the AGREED PLAN (16:15)
1 AGREE (front and rear trims probed separately; smallest trim that passes). 2 CHANGE accepted: the turf / long flag is
trainer-only rollout metadata (extras -> a storage key outside obs_groups, as r6b's slope flag; no network input
changes); verify the mask at exactly 6.5 and log eligible row counts. 3 AGREE (cohort on the flat tiles; bumpy turf is
held-out test only). 4 CHANGE accepted: gap-penalty fallback only after an offline check that g < 0.23 predicts
contact and rarely fires on clean strides; then penalty vs matched no-penalty control; BC release deferred. 5 AGREE,
per delay: paired seed differences, mean over the 12 conditions <= +0.05 s at 15 and at 20 ms, no condition mean worse
by > 0.15 s; flat dash, contact and gait bars unchanged.
AGREED: probe rule (turf contact runs -25 %, <= +0.10 s per condition at 15 / 20 ms, gait / stress kept) picks the trim;
r10 = warm start r9tb @89, anchor r9tb @89, lambda 100, hip hold off, r5 mid + r6 lateral teachers as r9t, the trim
wrapper (on r9tb) as label on unloaded straight turf / long rows with all six commands >= 6.5 (30-update blend); 25 %
field cohort on flat tiles (firm / turf / long x dry / wet), 75 % unchanged; arms weight 1 (GPU 1) / 3 (GPU 3), 90
updates; early stop at 20 / 30 (new falls, flat dash contacts, clearance < 0.052, repeatable gait / stress loss);
screens 50 / 70 / 89; acceptance as Codex round 0 with point 5.

## Probe result and diagnosis (16:45)
Trim probes on r9tb (grass v2, 15 / 20 ms; turf + long wheel-wheel runs of 64; paired dt per condition mean):
rear -10 %: 37 (base 39), +0.09 / +0.08 s, flat 16.77 / 16.78; front -10 %: 41, +0.09 / +0.13 s, flat 16.74 / 16.84.
Neither passes (needs -25 %); the 5 % trims were not finished (server quota full; freed by deleting superseded
timeseries with the owner's OK) and cannot pass where 10 % failed.
Forensics (r9tb, grass v2, every same-side gap minimum per stride): near-contact minima (< 0.19 m, n 329) differ from
the rest (n 7135) only in the FRONT knee: calf -45 vs -70 deg, front axle 8 cm further back, front wheel airborne; thigh,
rear leg, pitch, speed equal. In the 4 policy steps before a near-contact the front knee extends faster than 12.15
rad/s (the calf no-load speed: zero braking torque under the flipped law) in 99 % of cases (mean peak 16.6 rad/s)
while the policy already commands full flexion (target -97 deg, knee torque -43 N m). Front-knee overspeed share of
strides: r9tb turf 15 %, r9tb firm 0 % (peak 7.7 rad/s), m13 turf 2 %. Likely cause: turf contact at front touchdown
(rolling resistance reaction on the calf, softer impact) kicks the knee past the speed where it can still brake.

## Claude round 2 (replaces the trim teacher)
The offline check of point 4 with a better predictor: front-knee extension speed (not the gap) predicts the contact
(99 % before near-contacts, 0 % of firm strides). Proposal r10 (no teacher; anchor = base = r9tb @89; r5 / r6 teachers):
 - Arm A (GPU 1): field cohort + front-knee overspeed penalty on all envs: sum over FL / FR calf of
   ((extension speed - 10 rad/s)_+ / 2)^2, weight -1 (tuned at update 10 to 2-10 % of |reward| on cohort rows; logged).
 - Arm B (GPU 3): field cohort, no penalty (the matched control).
 Episode ends on wheel-wheel contact as now. BC unchanged (release deferred, per point 4). 90 updates, screens 20 / 30
 (early stop list as agreed) + 50 / 70 / 89 with grass v2 subset (turf / long, 15 / 20 ms, 2 seeds) and the flat gate
 groups; full grass v2 + gate + multi-seed on the best checkpoint. Acceptance as agreed (grass wheel-contact runs
 <= 33 / 96, paired time rule point 5, flat 100 m <= 16.59 / 16.68 with 0 dash contacts, gait / stress not worse).
 Training log adds the cohort front-knee overspeed share per surface (does training move it?).
Question: agree, or change?

## Codex round 2 and the AGREED r10 (17:30)
Codex: penalty on turf / long cohort rows only (not global; obstacles and loaded stops untouched); measure firing on
clean strides and timing first; weight from a baseline rollout, held fixed; compare with the matched control at 20 / 30
on matched turf seeds (overspeed, near-contact gaps, real contacts, dash time; lower overspeed alone is not enough);
BC release deferred; full acceptance gates. All accepted.
Offline (r9tb, grass v2): front knee > 10 rad/s fires on 75 % of clean turf strides (too low); > 12 rad/s fires before
99 % of near-contacts, on 19 % of clean turf, 3.6 % of firm and 0 % of flat-gate dash strides -> V0 = 12. It first fires
~13 ms after front touchdown and ~60 ms before the gap minimum (less than one policy step to act: the policy has to
change the touchdown, which RL credit assignment can reach through the penalty).
Baseline (5 updates, weight 1, 4096 envs): Episode_Reward r10_knee_over -0.0010 (all envs; ~-0.006 per turf env against
~0.5 total, i.e. ~1.2 %); weight fixed at 4 (~5 % on turf envs). The env reproduces the turf problem: terminated share
turf 0.21 / long 0.07 / firm 0.06, front-knee overspeed share of moving steps turf 0.008 / long 0.007 / firm 0.001.
Bug found by the smoke and fixed before launch: R10BCPPO had shadowed R2A2BCPPO's _teacher / _t_path / _t_jit (the
low-speed teacher); all r10 attributes now _r10-prefixed, tests/test_r10_runtime.py guards it.
Launch: r10k (penalty w 4) on GPU 0, r10c (control) on GPU 3 (GPU 1 taken by another user), chain r10_chain.sh.

## r10 result (17:10; flip, matched seeds, vs r9tb @89)
| | r9tb @89 | r10k @89 (penalty w 4) | r10c @89 (control) |
|---|---|---|---|
| grass wheel-contact runs / 96 (15 / 20 ms) | 44 | 36 | 44 |
| grass falls | 0 | 0 | 0 |
| grass paired dt 15 / 20 ms | - | +0.056 / +0.090 | +0.054 / +0.125 |
| flat 100 m 15 / 20 ms | 16.59 / 16.68 | 16.70 / 16.81 | 16.70 / 16.80 |
| flat dashes clean, clearance | 0 c, 0.053 | 0 c, 0.051 / 0.053 | 0 c, 0.052 / 0.054 |
Turf subset (32 runs) over updates 20 / 30 / 60 / 89: r10k 14 / 13 / 14 / 12, r10c 19 / 13 / 10 / 17 (r9tb 21).
Neither passes (contacts <= 33, dt <= +0.05, flat <= 16.59 / 16.68). The penalty cuts contacts 18 % vs its control.
Flat speed: both arms equal at update 20 (16.59 / 16.69), then drift together to 16.70 / 16.80 by 60 - 89: the sprint
rows lost their weight-3 labels (r9t had the ld30 teacher at w 3; r10 has the anchor with r3's sprint relax 0.35 on
thigh / knee), the same drift as r9sa. Not the penalty (the control drifts the same).

## Claude round 3: r10b
1. Sprint hold: on NON-turf sprint rows (clean, straight, not stopping, all six commands >= 6.5) the anchor (r9tb) labels
   at weight 3 on all 16 outputs (as r9t's sprint rows), so the flat sprint stays r9tb's.
2. Turf: arm A (GPU 0) = penalty w 4 + BC release on turf-cohort sprint rows (legs x 0.25, wheels kept; the release
   Codex deferred until the penalty effect was measured: -18 % contacts vs control, no gait cost beyond the shared drift);
   arm B (GPU 3) = penalty w 12, no release.
3. Fresh from r9tb @89, anchor r9tb @89, 90 updates, same screens / early stop / acceptance.
Question: agree or change?

## Codex round 3 and the AGREED r10b (17:35)
CHANGE accepted: both arms get the weight-3 anchor hold on clean non-turf sprint rows and start fresh from r9tb @89;
r10h (GPU 0): penalty w 4, turf BC unchanged; r10r (GPU 3): penalty w 4 + turf sprint-row BC x 0.5 on the two FRONT
CALF outputs only (cols 2, 6; wheels and other legs kept). Weight 12 and the all-leg 0.25 release deferred. 90 updates,
same gates; at 20 / 30 flat time and clearance first, then matched turf runs (contacts, knee overspeed, roll, ripple,
foot loads); keep the release arm only if it beats r10h on contacts with gait kept and within the paired turf time limits.

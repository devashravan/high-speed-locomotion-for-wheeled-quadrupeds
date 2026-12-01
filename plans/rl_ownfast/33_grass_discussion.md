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

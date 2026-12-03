# 224 — Objective 3 (stance geometry and efficiency): independent plan first

Write `224_codex_plan.md`. Planning only: no code edits, no launches, no git, no ssh. Claude writes
`224_claude_plan.md` in parallel; we then compare and merge (225), and the team lead decides.

## The objective (agreed list, `collab/220_objectives_final.md`, row 3)
Team lead's items, verbatim:
- 0. "xTerra's extra remark on stability, might be good if possible to achieve: hip side joint at 0 for better stability."
- 2. "COT optimisation without sacrificing speed (in hardware, COT calculated by battery power). According to xTerra:
  widening of hips might increase COT so look after that; wheels under front of the body may also decrease COT."
Agreed caveats: "hip at 0" applies to straight running (turns use up to ~12 deg hip side angle, sideways up to ~24 deg);
any stance change keeps the same-side wheel gap, posture rules, torque <= 95 % of the DC limit, wheel target <= ~41
rad/s, no kp / kd / actuator changes in deploy.yaml; flat dash speed is a regression check throughout.

## Where we are
- Base model: **m18v @4724** (m17a + slope climbing student; flat = m17a within noise: peak 6.905 m/s, 100 m 16.53 s
  at 0 ms, 6.37 / 17.42 s at 20 ms). Package `collab/sub_m18s/m18v_4724`.
- Objective 2 (erratic) is finishing with the Steer-Search-Distil method (`plans/steer_search_distil_paper.md`,
  results `collab/obj2/*_report.txt`): a stateless wrapper rule on m18v, calf target change <= 0.6 rad and thigh
  <= 0.7 rad per 20 ms step, confirmed on fresh seeds (smoothness 0.821 -> 0.700, peak -0.026 m/s, 20 ms 100 m
  +0.09 s); full battery qualification running now; distillation into a trained student comes next. Objective 3
  will therefore start from m18v + that rule (or its student). The team lead wants methods chosen on principle (the
  SSD stages: box / panel / noise / Morris screen / local grid + surface / fresh-seed confirm / qualification /
  distil), not hand-tuning.

## Baseline measured today (m18v, evaluator MuJoCo CPU, measured leg curve, flipped braking, sensor noise 1,
## seeds 0-1, 10 s from standing, steady window t >= 4 s; tool `collab/obj3/stance_base.py`, data `collab/obj3/stance_m18v.json`)
Hip side angle sign: + on FL moves the FL wheel outward (+y); the right legs are mirrored, so FL -x / FR +x = both in.

| scenario | hip side deg FL FR RL RR, mean / p95 abs | wheel x vs whole-robot COM, mm FL FR RL RR | track F / R mm | min same-side gap mm | CoT mech | power W | achieved |
|---|---|---|---|---|---|---|---|
| default pose (no motion) | 0 | +260 +260 -277 -277 | 395 / 395 | - | - | - | - |
| vx 1 | +1.2/1.7 -1.2/1.6 -0.6/1.0 +0.5/1.1 | +216 +216 -362 -362 | 410 / 388 | 537 | 0.26 | 60 | 1.00 |
| vx 3 | -2.6/3.3 +2.6/3.2 -2.0/2.6 +2.1/2.6 | +250 +249 -305 -306 | 362 / 368 | 520 | 0.44 | 291 | 2.92 |
| vx 5 | -1.9/3.9 +2.0/4.0 -3.0/4.0 +3.1/4.2 | +240 +240 -291 -291 | 372 / 359 | 320 | 0.64 | 712 | 5.02 |
| vx 7 | -1.1/5.5 +1.1/5.5 -0.9/4.8 +1.0/4.9 | +236 +236 -374 -375 | 382 / 385 | 309 | 0.80 | 1143 | 6.54 |
| yaw 1 | -8.4/11.7 -5.7/10.7 -0.8/4.0 -0.5/4.4 | +243 +235 -242 -246 | 383 / 394 | 422 | 2.59 | 80 | wz 0.89 |
| vy 0.5 | -5.7/13.3 -10.8/18.6 -2.7/12.7 -14.5/22.7 | +267 +252 -252 -203 | 426 / 467 | 390 | 0.90 | 105 | vy 0.51 |

Notes: robot mass in the MJCF 22.9 kg. CoT here = evaluator `cot_steady` = sum |tau x dq| / (m g v) (mechanical,
negative work counted as positive); no electrical model exists yet (no winding resistance / driver losses in the
repo as far as I know; the deploy.yaml has the motor torque-speed limits). Straight running tucks the hips IN by 2-3
deg at 3-5 m/s (track 395 -> 359-372 mm); at 7 m/s the mean is ~1 deg but p95 is ~5 deg (oscillation). Rear wheels
sit further back than the default pose at every speed (up to -375 mm vs -277). Earlier finding: at friction 0.4 the
policy splays the hips 6-7 deg OUTWARD at the dash start (`hipcap.py` wrapper fixed it on m5, never trained in).

## What I want from you (independent, do not wait for my plan)
1. Interpretation: what "hip side joint at 0" and "wheels under the front of the body" should mean as measurable
   targets for a wheeled quadruped running at 1-7 m/s (which frame, mean vs excursion, per speed band, launch vs steady,
   straight only). Say where you think xTerra's two remarks conflict with each other or with stability, speed, the
   wheel-gap rule, slopes or payload.
2. The efficiency measure: how to get a credible electrical CoT proxy in simulation (copper loss I^2 R from torque,
   driver / regen assumptions, wheel vs leg split), what parameters we would need and what to do without them. Which
   CoT numbers to compare (steady per speed, 100 m dash energy, a mixed mission).
3. The method: how to change stance with the SSD approach (operators on the parent's actions with an identity point:
   e.g. a hip-centering term, thigh / calf offsets that move the wheels fore-aft, gated by command / speed), the
   knob box, the panel (scenarios that excite each knob, including slopes, payload, friction 0.4, turning, sideways,
   20 ms delay), outputs and margins, and how to fold it into the same distillation as the objective-2 rule (one
   student or two stages). If you think a reward / training change is better than a teacher rule here, argue it.
4. Gates for success, as numbers relative to the parent, and what would make you stop and report "not achievable
   without losing speed".
5. The cheapest first step that would tell us whether there is anything to gain (e.g. a one-knob probe).
Keep it concrete and short (tables welcome). Read any file under `D:\inter iit` you need.

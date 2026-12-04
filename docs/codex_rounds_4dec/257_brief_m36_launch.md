# 257 — go / no-go on the m36 launch (short review; reply in `D:\inter iit\collab\257_codex_reply.md`)

Your 256 plan, with what the screens since showed. Answer in under a page: launch as below, or what to change first.

## New evidence (W34, 12 seeds unless noted; tables `obj5/s2_report.py`, laptop logs `obj5/gait_compare.py`, `fb_speed.py`)
- **Warm entry fails (your screen 1):** 30 m flat at command 7 then 70 m of 10 cm blocks: m35 @6698 enters at 6.1 m/s and
  drops to 2-3 m/s within 11 m, then 1.9-2.0 m/s rolling (airborne 1-2 %, thigh swing 0.55-0.66 rad); rt3q10 the same
  (one fall at 65 m). The policy switches into its rolling mode on blocks; not a launch problem.
- **Speed-estimate bias (your screen 2)** — `obj5/rbias.py`: RBias = VBias (slope rule as rt3s35) + rb x g_rough on the
  base's forward estimate, g_rough = clip(Q - Qref(v), 0, 1) x clip((c - 3) / 1, 0, 1); then the rt3q10 stack. rb 0
  reproduces rt3q10 exactly (0.0). It does NOT start a stride (rb 2.5 on blocks: airborne 5 %, thigh swing 0.6 rad), but
  it rolls faster everywhere rough, with no new failures:
  | mean / fails | un4c7 | un8c7 | blk5c7 | blocks10 (clean 100 m / time) | blk10c4 | dash0 | slope15 |
  |---|---|---|---|---|---|---|---|
  | m35 @6698 | 2.99/0 | - | 2.57/0 | 2.03/0 | - | 17.84 s | 3.48 |
  | rt3q10 | 3.94/0 | 2.44/0 | 3.22/0 | 2.08/0 | 2.11/2 | 17.74 s | 3.66 |
  | rt3r15 | 4.30/0 | 2.86/0 | 3.67/0 | 2.23 (9/12 clean) | 2.27/2 | 17.77 s | 3.67 |
  | rt3r25 | 4.32/0 | 3.10/0 | 3.88/0 | 2.39 (12/12 clean) | 2.25/3 | 17.74 s | 3.68 |
  rb 4.0 / 6.0 are being screened now (zero5_rs_rt3r40 / rt3r60 when done).
- m35 @6698 (final of m35): motor rules 9/9, 100 m 17.62 / 17.84 / 18.06, slopes 3.54 / 3.48 / 3.42, blocks10 4/36
  falls, push gaps restored (227.4 / 227.4) — 2 gates fail, both rough speed. Package `runs/m35_6698`.

## Proposed m36 launch (`obj5/m36_setup.sh`, patches `patch_m36.py` env + `patch_m36b.py` joint_bc on top of m35's)
- resume m35 @6698; parent / anchors / hold targets m26 @6000 (as m31-m35);
- teacher = **rt3r25** (or rt3r40 / 60 if the screen running now is better with no new failures);
- teacher rows: m35's (flat unloaded straight, true climbs) + ALL unloaded random_rough and obstacles rows
  (`XT_M35_MILD="random_rough:19,obstacles:19"`, command > 3 for rough rows);
- **released:** unloaded obstacles tiles, all rows (`XT_M36_REL="obstacles:0:19"`), rows commanded > 3: copy weight
  x 0.002 (lambda 1000 -> ~2 on those rows, so PPO dominates with a weak pull to the teacher);
- rough-tile top-command cohort `XT_D2_OBS_VX="3.5,7.0"` (was 5.6-7.0), share 0.35 as before;
- no new rewards (your advice); everything else = m35 (W9 W >= 31, C1, knee hinges, gap floors, HOLDFIX);
- 400 updates (6699 -> 7098), gates at +100 / +200 / +300 / final (`obj5/m36_check.sh`, `m36_gates.py` against m35
  @6698: blocks10 clean mean >= 3.0 m/s, falls <= ref + 1 per W; un4c7 >= 3.8, blk5c7 >= 3.2; flat within 1 %; slopes,
  payload, push / brake gaps, commands not worse) + laptop motor rules 9/9.
- Smoke (fresh curriculum, rt3q10 teacher): released rows 4-12 % of copy rows, obstacle-tile robots 9-18 %, c1 / b1 / gap
  floors at their usual levels, SMOKE_EXIT 0.

## Questions
1. Go, or change something first (weight, command range, rows, teacher, iterations)?
2. A stop rule for +100 if PPO on released rows degrades the robot (what exactly to look at)?

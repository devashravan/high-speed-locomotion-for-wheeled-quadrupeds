# 256 — m36 design: rough-ground MEAN speed targets (team lead, 4 Dec ~14:50)

Write your reply to `D:\inter iit\collab\256_codex_reply.md` early in the turn. Be concrete and evidence-based; no laptop
evaluator runs (Mars and the laptop are busy). Your 255 review was cut by the usage limit; its tile-lookup warning was
right (a15 origins are RUNUP_M before the course start) and is fixed (patch_m35 uses the twist command's current_tiles()).

## 1. The team lead's targets (his words, then mine)
"I don't want the full speed command at 10 cm obstacles or potholes, but what we have right now is too slow."
"10 cm blocks should be around 3.5 too; if too many falls then 3; but not less than that; I am talking about mean speed."
=> mean speed (100 m / time incl. launch) at command 7, W 33-35: 10 cm blocks >= 3.0 (target 3.5) with few falls;
mild rough clearly faster than now (graded: the rougher, the slower, never a fixed 3.5); flat sprint, slopes, motor rules
(every joint >= 95 % torque < 35 % of the dash), wheel gap never closer than the parent, no kp / kd changes — all kept.

## 2. What m35 is (built from your 254 plan; package `high-speed-locomotion-for-wheeled-quadrupeds/runs/m35_6500`)
Resume m34 @6399, teacher rt3q10 = rt3s35 + the team lead's proportional shake rule inside the teacher
(`collab/obj5/x6qteach.py`: after X6 feedback, c' = min(cs, max(2, cs - 1.0 * max(0, Q - Qref(v)))), c > 3), on flat
unloaded straight rows, true climbs and admitted mild rows (random_rough <= 9, obstacles <= 8). @6500: motor rules 9/9,
flat = m34, slopes +30-37 %, but rough unchanged: the resumed terrain curriculum (mean row 14.8) left only ~1.5 % of copy
rows on admitted mild rows. @6600 worse on blocks (14/36 fails). Gate tables: `obj5/zero5_m35_6500.json`,
`zero5_m35_6600.json`, `m35_gates.py`; AUTOPILOT_LOG.md 4 Dec entries.

## 3. Screens (W34, 12 seeds unless noted; mean m/s / fails) — `obj5/s2_report.py`, `zero5_bc_*`, `zero5_hb_*`, `zero5_da_*`
| | blk10 c3 | c4 | c5 | blk10 c7 | un2 | un4 | un6 | un8 | blk5 c7 | slope15 | 10 kg on un4 | dash0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m34 | 2.09/3 | 2.41/4 | 2.31/3 | 2.06/4 | 4.81 | 2.88 | 2.48 | 2.24 | 2.56 | 2.62 | 2.85 | 17.85 s |
| m35 @6500 | 2.11/2 | 2.47/1 | 2.35/3 | 1.99/2 | 4.69 | 2.90 | 2.47 | 2.24 | 2.58 | 3.45 | 2.84 | 17.85 s |
| rt3q10 (teacher) | 2.05/3 | 2.11/2 | 2.09/0 | 2.08/0 | 4.93 | 3.94 | 2.88 | 2.44 | 3.22 | 3.66 | 3.22 | 17.74 s |
| rt3d10 (base shown <= Qref shake) | 2.12/5 | 2.20/3 | 2.23/5 | 2.22/5 | 4.93 | 3.90 | 3.08 | 2.58/1 | 3.24 | 3.66 | 3.38 | 17.76 s |
- On 10 cm blocks every model and teacher averages 2.0-2.5 m/s at ANY command 3-7. Laptop physics logs of block runs
  (`obj5/blk_profile.py`): no stalls; 76-84 % of the time at 1.5-2.5 m/s — a locked rough gait (behaves as if commanded
  ~3, the m17a qcalm floor distilled into every descendant; X6 feedback showing 7 does not move it; hiding roll / pitch
  shake does not either -> the policy also reads roughness from other proprioception).
- History, blocks10 cmd 7, W34, seeds 0-5: **teammate A's Robust3 (flying trot, 54-66 % airborne) mean 4.70; 4 of 6 FINISH
  100 m in 20.6-23.8 s, but all 6 have self-contacts (wheel gap 132 mm) and 2 fall.** teammate B 2.76 (finishes in 36-38 s, 2
  of 6 clean). Helnah 2.21 (4 fails). m17a 2.02 (0 fails). => 3-3.5 m/s over these blocks is physically reachable with a
  flying gait; nobody does it cleanly.
- **Gait on 10 cm blocks** (laptop physics logs, `obj5/gait_compare.py`, W34, cmd 7, seeds 2 / 4): m35 @6500 ROLLS
  (vx 2.0, airborne 2 %, stride 1.5 Hz, front thigh / calf swing 0.6 / 0.6 rad, wheels 27 rad/s = 2.3 m/s rim, no
  self-contacts); Robust3 RUNS (vx 3.8-4.7, airborne 36-47 %, stride 3.2 Hz, swing 2.0 / 1.55 rad, 25-27 self-contact
  steps). Our models stay in their launch / rolling regime on rough ground and never reach the speed where their own
  stride takes over (on flat the stride engages above ~3.2 m/s).
- Evaluator blocks: boxes 0.3-0.6 m sides, height U(0.5, 1.0) x 10 cm, 30 % cover of a 4 m strip, whole 100 m
  (`rith-eval-local/scripts/_track_builder.py` 346-357). Wheel radius 0.086 m. The policy is blind (no height scan).

## 4. Training facts (m34 / m35 task, measured)
- Tiles 24 m; columns obstacles (boxes AND pits, +-(2 + 0.5 r) cm), flat, random_rough (+-0.25 r cm), a15_uneven (payload
  course 6 / 12 / 20 cm), d2_slope. Curriculum restored at mean row 14.8. `XT_D2_OBS_TOP 0.35`: 35 % of unloaded
  obstacle / random_rough robots get straight 5.6-7 m/s with line hold. Since m20b those rows are held to the parent
  (BC lambda 1000, BAND_W -1), whose labels carry the qcalm slowdown.
- Rewards include track_lin_vel_x (exp kernel), -100 failure, C1 calf-hip termination, gap floors, knee hinges, W9 wheel
  bound (rows with W >= 31). Source: `obj5/m34src/env_m34.py`, `bc_m34.py`, patches `patch_m3*.py`.

## 5. Options I see (rank them, fix them, or replace them)
A. **m36a**: rt3q10 labels on ALL unloaded rough rows (random_rough, obstacles, all levels). Brings mild rough to teacher
   speed (un4 ~3.9, blk5 ~3.2); 10 cm blocks stay ~2.1 (teacher's own speed). Fails the 3.0 blocks target by design.
B. **m36b**: A + release the BC pull on unloaded rough rows commanded >= 3 (weight 0-0.1) so PPO can push past the
   teacher, with a command distribution there that gives the tracking kernel a gradient (e.g. 3.5-5) and the graded
   rule as the cap. Risks: falls, self-contacts, slow learning of a new gait in 300-600 updates.
C. **Robust3 as a blocks-only teacher** (flying trot): distil on obstacle rows only. Risks: its self-contacts, motor
   rules, a gait switch the blind student must trigger from proprioception, cosine 0.00 with our weights (no soup).
D. Your idea (literature on blind fast rough-terrain locomotion: swing-height / air-time rewards, gait frequency,
   curriculum on obstacle height at speed, ...).

## 6. Questions
1. Which route gives the best chance of >= 3.0 mean on 10 cm blocks within a few hundred updates while keeping flat,
   slopes, motor rules and the gap rule? Give the concrete first run (rows, weights, rewards, commands, curriculum,
   init, iterations) and its stop rules / +100 gates.
2. What should be screened BEFORE launching (cheap tests on Mars) to de-risk it?
3. Is anything in the targets physically doubtful for a blind wheeled-legged robot (wheel radius 8.6 cm, 10 cm boxes)?

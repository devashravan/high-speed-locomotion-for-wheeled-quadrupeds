# Autopilot log (3 Dec night onward)

Loop: obj2 (m20) -> obj3 checkpoint -> obj4 checkpoint. Rules: no speed loss, no bars/step/mixed, no hardware, minimal DR, Mars >= 700 MB.

- 12:05 m20 training on Mars (m18v + front-calf 0.6 rad/step teacher), ETA ~12:25. Plans: plans/obj3_stance_cot_plan.md, plans/obj4_sim2real_plan.md.
- 12:15 wrote plans/obj2_smoothing_ssd_walkthrough.md (phase-by-phase explanation for the team lead).
- 12:20 m20 acceptance criteria fixed BEFORE seeing results: (1) smoother than m18v, paired (calf jump down clearly, t <= -3); (2) speed: paired dash peak / 100 m at 0 ms no worse than the teacher rule's cost (about -0.03 m/s, +0.03 s), at 20 ms no reproducible loss; (3) no new falls / self-contacts on panel, blocks 10 cm, uneven 8 cm (12 fresh seeds); (4) slopes 15 / 25 deg uphill within 0.1 m/s; (5) battery (no bars / step / mixed) not worse beyond seed noise. Pass -> m20 = parent for objective 3; fail -> keep m18v, log why.
- 12:25 battery counter (no bars/step/mixed) on the earlier qualification: m18v 251/306, calf+thigh rule 255/306.
- 12:30 m20 done (TRAIN_EXIT 0, 4724->5033). Eval started (tmux claude_m20ev): panel+blocks+uneven8 seeds 3-14 for m18v / m20@5033 / m20@4900, then battery for m20.
- 12:35 obj3 prep: geom.py (hip lever 144 mm built in; rear wheel 84 mm behind thigh), stance.py (identity checked), spanel3.py + probe1.py; plan updated (tuck-in variant, rear-forward focus, per-metre energy, cruise tracking gate).
- 12:50 m20 panel (seeds 3-14, paired vs m18v; obj2/evalck_m20_report.txt): @5033 calf jump -0.177 (-21 %), overall -0.065, braking -0.103; speed peak -0.016 (t -1.8, noise), 100 m +0.002 s, 20 ms equal; slopes +0.02; clearance +1.5 mm; blocks 10 cm 10/12 vs 12/12 (1 not done, 1 fell) -> extra blocks seeds 15-50 queued after the battery. @4900 worse on blocks (8/12). Obj3 probes start on the laptop with m20 @5033 as provisional parent (stance acts at cruise, smoothing in the sprint: independent).
- 12:58 the team lead (awake briefly): block m20's promotion only if it fails a case that is not tough and that m18v passes. Rule set: promote unless (a) m20 fails an easy case m18v passes (flat dash, turns, braking, pushes, uneven 4 / 8 cm, slopes, battery groups A-C), or (b) it is clearly worse on hard cases (10 cm blocks: m18v itself fails ~26 % of the battery's block runs) by a significant margin over the 36 extra seeds.
- 13:10 m20 battery (no bars/step/mixed) 254/306 vs m18v 251/306, BUT 10 cm blocks: m20 failed 17/57 vs m18v 5/57 (p = 0.004) -> NOT promoted (the bolt-on rule itself did not lose blocks; the student did). Fix: m20b = m20 with the smoothing labels only on flat, unloaded, straight rows (XT_D2_E_FLAT=1, XT_D2_BAND_W=-1, the m16g mechanism), m18v as target elsewhere. Launched 13:05 on Mars (tmux claude_m20b).
- 13:10 Obj3 probes (laptop, parent m20 provisional; obj3/probe1_m20_report.txt): hip centring backfires (targets to 0 -> hips sag outward +5-9 deg at 1 m/s, energy +2-9 %); hips already within 1-3 deg in straight running. Rear wheels forward: standing -27 % (30 mm) / -40 % (60 mm) on every energy proxy, but at 3 m/s neutral / worse and tracking + uneven times worse. Front shifts mixed. Decision: objective 3 = standing / near-zero-command posture rule. Grid3 (rear 20/40/60 x front 0/-15 x gate stand-only / <= 0.5 m/s, 13 cells incl. payload front/rear, 15 deg up/down, pushes, braking) started on Mars with parent m18v.
- 13:35 Obj3 grid3 (parent m18v, seeds 0-2; obj3/grid3_report.txt): front shift -15 hurts with a front payload (+15 to +75 %) -> dropped. Rear-only, monotone: 60 mm standing -38 %, front payload -19 %, rear payload -38 %, 15 deg facing up -8 % / down -41 %, go-stop -5.5 %; slope standing drift 1.72 -> 0.20 m; braking pitch 8.9 -> 7.7 deg; no falls; stand wheel gap 537 -> 518 mm (far from contact). Dash 0 ms +0.03 s for all rear settings (suspicious since the rule is off at sprint commands) -> confirm3 on seeds 3-14 for r40 / r60 stand-only gate started.
- 13:40 Mars disk hit 699 MB: m20 run backed up (collab/m16/mars_runs/m20.tar, md5 checked), its 4800/4900/5000 ckpts + pkg_m20_4900 + pkg_q_sm0607 removed, old logs gzipped.
- 14:05 Obj3 confirm3 (seeds 3-14, parent m18v; obj3/confirm3_report.txt): rear 40 / 60 mm standing-only: standing energy -35 / -40 %, payload front -15 / -19 %, rear -35 / -37 %, 15 deg up -7 / -8 %, down -30 / -41 % (slide 0.7 / 1.6 m less), go-stop -5 / -6 %; no falls. Costs: dash +0.017 / +0.025 s (the evaluator stands 1 s before the dash, so the launch starts from the shifted pose) and braking nose dip +1.5 / +2.5 deg (rule switched on by command 0 while still rolling). Fix: wheel-speed gate (w_on 3 rad/s from the policy's own wheel velocities), confirm3b running.
- 14:05 m20b trained (TRAIN_EXIT 0); its evaluation is queued behind confirm3b (process limit): panel seeds 3-14, blocks 15-50, battery.
- 14:30 Obj3 confirm3b (wheel-speed gate added): braking nose dip fixed (+0.4 deg n.s.), standing gains unchanged; launch cost remains (+0.017 s at 0 ms for 40 mm, n.s. at 20 ms; 60 mm +0.025 / +0.021 s). Codex 231 (choice question): option C = reject the bolt-on stance under the zero-speed-loss rule; reconsider only if a distilled student matches the parent-stance student's dash. -> m21 launched 14:28: m20b recipe + stance (rear +40 mm, zero command + wheels stopped) in the teacher; compare m21 vs m20b paired on the dash. m20b intermediate ckpts backed up (collab/m16/mars_runs/m20b.tar) and removed from Mars.
- 14:50 m20b panel (seeds 3-14; obj2/evalck_m20b_report.txt): calf jump -0.157 (-18 %), braking -0.085; speed equal (peak -0.006 n.s., 100 m -0.001 s; 20 ms -0.019 s, i.e. faster); slopes +0.02; blocks 39/48 vs m18v 44/48 (n.s.; m20 was 40/57 vs 52/57). One flat 0 ms dash self-contact (seed 5, t 14.4 s at 79 m, no fall) -> 36 extra dash seeds at 0 / 20 ms queued after the battery (m20b_dash.sh).
- 15:05 Obj4 prep: evaluator extensions (collab/obj4/patch_obj4_eval.py: XT_LAT_TAU_MS correlated delay jitter, XT_OBS_LAG_FIX / XT_OBS_LAG_P stale sensors, wheel_gap_min_mm metric) on copies only (laptop scripts/eval_obj4.py, Mars rith_slope/scripts/eval_obj4.py); default runs bit-identical (checked).
- 15:20 **OBJECTIVE 2 CHECKPOINT = m20b @5033 (PROMOTED).** Battery (no bars/step/mixed) 258/306 vs m18v 251/306 (friction group 21 vs 13 of 30); flat dash 36 extra seeds each: 0 ms 36/36 clean, peak 6.904 vs 6.905, 100 m 16.509 vs 16.549 s; 20 ms 36/36, 6.372 vs 6.376, 17.408 vs 17.402 s; smoothness calf -18 %, braking -0.085; slopes +0.02; blocks 39/48 vs 44/48 (n.s.; hard case). The single panel self-contact (dash seed 5) did not recur in 36 more seeds. Local copy collab/sub_m20/m20b_5033; Mars ckpt/pkg_m20b_5033 and m16p logs *_m20b/model_5033.pt.
- 16:05 **OBJECTIVE 3 RESULT: stance change REJECTED; objective-3 checkpoint = m20b @5033 (no change).** m21 (m20b recipe + rear +40 mm standing stance in the teacher) vs m20b, paired: standing energy -16 % (teacher -35 %), payload / slope standing -1 to -3 %, go-stop -3 %; dash 0 ms +0.054 s (t 7.0, 36 seeds), 20 ms +0.015 s (t 3.8), peak -0.018; slopes -0.035 / -0.023 m/s. Under the no-speed-loss rule: reject (Codex 231 had already advised rejecting the bolt-on rule). Objective 3 findings: "hip at 0" already met in straight running (1-3 deg; pulling hip targets to 0 makes hips sag outward and costs energy); the only stance lever with an energy gain is rear wheels forward while standing, and it costs launch speed as a rule and as a student. m21 run backed up (collab/m16/mars_runs/m21.tar) and removed from Mars; its battery was stopped (not needed).
- 16:15 Obj4 plan updated (parent m20b; lessons from obj2/obj3). Step 2 one-factor sweep started on Mars on m20b (17 factors x 7 cells x 12 seeds, tmux claude_s4).
- 17:05 Obj4 sweep on m20b (obj4/sweep4_m20b_report.txt, 12 seeds per cell): DRIFTING delay breaks it: 0-20 ms held ~100 ms -> dash 10/12 and push 9/12 fail (500 ms: 3 / 3); per-step jitter 0-20 ms is nearly harmless (push 1/12); fixed 20 ms and stale sensors hurt mainly 10 cm blocks (hard case); torque x0.8-1.1, kd x0.8-1.2, encoder bias x2: no failures -> no new randomisation for them (Xie / xTerra rule). kp x1.2 breaks dash / brake / push, but m18v also fails that battery case and gains are fixed by rule (not a target).
- 17:10 m22 launched (tmux claude_m22): from m20b, teacher m20b + calf limit on flat rows (as m20b), + drifting delay on 35 % of envs (0-20 ms, hold 20-500 ms log-uniform) with copy weight x0.1 on those rows (PPO decides there). Patch collab/obj4/patch_m22.py (options off by default; Mars backups *.pre_m22); smoke passed.
- 17:20 Mars disk: removed m20 run (not promoted; in m20.tar), m18v run dir (in m18v.tar; ckpt kept in m16p/checkpoints/m18v), pkg_m20_5033, pkg_q_m20. m22 eval queued (tmux claude_m22ev).
- 18:00 m22 results (obj4/evalck_m22_report.txt, m22_eval.log): nominal better (dash 0/12, wheel gap 189 vs 172 mm), 36 paired dashes equal at 0 ms and 0.026 s faster at 20 ms, calves / braking a bit smoother, slopes +0.01-0.02, panel clean. But drifting delay NOT fixed: tau 100 ms dash / push / brake 6 / 7 / 4 vs m20b 10 / 9 / 1; tau 500 ms 6 / 3 / 2 vs 3 / 3 / 0; all failures are same-side front-rear wheel touches (gap 155-165 mm, touch at 172). Codex 232: keep m20b as release, recheck m22 (uneven 8 cm at fixed 20 ms: 2 fails on seeds 9 / 10 that m20b passes) and the battery; promote m22 with drift open if clean; for drift, first find the mechanism from traces (delay switch vs wheel-gap collapse), then a targeted clearance fine-tune. Queued: uneven8 fix20 on 36 seeds for both, traces of m22 / m20b failures.
- 19:00 m22 rechecks clear: uneven 8 cm at fixed 20 ms on 36 fresh seeds m22 32/36 vs m20b 30/36 (the 2 sweep failures were noise); battery 257 vs 258/306 (even). Traces (obj4/diag_drift.py): the same-side gap swings ~300-990 mm each stride; the touch comes ~80-160 ms after the delay JUMPS UP to ~20 ms mid-sprint (all 3 traces); a constant 20 ms is fine, so it is the adaptation transient (the blind policy infers delay from 0.12 s of history).
- 19:00 **OBJECTIVE 4 CHECKPOINT = m22 @5342 (promoted per Codex 232 criteria, drifting delay partly open).** vs m20b: nominal dash 0/12 fails (vs 1), gap 189 vs 172 mm, 36 paired dashes equal at 0 ms and 0.026 s faster at 20 ms, smoother calves / braking, slopes +0.01-0.02, battery even, drifting-delay failures 28 vs 26 (tau 100: 17 vs 20, tau 500: 11 vs 6). Local copy collab/sub_m22/m22_5342 (deploy.yaml unchanged). m22 run backed up (collab/m16/mars_runs/m22.tar).
- 19:00 Follow-up m22b launched: from m22, drifting delay on 60 % of envs with hold 50-300 ms (the failing regime), copy x0.05 there; same gates.
- 19:50 m22b (from m22, drifting delay on 60 % of envs, hold 50-300 ms) vs m22 on the sweep: drifting-delay failures 19 vs 28 (tau 500: dash / push / brake 2 / 1 / 1 vs 6 / 3 / 2; tau 100: 7 / 7 / 1 vs 6 / 7 / 4), BUT new failures where m22 is clean: per-step jitter dash 2/12, fixed 20 ms on 4 cm uneven 2/12, nominal closest wheel gap 168 vs 189 mm -> REJECTED (gate: no new failures elsewhere). m22 stays the objective-4 checkpoint. Mars disk fell to 678 MB during the m22b evaluation (its extra dash runs were skipped by the 700 MB guard); m22b run and all evaluation caches backed up (collab/m16/mars_runs/m22b.tar, eval_caches_3dec_night.tgz) and removed; Mars 787 MB free.

## Night summary (3 Dec, autopilot)
| objective | checkpoint | what changed | key numbers vs the previous parent |
|---|---|---|---|
| 2 erratic | **m20b @5033** (from m18v) | front-calf target change limited to 0.6 rad / step, taught only on flat unloaded straight rows | calf jump -18 %, braking smoother; speed equal (20 ms 0.02 s faster); battery 258 vs 251/306; blocks n.s. |
| 3 stance / CoT | **m20b (unchanged)** | stance change rejected | hips already within 1-3 deg of 0 straight; rear-wheels-forward saves standing energy (-35 % as a rule, -16 % trained) but costs the launch (+0.054 s / 100 m trained) |
| 4 sim-to-real | **m22 @5342** (from m20b) | drifting actuator delay in training (35 % of envs) | nominal dash 0 fails, wheel gap 189 vs 172 mm, 20 ms dash 0.026 s faster, battery even; drifting-delay wheel touches still open (28 vs 26 failures; mechanism: delay jump up to ~20 ms mid-sprint) |
Open: drifting delay (m22b cut drift failures to 19 but broke clean cells). Next candidates: a targeted clearance fine-tune in the transition windows (Codex 232), or accepting the residual risk. Local copies: collab/sub_m20/m20b_5033, collab/sub_m22/m22_5342. Nothing committed or pushed.
- 4 Dec drift fix step 1 (replay, obj4/replay_report.txt): scripted 3 -> 20 ms jump held 200 ms at 30 stride phases x 3 seeds vs constant-3 ms sham: m22 touches in 56 / 90 windows (sham 0), mean min-gap drop -110 mm, lowest 151 mm; m20b 56 / 90, -119 mm. Nearly every phase fails: the jump itself is the cause, m22 no better than m20b. Criterion met -> step 2 (fine-tune) justified; this replay becomes a deterministic gate.
- 4 Dec drift fix step 2: m23 (from m22: drift only while sprinting, 60 % of envs capable, hold 60-200 ms; 220 mm hinge on the in-step closest same-side wheel approach for 200 ms after a delay rise, gate latched > 5 m/s; copy x0.1 on those rows; patch obj4/patch_m23.py, Mars backup *.pre_m23) and m23c (control: m22 recipe continued) chained on Mars; full-run share of drift-sprint + window rows 8.8 %, hinge active. Eval queued (obj4/m23_eval.sh): replay, timing sweep, 36 paired dashes vs m22.
- 4 Dec: m23 training check: fix signal weak (rise windows 3 % of rows, under 220 mm in 2 % of those; drift sprint rows average ~4 m/s achieved, touches need ~6.5+). the team lead: swap the control m23c for m23b. m23c parked (stage file renamed), its eval stopped. m23b = m23 + scripted jumps 5 -> 20 ms held 0.2 s every 0.5-1.0 s on drift-capable envs (80 %) moving faster than 5.5 m/s (patch obj4/patch_m23b.py, Mars backup *.pre_m23b); smoke passed (window rows under 220 mm: 6.7 %). Chain obj4/m23b_chain.sh: m23 -> m23b -> eval both vs m22.
- 4 Dec m23 replay: touches after a 3 -> 20 ms jump 67 / 90 (m22 56 / 90), mean gap drop -120 vs -110 mm: FAILS the first gate (penalty rarely fired in training). m23b exposure: window rows 1.4 %, 6.1 % of them under 220 mm (m23: 3 % / 2 %); hinge still ~0.08 % of samples. m23b replay next; if no clear gain, plan step 4 (offline lag probe).
- 4 Dec drift fix step 4 probe (obj4/lag_probe*.py, reports lag_probe_report.txt / lag_probe_noisy_report.txt; 20 m22 drift traces + 10 constant / fixed-20 references): a small MLP on 6 frames of actor-visible signals (with deploy sensor noise) predicts the current lag with MAE 2.2 ms (constant baseline 4.9), detects 78 % of delay rises, and warns >= 40 ms before the 220 mm crossing in 12 / 12 cases (median 80 ms) with 0 false alarms on constant / fixed-20 traces. 8 / 12 frames: no better -> no architecture change needed; the information is in the 6-frame input, the policy just does not react. Caveat: 12 crossing events, false alarms not yet checked on pushes / braking / terrain. Next per plan: oracle check that a correction timed from the true jump widens the gap.
- 4 Dec oracle check (stance shift front +x / rear -x timed from the scripted 3 to 20 ms jump, m22, 90 windows; obj4/replay.py R_ORACLE): touches 56 down to 28 (30 mm at the jump), 8 (60 mm at the jump), 25 (60 mm 60 ms late). A correction works; timing matters. Variants 2 running: 90 mm 60 ms late; 60 mm 40 ms late held 120 ms.
- 4 Dec m23b replay: 54 / 90 touches (m22 56, m23 67) -> the training route (drift exposure + 220 mm post-rise hinge) does not work; its remaining sweep / dash eval stopped. Oracle variants 2: 90 mm 60 ms late 23 / 90, 60 mm 40 ms late held 120 ms 21 / 90 -> a detector-triggered correction could reach about -60 %. m23 / m23b kept on Mars (ckpt/pkg_m23, pkg_m23b) for reference.
- 4 Dec detector rule built (obj4/detrule.py, build_dr.py): 0 mm variant identical to m22; wrapper reads the policy input in the same layout the detector was trained on (dump check: newest/oldest frames, last action exact). One laptop drift dash (seed 209): rule fired on 7/10 delay rises, min gap 183 mm vs m22 172 (anecdote, one seed). Mars dr_eval.sh started 21:36: replay (dr85 / dr95 vs m22 56/90), false-trigger sweep, 36 paired dashes 0/20 ms, blocks, uneven.
- 4 Dec detector rule replay (90 scripted 3 -> 20 ms jump windows, Mars): wheel contacts m22 56, dr85 16, dr95 20 (sham 0 for all); windows below 220 mm 67 / 36 / 40. Better than the 60 mm oracle 60 ms late (25). False-trigger sweep + paired dashes running.

- 4 Dec ~00:30 objective 5 step 3 (teacher search): gsat.py v2 on m22 (shown wheel speed raised to ~37 only when the wheels are maxed out, not gaining and the command is far above rolling speed; held on by leg swing; wheel commands unchanged, cap 95 %). Probe, 3 seeds: g1 (37, r0 0.6, d0 2.0, a0 5, q0 0.20) dash at W 40/37/35/34/33/31 = 6.87/6.69/6.52/6.45/6.37/6.21 (no cliff; folded f112 5.08 at 31); commands 3/4/5 at W34 = 3.04/4.17/4.64 (f112 2.62/3.56/4.68). v1 (wheel target shifted by the same offset) ran away (wheels 14-25 rad/s). Pure RL m24p final: 4.67/4.15/3.44 at 35/34/33, 3.1-3.2 at 32/31. Team lead: run the full 12-seed check of g1.

- 4 Dec ~00:56 m25 launched (team lead: Flat-rows training fix). From m22 @5342; teacher g1 (gsat) labels only flat unloaded straight rows (E_FLAT=1, BAND_W=-1), m22 on obstacle/rough/loaded rows, f112 on turn rows; wheel W 36 -> 33-35 by update 40; 310 updates. Why: g1 12-seed check passed all but 10 cm blocks at W 33-34 (11/24 not finished: 4 timeouts at 97-99 m, 3 stuck; its maxed-out signal also fires pushing over blocks, ~7 % slower there). Eval queued (m25_eval.sh).

- 4 Dec 01:53 m26 launched (team lead). m25 result (12 seeds, W 35/34/33): peak 6.52/6.44/6.35, 100 m 17.4/17.8/18.2 s, blocks 3/2/2 of 12, turn 0.49/0.48/0.47, slopes 15 deg 2.09/1.99/1.91 (g1 3.13/3.06/2.98), W31 5.45 (cliff). m26 = from m25 @5651, teacher g1 also on climbing rows (XT_W6_SLOPE_TEACH=1, SLOPE_BCW 1.0), W 33-35 for 80 %, 31.5/37.5 for 20 % (XT_W5_OUT), 400 updates. Patch obj5/patch_m26.py (backups *.pre_m26). Eval queued (m26_eval.sh). m25 + m24p checkpoints backed up to collab/m16/mars_runs.

- 4 Dec ~02:35 step 1 started on the laptop (fastest: ~12 s per logged dash, 2 at a time). Built: eval_obj4_sub.py (patch_duty + patch_sub + hip/trunk fields) in rith-eval-local/scripts; regression: logging off AND on give metrics identical to eval_obj4.py (92 keys), and g1 W34 seed 0 reproduces zero5 exactly (6.4424 / 17.4596 s); laptop g1 rebuild == Mars g1 (max diff 0.0). rt_events.py extracts per-wheel touchdowns from sub.npz.
  BASELINE (g1, W 34, seeds 0-2, rear touchdowns above 5.5 m/s): 0 ms: braking in the first 20 ms at the noise floor (median -0.035 N s), contact-point forward speed at touchdown -0.08..-0.12 m/s (already matched), executed retraction -4.7 rad/s, stance pushes +0.6..+1.0 N s. 20 ms delay: braking -0.39..-0.43 N s per rear touchdown, contact point moving FORWARD +1.1..+1.2 m/s at touchdown, retraction only -0.3..-0.5 rad/s, stance push only +0.36..+0.39 N s, i.e. rear wheels net-brake per stance. Codex 239 D stop rule 'baseline braking at noise floor' holds at 0 ms. Asked the team lead whether to run the pilot at 20 ms only.

- 4 Dec ~03:00 step 1 pilot DONE (team lead: run it at 20 ms). v1 wrapper rtr.py (Codex's +1 rad/s, 20 mm cap) not run:
  its knee load cue was no better than chance (rt_cue_check.py: ~45-70 % wrong) and traces (rt_trace.py) show the rear
  thigh PD request already at its limit in late swing (target - position ~ +1 rad one tick before touchdown), so +0.04 rad
  cannot matter. v2 rtr2.py = start the retraction EARLIER (late forward swing: hip-axle angle > -0.35 and rising),
  rearward hub shift 20 mm (rt2a) / 50 mm (rt2b) at constant hub height; identity 0.0, untouched outputs 0.0.
  W 34, seeds 0-2, paired with g1: 20 ms: braking -5 % / +1 % (no change), contact-point speed at touchdown unchanged
  (+1.1..+1.3 m/s), peak -0.068 / -0.106 m/s, 100 m +0.10 / +0.30 s -> FAIL; stop rule 'increment fails to change
  executed touchdown motion' met. 0 ms side effect: peak +0.068 / +0.065, 100 m -0.08 / -0.10 s (not the tested mechanism:
  0 ms braking is at the floor). Conclusion: at 20 ms the late rear touchdown is set by the delay with the swing joints
  already saturated; a retraction rule cannot fix it. Step 1 closed; next step 2 (audit).

- 4 Dec ~03:05 step 1 follow-up after Codex 242 (it showed the rear-thigh retraction request is NOT saturated 40-20 ms
  before contact: >= 95 % on 0-0.3 % of substeps; my '+1 rad' read used issued, not delayed, targets). Tested on the
  laptop, W 34, seeds 0-2 paired with g1:
  pred.py (my delay compensation, newest leg positions + v x DT): pd10 / pd20 at 20 ms +-0.03 m/s, contact speed
  unchanged or worse; at 0 ms -0.05 / -0.16 m/s -> no.
  adv.py (Codex 242 #1: one tick before the natural reversal, rear-thigh retraction torque at K x measured-curve bound,
  aimed at q + 0.02 qdot, target change <= DQ): adv90 (K 0.9, cue phi+0.02 phidot crossing -0.35, DQ 0.15): 20 ms
  braking -22 %, contact-point speed +0.81..+0.91 (g1 +1.11..+1.22), retraction -1.0..-1.3 rad/s (g1 -0.3..-0.5),
  peak +0.025 m/s, 100 m -0.03 s; 0 ms peak +0.028, -0.016 s; all clean, gap unchanged. advq30 (DQ 0.30): 20 ms -27 %
  braking, -0.077 s, but 0 ms self-contact 3/3. adve45 (earlier cue -0.45): 0 ms self-contact 3/3, +1.8 s. -> adv90 is
  the only safe variant; mechanism moves (passes the >= 20 % braking bar at W 34) but speed gain is within noise; Codex 239
  speed bar (+0.10 m/s or -0.20 s at W 33 / 20 ms) not yet tested. Torque and wheel-release gates not yet computed.

- 4 Dec ~03:20 adv90 full check (team lead: "Yes, check adv90"), seeds 0-2 paired with g1: W 33 / 35 at 20 ms braking -17 %
  / -18 % (below the 20 % bar), peak +0.018 / +0.023 m/s, 100 m +0.010 / +0.025 s; at 0 ms peak +0.025 / +0.026, 100 m
  -0.050 / -0.061 s but NEW self-contacts 2/6 (W33 s2, W35 s0); pushes W33 20 ms: braking -22 %, peak +0.017, 100 m
  -0.017 s, no failures. Motor rules (team lead 4 Dec: every joint >= 95 % of limit < 35 % of the time; wheel speed above
  35 rad/s minimal): g1, adv90 AND m26 fail at W 33/34/35 (worst thigh ~39-42 % at 20 ms, worst knee ~36 % and worst wheel
  torque ~41-45 % at 0 ms, over the whole dash; wheels above 35 rad/s 10-28 % of the time). STEP 1 CLOSED: adv90 fails
  (new self-contacts, no speed gain beyond noise, braking bar missed at W 33/35). Next: motor-rule compliance of the
  teacher (governor), asked the team lead whether the 35 % is over the whole dash or the sprint window.

- 4 Dec ~03:45 m26 @6050 12-seed result (eval finished 02:45; my waiter grepped M26_EVAL_EXIT but the script prints
  M25_EVAL_EXIT): speed = g1 (peak 6.54/6.45/6.38, 100 m 17.33/17.55/17.81 vs g1 17.30/17.48/17.71), slopes back to g1
  level (15 deg 3.00/2.88/2.75 vs m25 2.09/1.99/1.91), turn 0.50/0.49/0.48 (g1 0.44/0.41/0.40), blocks fail 10/36
  (m25 7, g1 12) with 4 self-contacts (m25 2, g1 1), NEW flat-dash self-contact W35 s4 at 0 ms, wheel above W
  16/18/21 % (g1 16/16/17). Zip runs/m26_6050.zip.

- 4 Dec ~04:10 low wheel-limit dash sweep on the laptop (team lead tested damping 0.20 = W ~27: wheels only; 0.15 =
  W ~30: legs used). 3 seeds, dash0: m26 @6050 W 30 6.08 peak / 19.39 s, then a CLIFF: W 29 / 28 / 27 / 26 = 3.20 /
  2.98 / 2.94 / 2.92 peak, 33.7-35.8 s (no stride, rolling only). Teacher g1 is smooth: W 30 / 29 / 28 / 27 / 26 =
  6.13 / 6.04 / 5.95 / 5.87 / 5.77, 18.44-19.61 s. So the student learned the stride switch only inside its training
  range (lowest seen 31.5); the teacher works down to 26 -> training lower W is possible by copying g1.

- 4 Dec ~04:35 launch (team lead: "m26 takes too much time to accelerate and take up its running stride ... if the
  command is 7 i have to stride ASAP"). launch.py (times from the command step), W 34, 0 ms, seeds 0-2: m22 on W 40,
  m14 on W 40, g1 and m26 on W 34 all lift the first wheel at ~1.0-1.2 s; 3 -> 6 m/s takes ~3.2 s (about 1 m/s^2) =
  inherited from m22's gait. Launch-gate teachers glaunch.py (g1 + s_cmd = ramp(cmd; 5, 6) x ramp(def; 2.5, 3) x
  ramp(wheel; wmin, wmin + 5)): gl0 (wmin 0): 100 m 17.23-17.31 s vs g1 17.46-17.48 (-0.20 s), 25 m split -0.27 s,
  6 m/s at 4.02-4.12 s vs 4.44-4.54, peak unchanged, 20 ms -0.18 s, no falls / self-contacts; BUT launch nose-down pitch
  peak +6.0-6.5 deg (g1 +4.4-5.3, m26 +3.7; rule <= 3-4). gl10 / gl20 in between (-0.17 / -0.10 s, +5.2-6.3 deg). First
  lift only ~0.25 s earlier even at gl0 (all 4 at 0.92-1.02 s): m22 does not stride from standstill when shown 37 rad/s.
  Codex 243 asked for the 3 -> 6 m/s diagnosis.

- 4 Dec ~04:45 m26 checkpoint battery (Mars, 12 seeds, all cells, W 35/34/33): best = m26 @6000 (5 failures of 468, all
  blocks: 2 self-contacts, 1 fall, 2 unfinished; no dash failures; 100 m 17.27/17.51/17.80; peak 6.545/6.470/6.374);
  5700 8, 5800 8, 5900 12, 6050 11 failures. Zip runs/m26_6000.zip (rank_m26.py).
  Codex 243 (launch): slowest split is 5 -> 6 m/s (1.5 s): front wheels give ~0 net forward force and rear knees request
  torque against a zero measured-curve bound on 23 % of stance / 15 % of swing (knee no-load ~12.2 rad/s joint side);
  traction not limiting (T/N ~0.2). gl0/gl10/gl20 also fail torque (worst joint 50-52 % vs m26 43-46 %) and narrow the
  wheel gap on some seeds -> rejected as they are. Training has no explicit stand -> 7 lane; sprint progress reward waits
  1.5 s; launch BC unset. Codex ranks: (1) softer fading command cue on g1, (2) in-stride command / wheel-floor bias
  ablations, then (3) a training launch lane (settled stand -> high straight step, randomized hold and W) with a dense
  capped forward-progress bonus in the first ~2 s, pitch / tuck / contact costs kept, wheel-utilization cost.

- 4 Dec 04:39 m27 LAUNCHED on Mars (team lead: "Yes, set up m27"). From m26 @6000 (resume / parent / anchor), patch_m27.py:
  launch lane XT_M27_L=0.5,0.5,1.5,5.5,7.5,2.0 (fresh flat starts incl. protected pure rows, stand then straight step,
  2 s window: progress +1.0, pitch -1.0 beyond 3 deg, height -0.5 below 0.40 m, copy weight 0 = XT_M27_LBCW=0), wheel
  W7_MIX 25 % 26-33 / 10 % 37.5 / 65 % 33-35. Codex 244 fixes applied (kind 4, terrain_types spawn column, reward
  lag 1, setup re-patch). Smokes: 1 = lane 0.2 % (plain rows only), 2 = 1.4 % window (current_tiles), 3 = 0.4 %
  (terrain_types, pure excluded), 4 = 1.8 % window (pure allowed). Mars disk freed to 3.2 GB (263 old pkgs -> laptop tar,
  1225 files verified). Eval chain m27_eval.sh queued (all saved ckpts, full battery W 35/34/33 + dash W 30/28/26).
  Plan doc: plans/obj5_wheel_pipeline.md.

- 4 Dec ~05:30 team lead's model_5500 (Desktop zip = raw rsl_rl checkpoint, iter 5500, our shapes, 5 terrain cols; not
  any of our runs). Exported into our m26 jit (parity method checked 0.0); needs mirror averaging (without: 3.4 m/s, no
  stride); our deploy.yaml assumed. Dash 3 seeds: W 34 / 30 / 28 / 26 = 6.55/17.27 s, 6.27/18.01, 6.13/18.41, 5.94/18.95
  (m26 @6000: 6.48/17.51, 6.08/19.24, 3.02/34.80 rolling, 2.91/35.95) -> no low-W cliff. Steady commands (2 seeds):
  cmd2 W33/W28 1.71/1.54, cmd3 2.53/2.17 (m26 2.03/2.17, 3.09/3.31) -> undershoots 15-28 %, worse at high damping.
  Physics-step logs W 34 0 ms: first lift 0.96-1.08 s (same as m26), 6 m/s at 4.18-4.44 s (m26 4.46-4.66); WHEEL torque
  >= 95 % of limit 90-91 % of the dash (m26 41-44 %, g1 45 %), any wheel > 35 rad/s 14-15 % (m26 10-11 %), > W 76-77 %;
  thigh 22 %, knee 35 % (m26 24 / 36); pitch peak +3.8-4.2; no failures.

- 4 Dec ~06:00 team lead: friend's method pasted (ww1 = model_5500: m22 teacher with view x 40/W privileged, W 30-40 at
  reset half 34-36, 30 % switched every 2-6 s, ramp 150 updates); "Port it yourself". Diagnosis: tracking undershoot ~
  cmd x W/40 (measured 0.05-0.14 above), wheel targets left in 40-wheel units (request/limit median 1.16 vs 0.95).
  wcap screen: xc94 100 m 17.69 (x5500 17.27), xc90 17.91, xc94w35 kills stride (2.7 m/s). Codex 245: rt_rules averaged
  the whole log incl. the 1.1 s stand -> FIXED to the dash window; corrected W 34 0 ms: knee 37.5-38.2 % (m26), 36.8-37.1
  (x5500), wheel 43-46 / 95.6-96.3 %, xc94 FAILS (wheel 35.8-37.0, knee 35.5-36.1), xc90 knee 34.8-35.4 (2/3 fail).
  20 ms: thigh 40.6-42.3 % (g1/m26). Port written: patch_m28.py (XT_W8 / _RAMP / _CHG env; per-transition W record +
  W-aware m22 teacher _w8_teach in TrackBC, XT_W8_TEACH mode,r0,r1,k; XT_W8_TURN), wteach.py (eval wrappers T0-T3),
  parity 2e-6; m28_setup.sh; Mars smoke PASSED (w8_buf mean 34.4 min 29.5, 0.4 changes/step). Teacher screen T0-T3 on the
  laptop running. Plan: plans/obj5_m28_plan.md (with Codex 245 staging). No training launched.

- 4 Dec ~06:50 m29 built + smoked (team lead: "Yes, build and smoke"). Teacher T6 (t4teach.py mode 2, kfb 2; no command
  threshold, no W) = pk/t6k2_teacher.pt, parity 0.0 vs screened t6k2_w34, Mars GPU vs laptop CPU 7.6e-6. patch_m29.py:
  wheel bound relative to each transition's recorded W (XT_W9_WB alpha,frac,ramp,weight). m29_setup.sh: from m26 @6000
  (resume confirmed "full resume from .../m26/model_6000.pt", it 6000), T6 on straight flat/climbing rows (teacher
  rows 23-26 %), rest held to m26, f112 turns, W8 at reset only (50 % 33-35, 50 % 26-40, low end 30 -> 26 over 100).
  Smoke A (bound off): exit 0, w8 mean 34.4 min 29.5, rmse to teacher legs 0.11-0.15 wheels 0.26-0.32. Smoke B (bound
  0.90 above 0.9 W): exit 0, bound active on 27-34 % of wheel entries, alpha only reached 1.26 in the smoke (actor
  updates start late), excess 0 -> the tight bound is NOT exercised by a smoke. Proposed: stage 1 bound off, stage 2
  bound phased in, self-contact check per checkpoint. Awaiting go.

- 4 Dec ~08:20 m29 stage 1 (from m26 @6000, T6 on straight flat/climbing rows, W8 at reset, no wheel bound, 400
  updates) trained + evaluated (zero5, 12 seeds, mirror braking). REJECTED: self-contact in 78-92 of the W 33-35 runs
  at every checkpoint (dash0 9-12/12, push 9-12/12, brake 3-4/12), pair RL/RR_calf_collision3 | RL/RR_hip_collision.
  Gains otherwise: 100 m @6200 17.23/17.44/17.74 (m26 17.27/17.51/17.80), peak +0.13-0.16, low W @6200
  18.4/19.3/20.8 (m27 18.6/19.5/21.3), W 28 cmd 6 5.33-5.44 (m26 3.35), gap 254-267 (m26 250). Losses: cmd 4 at
  W 33-35 3.78-3.90 (m26 4.02-4.12, = T6's 3.79), cmd 5 4.51-4.60 (m26 4.64-4.68). Motor rule m29 knee 38 % wheel 94 %.
  CAUSE (measured, fold_event.py on sub.npz): rear knee flexion rides at -11.9 rad/s in every model; m29 tips past the
  knee no-load 12.17 rad/s; the organiser's mirrored braking gives 0 N.m there in both directions (policy demands up
  to +119 N.m, gets 0 for ~60 ms); calf free-folds to the -2.80 stop and hits the hip; thigh whipped to 16.5 rad/s.
  Control: same checkpoint + seeds with plateau braking (training's law) = 0 self-contacts, thigh 10.7 rad/s.
  Training law (measured_leg.py) always gives the knee 54-77 N.m braking above no-load: no run ever trained on the
  mirrored law. Codex 247 asked (brief 247_brief_brake_gap.md); Mars screen t6_fold_screen.sh (T6 12 seeds, m26 /
  model_5500 low W) running. Stage 2 (wheel bound) NOT launched.

- 4 Dec ~08:35 CORRECTION to the entry above: "no run ever trained on the mirrored law" is WRONG. m26 and m29 train
  with XT_M2_MIRROR=0.75 (_m2_leg_law, brake_frac 0 on 75 % of envs; m29 log: knee at 13 rad/s flipped 0.00 N m on
  3055 / 4096 envs). What training lacks: a cost on knee FLEXION speed (m2_knee costs extension > 11 rad/s only) and an
  own-calf-hip contact term (b1_contact = cross-leg sensors only; c1_calf_hip exists only in the C1 chain). Codex 247
  stopped and resent with the corrected brief (first attempt log 247_codex_run_first_wrong.log).

- 4 Dec ~09:00 fold source + training check. 12-seed mirror screens (dash0 + push, W 34 / 33, 48 runs each): T6 11 / 48
  self-contacts, T5 4 / 48, g1 0, m26 0, model_5500 0, m22 alone 0 (but m22 does not stride at W 33-34: 3.9 m/s);
  T6 dash0 W30 1 / 12, W28 0 / 12. T6 failing seeds (W34 s2, s3, laptop) = same pair RL_calf_collision3 | RL_hip_collision,
  calf -2.86, flexion -16.9 rad/s. => the fold comes with the m22 sprint gait that the T5 / T6 wheel view unlocks, and
  T6's command feedback roughly triples it; m29 copied it (BC lambda 1000) and made it ~100 %.
  Training check (Codex 247's cheap test; mars_pose_test.py, m29 task scene compiled as in training): the pair has
  contype / conaffinity 1, no excludes; at RL calf -2.90 / -2.88 (thigh 1.64) CPU MuJoCo AND mujoco_warp both give the
  RL_hip | RL_calf_collision3 contact (-8.9 / -4.7 mm; evaluator XML -8.95 at -2.90) and sensor self_contact_RL_hip_link
  fires. So training generates and detects it; consequence = limb_contact only (-4, capped, latched once per policy
  step), no termination, no flexion-speed cost. Codex 247 reply: drop T6 as blanket label, restart from m26, port C1
  own-calf-hip latch + B1-or-C1 failure cost, add a flexion term that rises as the remaining braking torque on the
  measured curve falls (geared, speed-scaled, nominal knee no-load 12.165 rad/s), keep the extension term, cover
  command drops; screen by update 100. X6 teacher (x6teach.py = model_5500 + T6 command feedback, k 1 / 2) screen on
  Mars (x6_screen.sh) running.

- 4 Dec ~09:45 X6 k3 full battery (x6k3b): 6 fails (all blocks10), 100 m 17.05/17.20/17.38, uneven 22.2 s (m26 18.7),
  25 deg 1.57 (1.62); X6 k3/k4 tracking screened. Codex 248: agree hinge at no-load + C1 termination, start m26, decide at
  +100. Plan written to plans/obj5_deep_analysis.md section 11e; awaiting the team lead's go for m30 build + smoke.

- 4 Dec ~10:15 m30 built + smoked (team lead: "Yes, build and smoke"). patch_m30.py (env, on patch_m28 output):
  XT_M30_CALFHIP=1 = C1 port (latched c1_own_hip_{fl,fr,rl,rr}, spawn-latch clearing, termination c1_calf_hip,
  b1_contact_fail -100 on B1 or C1); XT_M30_W_FLEX=0.25 = flexion hinge at 12.165 x per-env knee speed scale, width 1,
  cap 2, all commands. Teacher X6 k3 (pk/x6k3_teacher.pt = screened pk/x6k3, max diff 0.0; Mars GPU vs laptop CPU
  4.8e-6). m30_setup.sh smoke: exit 0, resume from m26 @6000, teacher rows 19-28 %, c1_calf_hip active (index 17) and
  firing in iterations 10 / 12 (7.7 / 15.4 % of ended episodes) with b1_contact_fail charging (-0.0077 / -0.0115) while
  b1_contact was 0 -> combined cost works; m30_flex over-share 0 -> 0.4-0.7 % of env steps (m26 start also folds now
  and then under training's harder conditions). m30_eval.sh (as m29's) and m30_check100.sh (+100 decision, 8 jobs,
  during training) ready. Awaiting go to launch.

- 4 Dec ~09:58 (Mars clock) m30 LAUNCHED (team lead: "Yes, launch m30"): tmux claude_m30, m30_setup.sh go 400 0.25,
  ETA 38 min, GPU 69 % / 7.2 GB. tmux claude_m30c100 = m30_check100.sh (+100 decision, 8 jobs, during training);
  tmux claude_m30eval = m30_eval.sh (full battery per checkpoint after TRAIN_EXIT). Laptop waiter wait_m30c100.sh.

- 4 Dec ~10:30 NIGHT (team lead: "look at the problem and all the issues surrounding it deeply ... dont fix anything
  vaguely / keep working goodnight"). Facts so far:
  * m30 training: c1_calf_hip ends 12.5-16 % of ended episodes and is NOT falling over the first 117 updates
    (0.125 0.164 0.160 0.149 0.154 per 25-update block); flex over-share flat 0.43 %. Hypothesis: most folds happen on
    rows held to m26 (BC weight 1, lambda 1000), so PPO cannot move them. Not verified yet -> patch_m30d.py (diagnostic:
    exposure + hits per lag / b4 / W bin / mirror / load / terrain / cmd bin) for a short GPU run after m30 ends.
  * Training motor law: reset events = leg_motor_law only (exact nominal motor on every env, TQS chain line 657); no
    motor-strength / speed-scale randomisation -> lower no-load speeds are NOT the fold source (checked m30.log events).
  * zero5.py: extra named-only cells dash10 / dash30 / push20 / push30 (default battery unchanged, checked);
    fold_delay_sweep.sh (m26 + X6 k3, W 34 / 28, 12 seeds) queued after the +100 check.
  * Knee motor rule (rear knee 36.8 % X6, 37.8 % m26): 30 of the ~37 points are DRIVING at |dq| 11-12.2 rad/s
    (knee_sat_hist.py). Verified formulas vs evaluator (knee_law_check.py: L = 2 clamp(53.34 - 0.9759 wm -
    0.04997 wm^2, 0, 38.71), wm = 2|dq|, exact; PD request = 40 (def + 0.25 a - q) - dq exact at 0 ms; obs q - def and
    dq x 0.05 verified, obs_layout_check.py). Rear-knee drive cap kcap.py on X6 k3 (W 34 s1): c 0.90 -> knee 18.5 %
    but peak 6.571 -> 5.912, 100 m 17.24 -> 18.90 s (km 0.5 / 1.0 worse: 5.67 / 5.49). REJECTED (speed). Speed-gated
    caps (only above |dq| 10.5 / 11 / 11.5) being screened (kcap_screen2.sh).

- 4 Dec night: m30 +100 check (m30c_6100, 180 runs, 12 seeds, mirror): 0 self-contacts (m29 @6100 10-12/12 per cell);
  dash W34 / W33 17.28 / 17.50 s (m26 17.52 / 17.80), peak 6.583; push W34 18.52 (m26 18.68); W28 dash 19.21 s (m26
  cliff 34.8, m27 19.53, X6 18.46); tracking W34 cmd 3-6 2.92 / 4.01 / 4.70 / 5.56 (m26 3.03 / 4.07 / 4.66), W28
  3.22 / 4.19 / 4.65 / 5.06 (X6 2.92 / 4.30 / 5.06 / 5.57). PROBLEM: wheel gap min dash W34 / W33 278 / 279 mm vs m26
  291 / 285 (X6 288 / 287); push W33 211 vs 228 -> violates "wheels never closer than the parent". Training: c1 rate flat
  ~15 % (0.125-0.164 per block), b1_contact rising 0.158 -> 0.239 by update 135.
  Knee rule trade-off on X6 k3 W34 s1 (kcap.py, cap 0.90 only above |dq| von): von 12.0 knee 35.7 % peak 6.552 100 m
  17.30; von 11.8 knee 30.9 % peak 6.381 100 m 17.78; von 11.5 21.9 % 6.263 18.26; von 11.0 18.6 % 6.072 18.70.
  Seed-2 curve + 11.85 / 11.9 / 11.95 running (kcap_screen4.sh). Queued on Mars: fold_delay_sweep.sh (running),
  m30d_chain.sh (training-side fold map from m30 @6399, 30 updates, after TRAIN_EXIT), m30_eval.sh.

- 4 Dec night: KNEE RULE TRADE-OFF on X6 k3 (kcap.py rear knees, drive cap 0.90 x L only above |dq| von; W34 0 ms,
  seeds 1 / 2; rule = rear knee >= 95 % of limit < 35 % of the dash):
    none   36.8 / 37.1 %  peak 6.571 / 6.576  100 m 17.24 / 17.18
    12.0   35.7 / 36.4 %       6.552 / 6.573        17.30 / 17.36
    11.95  35.1 / 36.0 %       6.567 / 6.526        17.34 / 17.34
    11.9   34.1 / 34.7 % PASS  6.566 / 6.501        17.44 / 17.42
    11.85  32.9 / 32.2 % PASS  6.458 / 6.448        17.60 / 17.56
    11.8   30.9 / 31.8 % PASS  6.381 / 6.422        17.78 / 17.80
  -> cheapest pass costs ~0.04 m/s peak and ~0.2 s / 100 m (thin margin). Mechanism: 30 of the 37 points are driving at
  11-12.2 rad/s; a position-target cap there also loses drive inside the 20 ms step (PD request decays as the knee moves),
  hence the cost. No self-contact pairs in any capped run. Next: wheel + knee caps together (rules_combo.sh).
  Wheel-gap: min same-side gap happens with the front thigh swung back (+1.25) and the rear knee folded (-2.0) under the
  body (gap_where.py, m26 / X6 / m29 plateau runs). M16 gap floors (XT_M16) are OFF in m30 (env + log checked).

- 4 Dec night: FOLD vs DELAY sweep (fold_delay_sweep.sh, 12 seeds, mirror): self-contacts m26 / X6 k3: dash10 W34 0 / 0,
  push20 W34 0 / 0, dash30 W34 8 / 3, push30 W34 8 / 3, dash30 W28 1 / 2, push30 W28 0 / 3; W28 dash10 m26 has no stride
  (32.1 s), X6 18.4 s. -> the 30 ms lag envs are the prime suspect for m30's ~15 % c1 endings in training (training draws
  lags 0 / 10 / 20 / 30 ms). Pair at 30 ms being checked (pair30.sh); per-lag training map after m30 (m30d_chain.sh).
  Team lead accepted limit hits under 30 ms before (28 Nov / 30 Nov), so this affects the training signal, not the
  delivered model's gate.

- 4 Dec night: BOTH MOTOR RULES PASS on one wrapper (rules_combo.sh, X6 k3, W34 0 ms, seeds 1 / 2):
    X6 k3                         knee 36.8 / 37.1  wheel 96.5 / 96.2  >35 rad/s 12.8 %  peak 6.571 / 6.576  100 m 17.24 / 17.18
    + wheel cap 0.90 above 29     knee 36.1 / 36.1  wheel 31.8 / 31.9  >35  6.0 / 5.8 %  peak 6.463 / 6.482  100 m 17.56 / 17.52
    + knee cap above 11.9 (xr119) knee 33.2 / 34.8  wheel 30.9 / 30.6  >35  4.4 / 4.2 %  peak 6.401 / 6.438  100 m 17.72 / 17.66  PASS
    + knee cap above 11.85        knee 31.9 / 31.7  wheel 31.5 / 30.6                     peak 6.408 / 6.349  100 m 17.80 / 17.84  PASS
  (m26, no rules: peak 6.470, 100 m 17.52 at W34, 12 seeds.) No self-contact pairs. Gap 285-289 (m26 291 W34 min).
  -> price of full compliance vs uncapped X6 ~0.15 m/s peak, ~0.5 s / 100 m. Running: xr119 full battery on Mars
  (xr119_run.sh, 10 jobs; the m30 eval chain re-queued behind it to avoid a RAM overlap), xr119 rules at W33 / W35 and
  seeds 3 / 4 on the laptop (xr119_rules.sh), 30 ms contact pairs (pair30.sh).

- 4 Dec night: 30 ms self-contact pair (pair30.sh, laptop, W34 30 ms): m26 s3 FL_calf_collision3 | FL_hip_collision
  (145 steps), X6 s2 / s6 the same FL pair (93 / 115); m26 s2 none on the laptop (Mars had it: seeds do not reproduce
  exactly across machines). Front calves exceed the knee no-load 12.2 rad/s 1.3-1.6 % of the time at 30 ms (0 % at 0 ms).
  => under 30 ms delay the FRONT knee folds into its own hip by the same mechanism; m30's hinge + C1 termination cover
  all four calves. This is the most likely source of m30's ~15 % c1 endings in training (per-lag map pending, m30d).

- 4 Dec night: m30 @6100 laptop (W34 0 ms s1 / s2): peak 6.588 / 6.604, 100 m 17.30 / 17.24 (m26 s1 6.474 / 17.60);
  rules knee 37.5 / 37.6 %, wheel 92.9 / 93.1 % (FAIL, as X6), wheel > 35 rad/s 17.6 / 14.1 %.
  Same-side wheel gap distribution (gap_where.py, dash window, mm, min / p5 / median): m26 288.6-293.6 / 314-316 / 573-575;
  X6 292.7-298.2 / 318-320 / 579-582; xr119 (caps) 283.6-289.2 / 313-314 / 570-572; m30 @6100 281.8-286.8 / 308-310 /
  572. -> the X6 teacher keeps the wheels FURTHER apart than m26; m30's mid-copy mix and the caps shorten the fore-aft
  spacing (median -3 to -10 mm). Min always at front thigh swung back (+1.2-1.3) with the rear knee folded (-2.0).

- 4 Dec night: Codex 249 (collab/249_codex_reply.md): reject m30 @6100 as parent (gap -13 mm W34 dash, -17 mm W33 push);
  later m30 only if every cell's min gap >= m26 @6000, else start m31 from m26. Teach the wheel cap; for the knee compare
  A (imitate the combined wrapper) vs B (student cost on physics-step >= 95 % occupancy, budget 33 %). Codex reports a
  cheaper knee lever it ran itself: "earlier return" trim on rear-knee targets during fast late flexion,
  +A x clip((-q-1.45)/0.20,0,1) x clip((-dq-8)/2,0,1) rad, on xw90: A 0.10 -> knee 33.98 / 33.79 %, 100 m 17.64 / 17.64,
  gap 291.8 / 287.5 (xr119 33.2 / 34.8, 17.72 / 17.66). Its run files are not in collab -> I re-implemented it
  (kret.py) and am reproducing it (kret_screen.sh) before using it. Gap: floor per W / lag / scenario relative to m26
  (W28: m26 has no stride, dash gap 372.7 vs m30 282.5 -> report). Keep C1 at 30 ms; check per-lag hits with m30d.
  Promotion gate proposed: every motor <= 33 % (12 matched seeds, W33-35), 0 own-pair at 0 / 10 / 20 ms, gap >= m26
  per cell.
  Fold source screen (12 seeds, W34 / 33, dash + push, 48 each): m22 0 (no stride), g1 0, T5 4, T6 11.

- 4 Dec night: xr119 (X6 k3 + wheel cap 0.90/29 + knee cap above 11.9) 12-seed battery (zero5_xr119b.json):
  fails 8 (blocks10 only: 3 selfc + 5 unfinished; m26 5, X6 6); 100 m W35 / 34 / 33 17.53 / 17.73 / 17.92 (m26 17.27 /
  17.51 / 17.80; X6 17.05 / 17.20 / 17.38); peak 6.485 / 6.407 / 6.342 (m26 6.545 / 6.470 / 6.374); dash20 18.31 (m26
  18.19); push 18.42 (18.67); W30 / 28 / 26 18.5 / 18.7 / 19.2; tracking W34 1.98 / 2.85 / 4.03 / 4.94, W28 cmd6 5.52;
  uneven 23.4 s (m26 18.7, X6 22.2: the command feedback); slope15 2.86 (2.90), slope25 1.56 (1.62).
  Gap min (mm) xr119 vs m26: dash0 W35 273.6 / 271.3, W34 282.6 / 291.2, W33 270.2 / 285.3; push W34 250.7 / 223.1;
  blocks W34 205.6 / 160.5, W35 179.6 / 201.3, W33 187.3 / 213.3; brake ~281 / 290.
  E1 motor budget in training: on (stats) but every dual is 0 in m30 (eta / leg0 / wheel0 = 0); its shares (calf 19.5 %,
  wheel 57 %) do not match the evaluator rule (37.5 %, 93 %) -> not usable as the rule cost without a parity fix.

- 4 Dec night: Codex 249's earlier-return knee trim REPRODUCED (kret.py on xw90, A 0.10): W34 s1 / s2 knee 34.0 / 33.8 %,
  wheel 30.9 / 30.4 %, > 35 rad/s 3.3 / 3.0 %, peak 6.446 / 6.452, 100 m 17.64 / 17.64, gap 292 / 287 (Codex: 33.98 /
  33.79, 17.64 / 17.64, 291.8 / 287.5 - match). A 0.15: knee 33.3 / 33.3, 100 m 17.70 / 17.78, gap 281 / 283. W35 s1
  (A 0.10): pass, knee 34.0, wheel 27.0, peak 6.550, 100 m 17.38, gap 290. W33 s1: knee 33.6 but WHEEL 35.3 % FAIL
  (peak 6.361, 17.82, gap 287). -> trim beats the knee drive cap (xr119) on time and gap; the wheel cap needs more at W33.
  Screening wheel alpha 0.85 / onset 27 variants under the trim (wcap_w33.sh).

- 4 Dec night: wheel cap under the earlier-return trim (wcap_w33.sh, laptop, 0 ms):
    xrt10 (0.90 above 29)   W33 s1 wheel 35.3 FAIL knee 33.6 | 100 m 17.82 | W34 wheel 30.4-30.9 knee 33.8-34.0, 17.64, peak 6.45
    r10w85 (0.85 above 29)  W33 s1/s2 wheel 33.6 / 33.4, knee 33.4 / 33.1, 17.96 | W34 s1 wheel 29.2 knee 33.6, 17.76, 6.40
    r10w90t27 (0.90 above 27) W33 wheel 24.0 / 24.3, knee 33.0 / 33.2, 18.02 | W34 wheel 22.5 knee 33.3, 17.74, 6.45
    r10w85t27 (0.85 above 27) W33 wheel 22.5 / 22.8, knee 32.4 / 32.3, 18.18 | W34 wheel 19.3 knee 32.9, 17.94, 6.41
  Gaps 286-291. No self-contact pairs. Provisional stage-2 teacher = r10w90t27 (wheel margin ~10 points, knee ~33 %).
  The 12-seed Mars screen of xrt10 / r10w85 / r10w90t27 / r10w85t27 (dash, push, brake, blocks at W33-35) is running.

- 4 Dec night: r10w90t27 rules complete (laptop 0 ms): W35 s1 / s2 knee 33.8 / 34.0, wheel 21.6 / 21.3 (> 35 rad/s
  13.7 / 13.9 %), 100 m 17.52 / 17.44, peak 6.53 / 6.52; W34 s1-s3 knee 33.3 / 33.6 / 33.7, wheel 22.3-22.7 (> 35 rad/s
  2.6-3.4 %), 100 m 17.74 / 17.72 / 17.66, peak 6.42-6.45; W33 s1 / s2 knee 33.0 / 33.2, wheel 24.0 / 24.3, 18.02.
  Gaps 286-291. -> passes the team lead's < 35 % rule on every motor at W33-35 with ~1-2 points knee margin (Codex's
  proposed <= 33 % gate NOT met by the knee). r10w85 W35 s1 knee 33.8 wheel 24.4 (> 35 rad/s 7.7 %).
  Teacher r10w90t27 on the Mars GPU = laptop CPU (max diff 4.8e-6, jit_parity.py). m31_setup.sh + patch_m31.py on Mars.

- 4 Dec night: r10w90t27 under action delay (W34, laptop): 10 ms s1 / s2 knee 34.6 / 34.9, wheel 35.5 / 35.9 FAIL, thigh
  29 %, 100 m 17.80, gap 272 / 274 (m26 dash10 min 276.5); 20 ms knee 30.0 / 29.9, wheel 34.1 / 34.5, THIGH 37.1 / 37.0
  FAIL, 100 m 18.64 / 18.68, gap 258 / 252 (m26 dash20 min 250.3). No self-contacts. The caps act on the observed
  state while the torque lands 10-20 ms later. Team lead's earlier ruling (28 Nov): limit hits under delay are accepted
  -> the rule is judged at 0 ms; numbers reported, not gated.

- 4 Dec night: 12-seed Mars screen of the trim teachers (zero5_tr_*.json; dash0 / push / brake / blocks10, W35-33):
  dash0 100 m W35/34/33: m26 17.27/17.52/17.80; xrt10 17.40/17.57/17.77; r10w85 17.53/17.72/17.91; r10w90t27
  17.50/17.73/17.97; r10w85t27 17.70/17.93/18.17. Blocks fails: m26 5, xrt10 6, r10w85 14, r10w90t27 13, r10w85t27 14.
  Dash0 min gap W35/34/33: m26 271.3/291.2/285.3; X6 292.8/287.9/286.7; xrt10 281.6/280.6/280.5; r10w85 280.1/281.4/282.7;
  r10w90t27 281.2/280.5/280.3. Push min W34/33: m26 223.1/227.8; r10w90t27 214.4/213.6.
  => CONFLICT: every motor-rule-compliant teacher sits ~10 mm (W34) / ~5 mm (W33) below m26's dash-gap minimum, push
  9-20 mm below; X6 itself (no caps) is at m26's level. The caps shrink the fore-aft spacing. Codex 250 asked
  (gap-preserving variant? floors at teacher vs m26 level? which teacher?).

- 4 Dec night: GAP FIX FOUND (laptop, 0 ms). The caps move the rear legs ~0.05 rad forward (rear thigh p1 1.05 -> 0.99-1.00;
  median same-side wheel spacing X6 580 -> r10w90t27 567 mm; stride_cmp.py / gap_where.py). joff.py adds constant target
  offsets; rt03 = r10w90t27 + rear thighs +0.03 rad, rt05 = +0.05:
    r10w90t27 W34 s1/s2 gap 286 / 288, 100 m 17.74 / 17.72, knee 33.3 / 33.6, wheel 22.5 / 22.3; W33 gap 287, 18.02
    rt03      W34 s1/s2 gap 298 / 295, 100 m 17.70 / 17.76, peak 6.43 / 6.42, knee 34.0 / 33.7, wheel 24.3 / 24.3, launch
              pitch max 3.0 deg (3.6-3.9 before); W33 s1 gap 294, 17.92, knee 33.7, wheel 27.2   PASS
    rt05      W34 gap 301 / 305, 17.78 / 17.84, knee 34.7 / 34.0, wheel 26.0 / 25.4; W33 gap 303, 17.88   PASS
  No self-contacts. -> rt03 = rules pass + gap at / above m26's per-seed level (289-294) + no speed loss. 12-seed full
  battery of rt03 queued on Mars after the m30 eval (rt03_run.sh, label rt03b).

- 4 Dec night: rt03 rules complete (laptop, 0 ms): W35 s1/s2 knee 34.4 / 34.6, wheel 24.0 / 23.7, 100 m 17.48 / 17.48,
  peak 6.50 / 6.47, gap 299 / 295; W34 s1-s3 knee 34.0 / 33.7 / 34.5, wheel 24.3-24.8, 17.64-17.76, gap 295-298; W33
  s1/s2 knee 33.7 / 33.6, wheel 27.2 / 25.7, 17.92 / 17.98, gap 294 / 295. 20 ms W34 s1 gap 264 (m26 dash20 min 250),
  18.80. No self-contacts. ALL PASS; knee margin thin (max 34.6 at W35) -> testing trim A 0.12 / 0.15 (rt03_trim.sh).

- 4 Dec night: Codex 250 (250_codex_reply.md): baseline teacher r10w90t27, start m26 @6000 (unless m30 final clears m26's
  per-cell gaps), soft gap floor at the TEACHER's measured level (width 20 mm, weight 2), push recovery separate (with a
  283 mm floor the lag-only patch charged the maximum 18 at the push minimum), calibrate 30 ms / delayed pushes later.
  Its own gap fix: front-thigh trim -0.06 x clip((q + 0.02 dq - 1.06) / 0.12, 0, 1) on r10w90t27 -> W33 / 34 / 35 worst
  gap 293.4 / 291.8 / 293.0 (from 280), cost 0.13-0.24 s / 100 m, knee margin 0.3 at W35, > 35 rad/s 20.7-22.3 % at W35
  (logs rt_runs/codex250_thigh). My rear-thigh offset rt03 gives gap 294-299 at no speed cost on seeds 1-3 -> rt03 stays
  the candidate pending its 12-seed battery. patch_m31.py updated: XT_M31_GAP = f0,f2,f4,f6,fpush,width,weight with a
  push-recovery floor on the m2 recovery mask.

- 4 Dec night: stronger knee trim on rt03 (laptop, s1): A 0.12 W35 knee 34.6 / 17.60 s, W34 33.8 / 17.74; A 0.15 W35 33.6 /
  17.72, W34 33.1 / 17.92 (peak 6.27-6.39). More margin costs ~0.1-0.2 s -> keep rt03 (A 0.10); the student's own knee
  number is the gate. rt03 teacher on the Mars GPU = laptop CPU (4.8e-6). patch_m31.py (7-value) + m31_setup.sh on Mars.

- 4 Dec night: TRAINING FOLD MAP (m30d: m30 @6399 + XT_M30_DIAG, 30 updates, 4096 envs; 78 own calf-hip hits in 3.2 M
  exposed env steps; m30d_report.py): per 10k steps by lag 0 / 5 / 10 / 15 / 20 / 30 ms = 0.12 / 0.09 / 0.27 / 0.23 /
  0.29 / 0.33; mirrored braking 0.31 vs plateau 0.05 (95 % of hits on mirror envs); payload 0.32 vs 0.20; b4 drift 0.14 vs
  0.30; cmd <1 / 1-3 / 3-5 / 5-6 / >=6 = 0.12 / 0 / 0.30 / 0.27 / 0.41; terrain slope 0.42, obstacles 0.30, flat 0.21, rough
  0.15, uneven 0; W 30-33 0.13, 33-35 0.27, >35 0.25. => the fold is the flipped-braking mechanism everywhere, ~2.5x more
  under 10-30 ms delay, and more with payload, slopes and top commands; NOT only 30 ms (my earlier guess, corrected).
  0 ms flat dash in the evaluator: 0 / 180 for m30 @6100.

- 4 Dec night: m31 SMOKE (m31_setup.sh smoke; start m26 @6000, teacher rt03, provisional floors 0.290 / 0.270 / 0.250 /
  0.210, push 0.210, width 0.02, weight 2): exit 0; resume confirmed; teacher rows 19-27 %; C1 + hinge + m31 gap INFO
  lines; m31_gap_below_lag0 0-0.85 %, lag2 0-1.7 %; c1 fires 5-9 % of ended episodes; teacher rmse legs 0.10-0.17,
  wheels 0.19-0.32 once actor updates start. Launch waits for the m30 battery (start point) and rt03b (floors).

- 4 Dec night: m30 @6399 FINAL battery (zero5_m30_6399.json, 600 runs, 12 seeds, mirror): fails 5 (blocks only; m26 5),
  self-contacts 1 (blocks); 100 m W35 / 34 / 33 17.03 / 17.18 / 17.40 (m26 17.27 / 17.51 / 17.80; X6 17.05 / 17.20 /
  17.38); peak 6.655 / 6.590 / 6.513 (m26 6.545 / 6.470 / 6.374); W30 / 28 / 26 18.2 / 18.8 / 20.1 (m26 cliff at W28;
  m27 18.6 / 19.5 / 21.3); dash20 17.88 (18.19); push 18.34 (18.67); tracking W34 cmd 2-6 2.00 / 2.88 / 4.01 / 4.70 / 5.57
  (m26 2.03 / 3.03 / 4.07 / 4.66), W28 2.08 / 3.18 / 4.20 / 4.71 / 5.30; slope15 2.76 (2.90); slope25 1.58 (1.62); uneven
  19.25 (18.74); turn 2.57 (2.59). GAP (min, mm) vs m26: dash0 W35 282.7 / 271.3 ok, W34 270.5 / 291.2 FAIL, W33 274.2 /
  285.3 FAIL; push W34 213.9 / 223.1 FAIL, W33 221.4 / 227.8 FAIL; blocks W33 156.4 / 213.3 FAIL, W35 193.8 / 201.3 FAIL;
  brake W34 274.2 / 290.4 FAIL; dash20 all ok. Motor rules: as X6 (knee ~37.5 %, wheel ~93 %, FAIL).
  => m30 @6399 = fastest trained model on the new wheel, fold-free, low-W robust; FAILS the gap rule and the motor rules.
  Per Codex 249 / 250: m31 starts from m26 @6000. Remaining m30 checkpoint evaluations (6300 / 6200) stopped to free Mars
  (6100 measured by the +100 check: also gap fail). rt03 12-seed battery started (rt03b).

- 4 Dec night: rt03 12-seed battery (zero5_rt03b.json, 684 runs): fails 9 (blocks only, 3 selfc; m26 5); 100 m W35 / 34 / 33
  17.47 / 17.68 / 17.90 (m26 17.27 / 17.51 / 17.80); peak 6.491 / 6.419 / 6.326; W30 / 28 / 26 18.6 / 19.0 / 19.2;
  push 18.30 (m26 18.67); dash10 17.74; dash20 18.84 (m26 18.19); tracking W34 1.98 / 2.86 / 4.01 / 4.88 / 5.59, W28
  1.93 / 2.98 / 4.40 / 5.08 / 5.38; slope15 2.85; uneven 22.2 (command feedback; held to parent in training).
  GAP min vs m26 (mm): dash0 W35 290.6 / 271.3, W34 290.1 / 291.2 (-1.1), W33 293.3 / 285.3; dash20 255-259 / 250-254;
  dash10 W34 281.0 / 276.5; push W35 220.5 / 219.5, W34 245.3 / 223.1, W33 226.3 / 227.8 (-1.5); blocks W35 204.8 / 201.3,
  W34 170.7 / 160.5, W33 196.4 / 213.3 (-17); brake 290.5-292.4 / 288.8-290.4. -> gap at m26's level except blocks W33.
- m31 LAUNCHED (Mars clock 11:12): m31_setup.sh go, start m26 @6000, teacher rt03 (pk/rt03/final.pt), XT_M31_GAP
  0.288 / 0.279 / 0.254 / 0.210, push 0.218, width 0.02, weight 2; C1 + hinge as m30; 400 updates, ETA 39 min.
  Queued: m31_check100.sh (+100, 8 jobs), m31_eval.sh (full battery per checkpoint), laptop m31_rules100.sh (motor rules
  of @6100 on physics logs). Basis: Codex 249 / 250 (start m26, teacher-level soft floors); rt03 = Codex's baseline
  r10w90t27 + my rear-thigh +0.03 rad (gap at m26 level, no speed loss vs r10w90t27).

- 4 Dec night: m31 @6100 laptop rules (0 ms): W34 s1 / s2 knee 34.2 / 34.8, WHEEL 31.0 / 31.5 (teacher 24.3-24.8), 100 m
  17.70 / 17.58, peak 6.46 / 6.49, GAP 283 / 271 (teacher 295-298, m26 291); W33 s1 knee 34.0, WHEEL 37.2 FAIL (teacher
  26-27), 17.88, gap 279; W35 s1 knee 34.7, wheel 27.6, 17.50, gap 278. No self-contacts.
  Training (25-update blocks, to 6111): m31_gap_below_lag0 0.28-0.36 % of rows, lag2 0.55-0.67 %, lag4 0.46-0.60 %, push
  0.03-0.05 %; m31_gap term -0.001 per step; rmse legs 0.067 -> 0.081, wheels 0.15 -> 0.22; c1 12-15 %.
  Reading: the student blends the teacher's small corrections (rear thigh +0.03 rad = 0.12 action units, sharp wheel cap)
  with m26 on the 76 % held rows; the gap floor sees rare dips (0.3 %) and gives PPO almost no signal, while the
  evaluator's whole-run minimum catches exactly those dips. Same pattern as m30 (student gap below X6's). Waiting for the
  12-seed +100 check before acting; options: student-side wheel bound (patch_m29 XT_W9_WB, all rows), much stronger /
  sharper gap cost, or hold the other rows to a wrapped parent.

- 4 Dec night: m31 +100 check (zero5_m31c_6100.json, 180 runs, 12 seeds): 0 self-contacts; dash W34 / W33 17.61 / 17.84
  (m26 17.52 / 17.80, rt03 17.68 / 17.90), peak 6.468 / 6.393; push W34 18.70; W28 dash 20.13 (rt03 19.00); tracking W34
  cmd 3-6 2.92 / 4.03 / 4.74 / 5.61, W28 3.21 / 4.13 / 4.60 / 4.80. GAP FAIL: dash min W34 237.1 (seeds: 290.5 283.2 270.6
  280.4 292.5 288.3 290.0 284.7 291.0 237.1 288.8 278.0), W33 233.3, push W34 203.5 (rt03 290 / 293 / 245).
  Seed-9 replay (laptop, reproduced 237): the dip at t 14.05 s is an irregular stride - front-right calf nearly straight
  (-0.75 rad vs -1.37 normal) while its thigh is swung back (+1.14), rear-right thigh +1.19 / calf -1.90 -> wheels 227 mm
  (physics rate); p1 of the run 297; teacher rt03 same seed 294. So two gap issues: the general blend toward m26 (median /
  p5 lower) and rare irregular strides of the partially-copied student. Codex 251 asked about stopping m31 and relaunching
  with patch_m32 (hold rows carry the same corrections).

- 4 Dec night: Codex 251: stop m31 at +100; HOLDFIX alone from m26 @6000 after tightening (straight forward held rows in
  the teacher band, exclude teacher / launch rows, +-9 wheel action clamp, log cap / trim firing), keep BAND_W -1,
  S3_ALL 0, gap width 20 mm / weight 2. Its read: blend plausible; seed 9 is a distinct front-rear timing excursion
  (stride 4.54 vs 4.78 Hz).
  patch_m32.py rewritten accordingly; parity vs the wrappers (kcap wheel -> kret -> joff on m26, 918 saved inputs):
  max |diff| 9.5e-7 (m32_parity.py). m31 STOPPED at 6180 (failed its +100 gap gate). m32 SMOKE clean (m32_hold rows
  44-53 %, cap fires on 18-24 % of rows, trim 1-2 %, SMOKE_EXIT 0) -> m32 LAUNCHED (Mars 11:34): from m26 @6000,
  teacher rt03, XT_M31_GAP 0.288 / 0.279 / 0.254 / 0.210 / push 0.218 / 0.02 / 2.0, XT_M32_HOLDFIX
  0.90,27,0.10,0.03,30,0.5, 400 updates. Queued: m32_check100.sh, m32_eval.sh, laptop m32_rules100.sh.

- 4 Dec night: m32 @6100 laptop (0 ms): W34 s1 / s2 / s9 knee 34.3 / 34.1 / 34.8, wheel 32.1 / 32.4 / 32.2, gap 291 / 284 /
  291 (seed 9 fixed: m31 237), 100 m 17.74 / 17.66 / 17.62; W33 s1 knee 33.9, WHEEL 39.4 FAIL, gap 236, 17.94; W35 s1 knee
  34.5, wheel 28.2, gap 290, 17.52. No self-contacts.
  W33 s1 dip (gap_where): t 17.31 s, front-left calf -0.77 (nearly straight) with thigh +1.14, rear +1.15 / -1.87 -> 226 mm
  physics rate; p1 of the run 298.6 -> one irregular stride (same signature as m31 seed 9); teacher same seed 294.
  Wheel: the student stays ~8 points above the teacher (32 vs 24 % at W34) and fails at W33. Mechanism (numbers): near
  31-33 rad/s the wheel limit is ~4.5 N.m, the 0.90 cap leaves ~0.45 N.m; the student's wheel copy error ~0.2 action
  units = 1 rad/s target = 0.5 N.m at kd 0.5 -> symmetric error around a hard cap saturates ~half the time. A one-sided
  student hinge (patch_m29 XT_W9_WB, off in m31 / m32) targets exactly this.

- 4 Dec night: m32 +100 check (zero5_m32c_6100.json, 180 runs): 0 self-contacts. Dash W34 min gap 283.8 (seeds 283.8-297.6,
  mean 291.0; m31 237.1 / mean 281.3; m26 291.2 / 294.5; rt03 290.1 / 296.0) -> HOLDFIX removed most of the systematic
  blend. W33 min 236.0 = seed 1 (one irregular stride; other seeds 283.0-295.7, mean 285.6). Push min W34 213.0 (m26 223.1,
  rt03 245.3), W33 231.9 (m26 227.8). Brake 281.8-287.3. 100 m W34 / W33 17.65 / 17.87 (rt03 17.68 / 17.90); W28 dash 19.89
  (rt03 19.00); tracking W34 cmd 3-6 2.89 / 4.00 / 4.73 / 5.61, W28 3.14 / 4.15 / 4.60 / 4.83. Training: rmse wheels on
  teacher rows 0.20 vs 0.068 on corrected hold rows. Remaining: rare irregular strides; wheel duty above the teacher's
  (laptop W34 32 %, W33 39 % FAIL). Codex 252 asked about the one-sided wheel hinge (m33 = m32 + XT_W9_WB).

- 4 Dec night: Codex 252: restart as m33 from m26 @6000 with XT_W9_WB 0.88,0.80,30,2.0 (at 32 rad/s the 0.95 line is
  0.081 action units above the 0.90 cap, the cap-row wheel RMSE is 0.085); keep m32 @6100; check w9_alpha reaches 0.88.
  m32 STOPPED at 6134 (6100 kept). m33 SMOKE clean (w9_on_frac 0.46-0.52, alpha ramping 1.50 -> 1.46 in 3 updates,
  SMOKE_EXIT 0) -> m33 LAUNCHED (Mars 11:51): m32 settings + XT_W9_WB 0.88,0.80,30,2.0; 400 updates; m33_check100.sh,
  m33_eval.sh, laptop m33_rules100.sh queued.
  DIP MECHANISM (dip_actions.py, m32 @6100 W33 s1): on the student's own observations the teacher rt03 commands the same
  front-left targets (|diff| 0.01-0.03 action units; whole-cruise mean |diff| FL thigh 0.041 / calf 0.023, wheels 0.091).
  At 17.28-17.32 s both command the FL knee to FLEX (offset -1.0 to -1.36 rad), yet the calf EXTENDS at +18.2 rad/s
  (past the knee no-load 12.17 -> zero torque under mirrored braking) to -0.80 (beyond the -0.86 straight stop) while the
  thigh is swung back -> 226 mm. = the extension-side twin of the rear fold, on a FRONT knee; not a copy error (labels
  match); the student's trajectory occasionally reaches that state, the teacher's own trajectory does not. _m2_knee
  (extension speed > 11 rad/s, cmd > 5, weight 0.25) is active in m30-m33 but did not prevent it.

- 4 Dec night: FRONT-KNEE EXTENSION OVERSPEED = the gap-dip mechanism (front_ext_scan.py, 188 laptop 0 ms dash logs):
  24 runs with a front calf extending past 12.17 rad/s have gap mean 276.8 / min 207.2 mm; 164 without: 298.3 / 273.3.
  Every gap < 250 mm (m31 W34 s9 237.1, m32 W33 s1 236.0, m26 blocks W33 s5 / s10 207.2 / 213.3) has a front calf at 18-25
  rad/s reaching -0.69..-0.75 (straight stop -0.86). Rear calves extend at 22-23 rad/s at every push-off (harmless).
  patch_m34.py built (XT_M34_W_FEXT: front-calf extension hinge at no-load, every command; syntax ok, not launched).
  Codex 253 asked: restart m33 with it now or next stage; soft hinge vs termination; teacher-side remedy.

- 4 Dec night: Codex 253: keep m33 (isolates the W9 change); m34 later from m33 @6100 as the common parent, soft
  FRONT-only hinge with onset 0.8 x v_nl (9.73 rad/s), width 2, weight 1 (statistic kept at v_nl); a stop-crossing
  termination comes too late; consider lowering BC weight on precursor steps. Teacher-side trial (from the saved W33 s1
  trace: at the 17.240 s decision the knee was at +8.76 rad/s, torque +10.4 vs braking limit -36.3; at 17.261 already at
  the -8.7 limit): per front calf delta_q = -0.12 C((v-8)/2) C((q + 0.08 v + 1.10)/0.24).
  Built: kfront.py (that trim); patch_m34.py updated with XT_M34_FEXT_ONSET. Queued on the laptop after the m33 rules check:
  kfront_test.sh (m32 @6100 + kfront on the dip seeds W33 s1 / W34 s9; rt03 + kfront W34 / W33 s1 for cost).

- 4 Dec night: m33 @6100 laptop (0 ms): W34 s1 / s2 / s9 knee 33.6 / 33.9 / 34.2, WHEEL 17.4 / 17.3 / 17.9 (m32 32 %,
  rt03 24-25), thigh 16.7-17.6, 100 m 17.94 / 17.92 / 17.70 (rt03 17.64-17.76, m32 17.62-17.74), 20 m 5.04-5.08,
  gap 237 / 290 / 285 (s1 dips again); W33 s1 knee 33.2, wheel 18.2, 18.24 s (rt03 17.92-17.98), gap 291; W35 s1 knee
  34.3, wheel 17.0, 17.60 (rt03 17.48), gap 288. All motors pass everywhere. -> the W9 hinge (0.88, frac 0.80, weight 2)
  works but over-constrains: wheel 17-18 % (teacher 24-27 %), ~0.1-0.3 s slower and slower launches. A gentler bound
  (alpha ~0.92-0.95) should land near the teacher. The front-knee gap dip persists (s1 237).

- 4 Dec night: FRONT-KNEE TRIM (kfront.py, Codex 253 formula, A 0.12) works on the mechanism: m32 @6100 + kfront W33 s1
  gap 236 -> 297 (100 m 17.94 -> 17.88), W34 s9 291 -> 294 (17.62 -> 17.68). On the teacher: rt03 + kfront W34 s1 gap
  298 -> 300 (17.70 -> 17.76), W33 s1 294 -> 298 (17.92 -> 17.94). BUT the worst knee rises over 35 % (rt03kf W34 35.1:
  it is the REAR-left knee, 33.8 -> 35.1; front knees stay ~20 %; m32kf 35.3-35.7). As a teacher change it gives
  corrective DAgger labels exactly in the dip states (rt03's own labels there equal the student's). Testing a balanced
  teacher rt3x = wheel cap 0.90/27 + rear trim 0.12 + rear thighs +0.03 + front trim 0.08 (rt3x_test.sh).

- 4 Dec night: m33 +100 check (zero5_m33c_6100.json): W28 dash COLLAPSED 36.5 s, peak 2.89 (no legs; m32 19.89), W28
  cmd6 3.30; W34 / W33 17.85 / 18.18 (m32 17.65 / 17.87); gap dips W34 236.9 / 240.8, W33 241.9. Cause: the W-relative
  bound acts from 0.8 x W = 22.4 rad/s at W28 and starves the low-W stride. m33 REJECTED, stopped at 6143.
  patch_m29.py: XT_W9_WB 5th value wmin (bound only on rows with W >= wmin). patch_m32.py: HOLDFIX 7th value = front-knee
  trim (kfront law) on held rows; parity vs wrappers incl. KFront 0.08: max |diff| 9.5e-7 (128 / 918 rows active).
  Balanced teacher rt3x = X6 k3 + wheel cap 0.90/27 + rear trim 0.12 + rear thighs +0.03 + front trim 0.08 (laptop 0 ms):
  W34 s1 / s2 knee 34.2 / 34.3, wheel 24.7 / 25.3, 100 m 17.78 / 17.86, gap 301 / 297; W35 knee 34.7, wheel 23.5, 17.54,
  gap 296; W33 knee 33.9, wheel 27.1, 17.92, gap 293. ALL PASS. Student check: m32 @6100 + kfront 0.08 at the dip seed
  W33 s1 gap 236 -> 291. GPU parity rt3x 4.8e-6.
  m34 LAUNCHED (Mars 12:09): RESUME m32 @6100 (parent / anchors stay m26 @6000), teacher rt3x, gap floors as m31,
  HOLDFIX 0.90,27,0.12,0.03,30,0.5,0.08, XT_W9_WB 0.90,0.85,30,2.0,31, XT_M34 front-knee extension hinge weight 1, width 2,
  onset 0.8 x v_nl; 300 updates (6100 -> 6400). Smoke clean (m34_fext active, w9_on 33-36 %). +100 = model_6200.

- 4 Dec night: m34 @6200 laptop (0 ms): W34 s1 / s2 / s9 knee 33.3 / 33.5 / 33.8, wheel 23.6 / 22.9 / 23.6, thigh 18.1,
  gap 291 / 291 / 297, 100 m 17.90 / 17.96 / 17.84, peak 6.35; W33 s1 knee 33.5, wheel 26.5, gap 295, 18.20; W35 s1 knee
  34.3, wheel 20.2, gap 294, 17.76. ALL motors PASS, student wheel at teacher level, both former dip seeds clean, no
  self-contacts. Cost: 0.1-0.3 s / 100 m vs teacher rt3x, 0.3-0.5 s vs m26 (which fails the rules). 12-seed Mars +100
  check pending.

- 4 Dec night: m34 +100 check (zero5_m34c_6200.json, 180 runs, 12 seeds): 0 self-contacts. Dash gap W34 min 289.0 (seeds
  289.0-296.8; m26 291.2), W33 min 280.8 (one seed; others 287.6-294.7; m26 285.3) - NO deep dips (m32 / m33 236-242).
  Push min W34 227.5 (m26 223.1), W33 218.8 (m26 227.8, -9); brake 288-289. 100 m W34 / W33 17.90 / 18.15 (m26 17.52 /
  17.80; rt03 17.68 / 17.90), peak 6.33 / 6.25; push W34 18.84; W28 dash 20.57 (stride kept; m32 19.89); tracking W34
  cmd 3-6 2.90 / 4.01 / 4.72 / 5.56, W28 3.14 / 4.11 / 4.55 / 4.60. With the laptop rules check (all motors pass at
  W33-35, wheel at teacher level) m34 @6200 is the first student meeting the motor rules with gaps at m26's level (within
  2-4 mm on dash, push W33 -9). Training continues to 6400; m34_eval.sh runs the full battery per checkpoint after.

- 4 Dec night: m34 @6399 laptop rules (0 ms, seeds 1-3 at each W): W34 knee 33.7-34.0, wheel 23.4-24.7, thigh 17.0-17.8,
  100 m 17.74-17.94, peak 6.31-6.33, gap 285-292; W33 knee 33.2-33.7, wheel 27.9-28.7, 18.00-18.14, gap 287-294; W35 knee
  34.3-34.4, wheel 19.9-20.9, 17.58-17.74, peak 6.37-6.41, gap 287-297; > 35 rad/s 1.3-1.5 % (W33), 3.9-4.8 % (W34),
  12.1-12.9 % (W35). 9 / 9 PASS. 20 ms W34 s1: gap 279, 19.14 s, no contacts. No m34 run among the front-overspeed tail.

- 4 Dec midday: m34 @6399 full battery (zero5_m34_6399.json): fails 9 (blocks: 3 selfc, 3 fell, 3 unfinished); 100 m W35 /
  34 / 33 17.65 / 17.85 / 18.08, peak 6.390 / 6.325 / 6.259; W30 / 28 / 26 19.0 / 19.9 / 22.6; dash20 19.15; push 18.79;
  slope15 2.62; tracking W34 2.00 / 2.88 / 4.03 / 4.75 / 5.60, W28 cmd6 4.90. Gap vs m26: dash W34 -6, push W33 -11, blocks
  W35 -16 / W33 -48, brake W33 -7, all other cells ok. Motor rules pass 9 / 9 (laptop). Written to plans section 12f.

- 4 Dec midday (team lead: "Fix blocks and slopes"). Facts (12-seed batteries): blocks10 fails W35 / 34 / 33: m26 0 / 4 / 1,
  rt03 4 / 2 / 3, m30 2 / 1 / 2, m34 2 / 4 / 3 (m34: 3 fell, 3 self-contact, 3 unfinished; blocks runs average ~49.5 s for
  every model, many fails are cap timeouts). slope15 uphill W35 / 34 / 33: m26 3.02 / 2.90 / 2.77, rt03 2.92 / 2.85 / 2.77,
  m30 2.84 / 2.76 / 2.69, m34 2.70 / 2.62 / 2.54 (students below teacher AND parent; m30 already). Training: climbing rows
  (incline > ~10 deg, cmd > 2.5) take the teacher at weight 1 (SLOPE_BCW 1.0), slopes 14-25 deg pinned; C1 fold endings
  highest on slopes (0.42 / 10k steps); m34's W9 hinge acts on climbing rows too.
  Lever from 3 Dec (memory slope-rule-optimisation): VBias slope rule (raise the actor's own speed estimate when nose-up
  and commanded fast -> legs stride uphill); finalist A b 3.5, s 0.10:0.24, c 3:4 gave 15 deg 4.18 m/s on m17a (W40).
  Built slope-teacher candidates rt3s35 / rt3s25 = x5500 -> VBias(b 3.5 / 2.5, ih 1 history-min gate) -> X6 k3 -> wheel cap
  0.90/27 -> rear trim 0.12 -> rear thighs +0.03 -> front trim 0.08 (level and block-edge checks: 0 change). Queued Mars
  screen (slope15 / 25, blocks10, dash0, push, W35-33, 12 seeds) vs rt3x. Blocks forensics (m34 W34 s3 / s6 / s8, W33 s0,
  m26 W34 s5) running on the laptop.

- 4 Dec midday: team lead: the quiet-ground threshold rule "fires in other terrains where there is slight vibration and
  then speed drops too much ... should not drop the speed to a fixed 3.5 command ... the larger the magnitude of vibration
  the larger command drop". Facts: qcalm (final-submission/train/teachers/qcalm.py) = m17a teacher, labels on EVERY row:
  command shown pulled to cf (3.0 in m17a) when shake Q (max |roll rate| + |pitch rate| over 6 frames) exceeds 1.1 rad/s
  (rising to 2.0 at v_hat 3.5), fully on at 1.25 x threshold, off above v_hat 4.4-5.0, only for commands >= 5-6. It is
  distilled into m17a and every descendant (m18v -> m20b -> m22 -> m25 -> m26; model_5500 from m22 -> X6; m30 / m34 hold
  their rough rows to m26). Blocks forensics (laptop): m34 block runs finish in 48.8-52.7 s (~2 m/s), one fell at 8 s
  (base contact, roll 25.7 deg); front-calf extension overspeed in every blocks run (m26 too).
  Built: qprop.py = de-trigger (roll / pitch rates the base sees scaled so shown Q <= qs) + proportional drop
  c' = max(cf, c - k (Q - q0)); candidates m26q / m34q (qs 1.0, q0 1.5, k 1.0, cf 3.0), m34q2 (q0 2.0, k 0.8), m34d
  (de-trigger only). Mars queue: m34 eval -> slope screen (sl_*) -> severity sweep (sv_*: uneven 2 / 4 / 6 cm and 5 cm
  blocks at command 7) -> qprop screen (qp_*: blocks10, blk5c7, un4c7, slope15 / 25, dash0 at W34). Laptop: Q audit traces.

- 4 Dec midday: Q audit (q_trace.py, laptop, W34 s1, command 7): flat m34 vx 6.09 / m26 6.24 (qcalm gate on ~1 %, v_hat
  above the cut-off); uneven 2 cm m34 4.71 / m26 4.25 (gate on 39-40 %); uneven 4 cm m34 2.69 / m26 2.56 (gate on 58-64 %;
  even with Q < 1.1 (35 % of the time) vx stays 2.69 - the slow regime does not release); blocks 10 cm 2.03 / 1.98 (gate
  on 73-77 %). m34 checkpoints (full battery): 6200 fails 4 (blocks gap W34 / W33 230.8 / 211.5, W26 36.7 cliff),
  6300 fails 12 (7 fell), 6399 fails 9 -> rough-ground behaviour unsettled in training.

- 4 Dec midday: SLOPE TEACHER screen (zero5_sl_*.json, 12 seeds): slope15 uphill W35 / 34 / 33: rt3x 2.93 / 2.85 / 2.77,
  rt3s35 (VBias b 3.5, s 0.10:0.24, c 3:4, ih 1 under X6) 3.72 / 3.66 / 3.59, rt3s25 3.52 / 3.46 / 3.39 (m26 3.02 / 2.90 /
  2.77, m34 2.70 / 2.62 / 2.54); slope25 rt3s35 2.14 / 2.10 / 2.06 (rt3x 1.61 / 1.57 / 1.53, m26 1.66 / 1.62 / 1.57).
  Flat dash / push / gaps identical to rt3x (VBias acts only on sustained incline). Blocks fails rt3x 9, rt3s35 8, rt3s25 9;
  blocks gap W33 min rt3s35 229.1 (rt3x 162.7, m26 213.3). -> slope fix for the next teacher = rt3s35 (+0.8-1.0 m/s on
  15 deg vs m34). Severity sweep and qprop screen still running.

- 4 Dec midday: severity sweep (zero5_sv_*.json, W34, cmd 7, 0 failures): vx uneven 2 / 4 / 6 cm, blocks 5 cm: m26 4.49 /
  2.74 / 2.43 / 2.53; m34 4.81 / 2.88 / 2.48 / 2.56; X6 5.09 / 3.84 / 2.80 / 2.86. qprop screen (zero5_qp_*.json, W34):
  de-trigger only (m34d) blocks10 2.10 (m34 2.06), blk5 2.62, un4 2.97, dash 5.94 (6.12); + drop q0 1.5 k 1.0: 2.15 /
  2.71 / 3.06, dash 5.05 (!); + drop q0 2.0 k 0.8: dash 5.47; m26 + drop: blocks10 7 fails, dash 4.85. => hiding the shake
  signal does NOT release the slow regime (cap learned from other cues); a speed-unaware drop kills the sprint (normal
  sprint Q 2.5-3.5). Flat Qref(v) (qref_flat.py, 14 runs): median 0.3-0.5 below 2.5 m/s, 0.9-1.0 at 3-4, 1.9 at 4.5-5,
  2.6-2.9 at 5-6.5; p90 <= 0.8 / 1.1-1.25 / 2.5 / 3.2-3.6. Codex 254 asked for the m35 plan (rt3s35 teacher, rough rows
  to the teacher, speed-aware proportional rule).

- 4 Dec 13:30-14:00: Codex 254 pre-launch screens (zero5_pl_*.json, W34, 12 seeds): rt3s35 passes the admission gate
  (0 fails; un4c7 3.90 >= 3.2; blk5c7 2.98 >= 2.7); payload pl10 / pl10f / pl10s / pl10u4 v: m26 4.92 / 4.70 / 4.51 / 2.82,
  m34 4.90 / 4.76 / 4.66 / 2.85, rt3s35 4.98 / 4.89 / 4.90 / 3.21 (0 fails all; rt3s35 pl10u4 min gap 247 vs m34 312);
  dash20 W34 m34 19.1 s / rt3s35 19.0; dash0 W28 m34 19.9 / rt3s35 19.1.
- Team lead's proportional shake rule: qref_vhat.py = flat-ground p95 of Q against calib(m22 estimator), teacher family
  <= 1.0 below 2.5 m/s rising to 3.2-3.3 above 5.5 (normal sprint shake is far above qcalm's 1.1-2.0 trigger).
  x6qteach.py X6Q: c' = min(cs, max(2, cs - kq max(0, Q - Qref(v)))) after X6 feedback, raw c > 3. rt3q05 / rt3q10 =
  rt3s35 with X6Q kq 0.5 / 1.0 (kq 0 = rt3s35 exactly). Open loop drop mean: flat 0.00-0.03, uneven 2/4 cm 0.29/0.33,
  blocks 0.83 (kq 1). Closed loop (zero5_qa_ / qb_): blocks10 fails W35/34/33 rt3s35 0/3/5, rt3q05 2/3/3, rt3q10 1/0/1
  (m34 2/4/3, m26 0/4/1), rt3q10 blocks time 46.8/48.4/49.0 s (rt3s35 49.2/49.9/50.6); dash0 unchanged (17.5/17.7/18.0);
  un2/4/6c7 4.93/3.94/2.88, blk5c7 3.22 (rt3s35 4.94/3.90/2.74/2.98), slopes and payload-rough identical. Teacher = rt3q10.
  Mid commands (zero5_mc_*.json): un4c4 / un4c5 / blk5c5 v m34 3.47 / 3.59 / 3.36, rt3s35 3.60 / 3.91 / 2.96, rt3q10
  3.59 / 3.97 / 3.26, 0 fails (teacher 3 % slower than m34 on 5 cm blocks at command 5).
- Training terrain probe on Mars (tprobe.txt, tprobe2.txt): 20 rows x 5 cols of 24 m tiles: obstacles (boxes AND pits,
  +-(2 + 0.5 r) cm), flat, random_rough (+-0.25 r cm noise), a15_uneven (payload course, 6 / 12 / 20 cm bumps),
  d2_slope. Mild candidates: random_rough <= 9, obstacles <= 8; a15 not admissible.
- m35 code: patch_m35.py (env: extras m35_cls from the tile the robot is on now; slope bit, mild bit; unloaded, no push
  recovery), patch_m35b.py (joint_bc: per-transition record, climb = slope tile AND history-min tilt, mild rows cmd > 3,
  logs incl. W9 clipping on climbs), m35_setup.sh. Chain reproduces the live m34 sources byte for byte; teacher parity
  Mars GPU vs laptop 3.8e-6; anchors m26 @6000 verified. Smoke running; Codex 255 review running. No launch without go.
- 4 Dec ~14:00: Codex 255 ran out of quota (resets 15:23) after keeping rt3q10, warning that the box-only screen does not
  establish signed obstacle tiles (pits) or every command > 3, and flagging a tile-lookup issue. Checked: the a15 course
  puts its origin RUNUP_M (20 m) before the course start, so terrain origins are not all tile centres; patch_m35 now uses
  the twist command's current_tiles() grid lookup (the one _flat_tile / e_flat_mask use; same code on Mars). Smoke 2
  passed (SMOKE_EXIT 0): slope share 8-10 %, mild share 18-30 %, tile moved up to 44 %, teacher rows 31-47 % (mild 10-21 %,
  climbs 3-5 %), old-selector-only rows 2-3 %, new-only 0, W9 climb clip 0, c1 0. m35_check.sh / m35_gates.py ready.
  Waiting for the team lead's go (obstacles <= 8 admitted or random_rough only).
- 4 Dec 14:04: m35 LAUNCHED (team lead: "Launch, rough + obstacles"): resume m34 @6399, teacher rt3q10, mild random_rough<=9 + obstacles<=8, cmd>3, 300 it (6400-6699). Restored terrain curriculum mean level 14.8 -> mild rows only ~1.5 % of copy rows (smoke showed 10-20 % from a fresh start); climbs ~4 %. c1 / b1 in m32 / m33 range.
- m35 @6500: laptop motor rules 9/9 PASS (knee 32.9-34.6 %, wheel 20.5-29.4 %), 100 m 17.62-17.72 / 17.78-17.90 / 18.00-18.18 s at W35/34/33, 20 ms dash 19.10 s, no self-contacts. Mars part a: slope15 up 3.52/3.45/3.39 (m34 2.70/2.62/2.54), slope25 2.19/2.15/2.11 (m34 1.60/1.57/1.54), dash0 17.64/17.85/18.09 (m34 17.65/17.85/18.08), blocks10 fails 3/2/3 = 8/36 (m34 9/36; W35 gate <= 2 FAILS), dash W33 gap 281.2 vs m26 285.3 (-4 mm). Parts b-d running.
- 4 Dec 14:28: m35 @6500 full gates: 5 fail (un4c7 2.90 < 3.2, blk5c7 2.58 < 2.7, blocks10 W35 3 > 2, push gap W34 207.6 vs 227.1 and W33 211.1 vs 216.5); everything else passes (slopes +30-37 %, flat = m34, motor 9/9, payload / turn / cmds / brake / 20 ms no new failures). Package runs/m35_6500 + .zip (jit md5 d3b4c409..., deploy = m26 / m34 deploy b3ab10a6; training-written copy differs only in lin_vel_x 4.25). view.ps1: -W (eval_obj4.py with XT_WHEEL_W), models m35 / m34 / m26 / rt3q10; viewer m35 W34 dash 17.80 s, slope15 held 3.49.
- Why rough is slow (team lead: "speed is very slow on anything else except flat"): training DOES command 5.6-7 m/s on 35 % of unloaded obstacle / random_rough robots (XT_D2_OBS_TOP 0.35 since m17a), but since m20b those rows are held to the parent (m26), which carries the distilled qcalm slowdown; m35 gave the teacher only rows <= 9 / 8, where ~3 % of robots stand. Candidate m36: all unloaded rough rows to rt3q10 (screen un8c7 queued after the 6699 check; patch_m36 pin as alternative).
- 4 Dec 14:41: m35 @6600 gates: motor 9/9 (knee W35 up to 35.0 %, borderline), 100 m 17.60/17.82/18.04/19.70 s, slopes kept (3.50/3.43/3.37, 2.14/2.10/2.07), rough unchanged (un4c7 2.97, blk5c7 2.59), blocks10 4/3/7 = 14/36 (worse than 6500's 8/36), push W33 gap 209.5 vs 216.5 (W34 233.1 now ok). Best m35 so far = 6500.
- Team lead: "I dont want the full speed command at 10 cm obstacles or potholes but what we have right now is too slow" -> graded speed. Teacher shake-view option qs added to x6qteach.py (base shown <= qs x Qref(v) shake; proportional drop from the true shake); rt3d10 / rt3d15 / rt3d20 (kq 1.0 / 1.5 / 2.0, qs 1.0) built (rt3q10 rebuilt with qs 0 identical), screen queued on Mars after the un8c7 screen (dscreen.sh).
- 4 Dec ~14:50: team lead's targets: MEAN speed on 10 cm blocks ~3.5, 3.0 if falls, never below 3; mild rough clearly faster than now (no full speed on 10 cm / potholes). m35 final save is model_6698 (not 6699): old check chain stalled; new Mars chain3 (A blocks10 cmd 3/4/5, R un8c7, B rt3d variants, C m35 @6698 gates).
- Screens (W34, 12 seeds, mean m/s / fails): blocks10 at cmd 3 / 4 / 5 / 7: m34 2.09/3, 2.41/4, 2.31/3, 2.06/4; m35@6500 2.11/2, 2.47/1, 2.35/3, 1.99/2; rt3q10 2.05/3, 2.11/2, 2.09/0, 2.08/0 -> ~2.0-2.5 at ANY command. Laptop block logs: no stalls, 76-84 % of time at 1.5-2.5 m/s (a locked rough gait = acts as if commanded ~3, the m17a qcalm floor). un8c7: m26/m34/m35 2.24, rt3q10 2.44 (0 fails). Shake hidden from the base (rt3d10/15/20, qs 1.0): un4c7 3.90/3.69/3.66, un6c7 3.08/2.96/2.77, un8c7 2.58/2.44/2.36 (1-2 fails), blk5c7 3.24/3.09/2.95, blocks10 2.22/2.14/2.03 with 5/5/2 fails -> dead end; rt3q10 stays the teacher.
- Blocks10 history (cmd 7, W34, seeds 0-5): teammate A Robust3 mean 4.70 (4 of 6 FINISH 100 m in 20.6-23.8 s, all 6 with self-contacts, gap 132 mm, 2 falls); teammate B 2.76 (finishes 36-38 s, 2 clean); Helnah 2.21 (4 fails); m17a 2.02 (0 fails). => 3-3.5 m/s on 10 cm blocks is physically reachable with a flying gait; no model of ours does it cleanly; needs a new skill (training), not a threshold.
- 4 Dec ~15:20: gait on 10 cm blocks (laptop physics logs, gait_compare.py, W34 cmd 7, s2 / s4): m35@6500 ROLLS: vx 2.0, airborne 2 %, stride 1.5 Hz, thigh / calf swing 0.6 / 0.6 rad, wheel |w| 27 rad/s (= 2.3 m/s rim), no self-contacts. Robust3 RUNS: vx 3.8-4.7, airborne 36-47 %, stride 3.2 Hz, thigh / calf swing 2.0 / 1.55 rad, 25-27 self-contact steps. => our models stay in the launch / rolling regime on rough ground (never reach the speed where the stride takes over). Codex 256 asked for the m36 design (launch 15:25). patch_m36b.py (rough-row copy weight XT_M36_ROUGH_W) and m36_setup.sh written, compile on the m34 sources.
- 4 Dec 15:18: m35 @6698 (final) gates: only rough speed fails (un4c7 2.99, blk5c7 2.57); blocks10 falls 1/0/3 = 4/36, push gaps 227.4 / 227.4, dash 17.62 / 17.84 / 18.06 / 19.80, slopes 3.54 / 3.48 / 3.42, motor 9/9 (knee <= 34.8 %). Packaged runs/m35_6698 (+zip, jit md5 040c9449...). Viewer m35 = 6698, m35a = 6500.
- Codex 256 (B + curriculum first; screens). Warm entry (30 m flat + 70 m blocks 10 cm): m35@6698 enters at 6.1 m/s, rolls at 1.9-2.0 within 11 m -> mode switch, not launch. Rough-ground speed-estimate bias (rbias.py, RBias = VBias + rb x clip(Q - Qref(v)) x cmd gate; rb 0 == rt3q10 exactly): no stride (rb 2.5: airborne 5 %, thigh 0.6 rad) but faster rolling everywhere rough: rt3r25 un2 5.02 / un4 4.32 / un6 3.69 / un8 3.10 / blk5 3.88 / blocks10 2.42 (12/12 clean) / pl10u4 3.53, dash 17.74, slope 3.68, 0 fails; rt3r40 / r60 a bit faster but 1-2 falls and smaller gaps -> teacher rt3r25.
- Codex 257: go to +100 with rt3r25. m36 LAUNCHED 15:48: resume m35 @6698, teacher rt3r25, MILD all unloaded rough rows, obstacle tiles released (copy x0.002 above cmd 3), rough cohort 3.5-7 m/s, 100 updates (final 6797). Restored curriculum 14.73; released rows 5.4-8 % of copy rows (>= 5 %), teacher rough rows 12-17 %. Gates: m36_check.sh 6797 (+ blk10c4) on Mars, m36_rules.sh 6797 on the laptop, reference blk10c4 for m35 @6698 (ref_m35_6698). Stop / continue rules from Codex 257.
- 4 Dec 16:07: m36 @6797 (obstacles released to PPO, teacher rt3r25): motor 9/9; dash 17.58 / 17.78 / 18.00 / 19.38; slopes 3.59/3.53/3.46, 2.27/2.22/2.18; un4c7 3.61 (m35 2.92), blk5c7 2.97 (2.55), un4c5 3.91, blk5c5 3.50, un6 2.76; blocks10 clean 2.07/2.06/2.03 with falls 4/1/3 (m35 1/0/3) -> Codex 257 STOP; push gap 208.3 / 204.2 vs 227.4 (FAIL). No stride from 100 updates of release.
- Team lead 16:08: "on 10 cm blocks current speed is okay, just minimise the falls". m36a LAUNCHED 16:10: resume m36 @6797, teacher rt3r25 on ALL unloaded rough rows at full weight (no release), 200 updates (6900, final 6996); m36a_check.sh on Mars, m36a_rules.sh on the laptop, waiter_m36a.sh in the terminal tab.
- 4 Dec 16:35: m36a @6900 (parts a+b): mild rough up (un4c7 3.79, un4c5 4.05, un6 2.99, un8 2.43, blk5c7 3.19, blk5c5 3.52, blk10c4 0 falls vs 4), flat 17.58/17.76/17.97, slopes kept, payload / turn / cmds / dash20 no new fails, motor 9/9; blocks10 cmd 7 falls 3/2/2 = 7 vs m35 4. Smaller gaps on rough (un6 230 vs 279, blk5c5 211 vs 254).
- 16:38 AUTOPILOT again (team lead: "give me a good checkpoint without these weaknesses so we can focus on speed"). m36b LAUNCHED = m36a recipe straight from m35 @6698 (no m36 release detour): teacher rt3r25 on all unloaded rough rows full weight, 300 updates (6700 / 6800 / 6900 / 6997). Checks queued after m36a's (m36b_check.sh), laptop rules after m36a 6996 (m36b_rules.sh), waiter_auto.sh in the terminal tab.
- 4 Dec 17:05: 36-seed check (seeds 0-35, blocks10 W35/34/33 + push W34/33; ext_report.py): m35@6698 blocks10 fails 22/108 (sc/fell/unf 3/5/2, 1/2/4, 1/1/3), clean mean 2.09/2.06/2.02, push gap min 215/214; m36a@6900 17/108, 2.17/2.13/2.09, push 215/218. => m35's 4/36 was a lucky draw; m36a@6900 is not worse on blocks or push. Next: teacher rt3r25 + m36a@6996 on 36 seeds; m36b checkpoints too.
- 4 Dec 17:20: 36-seed blocks / push: m36a@6996 14/108 (clean 2.11-2.16, push min 214 / 208); teacher rt3r25 7/84 (2.45-2.50, push 221 / 224); m36b@6800 12-seed 6/36, un4 3.82, blk5 3.21, push 210. m36a@6996 knee 35.0 on W35 s3 (motor FAIL by a hair). Blocks self-contacts = FL / RL wheel-wheel (laptop replay W33 s25). New patch_m36 option XT_M36_OBS_GAP (rough-tile wheel-gap floor). m36c queued: from m36a@6996, teacher rt3r25, obstacle-tile floor 0.20 m (w 2, cmd > 1), push floor 0.218 -> 0.228, 300 updates; checks 7100 / 7200 / 7295 + 36-seed ext; Mars jobs capped (m36b / m36c checks 10, ext 8).
- 4 Dec 17:31: m36c smoke passed (obstacle-tile floor active: below-floor share ~0-0.07 %, push floor 0.228); the chain's own tmux name clashed with the training session (duplicate session) -> training started by hand as claude_m36ctrain at 17:31 (6996 -> 7296); m36_setup.sh now names training sessions claude_<name>_train. m36b@6900: motor 9/9, push / brake pass, 12-seed blocks 8/36.
- 4 Dec 18:00: team lead: knee up to 0.3 over 35 % is fine, pick the best. 108-run blocks10 / push: m36a@6900 17, m36a@6996 14 (push 214 / 208), m36b@6900 17 (207 / 219), m36b@6997 14 (206 / 216), m35@6698 22 (215 / 214), teacher 7/84. Battery side by side (cand_compare.py): m36b@6997 best or tied on nearly everything: 100 m 17.53 / 17.72 / 17.92 / 19.07, un2/4/6/8 4.98 / 4.03 / 3.05 / 2.50, blk5 c7 / c5 3.32 / 3.59, blk10c4 1 fail, slopes 3.48 / 2.17, payload equal; knee W35 35.1-35.3 (accepted). PICKED m36b@6997, packaged runs/m36b_6997 (+zip, jit md5 93a950e3...), viewer m36b. m36c (obstacle-tile gap floor, from m36a@6996) still being checked; replaces it only if better on the same tests.
- 4 Dec 18:15: m36c@7100 108-run blocks 21/108 (worse than m36b 14) -> m36b@6997 stays. 18:35: speed-push plan from m36b merged with Codex 258 -> plans/speed_push_m36b_plan.md (first bet: rear-knee swing relief x rear-thigh stance timing; knee saturates in swing 96-97 %%, rear thighs at limit 4 %% of positive work; target W34 6.6 / 17.3 s; awaiting go).

## 4 Dec evening: GEAR 3 (plans/gear3_final_plan.md; the team lead: flight up to 35-40 % on flat, "lets fkin start")
- Step 0 audit (gap_audit.py, phase_probe.py, g3_phase.py): gate gap = 3D wheel-centre distance (eval_obj4 l.428-431),
  minimum with BOTH same-side wheels in swing (front just lifted ~210 mm behind its hip, rear ~50 mm behind its hip);
  track split blocked by that metric (Robust3 min 140 mm, 71 mm sideways); W damper acts on the wheel JOINT velocity;
  6-frame phase probe median 6 deg. CORRECTION: m36b hind legs only 0.05-0.07 stride behind their diagonal front
  (thigh phase), same-side separation ~0.44 (contact-based 0.31 was rear chatter); report + notes fixed.
- Step 1 trot comparator (Mars zero5, 12 seeds x W33-35 x 0/20 ms): sp2id = m36b exactly; sp2kr (kret A 0.10) peak
  -0.15, 100 m +0.29 s (FAIL); sp2ld (ld 0.2 rt) +-0.01 (null); sp2kl = sp2kr. Trot levers exhausted.
- Step 2/3 rig: g3_takeover.py inside the evaluator (XT_G3; laptop eval_obj4(_sub).py patched, Mars copy rith_g3).
  Pattern = Fourier fit of m36b's targets (g3_extract.py, R2 0.98-0.99). Open-loop takeover at 6.1 m/s holds 6.15-6.17
  mean to 100 m (2 seeds), gap 287-295, pitch -3.7..+0.4, air 10-11 %; hold_c_mid feedback falls. Abrupt lag changes
  all fall within ~1 s (g3_lag1.sh). Mars duty metric (requested torque) reads m36b rear knee 50 % (rt_rules 34-35 %):
  CMA penalty is relative to m36b per joint.
- Step 4: g3_cma.py chain 1 on Mars (tmux claude_gthree, 30 gens x 18, W34 0 ms): A025 B025 A035 A045 B050 A057.
- 4 Dec ~21:00 chain 2 (fixed fall score; 30 gens x 18, W34 0 ms, single seed per candidate) best clean mean: A057 (trot
  timing re-tuned) 6.42, A045 6.26, A035 6.22, A025 6.05; bound family B025 / B050 4.0-4.6 (35 % air, many falls).
  12-seed check at 0 ms (g3_verify.py) vs m36b (peak 6.373, 100 m 17.716, gap 293): A057 6.437 / 17.623 / gap 276,
  A045 6.396 / 17.780 / 268, A035 6.328 / 17.972 / 270 -> all fail "wheels never closer"; 20 ms never took over (v_on 6.1).
- Chain 3 (scored at 0 AND 20 ms, v_on 5.5, gap floor 0:293 / 20:260): A045 best clean single seed 0 ms 6.14 / peak
  6.33 / 17.88 s / gap 304, 20 ms 6.00 / 6.24 / 18.25 s (m36b 20 ms: peak 5.73, 19.06 s): own-clock pattern is far less
  hurt by delay. Stopped after A045 (best +6.209) when the team lead said "use pycma".
- pycma 4.6.0 installed in ~/claude_stab/pylib on Mars (not the shared venv); g3_pycma.py (ask/tell, bounds, same score);
  chain 4 (tmux claude_gfour): p4_A045 warm from c3 mean (sigma 0.3), p4_A035, p4_A057, 60 gens x pop 9 x 0/20 ms.
- 4 Dec ~22:30 chain 4 (pycma) done. 12-seed paired check (g3_verify.py, W34) of the best clean pick per timing, vs m36b
  (zero5_sp_m36b: 0 ms peak 6.373 / 100 m 17.716 / gap 293; 20 ms peak 5.732 / 19.06 s / gap 260):
  p4_A045 (lag 0.45, pick gen 48): 0 ms mean 6.268 peak 6.408 t100 17.745 air 0.19 gap 298, 0 fails; 20 ms mean 6.196
  peak 6.402 t100 18.013 gap 260, 0 fails. -> equal to m36b at 0 ms, +0.67 peak / -1.05 s at 20 ms.
  p4_A057 (trot timing): 0 ms 6.399 / 17.754 / gap 277 (fail); 20 ms 3/12 falls (fail). p4_A035 plateau 5.87 (slow).
  Picks saved Mars obj5/g3/pick_p4_A045.json, pick_p4_A057.json.

## 4 Dec night: REAL ROBOT 5 m/s+ (plans/hw5_real_robot_plan.md; Claude + Codex 260); the team lead: "Yes, start step 1"
- Step 1 command map of m36b @6997 (hw1_map.py, Mars, obj5/hw1/map1.jsonl; 576 dashes, commands 5-6.5 + 7, W 33-35,
  0 / 20 ms, 12 seeds): 0 failures anywhere; lateral <= 0.18 m; gap >= 257 mm (20 ms) / >= 288 (0 ms).
  Middle-50 m mean (0 / 20 ms, W 33-35): cmd 5.0 4.76-4.80 / 4.72-4.76; 5.25 4.93-4.96 / 4.89-4.93; 5.5 5.12-5.16 /
  5.06-5.07; 5.75 5.34-5.42 / 5.23-5.24; 6.0 5.61-5.69 / 5.40-5.41; 7 6.16-6.29 / 5.55-5.66.
  Duty (Mars requested-torque metric, reads higher than rt_rules): up to 5.5 the worst joint is the rear WHEEL 21-28 %
  (knee <= 33 % only at 20 ms); from 5.75 the rear knee takes over: cruise 34-45 % at 5.75, 40-51 % at 6.0, 55-59 % at 7.
  => m36b rolls on its wheels to ~5.2-5.3 m/s and needs the legs above that. Lowest command passing the E gate
  (mid-50 >= 5.2, splits >= 5.0) at both delays and all W: 5.75 (margin 0.03-0.04 at 20 ms); 6.0 gives 0.2.

## 5 Dec — sim2real autopilot (the team lead asleep ~05:10; plan plans/sim2real_gap_plan.md, Codex 262/263; deadline 6 Dec 23:00)
- 05:00 Phase 0: final.pt = checkpoints/66_m36b/model_6997_jit.pt (md5 93a950e3); all 14 shared actor tensors equal the
  training checkpoint; export mirror-averages exactly like training (estimator.py forward); wheel feed-forward 0 (inactive).
  Package deploy.yaml lin_vel_x 7.0 (training-written yaml 4.25 = training command range). Evaluator vs training sim:
  objective-1 table (closed-loop speeds agree within 0.02 m/s except the top sprint). Hashes: obj5/day1/frozen_hashes.txt.
- 05:03 Timing fixture (obj5/day1/patch_ages.py on rith_hw eval_obj4: target birth step, tgt_age_ms, tick_miss,
  XT_TICKMISS_AT scripted misses): ages correct (single miss 40 ms, double 60 ms, 2 % random = 15 misses / dash).
  One 6->20 ms jump for 200 ms: gap 300 -> 173 mm (seed 0, cmd 7); double miss: 192 mm.
- 05:06 patch_overspeed.py on rith_hw _actuator.py (symlink replaced by own copy): XT_OVERSPEED="alpha[;names]" braking
  floor above no-load (knee s 10.76 N m per rad/s, cap 77.4). Unit-checked.
- 05:08 Screen A launched (Mars tmux d1scrA, obj5/hw2/d1A.jsonl): 22 factors x cmd 6.5 / 7.0 x dash/push/brake/un4 x 12
  seeds at W 34 (scripted events at stride phase 6 s + 0.021 x seed).
- 05:19 m37a LAUNCHED (Mars GPU, tmux claude_m37a_train): obj5/day1/patch_m37.py + m37_setup.sh, from m36b @6997 with
  m36b's recipe, LR 1e-5, 300 updates, saves every 50 (7000, 7050, ... 7297). Missed ticks 15 % envs (p U(0,0.06),
  repeat 0.3), kp x0.9-1.25 / kd x0.8-1.2 (+-5 %) 15 %, overspeed floor alpha 0.3-1.0 15 %; perturbed rows -> drift copy
  mask (x0.1). Smoke 0 errors. Screen-A eval processes reniced to +15 so training runs ~9 s/update.
- Screen A early (cmd 6.5): nominal 0/48; miss2 (double miss at cruise) dash 3 push 3 brake 3 un4 1; drift100 dash 1
  push 1; tick2 dash 1; jump / miss1 / lat6 0.
- Codex 264 (sol): keep m37a; m37c control (same, switches empty) in the next GPU slot; strict paired rules (nominal
  mid-50 loss <= 0.10 median / 0.20 max, no new hard failures, >= 3 parent-only miss2 failures rescued); scoring fixes
  applied to hw2_sweep.py (first forward crossing, brake must actually stop) and patch_overspeed.py (sag-matched w0 / s);
  holdout 60 fresh seeds per cell, decision 6.5 vs 7 rules in collab/264_codex_reply.md.
- 05:30 BUG found + fixed: rith_hw eval_obj4 loaded the SHARED rith/scripts/_actuator.py (sim2sim symlink inserts its
  resolved dir first), so XT_OVERSPEED had no effect: Screen-A rows osf05 / osf1 / osf1rk / osf1lat6 / real / realsag at
  cmd 6.5 (and any cmd-7 rows run before 05:30) are INVALID -> rerun after Screen A (A2). Fix: eval_obj4 imports its own
  _actuator first. Check: seed 0 cmd 6.5 60 m, osf1 holds RL knee to 13.3 rad/s (21.4 without) and takes 0.34 s longer.
- Screen A cmd 6.5 valid rows: nominal 0/48 (mid-50 6.17); miss2 3/3/3/1 of 12; drift100 1/1/0/0; tick2 1/0/0/0;
  miss2brk 1/1/0; kp1.1kd0.8 un4 1; kp1.2kd1.2 brake 2 (pitch 70 deg); weakbatt 0 failures but mid-50 5.15.
- 05:31 Queued on Mars: chain1 (after Screen A): d1B = m36b rescored with the fixed scoring on nominal, miss2, tick2,
  drift100, kp1.2, kp1.2kd1.2, osf1lat6, real, realsag, weakbatt, osf05, osf1, osf1rk (12 seeds, cmd 6.5 / 7, 4 tasks),
  then m37a @7100 / 7200 / 7297 on the same 10 core factors (paired). GPU queue: m37c control (switches empty, same
  recipe / LR / 300 updates) starts when m37a ends.
- 05:43 Screen A done (old scoring; cmd-6.5 osf/real rows invalid, cmd-7 osf/real valid). cmd 7 failures d/p/b/u of 12:
  drift100 6/4/3/1, jump 4/4/4/1, miss2 3/3/3/1, miss2push 4/2/0/0, miss2brk 4/4/0/0, kp1.2 2/3/3/0 (pitch 71),
  kp1.15 0/2/0/0, kp1.2kd1.2 0/1/2/0, real 0/1/0/2 (pitch 28), tick2 / miss1 / lat6 / osf* / weakbatt / realsag 0.
  Held speed (mid-50) cmd 7: nominal 6.23, osf1 5.94 (real braking above no-load costs ~0.3 m/s), weakbatt 5.15,
  realsag 5.55. cmd 6.5: nominal 6.17, miss2 3/3/3/1, drift100 1/1/0/0, kp1.2kd1.2 brake 2.
- 06:06 d1B (m36b, fixed scoring, 1248 runs) done: cmd 6.5 nominal 6.16, osf1 5.90 (0 fail), osf1lat6 5.86, real 6.03
  (dash 1), realsag 5.54, miss2 3/3/3/1, drift100 1/1/0/0, kp1.2kd1.2 brake 2; cmd 7 as Screen A (drift100 6/4/3/1, kp1.2
  2/3/3/0, miss2 3/3/3/1, real push 1 un4 2), osf1 5.94, realsag 5.55.
- 06:08 Mars unattended-upgrade replaced the NVIDIA userspace driver (580.178 -> 580.196) under the loaded 580.178
  kernel module: nvidia-smi "Driver/library version mismatch"; NEW CUDA processes will fail until a reboot (admin /
  team lead; other users on the machine, not touched). m37a (already running) continues. m37c queue cancelled.
- 06:15 m37a finished (TRAIN_EXIT 0; last checkpoint 7296, not 7297 -> chain's 7297 step replaced by chk7296.sh).
- 06:23 m37a @7100 paired vs m36b (d1B): not better. cmd 6.5 miss2 3/3/3/0 (m36b 3/3/3/1), kp1.2 1/1/3/0 (m36b 0),
  real 0 (m36b dash 1); cmd 7 miss2 2/2/2/0 (3/3/3/1), kp1.2 6/2/4/0 (2/3/3/0), kp1.2kd1.2 0 (0/1/2/0), realsag 2/1/0/0
  (0). Nominal held 6.16 / 6.21 (6.16 / 6.23).
- Failure anatomy (d1B + m37a_7100): miss2 / drift100 / kp1.2 failures are almost all SELF-CONTACT (same-side front/rear
  wheel centres reach ~152-162 mm; wheels touch below ~172 mm) at the event time; dash/push/brake fail together for the
  same seeds (same stride phase). Nominal cruise worst gap 206-212 mm -> ~35-40 mm margin; a 60 ms hold eats ~50 mm.
- 06:24 Wrapper test (no training): m36b + rear-thigh offsets +0.06 / +0.10 / +0.15 rad, and front -0.05 / rear +0.05
  (obj5/pk/m36b_jo*, m36b_jf; tmux claude_jt; hw2/jt_*.jsonl): nominal + miss2, dash + un4, cmd 6.5 / 7, 12 seeds.
- 06:46 m37a REJECTED (Codex 264/265 stop rule): @7200 worse than m36b (cmd 7 drift100 8/7/5/1 vs 6/4/3/1, tick2 2/2/0/3
  vs 0, kp1.2 3/2/2/0; cmd 6.5 miss2 4/4/4/0). 7296 check cancelled. m37c never ran (Mars GPU dead).
- Offset scan (wrapper, nominal + miss2, dash + un4, 12 seeds): +0.06: 6.5 miss2 dash 1, 7 miss2 0; held 6.10 / 6.12.
  +0.10: miss2 0 / 0; held 6.03 / 6.03. +0.15: miss2 0 / 0; held 5.95 / 5.95 (too slow).
- Codex 265: route (a) = fold the offset into m36b's last-layer bias as a documented post-training export stage;
  qualify 6.5 first; favour +0.08 if it passes with less pace loss than +0.10; laptop GPU only as a challenger.
- 06:45 Folded artifacts obj5/pk/m36b_fo06 / fo08 / fo10 (day1/fold_offset.py; mlp.6.bias ch 9 / 13 += off / 0.25;
  folded vs wrapper max |diff| 4.8e-7; checkpoint final_weights.pt folded too); uploaded to Mars ckpt/pkg_m36b_fo*.
  Laptop GPU: 4096 envs fit (5.85 / 6.1 GB) but 85 s / update (Mars 9 s) -> only a short challenger is possible.
- 07:14 +0.10 rear-thigh offset, full battery (hw2/jf_m36b_jo10, 1056 runs): fixes timing: cmd 6.5 drift100 0, jump 0,
  miss2 0, tick2 0, real 0; cmd 7 drift100 1/2/0/0 (m36b 6/4/3/1), jump 0 (4/4/4/1), miss2 0, real 0. BUT kp1.2 6.5
  10/11/5/1, 7 12/12/11/0 and kp1.2kd1.2 6/1/0/0, 12/8/3/0 = rear calf hits its own hip (RR / RL_calf_collision3 | hip;
  m36b at kp1.2 seed 0: none). Speed: nominal held 6.03 / 6.03, realsag 5.28 / 5.29, weakbatt 4.91, osf1lat6 5.73.
  => +0.10 fails the gate (new hard failure mode under stiff gains). Rear offset trades wheel gap for calf-hip room.
- 07:16 Front-thigh-forward screen (wrappers f04 = front -0.04, f07 = -0.07, f04r04 = front -0.04 + rear +0.04;
  hw2/fr_*; nominal, miss2, kp1.2, drift100, dash, both cmds). +0.08 / +0.06 full batteries running (hw2/jfp_*).
- 07:20-07:30 Front-thigh-forward offsets (dash screens, 12 seeds): f04 (front thighs -0.04 rad): cmd 7 nominal held
  6.10, gap 316 mm, pitch 4.1, drift100 0/12 (m36b 6), miss2 0 (3), kp1.2 1/12 (2); cmd 6.5 held only 5.78 (gait
  changes). f07: 0 failures everywhere but held 5.93 @7, 5.44 @6.5. +0.08 rear full battery: same calf-hip failures
  under kp1.2 (10/8/6/0, 12/12/9/0) -> rear offsets dropped (+0.06 battery cancelled). Running: ff_m36b_f04 full
  battery (11 factors x 4 tasks x 2 cmds), fr_m36b_f03 dash screen, zero5 skills sk_f04 (W34, seeds 0-11).
- 07:58 Codex 266: route (a) = m36b + folded constant front-thigh offset -0.04 rad ("ff04") at declared max 7.0; qualify
  the exact package on fresh seeds; g04 / laptop distillation only as challenger. Correction: the m36b failing cells I
  listed sum to 51 episodes (not ~33); f04 had 3 in the same 528 runs at cmd 7.
- 07:59 ff04 package (obj5/pk/m36b_ff04: final.pt md5 e694da1e, final_weights.pt 3c37e5e7; mlp.6.bias ch 1 / 5 -= 0.16;
  folded vs wrapper <= 4.8e-7 on dash / mirrored / low-command / x3 inputs; deploy.yaml unchanged, lin_vel_x 7.0).
- 08:00 QUALIFICATION running (Mars tmux claude_qual, obj5/day1/qual.sh): cmd 7, fresh seeds 10000-10059: W34 nominal /
  kp1.2 / realsag / miss2 x 4 tasks; W33+35 same; W34 drift100 / jump / kp1.2kd1.2 / real / tick2 / osf1lat6 /
  weakbatt / lat6 x 4 tasks; miss2push / miss2brk; m36b nominal parity; zero5 skills seeds 11000-11029 (ff04 + m36b).
- 08:04 Command sweep (the team lead's eval_policy_dhav1w, W34, measured + mirrored, 10 s): vx_mean m36b / ff04 at cmd 3 / 4 /
  5 / 6 / 6.5 / 7 = 2.90 / 4.05 / 4.78 / 5.59 / 5.99 / 6.01 vs 2.72 / 3.75 / 4.42 / 5.15 / 5.66 / 5.88 -> constant offset
  costs 0.3-0.45 m/s tracking at cmd 4-6 (hidden-eval sweep relevant). Deadline is 6 Dec 23:00 (today is 5 Dec), so the
  gated version is worth a try: m38 = self-distillation from m36b with teacher g04 (front -0.04 gated by command 5.0 ->
  6.5), m36b recipe, LR 1e-5, 100 updates, saves every 25, LAPTOP GPU (D:\inter iit\m38work, 85 s / update), started 08:05.
- 08:14 Laptop m38 killed by a tool-server restart (exit 4); relaunched 09:02 detached; 09:08 team lead rebooted Mars
  (ssh -t ... sudo reboot): GPU back (driver 580.196). 09:10 m38 moved to Mars (obj5/day1/m38_setup.sh: m36b recipe,
  teacher g04 = checkpoints/teachers/g04_for_m38.pt md5 8d10c0ff, LR 1e-5, 300 updates, saves / 50; ~6.2 s / update);
  laptop copy stopped. The reboot interrupted qual.sh in block C: qA (960) + qB (1920) kept; qC..qE, qP, skills re-queued
  (qual2.sh, nice 5), then qpar.sh (m36b fresh seeds miss2 / kp1.2 / drift100 / jump). m38chk.sh queued after training.
- Fresh-seed qualification so far (ff04, cmd 7, 60 seeds / cell): nominal W33/34/35 0 failures (720 runs); realsag 0;
  kp1.2 W34 3/7/3/0, W33+35 9/14/8/4 of 120; miss2 W34 4/4/4/0, W33+35 5/5/5/1 of 120; held nominal 6.10, realsag 5.46.
  -> not clean on fresh seeds; paired m36b fresh rows queued for the comparison.
- 09:30-09:45 m39 queued (obj5/day1/m39_setup.sh, after m38): m38 recipe + XT_M37_MOTOR "0.35,0.8,1.0,0.85,1.0" (leg
  torque / no-load speed scale per env; m36b trained with exact_frac 1.0 = nominal motor only) + XT_M37_OS "0.2,0.3,1.0";
  smoke first. Phase 1 completion: patch_imu.py (XT_IMU roll,pitch,tau: mount tilt + attitude-filter lag on the policy's
  gyro / gravity inputs) + hw2 factors imu_p2 / imu_pm2 / imu_r2 / imu_lp10 / imu_lp20 / imu_mix / ramp1 and joystick
  cells yawhi / lathi / relaunch; p1.sh queued for m36b + ff04. Skills block moved to the LAPTOP CPU (team lead's idea;
  i5-13420H, 8 jobs, ~13 runs / min): rith_slope copied to obj5/rith_slope_local, zero5 qsL_ff04 / qsL_m36b seeds
  11000-11029; Mars qual2 stops before its zero5 step (cut_skills.sh). m38 slowed to 8-16 s / update by the CPU load.
- 12:45 RESULTS. Fresh seeds 10000-10059, cmd 7, W34, 60 / cell (d / p / b / u): m36b vs ff04 (same seeds):
  drift100 34/26/13/8 vs 0/0/0/4; kp1.2 23/18/10/1 vs 3/7/3/0; jump 18/18/18/2 vs 0; miss2 11/11/11/1 vs 4/4/4/0
  (223 vs 29 failures). ff04 also: nominal 0 (W33/34/35, 720 runs), realsag 0, lat6 0, osf1lat6 0, real 0, weakbatt 0,
  tick2 2/2/0/0, kp1.2kd1.2 1/2/2/1, miss2push 7/60, miss2brk 0/60; held nominal 6.10 (m36b 6.23), realsag 5.46,
  weakbatt 5.05. Skills fresh 11000-11029 (laptop): drift20 m36b 17/30 vs ff04 0/30; blocks10 6/30 both; rest 0.
  Phase 1: IMU tilt / lag / mix and ramp: 0 failures both; stale 20 ms un4 m36b 6/12 vs ff04 1/12; joystick cells
  under drift100: m36b 11/36 vs ff04 0/36, nominal / 6 ms 0 both.
  m38 @7296 (dev seeds): cmd 7 like ff04 (miss2 0, jump 0, drift100 un4 1, kp1.2 2/3/1/0, tick2 1/1/0/0, kp1.2kd1.2
  brake 2); held 6.10; tracking cmd 1-5 = m36b (0.97 / 2.01 / 2.93 / 4.05 / 4.74), cmd 6 5.30 (m36b 5.59, ff04 5.15);
  skills: blocks10 2/12, slope15 3.23 (m36b 3.48). m39 trained (exit 0); m39chk running; m38 fresh qualification
  (qual_m38.sh) + laptop skills qsL_m38 running.
- 13:55 Results: risk battery (jfric02/05, imuacc +-, hz45/50s/55; 12 seeds x 4 tasks, cmd 7): m36b 1 failure (hz45 un4,
  wheel gap 169), ff04 0, m38 0; joint friction 0.5 N m costs ~0.35 m/s held on all three. qA_m38 (fresh, 60/cell):
  drift100 6, kp1.2 30 (flips), tick2 9, jump 0, miss2 9, kp1.2kd1.2 13, realsag 0. m39 rejected (dev cmd 7 ~15 fails).
  Laptop skills m38: drift20 0/30, blocks10 8/30, cmd5 4.74, slope15 3.22.
- 13:58 the team lead: ff04 cannot be the submission (hand-edited, not trained). Approved m40 = learned student of ff04
  (constant offset, all commands), m38 recipe, from m36b @6997, 300 upd, LR 1e-5; m40k queued after it (+ gain spread
  20 % envs, kp x1.0-1.25, kd x0.9-1.2). Smoke 0 errors. day1/m40chk.sh armed for both (dev cmd 7, sweep, skills).

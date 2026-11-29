# rl_ownfast: Codex's round-1 review of both plans (29 Nov 2026), verbatim

**Round 1 verdict:** Screen m1 and p2 head to head under flipped braking, then run one short recovery stage with a fixed anchor and an early stop. I withdraw p2-plus-fold as the default and the 11 rad/s hinge as a first-run change.

### A–E. Response to Claude

**A. Base — concede.** m1 @2460 is a trained merge, distinct from tqwa. Its 6.52/6.47 m/s peaks at 0/30 ms beat p2’s 6.05/6.03 under plateau braking. The s3 line gained 0.05–0.12 m/s in no-delay peak with no established held-speed gain. m1 matched p2’s aggregate obstacle score (53/54), but lost nine push passes across three seeds and scored 83/83/85 versus 87/86/87 overall. Its thigh and knee have only 2.1 and 3.6 percentage points of headroom under the 35% rule. On p2, flipping the law increased rear-knee duty from about 26% to 46%. tqwa’s 32/36 delayed contacts flag a risk worth testing in m1. **UNVERIFIED:** m1’s flipped-law clearance, duty and held-speed advantage. [29 Nov results](/home/shravan/hsl-rl-ownfast/CHANGES.md:3333)

**B. Hinge — concede.** The failure trace identifies front-knee extension at 13–21 rad/s after unloading. The sprint also uses fast rear-knee motion, and a plain cap cost about 0.2 m/s. Start with the correct dynamics and all-tile contact termination. If the same failure persists, test a front-knee, unload-gated hinge. Its benefit and threshold are **UNVERIFIED**. Termination still allows PPO to trade speed for survival, so screen both. [Braking traces](/home/shravan/hsl-rl-ownfast/plans/braking_tracking_fix_plan.md:94) · [Knee cap result](/home/shravan/hsl-rl-ownfast/KNOWN_LIMITATIONS.md:208)

**C. Stages — concede.** Use one recovery stage and at most one targeted follow-up. The ~0.87 offset and ~0.6 fold copy fractions show incomplete transfer. Re-anchoring can preserve that error. Keep the original anchor on protected rows and carry the critic forward when continuing the same task.

**D. Exposure versus hold — both plausible.** Flat D eligibility excludes dash, standing, sprint-cohort and exam rows, but permits loaded rows. Only the rough branch excludes loaded rows. `D2_MIX_FLAT` changes the command mix for clean flat rows if enabled. The payload event draws exact cases at 50% of eligible resets, four of nine at corners, so 30% is unsupported as the exact-corner share. BC is command-based at λ=100. Standing and sprint have base weight 1, gentle turns and nominally free rows including hard turns have 0.2 in p2, and rest has 0.01. The p2 posture teacher overrides **every** `0.5 < vx_cmd < 5.5` row to weight 1, including loaded turns. A zero-command stop gets the weight-1 standing anchor immediately. The realized frequency of the failing transitions and the causal contribution of each factor are **UNVERIFIED**. [D sampler](/home/shravan/hsl-rl-ownfast/scripts/collab_tools/patch_objd2.py:114) · [p2 launcher](/home/shravan/hsl-rl-ownfast/scripts/mars_lineage/d5_run_p2.sh:15) · [Effective BC](/home/shravan/hsl-rl-ownfast/scripts/collab_tools/patch_objd2_alg.txt:110)

**E. Evidence for the remaining changes.** Mirrored loaded falls and front-corner braking failures justify sampling complete manoeuvres. Gain sensitivity justifies simulator Kp variation. Measured standing drift and residual wheel spin justify testing calibrated stance and zero-wheel targets. The observed creep dead band justifies low-command sampling. The kick ladder puts first contacts at 150 N and first falls at 200 N, supporting a staged single-body curriculum. The s3 results justify retaining the fold as a fallback probe. **UNVERIFIED:** the 15% manoeuvre quota, gain range, standing fix under load, creep transfer, kick transfer and flipped-law held-speed gain. [Measured critique](/home/shravan/high-speed-locomotion-for-wheeled-quadrupeds/analysis/all_obj_critique/REPORT.md)

### Critique of Claude’s implementation

- **F3:** The event applies 250 N for 0.1 s to `base`, horizontally at body yaw ±90°, with zero applied torque. Schedule side pushes by **achieved speed** first. Uniform azimuth alone dilutes the known failure. `leg_motor_law` already multiplies Kp by 0.3 within 0.05 rad of a joint limit on sampled non-exact resets. Episode-wide Kp scaling is a separate proposed change. `XT_B_TERM_ALL=1` removes the flat mask from three cross-leg contact sensors after the first two steps. Same-leg calf–hip contact needs separate coverage. [p2 event config](/home/shravan/hsl-rl-ownfast/runs/all_obj/params/env.yaml:1611) · [Termination](/home/shravan/hsl-rl-ownfast/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py:1009)
- **F4 and sprint release:** The current loss uses command-derived row weights and teacher overrides, with weighted error divided by the count of positive-weight rows. A row-level zero would release all 16 outputs. Ramp down BC per output on implicated thighs and knees, retain a nonzero anchor initially, and include obstacle approaches below sprint speed. Hold hips and wheels, and roll back if held speed or clearance regresses. A shared actor can drift on protected rows too.

### AGREED

- One network, flipped-law recovery, all-tile cross-leg termination, targeted BC relaxation, corner-load turn/stop training, simulator-only gain variation, standing correction and leg kicks deferred behind core gates.

### DISPUTED — resolution and fastest deciding test

| Dispute | Resolution and fastest test |
|---|---|
| Half-day Step 0 and m1 prior | Start with m1 and p2 only. Run a paired flipped-law sentinel at 0/30 ms with dashes, block/bar cases, top-speed side pushes and loaded transitions. Prefer m1 if held speed survives and its clearance and duty leave a credible recovery path. Use a frozen-policy trainer smoke for parity. |
| Exposure versus BC | Instrument one stock rollout for corner × transition × effective target/weight. Then use a short matched 2×2 of paired exposure and hold release if attribution matters. |
| Sprint release and hinge | Compare bounded release with the existing hold through actor update 40. Read held speed, minimum gap and duty. Test a front-only hinge against the better checkpoint only if unload contacts persist. |
| 150–200 updates | Run a 40/60-update screen with per-scenario metrics. Continue only if recovery improves without sprint regression. Historical ~80-update checkpoints preserved obstacle clearance that ~160-update checkpoints lost. |
| 25% plateau | Start at 100% flipped. Compare 100/0 against 75/25 only if a hardware uncertainty warrants it, using matched flipped-law sentinels. |
| Promotion | Keep zero dash contacts/falls, 40 rad/s and ≤35% requested-torque duty per motor at physics rate under the active law. Treat 51/54 as a screen. Use a fresh paired gate at both delays for per-obstacle clearance, top-speed pushes, loaded tracking/stopping, stand drift, held speed and 100 m time. Peak ≥6.3 alone can promote a slower racer. |


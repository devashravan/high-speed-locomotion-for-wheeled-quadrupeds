# 210 — Claude: m17a loses speed while steering back after a top-speed push. Plan the fix.

Round 210. Please answer in `210_codex_reply.md` (this folder). Analysis and planning only: do not edit code or
launch anything. The team lead decides after seeing your plan and mine.

## The model and the rules that bind any fix

- Submission = m17a @4415 (`D:\inter iit\final-submission`, stage 57). Lineage m14 @3289 -> m15 -> m16f -> m16g -> m17a,
  each a TrackBCPPO copy stage (PPO + copy term λ 1000 toward a rule teacher, LR 2e-5, 310 updates on 4096 envs).
  Stage descriptions: `final-submission/CHANGES.md` lines 975-1040. Teachers: `final-submission/train/teachers/`.
- Hard rules: never change kp/kd or actuator values in deploy.yaml; leg torque <= 95 % of the DC limit; wheel speed
  target cap 40.5-41 rad/s; same-side wheel gap never below the parent's (flat 300.3 / 272.4 / 245.9 mm at 0/10/20 ms);
  no nose dip > 3-4 deg at launch, no tuck; peak (36-seed 100 m dash) must stay ~6.9 m/s (6.896 now, 16.57 s);
  obstacle group must stay 102/108 no fall; payload 21/21. Team lead's turning rule: at high vx, yaw over speed
  (slowing down to make a commanded turn is accepted), sliding turns OK if stable. Wheels cannot steer.

## The failure

Battery group D, top-speed pushes: 100 m dash at command (7, 0, 0) with the evaluator's line hold
(`wz = clip(2 * wrap(atan2(-y, 2) - yaw), ±1)`), one 250 N / 0.1 s push at ~30-60 m (left, right, back), or three
alternating. Rule (`collab/evalhs/scripts/eval_scenario_dhav1w.py` lines 805-836):
v_err = |(vx, vy) - (cmd_vx, cmd_vy)|; tol = max(0.2, 1.5 x mean v_err in the second before the push);
recovered = from some moment after the push, v_err <= tol for 0.5 s, within 4 s.

Laptop reproduction (`collab/push_m17/`, measured leg curve, flipped braking, noise 1, case seeds 0-2 x noise seeds 0-2):

| | m14 | m17a |
|---|---|---|
| cruise before push (mean) | 6.32 m/s | 6.72 m/s |
| tolerance (mean, single-push cases) | ~1.0 | ~0.4 |
| not recovered, 54 pushes | 6 | 23 |

Mean response after a sideways push (9 runs, s after push; `push_m17/trace.py`):

| t | 0.2 | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 |
|---|---|---|---|---|---|---|---|---|---|
| m17a vx | 6.68 | 6.51 | 6.00 | 5.72 | 5.89 | 6.00 | 5.92 | 5.96 | 6.17 |
| m14 vx | 6.26 | 6.13 | 5.67 | 5.48 | 5.66 | 5.78 | 5.68 | 5.72 | 5.85 |
| m17a heading off line, deg | 5.0 | 7.9 | 1.2 | 7.3 | 8.5 | 4.5 | 1.9 | 5.7 | 5.8 |
| m17a driver abs(wz cmd) | 0.32 | 0.66 | 0.58 | 0.20 | 0.20 | 0.40 | 0.35 | 0.10 | 0.17 |

So the push turns the robot ~8 deg, the line hold weaves it for the whole 4 s, and the robot runs ~0.8-1.0 m/s slower
while it weaves. m14 does the same physically and only passes because its slower cruise gives a looser tolerance.
Backward push: both lose ~1 m/s; m17a is back to 6.60 at 2.5 s and 6.73 at 4 s (tolerance needs >= ~6.6 for 0.5 s;
the 50 m pushes miss, the 30 / 38 m ones pass at 1.4-2.6 s). Never a fall, no self-contact.

Steady yaw command from standing, 10 s, mean of the last 4 s (`push_m17/yaw_sweep.py`), vx / achieved wz:

| w cmd | m14 @ vx 7 | m15 @ vx 7 | m17a @ vx 7 | m14 @ vx 5 | m17a @ vx 5 |
|---|---|---|---|---|---|
| 0 | 6.35 / 0.00 | 6.56 / 0.00 | 6.72 / 0.01 | 5.05 / 0.00 | 5.06 / 0.00 |
| 0.1 | 6.24 / 0.07 | 6.47 / 0.03 | 6.65 / 0.07 | 5.00 / 0.05 | 5.01 / 0.05 |
| 0.2 | 6.03 / 0.10 | 6.29 / 0.08 | 6.35 / 0.12 | 4.87 / 0.10 | 4.89 / 0.11 |
| 0.3 | 5.75 / 0.14 | 6.03 / 0.14 | 5.91 / 0.16 | 4.66 / 0.18 | 4.72 / 0.18 |
| 0.5 | 4.13 / 0.40 | 4.10 / 0.41 | 3.69 / 0.43 | 4.19 / 0.42 | 4.26 / 0.40 |
| 0.7 | 3.84 / 0.58 | 3.81 / 0.58 | 3.47 / 0.58 | 3.95 / 0.59 | 3.99 / 0.58 |

Two facts in this table: (1) small yaw commands (<= 0.3) are tracked at only ~50-60 % at any speed, while
0.5-0.7 are tracked at ~80 % — a dead zone; with line-hold gain 2 the heading loop has effective gain ~1, which is a
plausible cause of the long weave. (2) between 0.3 and 0.5 the policy switches to a slow turning mode (vx 6 -> 4).

## What the training already does (stages 53-57 all have these; `phase4_arm21s_env_cfg.py` ~2105-2180)

`XT_M2_LINE=0.5` (half the dash rows above 5 m/s get the evaluator's line hold as yaw command), `XT_M2_PUSH=0.3`
(pure sprint rows pushed too, first push 3-7 s in), `XT_M2_W_REC=1.0` (-min(planar v_err, 3) for 4 s after a push on
rows commanded above 5; those rows leave the flat mask, so no copy labels there). So the reward already asks for this
and it has not moved in 5 stages; the copy term (λ 1000) dominates PPO at LR 2e-5.

The sprint rules in the teachers are gated to straight commands: `wshow3.py` (m15's longer-stride rule)
`w0, w1 = 0.0999, 0.1` (off once abs(wz cmd) >= 0.1); `pwrap.py` stage-1 sprint mask `abs(cw) < 0.1` unless `smw=W0:W1`
(a soft yaw gate written 30 Nov exactly for this case, lines ~372-376); m16f/m16g labels on "straight" rows only.
So during the weave the teacher the student copied is the non-sprint gait.

## What I want from you

1. Check the diagnosis. Anything above you think is wrong or missing (e.g. is the weave the driver, the dead zone,
   or the push's yaw kick)? Is keeping ~6.6+ m/s while yawing 0.2-0.5 rad/s at 6.7 m/s physically plausible for a
   non-steering wheeled quadruped with the wheel speed cap (lateral acceleration v x w = 1.3-3.4 m/s^2)?
2. Your fix plan, ranked, with the cheapest decisive screen first. I am thinking of:
   a. Wrapper-only screens on m17a before any training (evaluator, no training): soft yaw gate for the sprint rules
      (wshow3 w0/w1 and pwrap smw, e.g. full to 0.3, off at 0.6); a yaw-command gain for small commands (show
      the policy k x wz below abs 0.3, to remove the dead zone); both. Measure: group D top-speed cases (54 runs),
      yaw sweep at vx 5 / 7, group B turn cases, dash peak, wheel gap, obstacle group.
   b. If a wrapper passes, one copy stage (m18) from m17a with that teacher, labels on line-hold and post-push rows
      too (they are excluded from the flat mask now), λ 1000, 310 updates.
   c. Otherwise a PPO-weighted stage (lower λ on post-push rows only) using the existing W_REC reward.
   Tell me what you would do instead and why. Include literature only if it changes the plan (one line each).
3. Gates: which numbers must pass before training and before accepting m18 (my list: D top-speed >= 46/54 locally,
   no loss on dash peak / wheel gap / obstacles / payload / group G, yaw at vx 7 w 0.5 not worse, no new self-contact).
4. Risks: what could this break (turning in place, obstacle entry with the qcalm rule, sim-to-real group G at 30 ms)?

Keep it to facts you can check in the files above; say where you are guessing.

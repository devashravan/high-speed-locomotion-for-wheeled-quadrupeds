# Fix plan: flipped braking curve + command tracking (28 Nov 2026, night)

Base: p2 @2160. Nothing here is trained yet. This is the outcome of three argued rounds between Claude and GPT (Codex,
astra, high effort): `collab/175_codex_reply.md`, `176_codex_reply.md`; round 3 (`collab/tools/codex_177.sh`) was cut
off when Codex hit its usage limit (resets 01:14 on 29 Nov), so clauses S1-S7 below carry GPT's positions up to
round 2 and are not yet signed clause by clause.

## 1. The problem, in measurements

Review meet: "For braking, flip the existing curve for now." Until tonight every evaluation and every training run let
the leg motors brake at the 38.71 N m plateau at any speed. With braking limited by the driving curve instead
(zero torque past 24.3 rad/s at the motor, 12.2 rad/s at the knee), p2 @2160 gives:

| | plateau braking | flipped braking |
|---|---|---|
| Battery, three seeds | 87 / 86 / 87 | 77 / 80 / 77 |
| Obstacle cases passed (of 18) | 18 / 17 / 18 | 8 / 12 / 9 |
| Obstacle cases with self-contact | 0 / 0 / 0 | 9 / 6 / 9 |
| Dash, 30 ms delay: runs with a self-collision | 0 of 12 | 5 of 12 |
| Dash, 30 ms delay: closest same-side wheel distance | 212.4 mm | 155.9 mm |
| Dash, no delay | clean, 6.051 | clean, 6.148 |

Flat, turning, push, payload and gain cases are unchanged.

**What touches, and why** (`collab/tools/s4_p2m.txt`, physics-step log of the failing delayed runs): the contact is
always the front wheel against the rear wheel of the same side. In the 120 ms before it, the front knee carries
30-50 N m in stance with its target 1.3 rad beyond the knee, then extends at 13-16.5 rad/s. The controller asks to
pull it back, but past 12.2 rad/s the flipped curve gives exactly zero torque in both directions, so the front leg
straightens on its own and throws its wheel back while the rear leg is swinging forward to land.

## 2. What was tried without training

| Probe on p2 (flipped braking, 12 seeds) | Peak 0 / 30 ms | Self-collisions at 30 ms | Notes |
|---|---|---|---|
| none | 6.148 / 6.003 | 5 | |
| Rear knee damper (GPT's idea), three strengths | 6.09-5.94 / 5.98-5.97 | 8 / 7 / 5 | nose up 3.3-4.1 deg; obstacles no better. Reactive, arrives too late. Dropped by both. |
| Rear knee target lead capped at 0.8 / 0.7 / 0.6 / 0.5 rad | 5.96 / 5.59 / 5.16 / 4.38 at 0 ms | 2 / 2 / 0 / 0 | proves the stored lead is a lever; far too costly |
| Front cap 1.0 / 0.9 rad | 6.148 / 6.01-6.00 | 3 / 1 | **identical to p2 at no delay** (the front lead never exceeds 0.9 there) |
| Rear 0.9 with front 1.1 / 1.0 / 0.9 | 6.07 / 6.09-6.11 | 1 / 3 / 5 | not monotonic: 12 seeds cannot rank |

Under plateau braking none of the caps causes a collision; rear caps cost 0.06-0.19 m/s at no delay, front caps nothing.

## 3. Who conceded what

| Point | Outcome |
|---|---|
| The braking statistic alone can pick a fix | GPT conceded: its damper cut braking above the flipped curve from 6.1 % to 1.3 % while delayed collisions rose |
| A reactive correction at policy rate can fix the delayed case | GPT conceded (damper failed) |
| Which knee causes the contact | Claude conceded: it is the FRONT knee; the rear-knee story came from undelayed flat averages (GPT's attack was right) |
| Relax the hold only in flipped-curve environments | GPT conceded: the policy cannot see the braking law, both laws get the same freedom |
| A penalty with a budget will move this policy | Claude conceded: e6's limits came from copying a teacher, its penalties were switched off. Labels are what has worked every time |
| The rear cap screen proves the cause | Claude conceded: it confounds speed, pitch and both legs; it shows a lever |
| "Only knee speed matters" | Claude conceded: wheel clearance is the quantity to protect |
| Fix braking and tracking in one training run | Claude conceded: p3 mislabelled nothing yet still lost 6 mm of obstacle clearance and overshot; one change per run |
| Real motors brake at least at the plateau | Claude conceded it is not established; GPT conceded the flipped reading is provisional. **The judge has to say.** |
| No gap may shrink even where contact is zero | Claude conceded: p2's minima apply under BOTH laws |
| A failed probe family means 6.0 m/s and flipped-braking safety conflict | Claude conceded: it would only show which teachers missed which gates |

Still open between us: GPT's predictive guard (cap the front knee lead only while the same-side wheels are predicted
to close within 50 ms). Claude's objections: the wheels close on every stride, so it is a front-stance cap with a
phase window rather than a collision predictor, and it reads joint angles that are 30-50 ms old. It is implemented
(`collab/tools/pwrap.py`, keys pgf / pgr / pgd / pgw / pgt / pgv) and in the 36-seed comparison; the data decides.

## 4. The plan

- **S1. Pick the teacher on enough data.** 36-seed dashes at 0 / 30 ms under flipped braking (collisions, closest
  wheel distance, peak, pitch) and the six-seed obstacle group under flipped braking. Candidates: front cap 0.9 / 0.8,
  GPT's guard at 0.9 / 0.7 / 0.5, guard on both axles, guard with a wider trigger (`collab/tools/chain7.sh`).
- **S2. Teacher = the least invasive candidate** that removes the delayed dash collisions and restores the obstacle
  group, with mean peak >= 6.0 at no delay and pitch within 2 deg under both laws, and nothing worse than p2 under
  plateau braking. At most one more shape is tried if none qualifies.
- **S3. Distil it into p2 @2160.** Teacher labels on all 16 outputs on every row; each environment draws flipped
  (75 %) or plateau (25 %) braking at reset; the limit bookkeeping reads the environment's own curve; LR 2e-5,
  10 warm-up + 100 updates, a checkpoint every 10 updates from 40; teacher error logged separately on the rows where
  the guard acts.
- **S4. Gate under both braking laws** with p2's minima: dash distance 283.6 / 212.4 mm at 0 / 30 ms, obstacle
  distance 180.9 mm, battery 87 / 86 / 87, six-seed obstacles 105, no self-contact, mean peak >= 6.0, pitch and launch
  dip, wheels <= 40 rad/s, requested torque >= 95 % for <= 35 % of the run per motor under the law in force. Cheap
  screen first (36-seed flipped delayed dash), full gate for survivors.
- **S5. Tracking.** Remeasure the command correction on the promoted policy and ship it inside the policy file; gate
  that exact file (within 0.1 m/s at commands 2-5.5, both turn directions at command 4, braking transitions, both
  laws). Train it into the weights only if a full gate cycle is left.
- **S6. If no teacher qualifies:** The team lead gets the table of teachers against gates and the choice between (i) p2 with
  the command correction, valid for plateau braking, flipped-curve risk stated, and (ii) a reward-only training run
  under the mixed law with clearance and knee-overspeed terms, lower odds.
- **S7. Ask the judge now:** the braking torque limit at 20 and 25 rad/s motor speed, with sign, and whether the
  scoring simulator applies the flipped curve.

## 5. Biggest risk
The dash is the easy case. p2 fails 6 to 10 of 18 obstacle cases under flipped braking with no delay at all, and no
probe so far has been screened there on enough seeds. A teacher that only fixes the dash will distil into a policy
that still fails the gate. The early sign is the six-seed obstacle count of the chosen teacher in S1.

## 6. Results of S1

**36 seeds per delay, flipped braking, p2 @2160 with each teacher** (`collab/tools/kc3_dash.txt`):

| Teacher | Mean peak, no delay / 30 ms | Closest wheel distance, no delay / 30 ms (mm) | Self-collisions at 30 ms (of 36) | Pitch |
|---|---|---|---|---|
| none (p2) | 6.146 / 6.005 | 283.6 / 155.9 | 16 | -1.6 |
| front cap 0.9 | 6.146 / 6.006 | 283.6 / 167.5 | 8 | -1.6 |
| front cap 0.8 | 6.149 / 6.030 | 285.1 / 130.7 | 7 | -1.6 |
| GPT's guard, front cap 0.9 | 6.146 / 6.004 | 283.6 / 162.1 | 8 | -1.6 |
| GPT's guard, front cap 0.7 | 6.132 / 6.003 | 285.0 / 166.2 | 4 | -1.5 |
| GPT's guard, front cap 0.5 | 6.038 / 6.009 | 291.0 / 168.6 | 3 | -1.0 |
| guard on both axles (front 0.7, rear 0.9) | 6.125 / 6.131 | 286.8 / 156.5 | 9, plus 1 fall | -1.8 |
| guard 0.7, wider trigger | 6.118 / 6.002 | 284.2 / 141.4 | 4 | -1.4 |

**One more shape (clause S2), same test** (`collab/tools/kc4_dash.txt`): the guard's cap shrinks with the front
knee's observed extension speed (0.03 or 0.05 rad per rad/s), and the knee damper moved to the front axle.

| Teacher | Mean peak, no delay / 30 ms | Closest wheel distance (mm) | Self-collisions at 30 ms (of 36) | Pitch |
|---|---|---|---|---|
| guard 0.9, speed term 0.05 | 6.136 / 6.003 | 284.0 / 177.1 | 3 | -1.6 |
| guard 0.7, speed term 0.05 | 6.072 / 6.001 | 290.9 / 165.5 | 4 | -1.1 |
| guard 0.7, speed term 0.03 | 6.078 / 6.004 | 292.1 / 162.6 | 8 | -1.2 |
| guard 0.5, speed term 0.03 | 5.951 / 6.003 | 299.0 / 157.8 | 4 | -0.5 |
| front knee damper | 5.825 / 5.625 | 322.7 / 179.4 | 2, plus 1 body contact | +1.8 |

Wrappers take the delayed collisions from 16 to 3 of 36 at essentially no cost, and stop there. Probing ends here.

**Obstacle group, 18 cases x seeds 0 / 1 / 2, no delay** (`collab/tools/egj_tm.txt`, `egj_tp.txt`, `bm_battery.txt`):

| Teacher | Flipped braking | Plateau braking |
|---|---|---|
| none (p2) | 8 / 12 / 9 | 18 / 17 / 18 |
| guard 0.9 + speed term | 9 / 11 / 14 | 14 / 17 / 18 |
| guard 0.5 | 8 / 9 / 11 | 17 / 18 / 18 |
| guard 0.7 | 8 / 9 / 7 | 17 / 17 / 18 |

**No teacher qualifies.** The wrappers fix about 80 % of the delayed dash collisions and nothing on obstacles, which
is the risk named in section 5. Clause S6 applies: the choice goes to the team lead.

**The team lead's eval under the flipped rule** (Desktop\torque_study\p2_2160_flipped and p2_2160_plateau; command 7, steady
4 s; share of time the requested torque is at 95 % or more of the limit): rear knees 46.1 / 46.3 % flipped against
26.3 / 25.3 % plateau (rule: 35 %), front knees 16 % either way, thighs 3-8 %; rear knee speed up to 18.1 rad/s
against 14.2; body speed 6.09 against 6.00.

**What touches first on obstacles** (`collab/tools/s4_blk_m.txt`, `s4_bar_m.txt`, `s4_blk_p.txt`; p2, flipped braking,
NO delay, top command, 12 seeds): 10 cm blocks 4 runs with contact, 10 cm bars 6; 8 of the 10 are the same-side front
wheel against the rear wheel, 2 are a front calf against its own hip. Under plateau braking on the blocks: none
(closest distance 178 mm). The sequence is the same as in the delayed dash, at only 3.4-4.2 m/s: the front knee holds
31-37 N m in stance (target 0.75-0.90 rad ahead of the knee, wheel load 260-410 N), the wheel leaves the block edge
(load 411 -> 125 -> 40 N in 20 ms) and the knee extends at 12 -> 16 -> 19 -> 21 rad/s with zero torque available,
straightening to its stop while the rear leg swings forward. So obstacles fail for the same reason, and a cap of 0.5
rad is still enough stored drive to pass the no-load speed once the load vanishes suddenly. This is why no wrapper
helps there, and why GPT puts the odds of the training run at about 10 %.

## 7. Final agreed text (round 3: `collab/178_codex_reply.md`; GPT signed T1, T2, T5, T6 and rewrote T3, T4, T7, T8;
## Claude accepts its four rewrites)

- **T1.** Start and anchor = p2 @2160; same trainer as p1 / p2 / p3; LR 2e-5; 10 warm-up + 120 updates; a checkpoint
  every 10; screens counted from the moment the actor unfreezes.
- **T2.** Braking law per environment at reset: 75 % flipped, 25 % plateau, written into both leg actuator banks and
  into the limit bookkeeping. Before training, check on the simulator itself that an opposing request above 12.2 rad/s
  at the knee gives zero applied torque under the flipped law and braking under plateau, at 0 and 30 ms delay.
- **T3 (GPT's text; Claude's version was wrong because it threw away the teacher exactly where it acts).** Flat
  straight sprint rows: rear thighs and knees free; front knees free except a one-sided penalty for extending beyond
  the guard teacher's target. Rows on obstacle tiles, including approaches below command 5.5: all eight thighs and
  knees free. Every other output on every other row held to p2 at weight 1, under both laws.
- **T4 (GPT's text).** Keep the existing contact and clearance terms (`limb_contact`, `b1_contact_fail`,
  `wheel_clearance`, `wheel_clearance_fore_aft`, `a16b_wheel_margin`, `a20g_min_gap`) and switch contact termination
  on for every tile. Stance floors at p2's values (fore-aft 0.295 m, track 0.362 m), weight 2 each. One new term on
  the freed rows: knee over-speed in the EXTENDING direction only, sum over knees of ((speed - 11) / 2)^2 above 11
  rad/s, averaged over physics steps, unclipped, weighted so that p2 on a flipped sprint row pays about 10 % of its
  tracking reward. Requested duty is gated separately.
- **T5.** No command map in this run. Tracking = map remeasured on the promoted policy, built into the policy file,
  and that exact file gated (within 0.1 m/s at commands 2-5.5, both turn directions at command 4, braking transitions,
  full gate).
- **T6.** Screen every checkpoint from update 40: 36-seed flipped delayed dash, and the obstacle group under both
  laws. Finalists must meet p2's minima under each law: no delayed contact, dash distance 283.6 / 212.4 mm, obstacle
  distance 180.9 mm, six-seed obstacles 105, battery 87 / 86 / 87, stance, pitch within 2 deg, launch dip <= 4 deg,
  mean peak >= 6.0 at no delay, wheels <= 40 rad/s, requested torque >= 95 % for <= 35 % per motor under the law in
  force.
- **T7 (GPT's text).** Screen at updates 40 and 60. Stop at 60 if both still have 16 or more delayed contacts of 36
  AND 29 or fewer flipped obstacle passes of 54. Nothing that is worse than p2 under plateau is ever promoted.
- **T8 (GPT's text).** Ask the judge now. If the answer is "plateau", flipped-curve work stops and p2 with the command
  map ships after that exact file passes the plateau gate.

Code to write (GPT's list): the per-reset braking draw, the knee term and per-law logging in `collab/tools/patch_objd2.py`;
tile flags carried with the minibatches and the T3 weights in `collab/tools/patch_objd2_alg.txt`; a launcher cloned
from `d5_run_p3.sh` (130 iterations, guard teacher, both stance terms, contact termination on all tiles).

**Odds.** GPT: about 10 % that the run passes every gate. Claude agrees it is low: the failure comes from stored
position error at the moment a loaded knee is suddenly unloaded, which the controller gains (which may not be changed)
create, and which the policy can only avoid by loading the knees less on obstacles.

**The question for the judge** (the team lead to send): "For the leg actuators, when a joint is driven faster than its
no-load speed (24.3 rad/s at the motor, 12.2 rad/s at the knee) by an external load, how much torque opposing the
motion can the actuator give? Flipping the motoring curve gives exactly zero there. Please give the braking torque
limit at 20 and 25 rad/s motor speed, and say whether the scoring simulation uses the flipped curve or full braking
torque."

No delay: no collisions for any of them. GPT's guard beats the flat cap at the same cost (Claude's objection A1 did not
matter in practice), the rear axle must be left alone, and nothing reaches zero: the closest delayed distance stays
far below the 212.4 mm gate.

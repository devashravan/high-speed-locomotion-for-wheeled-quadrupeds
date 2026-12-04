# Objective 5 — wheel actual max 33-35 rad/s with the smallest speed loss: merged plan (Claude + Codex, rounds 236-237, 4 Dec)

Sources: `collab/236_claude_plan.md`, `collab/236_codex_plan.md`, `collab/237_codex_reply.md`. Awaiting the team lead's go.

## The change
Organiser, 4 Dec: "vary your max wheel speed (actual, not no load) between 33 rad/s and 35 rad/s ... should only take
500 iterations ... just decrease the max speed of the wheel per iteration". In the starter kit this is
`WHEEL_MAX_SPEED` 40 -> 33-35; it exists only as the wheel joint damping in the XML,
`damping = (14 x (1 - W / 45) - 0.2) / W`: 0.0339 (40) -> 0.0832 (35) / 0.0948 (34) / 0.1071 (33). No-load 45, stall 14,
wheel gain 0.5, action clip and deploy.yaml are unchanged. Evaluator switch: `XT_WHEEL_W` (`collab/obj5/patch_wheel_w.py`).

## Measured (no training)
Frozen m22, training machine, 12 seeds (`collab/obj5/zero5_m22_report.txt`):

| W | peak 0 ms | 100 m | peak 20 ms | 100 m | 15 deg uphill | 25 deg uphill | command 5 gives |
|---|---|---|---|---|---|---|---|
| 40 | 6.89 | 16.50 | 6.38 | 17.39 | 3.05 | 1.54 | 5.01 |
| 37 | 6.45 | 18.19 | 6.18 | 18.33 | 2.29 | 1.30 | 5.00 |
| 35 | 4.52 | 24.15 | 4.77 | 23.10 | 2.07 | 1.17 | 4.88 |
| 34 | 3.91 | 27.76 | 4.33 | 25.07 | 1.99 | 1.11 | 4.77 |
| 33 | 3.34 | 31.59 | 4.05 | 26.69 | 1.91 | 1.05 | 4.63 |

No new falls or self-contacts in any cell (dash, brake, push, turn, uneven, blocks, slopes, steady commands); the policy
just stops running: it ramps its stride from the wheel speed it sees, and a loaded wheel now tops out at ~0.93 W.

Wrappers on m22, laptop, one seed (`collab/obj5/weq.py`, `zero5.py`):
- "old wheel world" (wheel speeds shown x 40 / 34, intended wheel torque kept, added wheel loss paid): W 35 / 34 / 33 ->
  peak 6.60 / 6.48 / 6.39, 100 m 17.03 / 17.37 / 17.69 s; 20 ms 6.09 / 6.03 / 5.95. One fixed setting covers 33-35.
- wheel-speed inputs x 1.122 only (no output change; folds into the first layer of m22): 6.50, 17.42 s at W 34.
- wheel request capped at 95 % / 85 % of the limit: 6.44, 17.53 s / 6.35, 17.85 s; share of time a wheel request is
  clipped 74 % -> 17 % / 5 % (m22 today at W 40: 58 %).
- steady commands under the wrapper: 2 / 3 / 4 / 5 -> 1.93 / 2.50 / 3.42 / 4.57 with a low-speed fade (commands 3-4 low).
So: the gait is recoverable at ~0.4 m/s and ~0.9 s below today; the loss is the wheel part (3.19 -> 2.73 m/s), the leg
sweep (~3.7 m/s) is unchanged; the 95 % wheel rule costs ~0.04 m/s.

## Steps (agreed)
1. **Wheel rule and torque check**: paired wheel-cap screen (none / 95 % / 85 %) at W 33 / 34 / 35, 0 and 20 ms, 12 seeds,
   with torque logged per physics step after the delay (per-wheel duty, longest burst near the limit). Proposal to the
   team lead: keep 95 % for all motors and require the wheel torque to drop between high-load phases; show him the
   price in peak, 20 m and 100 m.
2. **Folded start point**: write the x1.122 wheel-speed input scale into the first layer of m22 (actor and velocity
   estimator, 24 columns), check action parity against the wrapper, screen it at W 33 / 34 / 35 on all cells.
3. **Teacher search, no training** (objective 2's method), under the cap, in this order: (a) earlier stride
   engagement, one rule for the command-7 launch and the 2.6-4.5 m/s commands (20 m time, command tracking up and down
   through 2.6 m/s); (b) longer stance sweep and rear-thigh timing; (c) only then wheel load, wheels dragged above W,
   flight share. Score = the worst of W 33 / 34 / 35; gates = no parent-pass failure, wheel gap, torque rule.
4. **Training** from the folded start: W 34 for 40 updates, widen the per-episode range to 33-35 over 80 updates, on
   to 310; continue toward 500 only while passing checkpoints still gain peak or time. Per-env wheel damping (mjlab
   per-world `dof_damping`), teacher = step 3's best with each env's W, copy on all rows, sprint rules only on flat
   unloaded straight rows, lower copy weight on rows where tracking is still weak so PPO works there.
5. **Qualification** of the plain export at W 33 / 34 / 35 (plus 33.5 / 34.5): 36 paired dashes 0 / 20 ms (peak, 20 m,
   100 m), battery without bars / step / mixed, slopes, command sweep vx -1..7 / vy / wz, two pushes, 10 kg payload,
   uneven / blocks, drifting delay, wheel gap, torque by physics step. Rank passing checkpoints by worst-W peak, then
   100 m time. Report the loss against m22 at W 40.
6. **Control (deferred)**: the organiser's plain route (curriculum from 40, copy to the parent at low weight, no new
   teacher), same budget, only if step 4 stalls.
7. **Drift fix (objective 4)**: the detector rule (touches 56 -> 16-20 of 90) is retrained on the objective-5
   checkpoint; not distilled into m22.

## Expected
6.45-6.5 m/s if only the gait is recovered; more only from the legs (stride, timing, earlier start). Unknown until
step 3: how much leg thrust is left at 6.5+ m/s, and whether one policy serves 33 and 35 equally (0.2 m/s apart today).

## Questions for the organiser
Does the official evaluator's XML carry the new damping; one value or drawn per run in 33-35; is the torque curve
(stall 14, no-load 45) unchanged; how is a wheel spun above its actual max by the ground treated?

## Update after the team lead's idea (4 Dec, round 238): legs fill what the wheels cannot give
Team lead: the policy should not key on a wheel-speed number; it should notice that the commanded speed is not met
while the wheels are already used as much as they can be, and then bring in the legs. Claude and Codex both agree
(`collab/238_codex_reply.md`).
Evidence: the fixed x1.122 input scale (tuned for W 34) at other limits, one seed: W 40 / 37 / 34 / 32 / 31 / 30 ->
peak 6.83 / 6.76 / 6.50 / 6.17 / 5.04 / 4.31, 100 m 16.3 / 16.6 / 17.4 / 18.8 / 22.0 / 25.2 s. The cliff only moves
from ~36 to ~31.
Changes to the steps:
- Step 3a's "earlier stride" hand rule is replaced as the main teacher by a **demand-and-wheel-response teacher**:
  blend the existing stride in when (1) the forward command exceeds the estimated trunk speed, (2) the wheel request
  is high relative to its 95 % limit, and (3) the wheel acceleration is fading (first three vs last three frames).
  Only the six-frame window and recent leg actions are used. The fixed-scale rule stays as the comparison.
- Training W: first pass the official band 33-35 as planned; then 80 % of resets in 33-35 and 10 % each at 31.5 and
  37.5 (Codex) so an absolute wheel speed no longer predicts the teacher. 40 stays out (reference only).
- Copy weight x0.1 on transition rows so PPO can improve the timing.
- New gate, held out (never trained): W 31, 32, 36, 37, 38; wheel torque x0.95 / x0.9; 10 kg off-centre payload;
  slopes 15 / 25 deg; commands rising and falling through 2.6-4.5 m/s. Pass = the stride engages and the dash
  finishes everywhere, and no cliff: paired median loss <= 0.25 m/s of peak and <= 0.25 s to 20 m per 1 rad/s.
  At 33-35 the generalist is compared with the specialist on worst-W peak, 20 m and 100 m.
- Risks to check: wheel slip (wheels look healthy, trunk stalls), delay and touchdown noise on the wheel signal, the
  speed estimate carrying the old-wheel bias; parent behaviour kept for braking, tight turns and blocked recovery.
- Open between Claude and Codex: the plain route (PPO with W lowered per iteration, low copy weight, no teacher) is the
  purest form of the idea. Claude: run it now next to the teacher route (about half an hour of training). Codex: keep
  it in reserve because earlier pure-PPO fine-tunes lost the gait.

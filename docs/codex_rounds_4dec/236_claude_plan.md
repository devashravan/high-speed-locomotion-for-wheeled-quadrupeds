# 236 — Claude's plan: objective 5, wheel actual max 33-35 rad/s with the smallest speed loss (4 Dec)

## What the change is
The kit's `WHEEL_MAX_SPEED` (40) becomes 33-35; no-load 45, stall 14 N.m, wheel gain 0.5, action clip and deploy.yaml
stay. In the simulator it is only the wheel joint damping: 0.0339 -> 0.0832 (35) / 0.0948 (34) / 0.1071 (33).
Evaluator copy: `XT_WHEEL_W` (`collab/obj5/patch_wheel_w.py`); free spin checked at 40 / 35 / 33.

## What it does to m22 (measured, no training)
- Frozen m22 does not lose 0.5 m/s, it loses the run: peak 6.90 (W 40) -> 6.44 (37) -> 5.42 (36) -> 4.53 (35) ->
  3.37 (33). Cause: the policy ramps its stride from the wheel speed it observes (wheels reach 33-35 rad/s before the
  legs start); a loaded wheel now tops out at ~0.93 W = 30.5-32.5 rad/s, below that trigger.
- "Old wheel world" wrapper (`collab/obj5/weq.py`), no training: wheel speeds shown x k, the wheel torque the policy
  meant is kept and the added wheel loss is paid on top. W 34, k = 40 / 34: **6.48 m/s, 17.37 s** (m22 today 6.90,
  16.46). The whole gait comes back; what is lost is exactly the wheel part (3.19 -> 2.73 m/s); the leg sweep is
  unchanged (~3.7 m/s). So the unavoidable-looking loss with today's legs is ~0.42 m/s and ~0.9 s.
- The wheel motors then sit at ~93 % of their torque limit on average just to pay their own loss (3.8 of 4.1 N.m at
  31.8 rad/s). Asking the stance wheels for more speed gives nothing (motor already at the limit).

## Where speed can come back (physics, in the order I would test)
Trunk speed = stance wheel speed x 0.086 + leg sweep. The wheel can only be driven to ~0.93 W. Beyond that the legs
have to carry the trunk and the ground spins the wheels above what the motor can hold; they then brake:
net wheel torque at W 34 = +0.6 N.m at 32 rad/s, 0 at 34, -0.8 at 36, -1.2 at 37 (10-14 N per stance wheel).
1. **Leg thrust / sweep rules on the recovered gait** (the levers that already gave speed: stride length, rear-thigh
   timing lead, top-speed boost). Every 0.1 m/s gained by the legs is kept, minus the growing wheel drag. Running the
   wheels back at 37 rad/s would cost ~20 N more thrust per stance wheel than today (~150-250 W at 6.9 m/s).
2. **Wheel torque share**: at the new loss the wheels are near their limit; a cap on the wheel request (for the 95 %
   rule and "not sustained at the limit") costs speed. Measure the trade first; the team lead decides the wheel rule.
3. **Earlier start of the run** (launch): the rolling phase now ends at ~2.7 m/s instead of 3.2; the stride ramp must
   start earlier (the wrapper does: 20 m in 4.68 s vs 4.50). Tune k and the ramp for 20 m time.
4. **Less stance time** (team lead allows ~45 % airtime): the drag only acts in stance. Test last; it changes impacts,
   wheel gap and posture.
Honest range: 6.45-6.5 if we only recover the gait; 6.6-6.8 if the legs have ~10 % thrust left; 6.9 again only if
they have more than that. Unknown until step 2 below.

## Steps
1. **Baseline (running)**: frozen m22 at W 40 / 38 / 37 / 36 / 35 / 34 / 33, 12 seeds, all cells (dash 0 / 20 ms, brake,
   push, turn, uneven, blocks, slopes 15 / 25, steady commands 2-5): `collab/obj5/zero5.py`.
2. **Teacher search, no training (SSD method as in objective 2)**: wrapper family = old-wheel-world (k, c, low-speed
   fade so commands below ~2.5 m/s are untouched) + sprint rules (stride, lead, boost) + wheel torque cap. Box ->
   one-at-a-time panel -> Morris screen -> local surface -> fresh-seed paired confirmation. Objective: 100 m time and
   peak at W 33, 34 and 35 (the worst of the three counts), 0 and 20 ms. Constraints: no failures, wheel gap >= m22's,
   legs <= 95 %, the wheel rule, knee share, launch dip, posture. Also: one fixed setting for 33-35 vs a setting per W
   (the trainer knows each env's W, so the teacher may use it; the student has to infer it from its wheels).
3. **Start point by weight surgery (to test)**: with k = 1 + 2c the wrapper needs no output correction and is exactly
   "wheel-speed inputs x k"; that folds into the first layer of m22. A plain policy that already runs at the new limit
   is a far better start for training than m22 (which rolls).
4. **Training (copy stage from the surgery start or m22)**: per-env W sets the wheel `dof_damping` (mjlab supports
   per-world joint damping); curriculum as the organiser says: upper end of W from 40 down to 35 over ~200 updates,
   each env drawing W in [upper - 2, upper], then ~150-300 updates at 33-35. Teacher = step 2's best with each env's W.
   Copy on all rows (it is the parent in the old world, so obstacle / slope / payload behaviour is the parent's);
   sprint rules only on flat unloaded straight rows (objective 2's lesson). Second run only if the first copies well:
   copy weight x0.1 on sprint rows so PPO can look for more leg thrust.
   Control with equal budget: the organiser's plain route (curriculum, copy to the parent at low weight, no new teacher).
5. **Gates**, at W 33 / 34 / 35, against (a) m22 at W 40 = the loss we report, (b) the teacher at the same W = what the
   student should reach: 36 paired dashes 0 / 20 ms (peak, 100 m, 20 m); battery without bars / step / mixed; slopes;
   command sweep vx -1..7, vy, wz (tracking and the peak per command); pushes; 10 kg payload; uneven / blocks;
   drifting delay not worse than m22; wheel gap; torque rules. Stop: student > 0.1 m/s under its teacher after 310
   updates -> fix the copy (rows, weight) before spending more; any lost battery pass -> narrow the labelled rows.
6. **Drift fix (objective 4)**: the detector was trained on m22's gait at W 40; retrain it on the objective-5
   checkpoint instead of distilling it now.

## Questions for the organiser
Does the official evaluator's XML get the new damping, and is it one value or drawn per run in 33-35? Is the torque
curve (stall 14, no-load 45) unchanged? Is a wheel spun above its actual max by the ground acceptable on the robot?

## Unsure
Whether the legs have thrust left at 6.5+ m/s under the measured leg curve (front thigh is the loaded motor); whether
one policy can serve 33 and 35 without knowing W (2 rad/s = 0.17 m/s of wheel part); how much the wheel rule costs.

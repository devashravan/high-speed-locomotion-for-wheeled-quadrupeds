# 238 — Teach the legs to fill the wheel shortfall

**A.** The team lead is right about what the policy should learn. The 12-seed drop from 6.89 to 3.34 m/s at W=33 and the recovery with input scaling show how brittle m22's learned cue is. I agree with Claude on testing transfer and measuring its speed and launch costs. I'd use a teacher with a directly observable trigger and a small cohort outside 33–35. Keep the equal-budget plain low-copy PPO arm in reserve for an inconclusive result, given the previous gait loss.

**B.** Blend in the existing stride when forward command exceeds estimated trunk speed, motoring request is high relative to the signed 95% envelope, and wheel acceleration is fading. Estimate the trend from the first and last three frames, combining stance-wheel estimates robustly. Start blending during the slowdown so the stride can build before a full plateau. Use clipped historical targets aligned with the observed response. Start with m22's proprioceptive velocity estimate and check it against simulator trunk speed. Use the latter to reject ambiguous teacher labels in training. The rule uses only the six-frame window and recent leg actions. Use per-W scaling as a recovery baseline, since dividing by W can still reward a speed shortcut.

**C.** Keep the 237 folded start and widen to 33–35 as planned. After it passes there, try 80% of resets in 33–35 and 10% each at W=31.5 and 37.5. Use one W per episode, independent of command and terrain, with the other randomisation fixed. At similar wheel speed and command, check for both accelerating examples and loaded plateaus in the training data. Balance those examples first if the cue remains confounded. Keep W=40 out of this adaptation as the historical reference.

**D.** Compare plain exports from both teachers on 12 paired seeds at 0/20 ms. Hold out W=31, 32, 36, 37 and 38 and test torque ×0.95/0.9, 10 kg off-centre payload and 15°/25° slopes separately. Check command 7 and rising/falling commands through 2.6–4.5 m/s. At matched wheel speed and command, look for earlier stride onset in high-effort plateau traces than in traces where wheels are still accelerating. Require stride engagement and completion on each held-out flat dash and preserve matched parent passes. Flag a paired median loss over 0.25 m/s peak or 0.25 s extra to 20 m per 1 rad/s drop as a held-out cliff. At 33–35 keep all 237 gates and compare worst-W peak and 20/100 m times against the specialist.

**E.** Slip can leave wheel effort and acceleration looking healthy while trunk speed stalls. Latency and touchdown can make a recent target look ineffective, and the velocity estimator may inherit the W=40 bias. Check estimator error and label agreement on those traces. If six frames leave the case ambiguous, downweight the label and retain parent behaviour for braking, tight turns and blocked recovery. Carry stride support through unloading via recent leg actions so correcting the deficit does not immediately switch the legs off.

## Changes to 237

1. Keep the folded start and the signed torque, gap and parent-pass gates.
2. Replace the earlier-stride rule as the main teacher with the demand-and-wheel-response teacher. Retain the old rule for comparison.
3. Add targeted W probes only after the official band passes, then check the training examples for speed shortcuts.
4. Keep copy on stable gait rows. Try 0.1 copy weight on transition rows to let PPO improve timing.
5. Add held-out W and wheel-authority checks before ranking the plain exports. Use the equal-budget low-copy control if attribution remains unclear.

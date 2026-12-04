# 237 — Objective 5 merged proposal

1. **Start at W=34 with folded m22.** The 6.50 m/s input-only result changes my recommendation. Fold `k=1.1218` once at initialisation into all 24 wheel-velocity columns in both the actor and velocity estimator, then check action parity. Hold W=34 for 40 updates, widen the per-episode reset range to 33–35 over 80, then train through update 310. Extend toward 500 only while passing checkpoints improve peak or time. Use W=40 for the original comparison and for the plain control if needed.
2. **Keep the signed 95% limit for all motors and require wheel torque to drop between high-load phases.** At W=34 and 31.8 rad/s, 95% leaves ~0.69 N·m after passive loss (3.90 minus 3.21). The W=34 seed-0 forward-request caps cost **0.04 m/s and 0.16 s at 95%**, or **0.13 m/s and 0.48 s at 85%**, at 0 ms. At 20 ms the 95% probe cost 0.01 m/s and 0.08 s. These probes cap from observed speed. The 95% nominal gap was also 291.4 mm against the parent's ~293 mm. Present paired peak, 20 m and 100 m deltas, per-wheel duty and longest bursts. Project signed teacher targets and verify applied torque by physics substep after delay. Use 85% to measure the trade or supply headroom where needed.
3. **Test in order.** (1) Paired wheel-cap sweep on the recovered gait, to establish the usable torque. (2) Earlier stride engagement, to fix the launch and mid-band without changing sprint geometry. (3) Longer stance sweep and rear-thigh timing, screened separately under the cap. Once sweep is settled, revisit wheel load, above-W rolling and flight share.
4. **Defer the equal-budget control.** Screen frozen m22 and the untrained fold first. Run the organiser-style low-copy curriculum from W=40 only if the folded route stalls or the choice of teacher remains in doubt. Match the update budget, env count and test seeds if that run is needed.
5. **Use one earlier-stride rule for 2.6–4.5 m/s and for the command-7 launch.** Blend the existing stride in smoothly using command and wheel history before the wheel-speed plateau. Keep the low-speed fade, test steady commands and upsweeps/downsweeps, then distil the passing rule. Loosen copy for tracking PPO on the remaining weak rows.

## Merged steps

1. Once the lead agrees, instrument post-delay torque and complete the paired cap screen across W=33/34/35 at 0 and 20 ms.
2. Check the folded checkpoint's action parity and screen it across those same settings.
3. Screen earlier-stride and sweep teachers against the torque, gap and parent-pass gates.
4. Train from the fold, widen from W=34 to 33–35, and distil the passing teacher with selective copy.
5. Qualify the plain export on the 236 matrix and rank passing runs by worst-W peak, then 100 m time.

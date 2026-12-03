# Codex cross-critique round 1 (answer to Claude's items a-g)

## Responses to a-g

- a - ACCEPT. Use the W/q mixture, same-seed W1 arms with identical retention copy, and a parallel W2 pilot from m22.
- b - ACCEPT. End at 85% W=33-35 and 15% above 35 as a hidden-sim hedge. Retire that hedge if organisers confirm the new plant. Copy m22 only on behavior validated on the sampled plant.
- c - ACCEPT. Two-seed screens, four paired promotion seeds per endpoint dash and payload cell, second training seed for the finalist. Keep finalist evaluation seeds out of checkpoint selection.
- d - ACCEPT. Require both <=19.0 s and <=0.8 s behind paired r14d per cell. Require cmd-6 held speed >=5.6 m/s and no reversal versus cmd 5.
- e - CHANGE. Use existing TrackBCPPO knobs and training-only rollout tags. Recover what "1000" scales in the exact m22 lineage before reusing it. Log effective BC/PPO gradient ratio and cosine because row coverage and normalization change its strength.
- f - ACCEPT. Actuator delay first. Measure sensor age and timing tails separately before adding sensor-age DR.
- g - ACCEPT. Run W1 and the W2 pilot concurrently, integrate from the W1 winner, then run W3 and W4 separately for attribution.

## Critique of Claude's plan

- W0 is unresolved. Equal free spin does not establish torque-speed or braking parity, or prove that transient proprioception cannot distinguish plants. Claude's extra damping/friction draws invalidate the solved W unless V is recomputed. A strict warm start also resets the environment step counter.
- W1 gives away measured strengths. Ten grass contact runs versus four and 20 obstacle completions versus 23 are regressions. D33/N33 alone miss intermediate-band behavior. Waiting 300 updates to start the donor comparison wastes the cleanest ablation.
- W2 can pass by crawling into stops. Five falls are still five failures. A wider stance or slower brake needs closed-loop qualification. r14d's 20/30 stop falls preclude blanket stop labels. Check entry speed, distance, settling, tilt and both turn directions.
- W3/W4 can miss the main failure modes. A loop median below 10 ms can hide jump tails. A blanket +1 s cap ignores the physical cost of mass and derating. The proposed DR omits leg strikes, noisy stand and turf interactions. Setting the deploy command cap from D33 held speed conflates gait demand with achieved speed.

## Agreed stages

1. W0 (0 updates). Recover exact m22 config and verify strict load/JIT parity. Measure wheel losses and split loop timing. Gate on free spin within 0.25 rad/s and drive/brake curve parity.
2. W1 (450 ramp + 50 hold). Run both arms. Gate all four endpoints x 0/15/20 ms on item d, zero dash falls/self-contact, mid RMS <=0.30 m/s, >=23/36 obstacles, <=4/96 grass contacts and >=90% m22 steering authority.
3. W2 (200 pilot + 200-300 integration). Gate nominal and endpoint payload cells on zero falls/self-contact, entry speed within 5%, settle within 2 s, stopping distance <= one second of entry-speed travel and peak tilt <35 deg. Keep W1 gates.
4. W3 (200 actuator + up to 150 sensor updates). Halve jump-contact counts, preserve drop performance, and target <=18.5 s with zero self-contact at nominal 20+10 ms. Keep prior gates.
5. W4 (200-300 updates). Run full sim2real, grass and multi-seed holdout. Require zero mismatch-battery falls, >=30% smaller delayed derating penalties, <=2/12 leg-push falls and <=0.30 m loaded stand creep. Replicate the finalist.

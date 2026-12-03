# 39: agreed plan, m22 on the 33-35 rad/s wheel and sim-to-real (Claude + Codex, 3 Dec 2026)

## Sources

- Facts: `39_w33_facts.md`.
- Independent plans: `39_plan_claude.md` and `39_plan_codex.md`.
- Cross-critique: `39_discussion_codex_r1.md`.
  - Codex accepted a, b, c, d, f and g. It changed e: reuse the TrackBCPPO knobs, but first recover what m22's copy weight scales.
  - Claude accepted Codex's critiques:
    - recompute V whenever damping or friction is perturbed;
    - keep m22's grass and obstacle numbers as the bar, not a looser one;
    - run the r14d donor arm from the start, as a same-seed ablation;
    - a stop "fix" that only brakes softly or creeps fails;
    - check all four plant endpoints, not only the 33 rad/s ones.

## Wheel plant used in training (all W stages)

Event `wheel_plant` in `mdp/domain_randomization.py` (written).
- **Free spin W:** drawn per robot at reset.
- **Loss split q:** 30 % damping-only (q = 1), 30 % weaker motor (q = 0), 40 % mixed with q ∈ [0.2, 0.8]:

      b = b0 + q (b_D − b0),   V = W / (1 − (F + b W) / T)

  This reproduces D33 / D35 / N33 / N35 exactly.
- **Ramp:** the W band moves from 40 to [33, 35] over 450 iterations, then holds for 50.
- **Hedge:** 15 % of robots keep W ∈ (35, 40]. This covers the chance that the organisers' hidden sim still uses 40. Drop it if they confirm the new plant.
- **Friction loss F:** fixed at 0.2 in W1, widened in W4. V is always recomputed.

## Stages

1. **W0 (no updates).**
   - Recover m22's exact task config (owner is pushing it).
   - Strict load and JIT parity with `model_5342.pt`.
   - Free spin in the mjlab env within 0.25 rad/s of W, plus a drive / brake curve parity check against the evaluator.
   - Hardware team: wheel spin-down (Coulomb plus viscous fit), top speed at high and low battery, split loop timing.
2. **W1 (450-iteration ramp + 50 hold).** Warm start from m22, two arms on the same seed:
   - (A) PPO with m22 retention copy rows;
   - (B) the same, plus r14d sprint labels on straight rows at cmd ≥ 5.5, only where r14d sprints cleanly on that plant and delay. Taper them in the last 100 iterations.

   **Retention copy rows (m22 labels):** cmd ≤ 2.5, stand, lateral / reverse / yaw, obstacles. They apply only where m22's behaviour is valid on the sampled plant.

   **Gate:**
   - every plant (D33 / D35 / N33 / N35) × {0, 15, 20 ms} dash ≤ 19.0 s and ≤ 0.8 s behind paired r14d;
   - no dash falls or self-contact;
   - cmd 6 held ≥ 5.6 m/s, with no drop against cmd 5;
   - mid rms ≤ 0.30;
   - obstacles ≥ 23/36;
   - grass wheel-contact runs ≤ 4/96;
   - steering ≥ 90 % of m22.
3. **W2: loaded stops and turns.**
   - A 200-iteration pilot from m22, run in parallel with W1: PPO only, against gated recovery copy rows (r14d on loaded turns; a brake-and-hold rule teacher on stops, validated closed-loop first).
   - The better recipe is then integrated on the W1 winner for 200-300 iterations.

   **Gate:**
   - zero falls and zero self-contact on the 10 kg corner stop and turn cells, on the nominal plant and all four endpoints;
   - entry speed within 5 %;
   - settle within 2 s;
   - stopping distance ≤ 1 s of entry-speed travel;
   - peak tilt < 35°;
   - W1 gates hold.
4. **W3: delay.**
   - 200 iterations with actuator delay: constant, jumps or drops, and jitter.
   - Then up to 150 with sensor age, only after the hardware loop timing is measured.

   **Gate:**
   - jump-contact counts halved;
   - drop performance kept;
   - ≤ 18.5 s with zero self-contact at 20 ms actuator plus 10 ms sensor delay;
   - prior gates hold.
5. **W4: wider sim-to-real DR (200-300 iterations).** Adds one family at a time:
   - derating, kd and kp, per-joint gain and torque spread;
   - leg damping and friction, armature, mass and leg mass, tyre radius;
   - turf and μ;
   - noise, bias, gyro bias and IMU tilt;
   - 250 N leg pushes on about 5 % of episodes.

   **Gate:**
   - zero falls across the mismatch battery;
   - delayed derating penalties ≥ 30 % smaller;
   - leg-push falls ≤ 2/12;
   - loaded stand creep ≤ 0.30 m;
   - the finalist replicated on a second training seed.

**Evaluation:**
- Screens: 2 seeds.
- Promotion: 4 paired seeds per endpoint dash and per payload cell.
- Finalist evaluation seeds stay out of checkpoint selection.
- Training-only rollout tags carry the copy masks. They are never actor or critic inputs.
- Log the BC / PPO gradient ratio and cosine.

**Unchanged:** network, actor obs, action layout, clips, 50 Hz and gains. The WHEEL_MAX_SPEED characterisation is committed with the checkpoint, as confirmed by the organisers.

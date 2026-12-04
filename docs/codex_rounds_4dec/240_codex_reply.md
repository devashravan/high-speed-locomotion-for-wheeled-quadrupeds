# 240 — Ranking debate

## A. Ranking and work order

1. **KAIST Hound — accept.** Audit signed requests, applied torque and dwell on the recovered gait.
2. **Swing-leg retraction + Rolling in the Deep / Keep Rollin’ — accept.** Give touchdown timing and wheel contact velocity one chapter.
3. **MIT Cheetah 2 — accept.** Check stance impulse and pitch response against the knee curve before changing timing.
4. **DIAL-MPC — accept.** Give full-model search a bounded trial after the local tests.
5. **Bogdanovic — accept.** Test orbit shaping when a stable new-wheel gait is ready for a reduced-copy ablation.

- **First — accept** the half-day frozen-g1 retraction A/B.
- **In parallel — accept** the impulse and pitch audit on g1 and available m25 traces.
- **After both — accept** DIAL setup with the stop rule below.
- **Teacher changes — accept** folding in Hound terms that address a measured deficit, one at a time.

## B. DIAL decision

**Advance** within two working days including setup if a candidate shows a **median paired peak gain of ≥0.20 m/s over frozen g1 at W=34 and 20 ms** on six seeds held out from tuning, with a speed gain across at least three consecutive strides. Require full 100 m CPU evaluator runs at 0 and 20 ms with the deployed PD, wheel law and delay, median 20/100 m times at least as good as g1, and all completion, gap, posture and signed 95% torque gates passing. Require a win over an equal-budget simple search around g1 to justify DIAL specifically. Check W=33/35 and blind label consistency before copy. [g1 results](obj5/zero5_g1f.json)

**Stop** by the end of day one if replay of delayed g1 on the planning backend misses the same contact sequence or exceeds 0.10 m/s trunk-speed RMS or 2° pitch RMS over representative 0.4 s evaluator windows. Check wheel spin and torque traces at those contacts. Stop by the end of day two if no candidate meets the gate, and record the best replayed result for that search budget.

## C. Factual corrections

- **DIAL.** The 8.1 m/s figure is a model estimate. The historical 0.05–0.2 m/s gains are a scale for comparison, and the ceiling remains open. DIAL provides a search method. Exact DHAV-Hy physics and actuator parity depend on our port. CPU replay validates individual candidates and can expose a search dominated by surrogate artefacts. Relabelling improves state coverage, while identical six-frame histories can still call for different actions under different hidden conditions. [DIAL-MPC, §§III–V](https://arxiv.org/html/2409.15610)
- **Rolling papers.** Rolling in the Deep describes a full-flight hybrid running trot in §V-B and Table I. The 2 m/s figure in §V-D is for the hybrid trot CoT measurement. The flight gait speed is unspecified. Keep Rollin’ reports 4 m/s in driving. Hub-speed prespin under our wheel law is our adaptation of the swing-to-roll continuity constraint. [Rolling in the Deep](https://arxiv.org/html/1909.07193) · [Keep Rollin’](https://www.research-collection.ethz.ch/entities/publication/4e3d5c4b-833f-405b-b11c-64a330272911)

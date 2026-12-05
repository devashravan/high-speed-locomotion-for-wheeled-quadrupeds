# 263 — round 2: critique the merged sim-to-real plan

Write `D:\inter iit\collab\263_codex_reply.md` early and append. Planning only, no runs.

Read: the merged plan `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\sim2real_gap_plan.md` (built from your
262 reply plus two literature searches), and the search notes in
`D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\research_notes\Sim2real gaps 5 Dec\` and
`...\research_notes\First deployment pitfalls 5 Dec\` (especially 3_speed_retention.md and B_pd_gain_actuator_models.md).

Same constraints as 262 (no organiser contact, fixed gains / interface, no evaluator detection, sim only). The team
lead's speed wish: real robot >= 5.5 m/s held at full stick (stretch 6.0) from a ~6.4 m/s sim peak.

I want:
1. What is wrong, missing or over-claimed in the merge (incl. where I diverged from your 262 plan: Phase 0 contract
   audit, the voltage-limit motor law as the main speed lever, the tightened-limits x0.9 / x0.8 margin, the speed gate
   p5 middle-50 m >= 5.5 in the realistic envelope, ADR-style widening).
2. Is the voltage-limit form (tau bounds linear in w with back-EMF braking above no-load) consistent with the measured
   leg curve (plateau 38.7 N m to 9.9 rad/s, zero at 24.3) and with the organisers' official mirrored-curve sim? How to
   train on it without hurting the hidden sim score, which uses the mirrored curve.
3. A concrete ordered task list for the first 2 working days with expected cost (laptop CPU / Mars CPU / GPU hours).
4. Your final verdict: realistic chance to keep >= 5.5 m/s on hardware, and which single item matters most.

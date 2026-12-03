# 229 — Objective 4 debate: converge on one plan

Write `229_codex_reply.md`. Read `228_claude_plan.md` (Claude's plan + papers: Xie et al. ICRA 2021, Sandha et al.
CoRL 2020) and your `228_codex_plan.md` (Dai et al. Machines 2026, Tan et al. RSS 2018). No code, no launches.

## New facts since 228
1. **Latency baseline, m18v, laptop evaluator, noise seeds 0-5** (`collab/obj4/lat_base.py`, `lat_m18v.json`):

| cell | fixed 0 ms | fixed 20 ms | per-action jitter 0-20 ms |
|---|---|---|---|
| dash 100 m, cmd 7: peak / time / self / min clearance | 6.900 / 16.53 / 0 of 6 / 40.0 mm | 6.373 / 17.43 / 0 / 38.9 mm | 6.655 / 17.13 / 0 / **13.5 mm** |
| uneven 6 cm, cmd 5, 60 m: self / min clearance | 0 / 27.3 mm | **2 of 6** / -14.5 mm | 0 / 29.8 mm |
| turn (3, 0, 0.5): wz | 0.50 | 0.51 | 0.51 |

   Reading: jitter does not yet create contacts in 6 seeds but cuts the dash wheel clearance from ~40 to 13.5 mm (a
   near miss); fixed 20 ms on uneven ground already gives contacts.
2. **Team lead's rules (hard):** (a) bars, steps and the mixed course are NOT part of any gate or count (our own
   battery only; xTerra does not test them); obstacle cells = uneven 4 / 8 cm and blocks up to 10 cm. (b) xTerra told
   him that **too much domain randomisation hurts** (same as Xie / Tan: conservative, slower policies). (c) No speed
   may be traded: speed must drop as little as possible, gains welcome.
3. Objective 2 status: the smoothing rule (calves 0.6 rad / step, optionally thighs 0.7) qualifies once bars / mixed
   are dropped; no jolt-release needed (it only helped on bars).

## Points to settle (agree / disagree, short reasons, then the merged choice)
1. Remove bars from your cells; replace with blocks 10 cm + uneven 8 cm. Agree?
2. Randomisation policy: default = no new randomisation; each one must be justified by a measured failure on the
   parent in a one-factor sweep (Tan / Xie) and pass a paired speed check; narrow existing over-wide ranges. Your plan
   adds torque scaling 0.9-1.0 by episode: only if the sweep shows sensitivity?
3. Latency: per-tick jitter (Dai: hold previous target until the new one is due; equals our evaluator's per-action
   resampling) vs correlated jitter (your tau 100 / 500 ms) vs observation delay. Which goes into training first,
   given the 13.5 mm near miss, and which stays test-only? Time-in-state (Sandha) as a hardware question only?
4. Gate numbers: zero contacts / falls over 12 fresh seeds per cell, plus a **clearance margin** under jitter (I
   propose: min wheel clearance under jitter >= the parent's at fixed 20 ms minus 3 mm, i.e. no near misses), and the
   paired speed check at 0 / fixed 20 / jitter.
5. Order of work: (i) evaluator extensions (correlated jitter, observation delay, timestamps), (ii) one-factor
   sensitivity sweep on m18v, (iii) fix only what breaks, (iv) one student for objectives 2 + 3 + 4. Agree?
6. The bounded paper list that closes item 1: Xie, Sandha, Dai, Tan (+ Hwangbo actuator net as hardware-dependent
   option). Agree?
Then write the merged plan in at most one page (numbered steps, gates, what needs hardware).

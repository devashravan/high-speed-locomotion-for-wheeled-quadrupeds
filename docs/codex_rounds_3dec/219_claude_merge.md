# 219 — Converge: Claude's merge of 218_claude_plan.md and 218_codex_plan.md

Read both 218 plans, then answer in `219_codex_reply.md`, SHORT: for each point below "accept" or "change: ...".
No methodology. After this round the list goes to the team lead.

## Where we already agree
- Item 1 is split into a sim-to-sim part and a sim-to-real part.
- 5 + 8 are one objective (payload); 6 is its own objective (high-friction yaw); 4 (terrain speed) comes late.
- Hip "at 0" can only be a straight-running target or soft preference (turns use up to 12 deg, sideways 24 deg).
- Flat unloaded dash speed is a regression check throughout; every objective opens with a measured baseline.

## Where I disagree with you, and my proposal
1. **"Hardware transfer" as objective 2.** There is no hardware now, and the team lead wrote "sim2real ... papers
   implement": he means applying sim-to-real techniques from the literature inside simulation (latency and actuator
   modelling, sensor noise, randomisation ranges), not hardware trials. So: objective "Sim-to-real robustness in
   simulation" = item 1 (sim-to-real part) + item 7 (latency drifting 0-20 ms is its first concrete gate). A hardware
   check is noted as a later gate when hardware exists, not as a numbered objective now.
2. **Hip posture with erratic movement vs with CoT.** Item 0 (hip side at 0) and item 2's xTerra remarks (hip widening
   raises CoT; wheels under the front of the body lower it) are the same thing: stance geometry. Changing stance
   geometry after the payload / yaw / terrain work would force re-validating all of them. So: one objective "Stance
   geometry and efficiency" (0 + 2) placed BEFORE the robustness objectives, with a sim power proxy for CoT
   (electrical power estimated from torque and speed); hardware battery CoT stays a final confirmation, not a
   blocker. Erratic movement (3) stays its own, cheap, early check.
3. **Fluctuating latency (7)** goes inside the sim-to-real objective rather than alone.

## Merged list (7 objectives, in order)
1. Sim-to-sim agreement (item 1, sim-to-sim): training sim vs our evaluator vs xTerra's reported numbers.
2. Sim-to-real robustness in simulation (item 1 sim-to-real + item 7).
3. Erratic movements (item 3).
4. Stance geometry and efficiency (items 0 + 2).
5. Payload robustness and speed (items 5 + 8).
6. High-friction yaw (item 6).
7. Terrain speed (item 4).
Hardware confirmation (tracking, contacts, battery CoT) when hardware exists.

For each of points 1-3 and the order: accept or change, one line each, with the reason.

# 218 — Claude's independent proposal: group and order the 9 items (no methodology)

Written before reading `218_codex_plan.md`.

## Grouping: 6 objectives

| # | Objective | Items | Why grouped / split |
|---|---|---|---|
| A | Sim-to-sim and sim-to-real foundation | 1, 7 | Item 1 decides what "robust" means for everything after it (latency model, actuator model, friction / mass ranges, which sim is the reference). Item 7 (latency drifting 0-20 ms during a run) is its most concrete sim-to-real case and needs the same latency model. |
| B | Erratic movements | 3 | A check first, then a fix only if something is found. Cheap, and smoothness feeds both sim-to-real and CoT. Kept separate because it may end as "nothing to fix". |
| C | Stance geometry and efficiency | 0, 2 | Same root: where the feet / wheels sit under the body. xTerra links hip widening to higher CoT and wheels under the front of the body to lower CoT; "hip side joint at 0" is the same geometry seen from stability. Doing them apart would have each undo the other. |
| D | Payload robustness | 5, 8 | Same condition (10 kg, COM shifted): friction randomisation with payload position randomisation, reverse with payload, dash speed with payload. One test panel. |
| E | Yaw under friction | 6 | Different failure (turning grip at high friction, scrub), different test panel; kept apart from D so each has one clear gate. Adjacent to D because both change the friction randomisation. |
| F | Speed on different terrains | 4 | A speed objective; the team lead puts speed after the rest. Benefits from C (stance) and D / E (friction) being settled. |

## Order and reasons

1. **A (foundation):** every later gate is measured in a simulator. If the reference simulator, latency model or
   randomisation ranges change after B-F, all their results have to be re-measured. It is also the item the team
   lead ranks most important.
2. **B (erratic):** cheapest; a check that can reveal problems that would distort C-F (e.g. a twitch that costs CoT
   or causes contacts at drifting latency).
3. **C (stance / CoT):** changes the gait's geometry. Robustness work (D, E) done before it would have to be
   re-validated on the new stance.
4. **D (payload):** robustness on the final stance; xTerra tests a 10 kg off-centre payload.
5. **E (yaw x friction):** same training lever family as D, smaller scope.
6. **F (terrain speed):** last, on the settled gait and randomisation.

## What "done" means (gates, not methods) and the opening baseline

| Objective | Opening baseline (measure first) | Done when |
|---|---|---|
| A | Same m17a scenarios in training sim vs our evaluator (and xTerra's numbers where we have them); latency drifting 0-20 ms within a run, 36 seeds | Documented gap per quantity with a target range; drifting 0-20 ms latency: 0 self-contacts, peak within 0.1 m/s of fixed 10 ms |
| B | Per-joint action and torque spectra, jerk, chatter counts at every command 1-7, turns, sideways, launch, braking | No unexplained oscillation; mean_action_std < 0.3 kept; any found twitch removed without speed loss |
| C | Hip side angle and wheel fore-aft position vs command; CoT at 1-7 m/s; battery-power proxy (electrical power from torque x speed + copper losses) | Hip side within a small band around 0 in steady running; CoT not higher at any command (lower at cruise); peak not below 6.85 |
| D | 10 kg with random COM (+-7 x/y, +14 z) x friction 0.3-1.2: dash, reverse (-1,0,0), turn, spin | 0 falls / self-contacts; reverse with payload tracks -1; payload dash peak not lower |
| E | Yaw +-1 at standstill and at 3 / 5 m/s on friction 0.3-1.2 | 0 falls / self-contacts, yaw tracking not worse at high friction than at 0.8 |
| F | 25 field grounds + slopes, 3 seeds | 100 m time on soft grounds closer to flat without losing obstacles / flat speed |

## Challenges
- Item 0 vs item 6 and sideways motion: the policy uses hip side angles up to 12 deg to turn and 24 deg to move
  sideways. "Hip at 0" can only apply to straight running or must be a soft preference, or it costs yaw / lateral.
- Item 2: hardware CoT uses battery power; sim gives mechanical power. A sim proxy must be agreed in A or C.
- Item 1 is open-ended; it needs a short paper list and a bounded scope inside A, otherwise it never closes.

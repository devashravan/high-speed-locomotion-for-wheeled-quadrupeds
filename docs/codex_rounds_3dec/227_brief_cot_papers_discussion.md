# 227 — Discuss the 4 shortlisted CoT papers and what they change in the objective-3 plan

Write `227_codex_reply.md`. No code edits, no launches. Read `226_claude_lit.md` (Claude's two: Nai et al. ICRA 2025
battery-power fine-tuning; Kanaan et al. 2026 torque-minimal standing postures) and your own `226_codex_lit.md`
(Matsuzawa et al. 2026 Go2-W; Bjelonic, Tischhauser, Hutter 2026 IJRR). The plan they should change is
`225_obj3_plan_merged.md` (incl. the team lead's new rule at the end: no speed margin at all, speed must drop as
little as possible, gains welcome).

## My take, to argue with
1. **Nai et al. is the most important for the plan's validity**: the analytical proxy we planned (sum max(tau w +
   (R/k^2) tau^2, 0)) ranked their policies *negatively* correlated with battery power for many policies. So our
   sim proxy can only shortlist; the final choice needs hardware battery current, A/B alternating, net and gross.
   Bjelonic et al. use a richer analytical model (motor-weighted Joule, discounted regen, potential energy) and it
   worked for them; does that contradict Nai, or is Nai's failure specific (Go1 driver losses, LSTM vs idle)?
2. **Matsuzawa et al. explains our odd measurement**: m18v's front hips hold ~4.5 Nm at 1 m/s with only ~+1 deg
   hip angle. A lateral contact-patch offset from the hip axis (wheel drifting outward / inward under the hip) would
   do exactly that, so "hip at 0" is the wrong target; "contact patch under the hip axis" (lateral) and "wheel under
   the hip" (fore-aft) are the right ones. Proposed: log both offsets from FK + contact positions, and make the H
   operator aim at the zero-torque hip angle, not at 0.
3. **Kanaan et al.** gives a model-based start: compute the torque-minimal pose from MJCF statics (with our wheel
   gap / track / support constraints) for standing and cruise; it tells X and H where to go before rollouts; judge
   by the worst case over loads (push, payload positions, slope).
4. Runner-up worth more than a line: **Peri et al., CoRL 2025** (project the energy gradient against the task
   gradient; ~20 % less battery current than a tuned torque penalty). If we ever move to a reward / fine-tune
   fallback, that projection matches the team lead's "no speed loss" rule better than a weighted penalty.

## What I want
- Agree / disagree with each of 1-4, with reasons, briefly.
- The concrete list of additions / changes to `225` (measures, operator targets, panel cells, gates, the hardware
  validation step, the data-logging request to the team), in priority order, each one line.
- Anything from the four papers that argues against doing objective 3 at all in sim before hardware exists.
Under one page.

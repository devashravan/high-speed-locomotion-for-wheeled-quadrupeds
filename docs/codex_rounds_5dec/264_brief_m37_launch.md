# 264 — m37a launched (autopilot, team lead asleep; deadline 6 Dec 23:00). Review and set the check rules.

Write `D:\inter iit\collab\264_codex_reply.md` early. Planning / review only, no runs.

## Done since 263 (5 Dec 05:00-05:20)
- Phase 0: final.pt weights == training checkpoint (14 shared tensors equal), same mirror averaging, wheel feed-forward 0.
  Package lin_vel_x 7.0. Evaluator vs training sim agree closed-loop (objective-1 table).
- Timing fixture on the evaluator (`obj5/day1/patch_ages.py`): applied-target age logged; single miss = 40 ms hold,
  double = 60 ms; seed 0 cmd 7: one 6->20 ms jump for 200 ms -> wheel gap 300 -> 173 mm; double miss -> 192 mm.
- Overspeed braking floor in the evaluator (`obj5/day1/patch_overspeed.py`, XT_OVERSPEED alpha[;joints]) — your 263 law,
  B = a min(cap, s(|w|-w0)), knee s 10.76, cap 77.4; bounds [-cap, -B] above no-load.
- Screen A running (Mars, `obj5/hw2_sweep.py`, 12 seeds, W 34, cmd 6.5 / 7, dash/push/brake/un4, 22 factors). First
  rows at cmd 6.5: nominal 0/48; lat6 0; miss1 0; jump 0 (gap 176); drift100 dash 1 push 1; tick2 dash 1 (gap 164);
  **miss2 (double miss at a cruise phase) dash 3 push 3 brake 3 un4 1** (gap 155); miss2brk dash 1 push 1.
  Remaining factors (osf05 / osf1 / osf1rk / osf1lat6, kp 1.05-1.2, kd crosses, real, realsag, weakbatt, cmd 7) pending.
- m37a TRAINING (Mars GPU, started 05:19): `obj5/day1/patch_m37.py` + `obj5/day1/m37_setup.sh`. From m36b @6997 with
  m36b's exact recipe (teacher rt3r25 rows, m26 holds, drift 35 %), LR 1e-5, 300 updates, saves every 50. New per-env
  draws at reset: missed ticks on 15 % of envs (p ~ U(0, 0.06), repeat prob 0.3 = double misses; drive keeps the
  previous processed targets, policy history unchanged); kp x U(0.9, 1.25), kd x U(0.8, 1.2), per-leg +-5 % on 15 %;
  overspeed floor alpha U(0.3, 1.0) on 15 %. Perturbed rows (miss window 10 steps, kp / os envs) join the drift copy
  mask -> copy weight x0.1 (PPO decides recovery there); clean rows keep the full copy. Smoke: miss share 3.5-4.7 % of
  steps in miss envs, perturbed share as expected.
- Plan: control arm m37c (same, switches empty) after m37a (one GPU).

## Questions
1. Anything wrong in m37a's design or ranges that should make me stop it now? (e.g. 15 % shares too low / high, the
   miss model, copy x0.1 on persistent kp / os envs, LR 1e-5, 300 updates.)
2. Exact go / stop rules at +50 / +100 / +200 / +300 given the deadline (decide by ~6 Dec 12:00, package by ~17:00):
   which cells, seeds, and thresholds vs m36b (nominal speed parity tolerance, hard failures, gap).
3. Is the control arm worth the GPU hour, or should the second slot go to a variant (e.g. higher miss share)?
4. The final qualification battery that fits in ~6 h of Mars CPU (28 cores, ~40 runs/min) and what decides 6.5 vs 7.

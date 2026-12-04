txt = """
- 4 Dec night: FOLD vs DELAY sweep (fold_delay_sweep.sh, 12 seeds, mirror): self-contacts m26 / X6 k3: dash10 W34 0 / 0,
  push20 W34 0 / 0, dash30 W34 8 / 3, push30 W34 8 / 3, dash30 W28 1 / 2, push30 W28 0 / 3; W28 dash10 m26 has no stride
  (32.1 s), X6 18.4 s. -> the 30 ms lag envs are the prime suspect for m30's ~15 % c1 endings in training (training draws
  lags 0 / 10 / 20 / 30 ms). Pair at 30 ms being checked (pair30.sh); per-lag training map after m30 (m30d_chain.sh).
  Team lead accepted limit hits under 30 ms before (28 Nov / 30 Nov), so this affects the training signal, not the
  delivered model's gate.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

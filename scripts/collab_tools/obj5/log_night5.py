txt = """
- 4 Dec night: BOTH MOTOR RULES PASS on one wrapper (rules_combo.sh, X6 k3, W34 0 ms, seeds 1 / 2):
    X6 k3                         knee 36.8 / 37.1  wheel 96.5 / 96.2  >35 rad/s 12.8 %  peak 6.571 / 6.576  100 m 17.24 / 17.18
    + wheel cap 0.90 above 29     knee 36.1 / 36.1  wheel 31.8 / 31.9  >35  6.0 / 5.8 %  peak 6.463 / 6.482  100 m 17.56 / 17.52
    + knee cap above 11.9 (xr119) knee 33.2 / 34.8  wheel 30.9 / 30.6  >35  4.4 / 4.2 %  peak 6.401 / 6.438  100 m 17.72 / 17.66  PASS
    + knee cap above 11.85        knee 31.9 / 31.7  wheel 31.5 / 30.6                     peak 6.408 / 6.349  100 m 17.80 / 17.84  PASS
  (m26, no rules: peak 6.470, 100 m 17.52 at W34, 12 seeds.) No self-contact pairs. Gap 285-289 (m26 291 W34 min).
  -> price of full compliance vs uncapped X6 ~0.15 m/s peak, ~0.5 s / 100 m. Running: xr119 full battery on Mars
  (xr119_run.sh, 10 jobs; the m30 eval chain re-queued behind it to avoid a RAM overlap), xr119 rules at W33 / W35 and
  seeds 3 / 4 on the laptop (xr119_rules.sh), 30 ms contact pairs (pair30.sh).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

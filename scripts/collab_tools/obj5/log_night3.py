txt = """
- 4 Dec night: KNEE RULE TRADE-OFF on X6 k3 (kcap.py rear knees, drive cap 0.90 x L only above |dq| von; W34 0 ms,
  seeds 1 / 2; rule = rear knee >= 95 % of limit < 35 % of the dash):
    none   36.8 / 37.1 %  peak 6.571 / 6.576  100 m 17.24 / 17.18
    12.0   35.7 / 36.4 %       6.552 / 6.573        17.30 / 17.36
    11.95  35.1 / 36.0 %       6.567 / 6.526        17.34 / 17.34
    11.9   34.1 / 34.7 % PASS  6.566 / 6.501        17.44 / 17.42
    11.85  32.9 / 32.2 % PASS  6.458 / 6.448        17.60 / 17.56
    11.8   30.9 / 31.8 % PASS  6.381 / 6.422        17.78 / 17.80
  -> cheapest pass costs ~0.04 m/s peak and ~0.2 s / 100 m (thin margin). Mechanism: 30 of the 37 points are driving at
  11-12.2 rad/s; a position-target cap there also loses drive inside the 20 ms step (PD request decays as the knee moves),
  hence the cost. No self-contact pairs in any capped run. Next: wheel + knee caps together (rules_combo.sh).
  Wheel-gap: min same-side gap happens with the front thigh swung back (+1.25) and the rear knee folded (-2.0) under the
  body (gap_where.py, m26 / X6 / m29 plateau runs). M16 gap floors (XT_M16) are OFF in m30 (env + log checked).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

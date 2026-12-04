txt = """
- 4 Dec ~10:30 NIGHT (team lead: "look at the problem and all the issues surrounding it deeply ... dont fix anything
  vaguely / keep working goodnight"). Facts so far:
  * m30 training: c1_calf_hip ends 12.5-16 % of ended episodes and is NOT falling over the first 117 updates
    (0.125 0.164 0.160 0.149 0.154 per 25-update block); flex over-share flat 0.43 %. Hypothesis: most folds happen on
    rows held to m26 (BC weight 1, lambda 1000), so PPO cannot move them. Not verified yet -> patch_m30d.py (diagnostic:
    exposure + hits per lag / b4 / W bin / mirror / load / terrain / cmd bin) for a short GPU run after m30 ends.
  * Training motor law: reset events = leg_motor_law only (exact nominal motor on every env, TQS chain line 657); no
    motor-strength / speed-scale randomisation -> lower no-load speeds are NOT the fold source (checked m30.log events).
  * zero5.py: extra named-only cells dash10 / dash30 / push20 / push30 (default battery unchanged, checked);
    fold_delay_sweep.sh (m26 + X6 k3, W 34 / 28, 12 seeds) queued after the +100 check.
  * Knee motor rule (rear knee 36.8 % X6, 37.8 % m26): 30 of the ~37 points are DRIVING at |dq| 11-12.2 rad/s
    (knee_sat_hist.py). Verified formulas vs evaluator (knee_law_check.py: L = 2 clamp(53.34 - 0.9759 wm -
    0.04997 wm^2, 0, 38.71), wm = 2|dq|, exact; PD request = 40 (def + 0.25 a - q) - dq exact at 0 ms; obs q - def and
    dq x 0.05 verified, obs_layout_check.py). Rear-knee drive cap kcap.py on X6 k3 (W 34 s1): c 0.90 -> knee 18.5 %
    but peak 6.571 -> 5.912, 100 m 17.24 -> 18.90 s (km 0.5 / 1.0 worse: 5.67 / 5.49). REJECTED (speed). Speed-gated
    caps (only above |dq| 10.5 / 11 / 11.5) being screened (kcap_screen2.sh).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

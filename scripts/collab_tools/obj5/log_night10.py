txt = """
- 4 Dec night: Codex 249's earlier-return knee trim REPRODUCED (kret.py on xw90, A 0.10): W34 s1 / s2 knee 34.0 / 33.8 %,
  wheel 30.9 / 30.4 %, > 35 rad/s 3.3 / 3.0 %, peak 6.446 / 6.452, 100 m 17.64 / 17.64, gap 292 / 287 (Codex: 33.98 /
  33.79, 17.64 / 17.64, 291.8 / 287.5 - match). A 0.15: knee 33.3 / 33.3, 100 m 17.70 / 17.78, gap 281 / 283. W35 s1
  (A 0.10): pass, knee 34.0, wheel 27.0, peak 6.550, 100 m 17.38, gap 290. W33 s1: knee 33.6 but WHEEL 35.3 % FAIL
  (peak 6.361, 17.82, gap 287). -> trim beats the knee drive cap (xr119) on time and gap; the wheel cap needs more at W33.
  Screening wheel alpha 0.85 / onset 27 variants under the trim (wcap_w33.sh).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

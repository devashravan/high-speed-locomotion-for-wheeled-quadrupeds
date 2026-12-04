txt = """
- 4 Dec night: xr119 (X6 k3 + wheel cap 0.90/29 + knee cap above 11.9) 12-seed battery (zero5_xr119b.json):
  fails 8 (blocks10 only: 3 selfc + 5 unfinished; m26 5, X6 6); 100 m W35 / 34 / 33 17.53 / 17.73 / 17.92 (m26 17.27 /
  17.51 / 17.80; X6 17.05 / 17.20 / 17.38); peak 6.485 / 6.407 / 6.342 (m26 6.545 / 6.470 / 6.374); dash20 18.31 (m26
  18.19); push 18.42 (18.67); W30 / 28 / 26 18.5 / 18.7 / 19.2; tracking W34 1.98 / 2.85 / 4.03 / 4.94, W28 cmd6 5.52;
  uneven 23.4 s (m26 18.7, X6 22.2: the command feedback); slope15 2.86 (2.90), slope25 1.56 (1.62).
  Gap min (mm) xr119 vs m26: dash0 W35 273.6 / 271.3, W34 282.6 / 291.2, W33 270.2 / 285.3; push W34 250.7 / 223.1;
  blocks W34 205.6 / 160.5, W35 179.6 / 201.3, W33 187.3 / 213.3; brake ~281 / 290.
  E1 motor budget in training: on (stats) but every dual is 0 in m30 (eta / leg0 / wheel0 = 0); its shares (calf 19.5 %,
  wheel 57 %) do not match the evaluator rule (37.5 %, 93 %) -> not usable as the rule cost without a parity fix.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

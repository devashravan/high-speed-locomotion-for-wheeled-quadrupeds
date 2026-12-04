txt = """
- 4 Dec night: 12-seed Mars screen of the trim teachers (zero5_tr_*.json; dash0 / push / brake / blocks10, W35-33):
  dash0 100 m W35/34/33: m26 17.27/17.52/17.80; xrt10 17.40/17.57/17.77; r10w85 17.53/17.72/17.91; r10w90t27
  17.50/17.73/17.97; r10w85t27 17.70/17.93/18.17. Blocks fails: m26 5, xrt10 6, r10w85 14, r10w90t27 13, r10w85t27 14.
  Dash0 min gap W35/34/33: m26 271.3/291.2/285.3; X6 292.8/287.9/286.7; xrt10 281.6/280.6/280.5; r10w85 280.1/281.4/282.7;
  r10w90t27 281.2/280.5/280.3. Push min W34/33: m26 223.1/227.8; r10w90t27 214.4/213.6.
  => CONFLICT: every motor-rule-compliant teacher sits ~10 mm (W34) / ~5 mm (W33) below m26's dash-gap minimum, push
  9-20 mm below; X6 itself (no caps) is at m26's level. The caps shrink the fore-aft spacing. Codex 250 asked
  (gap-preserving variant? floors at teacher vs m26 level? which teacher?).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

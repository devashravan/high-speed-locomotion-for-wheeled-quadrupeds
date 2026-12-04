txt = """
- 5 Dec morning: team lead: the quiet-ground threshold rule "fires in other terrains where there is slight vibration and
  then speed drops too much ... should not drop the speed to a fixed 3.5 command ... the larger the magnitude of vibration
  the larger command drop". Facts: qcalm (final-submission/train/teachers/qcalm.py) = m17a teacher, labels on EVERY row:
  command shown pulled to cf (3.0 in m17a) when shake Q (max |roll rate| + |pitch rate| over 6 frames) exceeds 1.1 rad/s
  (rising to 2.0 at v_hat 3.5), fully on at 1.25 x threshold, off above v_hat 4.4-5.0, only for commands >= 5-6. It is
  distilled into m17a and every descendant (m18v -> m20b -> m22 -> m25 -> m26; model_5500 from m22 -> X6; m30 / m34 hold
  their rough rows to m26). Blocks forensics (laptop): m34 block runs finish in 48.8-52.7 s (~2 m/s), one fell at 8 s
  (base contact, roll 25.7 deg); front-calf extension overspeed in every blocks run (m26 too).
  Built: qprop.py = de-trigger (roll / pitch rates the base sees scaled so shown Q <= qs) + proportional drop
  c' = max(cf, c - k (Q - q0)); candidates m26q / m34q (qs 1.0, q0 1.5, k 1.0, cf 3.0), m34q2 (q0 2.0, k 0.8), m34d
  (de-trigger only). Mars queue: m34 eval -> slope screen (sl_*) -> severity sweep (sv_*: uneven 2 / 4 / 6 cm and 5 cm
  blocks at command 7) -> qprop screen (qp_*: blocks10, blk5c7, un4c7, slope15 / 25, dash0 at W34). Laptop: Q audit traces.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

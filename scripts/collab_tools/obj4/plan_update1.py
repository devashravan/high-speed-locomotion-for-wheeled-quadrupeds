p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj4_sim2real_plan.md"
s = open(p, encoding="utf-8").read()
s += """
## Autopilot update before implementation (3 Dec ~16:10)
- **Parent = m20b @5033** (objective-2 checkpoint; objective 3 left it unchanged).
- From objective 2: a copy stage that puts new labels on every row lost 10 cm blocks (m20); restricting the new
  labels to flat, unloaded, straight rows (XT_D2_E_FLAT=1, XT_D2_BAND_W=-1) kept them (m20b). Any objective-4 training
  change keeps the parent's labels on obstacle / rough / loaded rows the same way.
- From objective 3: launch / dash costs of a few hundredths of a second appear easily and need >= 36 paired dash seeds
  to see; every objective-4 candidate is judged on 36 paired seeds at 0 / 20 ms and under jitter.
- Tools ready: `collab/obj4/patch_obj4_eval.py` (evaluator copy `scripts/eval_obj4.py`: XT_LAT_TAU_MS correlated
  jitter, XT_OBS_LAG_FIX / XT_OBS_LAG_P stale sensors, wheel_gap_min_mm metric; default runs bit-identical) and
  `collab/obj4/sweep4.py` (17 factors x 7 gated cells x 12 seeds = 1,428 runs per model).
"""
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")

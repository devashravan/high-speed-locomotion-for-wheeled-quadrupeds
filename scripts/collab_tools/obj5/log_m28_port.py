txt = """
- 4 Dec ~06:00 team lead: friend's method pasted (ww1 = model_5500: m22 teacher with view x 40/W privileged, W 30-40 at
  reset half 34-36, 30 % switched every 2-6 s, ramp 150 updates); "Port it yourself". Diagnosis: tracking undershoot ~
  cmd x W/40 (measured 0.05-0.14 above), wheel targets left in 40-wheel units (request/limit median 1.16 vs 0.95).
  wcap screen: xc94 100 m 17.69 (x5500 17.27), xc90 17.91, xc94w35 kills stride (2.7 m/s). Codex 245: rt_rules averaged
  the whole log incl. the 1.1 s stand -> FIXED to the dash window; corrected W 34 0 ms: knee 37.5-38.2 % (m26), 36.8-37.1
  (x5500), wheel 43-46 / 95.6-96.3 %, xc94 FAILS (wheel 35.8-37.0, knee 35.5-36.1), xc90 knee 34.8-35.4 (2/3 fail).
  20 ms: thigh 40.6-42.3 % (g1/m26). Port written: patch_m28.py (XT_W8 / _RAMP / _CHG env; per-transition W record +
  W-aware m22 teacher _w8_teach in TrackBC, XT_W8_TEACH mode,r0,r1,k; XT_W8_TURN), wteach.py (eval wrappers T0-T3),
  parity 2e-6; m28_setup.sh; Mars smoke PASSED (w8_buf mean 34.4 min 29.5, 0.4 changes/step). Teacher screen T0-T3 on the
  laptop running. Plan: plans/obj5_m28_plan.md (with Codex 245 staging). No training launched.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")

#!/usr/bin/env bash
# Wrapper batch w7 (28 Nov): speed-gated wheel bound, NO leg offsets. The rule allows >= 95 % for 35 % of the time:
# leave the wheel request alone while the wheel is slow (loaded in stance, ~33-37 rad/s) and cap it (90 % of the line,
# fade to 39.8 rad/s) only when it runs fast (in the air). Hoped for: the base's stance torque and speed back, the legs'
# posture untouched (so obstacles as the base), wheel time near the limit inside the budget, wheel <= 40 rad/s.
# Fields: label:margin:mode:fade:guard:offsets:gate:free_w
cd "D:/inter iit/collab/tools"
XT_NOWAIT=${XT_NOWAIT:-1} XT_JOBS=${XT_JOBS:-5} bash wsearch.sh w7 \
  fw36:0.10:wheels:38.0:0:0:0:36.0 \
  fw37:0.10:wheels:38.0:0:0:0:37.0 \
  fw38:0.10:wheels:38.5:0:0:0:38.0 \
  fw385:0.10:wheels:39.0:0:0:0:38.5 \
  fw37a80:0.20:wheels:38.0:0:0:0:37.0

#!/usr/bin/env bash
# Wrapper batch w3 (knee): on the wheel-compliant setting (wheel cap 90 %, fade 38, rear thigh +0.06 / knee -0.05):
# knees projected too (wk), front-thigh shifts, deeper rear shift. 8 dash workers (e1 is training on the GPU).
cd "D:/inter iit/collab/tools"
B="38.0:0"
XT_JOBS=8 bash wsearch.sh w3 \
  wk90:0.10:wk:$B:0.06,-0.05:5.0,6.0 \
  wk94:0.06:wk:$B:0.06,-0.05:5.0,6.0 \
  wk94c8:0.06:wk:$B:0.06,-0.08:5.0,6.0 \
  ft3:0.10:wheels:$B:0.06,-0.05,0.03,0:5.0,6.0 \
  ft5:0.10:wheels:$B:0.06,-0.05,0.05,0:5.0,6.0 \
  ft5c5:0.10:wheels:$B:0.06,-0.05,0.05,-0.05:5.0,6.0 \
  wk94ft5:0.06:wk:$B:0.06,-0.05,0.05,0:5.0,6.0 \
  rt8c8:0.10:wheels:$B:0.08,-0.08:5.0,6.0

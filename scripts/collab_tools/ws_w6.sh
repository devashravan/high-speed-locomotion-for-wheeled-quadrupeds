#!/usr/bin/env bash
# Wrapper batch w6: fine search around w5's near-misses (f3c3r8c8: 6.169 / 6.122, gap 264.0 / 178.3; f3r8c10:
# 6.134 / 6.145, gap 259.2 / 187.1) for peak > 6.13 at both delays with gaps >= 262.0 / 187.1 and no self-contact.
# offsets = rear thigh, rear calf, front thigh, front calf (rad), gated 5 -> 6 m/s; wheel cap 90 %, fade from 38.
cd "D:/inter iit/collab/tools"
B="0.10:wheels:38.0:0"
XT_JOBS=${XT_JOBS:-14} bash wsearch.sh w6 \
  f3c2r8c10:$B:0.08,-0.10,0.03,-0.02:5.0,6.0 \
  f3c3r8c10:$B:0.08,-0.10,0.03,-0.03:5.0,6.0 \
  f3c3r9c10:$B:0.09,-0.10,0.03,-0.03:5.0,6.0 \
  f2c2r8c10:$B:0.08,-0.10,0.02,-0.02:5.0,6.0 \
  f3c3r9c8:$B:0.09,-0.08,0.03,-0.03:5.0,6.0 \
  f2c2r8c8:$B:0.08,-0.08,0.02,-0.02:5.0,6.0 \
  f3c5r8c10:$B:0.08,-0.10,0.03,-0.05:5.0,6.0 \
  f25c3r85c9:$B:0.085,-0.09,0.025,-0.03:5.0,6.0

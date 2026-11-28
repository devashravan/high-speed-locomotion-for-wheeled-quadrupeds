#!/usr/bin/env bash
# Wrapper batch w4: fine search around the wheel-compliant teacher (wheel cap ~90 %, fade from ~38 rad/s, rear thigh
# back, rear knee more bent) for the best peak at BOTH delays with gaps >= the base (262.0 / 187.1) and wheel <= 40
# rad/s; now with the physics-rate duty lines. 8 dash workers while a training run is on the GPU.
cd "D:/inter iit/collab/tools"
XT_JOBS=${XT_JOBS:-8} bash wsearch.sh w4 \
  a90f38rt6c8:0.10:wheels:38.0:0:0.06,-0.08:5.0,6.0 \
  a90f38rt6c65:0.10:wheels:38.0:0:0.06,-0.065:5.0,6.0 \
  a90f38rt7c8:0.10:wheels:38.0:0:0.07,-0.08:5.0,6.0 \
  a88f38rt6c8:0.12:wheels:38.0:0:0.06,-0.08:5.0,6.0 \
  a90f37rt6c8:0.10:wheels:37.0:0:0.06,-0.08:5.0,6.0 \
  a90f38rt5c8:0.10:wheels:38.0:0:0.05,-0.08:5.0,6.0

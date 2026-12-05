# E. Command smoothing / operator inputs (rate limits, ramps, full-stick + yaw, release)

Notes 5 Dec 2026. Earlier report covered only xTerra's SVAN M2 joystick facts (normalised axis, 200 Hz, physical
joystick overrides). "INFERENCE" = mine.

## Sources

### Tao et al. 2026 BP2, "Extending the speed limit ... refined actuator modeling and adaptive command scheduling", arXiv 2609.13289v1
URL: https://arxiv.org/html/2609.13289v1
- Adaptive Command Scheduling (ACS, Eq. 8, Sec. III-B3): next training command constrained to
  [v_curr - dv, v_curr + dv] around the INSTANTANEOUS body velocity, dv = 1 m/s.
- Baseline "fixed acceleration" command scheduling (commands changed at a fixed 2-4 m/s^2) -> training instability
  and collapse (Table II "-", Sec. IV-A). Row "Uniform command sampling (w/o ACS)" reached 11.0 vs 12.4 m/s for the
  full method in sim (Table II).
- Evaluation: accelerate - hold - decelerate profile, 4 m/s^2 bound in MuJoCo sim-to-sim (Sec. IV-B); outdoors the
  same profile, 100 m in 11.67 s, peak 11.65 m/s (Sec. IV-D). Hardware command interface / joystick filter not
  described.
- INFERENCE for DHAV-Hy: two lessons. (1) at top speed the published fastest robot never sees a command far from its
  current speed in training, and is deployed with a ramped profile; a full-stick STEP from 0 to 7 is outside that
  envelope. (2) If xTerra's command path has no ramp, the team can only put the ramp inside the policy's training
  distribution (sample step commands too) or rely on the policy's own acceleration limit. Deploy.yaml has no ramp
  field (the team cannot change the interface).

### Margolis et al. 2022, Rapid Locomotion (Mini Cheetah), arXiv 2205.02824 (search snippet; earlier notes read the paper for the speed gap)
- Real-world tests ramped the velocity command up to 6.0 m/s; training used a velocity curriculum because "if most
  commands are high-velocity" learning fails (snippet).

### Search-snippet-only (not opened)
- CHRL (arXiv 2310.15583): human operator random commands; robot stops stably when command suddenly set to zero.
- Lee/Rudin-style action-rate penalties: constrained RL eval paper arXiv 2309.15430 uses -0.01 weights on first and
  second derivative of actions (snippet).

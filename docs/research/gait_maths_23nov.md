# Gait maths for DHAV-Hy: how fast without flight (23 Nov)

Scripts: `scripts/analysis/gait_math/` (numpy only). Full write-up: the team doc
"Gait maths for DHAV-Hy". Simplified planar model, about +-0.5 m/s; confirm with
`scripts/analysis/sprint_feasibility_to.py` (duty >= 0.5).

## Result

- **Zero-flight ceiling with margins ~ 4.5 m/s.** Safe criterion (85 % torque,
  loads x1.25, 0.5 m/s^2 margin): linear curve 4.25 (10 kg: 3.75), measured
  curve 4.50 (10 kg: 4.00). At 100 % torque and nominal loads: 4.50 / 4.25 /
  4.75 / 4.75.
- **What binds is the swing reversal.** Rim speed is capped at ~3.1-3.2 m/s
  (2.8-3.0 with 10 kg) by wheel torque against rolling resistance, so the
  stance legs sweep the hubs back at u = v - 3.2. In the swing the hub must go
  from -u to forward and back to -u in time T_sw:

      a_swing = 4 u^2 (1 + k) / (k^2 S),   k = (1 - duty) / duty

  The leg (~0.19 kg m^2 about the hip) reaches ~51 m/s^2 (linear) / ~61 m/s^2
  (measured). Higher duty makes the swing harder; flight buys swing time:

  | duty | flight | top speed, linear (m/s) | top speed, measured (m/s) |
  |---|---|---|---|
  | 0.55 | 0 % | 4.32 | 4.54 |
  | 0.50 | 0 % | 4.50 | 4.75 |
  | 0.45 | 10 % | 4.70 | 4.99 |
  | 0.40 | 20 % | 4.93 | 5.27 |
  | 0.20 | 60 % | 6.43 | 7.07 |

  Cross-check: Robust3 is airborne ~60 % at 7.5 m/s; Arpit's trot lifts wheels from ~4.2 m/s.
- **Other limits:** front and rear wheels share a plane, so the stroke is <= 0.25 m
  (0.30 m with the front stroke 4 cm forward and the rear 4 cm back) for 2 cm of
  tyre clearance; swing lift 2-3 cm (6 cm drives the knee to ~16 rad/s); the
  stance knee runs out of torque above ~5.7 m/s on the linear curve.
- **Geometry (XML):** hip-to-axle 0.3545 m, base 0.4405 m, COM 0.351 m, half
  track 0.1976 m, hips at x +-0.2235 m.
- **Tipping:** 5.52 m/s^2 nominal, 3.95 with 10 kg at +14 cm z, 2.55 with 10 kg
  also 7 cm sideways; grip at mu 0.3 gives 2.94. Yaw envelope
  |wz| <= min(1.5, 2.5 / |vx|). The trot's 2-wheel diagonal phases have no
  static roll margin.

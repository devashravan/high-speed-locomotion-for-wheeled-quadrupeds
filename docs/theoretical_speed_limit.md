# Theoretical forward-speed and 100 m limits (DHAV-Hy)

Sources:

- `assets/dhav1w/xmls/dhav1w.xml` (MuJoCo) and `urdf/dhav1w_rl.urdf`;
- `assets/dhav1w/dhav1w_constants.py`;
- `deploy.yaml` (actuator block).

Geometry is measured at the default stance in MuJoCo.

## Inputs from the model files

| Quantity | Value | Where |
|---|---|---|
| Mass | 22.914 kg | XML header / URDF |
| Wheel radius | 0.086 m | wheel collision cylinder |
| Wheel motor | 14 N·m stall, 45 rad/s no-load, linear curve τ ≤ 14(1 − ω/45) | `deploy.yaml` dc_motor, constants |
| Wheel joint losses | frictionloss 0.2 N·m, damping 0.03389 N·m·s/rad | XML `wheel` class |
| Contact friction (wheel has priority) | slide 0.8, torsion 0.02, rolling 0.01 m | wheel geom, condim 6 |
| Thigh / hip motors | 40 N·m, 19.03 rad/s no-load | constants |
| Knee | 80 N·m, 9.52 rad/s | constants |
| URDF wheel velocity limit | 73 rad/s | not binding: the motor curve gives 0 torque at 45 |
| COM | x −0.031, z 0.354 m | MuJoCo, default stance |
| Front / rear axle x | +0.229 / −0.308 m (wheelbase 0.537) | MuJoCo |
| Hip(thigh joint) → hub | 0.358 m | MuJoCo |
| Knee → hub | 0.226 m | MuJoCo |

## 1. Wheels only (rolling, legs held)

Wheel torque balance at steady speed:

    14(1 − ω/45) = 0.2 + 0.03389·ω + μ_roll·N

| Case | Wheel speed | Hub speed | Body speed |
|---|---|---|---|
| Free spin, no load (the spec `WHEEL_MAX_SPEED`) | 40.0 rad/s | **3.44 m/s** | – |
| Motor no-load (zero torque, unreachable) | 45 rad/s | 3.87 m/s | – |
| On the ground, 22.9 kg (rolling torque 0.01 × 56 N = 0.56 N·m per wheel) | **38.37 rad/s** | **3.30 m/s** | **≈ 3.19 m/s** |
| On the ground, +10 kg | 37.66 rad/s | 3.24 m/s | ≈ 3.14 m/s |

Body speed is ~3% below hub speed in MuJoCo, from the soft contact (the
effective rolling radius is ~0.083 m). This is calibrated on B, which measured
38.4 rad/s and 3.20 m/s, i.e. B sits exactly on this ceiling.

**Acceleration off the line** is limited by tipping back, not by the motors:

| Limit | Value |
|---|---|
| Tip back (front wheels unload) | a ≤ g·(x_COM − x_rear)/h_COM = **7.7 m/s²** |
| Friction | 0.8 g = 7.8 m/s² |
| Motors | 4·14/0.086/m = 28 m/s² |

**100 m from standing** (integrating the motor curve, tip-limited launch):

| Case | 100 m time |
|---|---|
| Wheels only, in this sim (3.19 m/s) | **31.4 s** (B: 31.9 s, within 0.5 s) |
| Wheels only, +10 kg | 32.1 s |
| Spec ceiling 3.44 m/s, perfect launch | 29.3 s |

## 2. Wheels + legs (leg-assisted / skating gait)

The wheel ceiling applies only to the hub's speed over the ground. In stance a
leg can sweep its hub backward relative to the body, so

    v_body = v_hub (≤ 3.30) + v_sweep

This is how Soumil's `model_7299` reaches 3.77 m/s: wheels at ~38 rad/s, legs
adding ~0.5 m/s.

Upper bound on v_sweep (diagonal trot, duty 0.5):

- the leg swings back and forth sinusoidally;
- the swing is limited by the thigh motor's torque-speed curve, with leg
  inertia about the thigh ≈ 0.15 kg·m²;
- the stroke is limited by the front/rear tyre gap (0.365 m on a side).

| Stroke | Thigh amplitude | Max frequency | Mean stance sweep |
|---|---|---|---|
| 0.20 m | 0.28 rad | 4.0 Hz | 1.6 m/s |
| 0.25 m | 0.35 rad | 3.5 Hz | 1.7 m/s |
| 0.30 m | 0.42 rad | 3.1 Hz | 1.8 m/s |

This bound ignores:

- balance with only two wheels down;
- the sinusoid's slow ends (where the stance wheel would have to exceed its
  roll limit or skid);
- energy and heat.

Two estimates follow:

- **realistic ceiling**: ~60–70% of the sweep, so +1.0–1.2 m/s → **≈ 4.3–4.5 m/s**;
- **hard upper bound**: **≈ 5.0 m/s**.

| Speed | 100 m (tip-limited launch, then cruise) |
|---|---|
| 3.80 m/s (Soumil, measured) | 26.6 s ideal (measured 27.2 s) |
| 4.4 m/s (realistic leg-assist) | **≈ 23.0 s** |
| 4.9 m/s (upper bound) | ≈ 20.7 s |

## Summary

- **Wheels only:** 3.44 m/s is the spec ceiling, and **3.30 m/s hub / ~3.2 m/s
  body** is what the sim allows under load. B already reaches it, so further
  wheel-only training cannot add speed; only leg assist can.
- **With legs:** ≈ 4.3–4.5 m/s is a realistic target and ~5 m/s a hard bound.
  The best team checkpoint (Soumil, 3.80 m/s, 27.2 s) is about halfway from the
  wheel ceiling to that target.
- **Real hardware:** `WHEEL_MAX_SPEED` 40 rad/s is xTerra's operator spec, so
  3.44 m/s is the wheel-only ceiling there too. Leg assist is the only route past it.

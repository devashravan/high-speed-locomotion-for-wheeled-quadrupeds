# Running-gait feasibility for the DHAV-1W at 4.0-5.5 m/s

Notes for the trajectory-generator (TG) teacher of the stage-5c-successor design (arXiv 2601.10723 method with a running-gait library). Everything numeric comes from `gait_feasibility.py` in this folder (run with `PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/gait_feasibility.py"`); its full output is in `gait_feasibility_tables.md` and is appended at the end of this file. Statements marked **(inferred)** are the author's modelling inferences, not published or measured results.

## 1. Verified inputs

Geometry, read from `xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml`:

| item | value | where |
|---|---|---|
| hip_link from base | `pos="0.2235 0.0535 0"` (FL; FR/RL/RR mirrored) | line 106, 135, 164, 193 |
| thigh_link from hip | `pos="0 0.09815 0"` | line 111 |
| calf_link from thigh | `pos="0 0 -0.25"` | line 117 |
| axle site / wheel body from calf | `pos="0 0.04596966 -0.22088353"` | lines 124-125 |
| wheel collision cylinder | `size="0.086 0.027"` (r = 0.086 m) | line 129 |
| default stance height | 0.44049 m "with all four wheels level" | header lines 11-13 |
| abduction / thigh / calf joint ranges | ±0.8378 / [-1.7169, 2.5758] / [-2.80, -0.86] rad | lines 35, 39, 43 |
| leg joint damping / armature / frictionloss | 0.1 / 0.013841 / 0.2 | lines 35, 39, 43 |
| wheel joint damping / armature / frictionloss, actuatorfrcrange | 0.03388889 / 0.01 / 0.2, ±14 N.m | line 47 |
| motor ctrlranges | hip, thigh ±40; knee ±80; wheel ±14 | lines 36, 40, 44, 48 |
| base inertial mass | 8.07906 kg; total subtree 22.9138 kg | line 97, MuJoCo `body_subtreemass` |

Actuator model, `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`: `GEAR_RATIO = 10.0`, `KNEE_REDUCTION = 2.0` (lines 24-25); `STIFFNESS_HIP = 40.0`, `DAMPING_HIP = 1.0`, `EFFORT_HIP = 40.0`, `HIP_NO_LOAD_SPEED = 19.0315` (27-30); knee stiffness/damping 40/1, `EFFORT_KNEE = 80`, `KNEE_NO_LOAD_SPEED = 9.51575` (32-35); wheel `EFFORT_WHEEL = 14`, `WHEEL_NO_LOAD_SPEED = 45`, `WHEEL_MAX_SPEED = 40`, `WHEEL_DAMPING = 0.5` (velocity-control Kd), `WHEEL_JOINT_DAMPING` derived as `(14*(1-40/45) - 0.2)/40 = 0.03389` (40-63); `soft_joint_pos_limit_factor=0.9` (159); `DHAV1W_ACTION_SCALE` hip 0.125, thigh 0.25, calf 0.25, wheel 5.0 (181-187); default joint angles thigh 0.65 (front) / 0.87 (rear), calf -1.44 / -1.37528 (128-135).

Torque-speed derating, `.venv/Lib/site-packages/mjlab/actuator/dc_actuator.py` `dc_motor_clip` (lines 25-50): the PD torque `Kp (q* - q) + Kd (qdot* - qdot)` is clamped to `max_effort = min(saturation_effort * (1 - vel/velocity_limit), force_limit)` and `min_effort = max(saturation_effort * (-1 - vel/velocity_limit), -force_limit)`. With `saturation_effort == effort_limit` for all three groups this is: driving quadrant tau_max = 40 (1 - |w|/19.03) for hip/thigh, 80 (1 - |w|/9.52) for the knee, 14 (1 - |w|/45) for the wheel; braking quadrant (torque opposite to velocity) keeps the full 40 / 80 / 14. Above no-load speed the motor can only brake. There is no thermal or continuous-torque limit in the model.

Action contract: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` line 165 `clip_actions=100.0` (a numerical bound only, so a leg target can be up to ±25 rad from default; the 0.25 scale is not a physical clip); `env_cfgs.py` line 190 clips the wheel velocity target to ±45 rad/s.

Derived from a MuJoCo pass on the compiled model at the default pose (script in this folder's history; numbers reproduced in `gait_feasibility.py` header):

- thigh-joint -> axle vector: front (0.0056, 0.046, -0.3545) m, rear (-0.0842, 0.046, -0.3545) m; vertical hip-to-axle 0.3545 m, used as the leg length L; planar link lengths L1 = 0.25, L2 = 0.2209 (in-plane; the 3-D calf-to-axle length is 0.2256, the 0.046 m lateral offset is out of the sagittal plane).
- joint-space inertias (mass-matrix diagonal incl. armature): thigh 0.168 (front) / 0.175 (rear) kg m^2, calf 0.0577, wheel 0.0112, thigh-calf coupling 0.050.
- whole-body pitch inertia about the CoM 1.375 kg m^2; CoM at (-0.0306, 0, -0.0862) m from the base origin, so the front hips are 0.254 m ahead of the CoM and the rear hips 0.193 m behind.
- static gravity torque on a hanging leg at the default pose: thigh 1.2 / 2.3 N.m (front / rear), calf -1.5 / -1.0 N.m.

Literature context used (`reports/Fast legged gait RL literature.md`): line 22 (Froude: 3.9 m/s is Fr 5.2 and 5 m/s Fr 8.5 on a 0.3 m leg; every robot above Fr 2 used a flight gait), line 24 (stride frequency saturates near 4 Hz; speed comes from stride length), line 28 (HOUND stance 0.11 s at 4.67 m/s; a 0.3 m leg at 5 m/s has a 0.04-0.05 s stance, 2-3 policy steps), line 188 (rolling stance physics: v_body = w r + v_retract; retraction of about 1.1 m/s for 5 m/s with a 3.9 m/s wheel; wheel must spin at the hub ground speed at touchdown), lines 200-205 (library table: running trot 0.55-0.65 swing at 3-4 Hz, bound 0.6 at 3-3.5 Hz, HOUND rotary gallop offsets).

## 2. Modelling assumptions (all mine)

1. **Rolling stance at the ceiling.** During stance the wheel rolls without slip at 40 rad/s, so the hub moves at 3.44 m/s over the ground and the leg must sweep the axle backward relative to the body at `v_ret = v - 3.44`. This is the task's stated assumption. A variant with the hub at 3.0 m/s (`v_ret = v - 3.0`) is also computed because at 40 rad/s the wheel has exactly zero net torque (Table E): the gait can hold speed but cannot accelerate or recover losses.
2. **Constant hip height in stance.** The stance is a straight horizontal sweep of length `S = v_ret t_st`, symmetric about the hip (touchdown at +S/2, liftoff at -S/2). Table A's "dip" column (6-20 mm CoM excursion for the required flight) shows this is a small error.
3. **Two-beat timing.** Trot and bound have identical timing: stance `(1-s) T` per pair, two flights of `(s - 0.5) T` each, flight fraction `2s - 1`. Gallops are evaluated numerically from the union of the four stance windows (Table C).
4. **Vertical impulse.** Each leg stances once per cycle and the four legs share body weight equally, so the mean per-leg stance force is `m g / (4 (1 - s))`; a half-sine profile gives the peak `pi/2` times that. The diagonal pair straddles the CoM so the trot has no first-order pitch impulse; a static split would put 57% on the rear leg of a pair (0.254 / (0.254 + 0.193)), raising rear-leg forces and knee torques by 14% over the table.
5. **Stance torques.** `tau = J^T F` with a vertical F: thigh lever = horizontal foot-to-hip offset, knee lever = horizontal foot-to-knee offset (0.157 m at the default pose). The task's "simple" estimate `F_pk * S/2` is also reported; it is a product of maxima (the force peaks mid-stance where the thigh lever is zero) and over-estimates the thigh.
6. **Velocity-matched swing.** The foot leaves the ground retracting at `v_ret` (body frame) and must touch down retracting at `v_ret`, otherwise the pre-spun wheel (at most 40 rad/s) cannot roll without slip. The swing must therefore reverse the foot from `-v_ret` to a forward peak and back to `-v_ret` while advancing `S`. This is the dominant kinematic demand and it is what the published generators (2601's fixed-under-hip stance, WTW's Raibert offset) do not contain.
7. **Swing profiles.** z follows 2601's Hermite lift (`-16 psi^3 + 12 psi^2` / `16 psi^3 - 36 psi^2 + 24 psi - 4`). x is evaluated three ways: a velocity-matched cubic Hermite (smooth; peak acceleration `6 (S + v_ret t_sw) / t_sw^2`, concentrated at the swing ends where joint speed is low, which suits a DC curve), a rest-to-rest cosine that ignores the boundary velocity (optimistic reference, physically wrong at touchdown), and a **time-optimal bang-bang on the DcMotor curve** for the thigh alone (full 40 N.m when braking, `40 (1 - |w|/19.03)` when driving, losses `0.1 w + 0.2 + 2` N.m), which no trajectory can beat. A naive constant-acceleration bang-bang is not reported: it holds full acceleration at peak speed where the DC curve has the least torque, and is the worst profile for this motor.
8. **Swing torque.** Required motor torque per joint = `M qdd + 0.1 qd + 0.2 sign(qd) + 2 N.m` (inertia from the mass-matrix diagonal at the default pose, joint damping and frictionloss from the MJCF, a constant gravity margin). Coriolis and the thigh-calf coupling (0.05 kg m^2) are ignored; the folded swing leg has a somewhat lower inertia than 0.168 (a 0.14 kg m^2 leg would shorten the time-optimal swing by about 11%).
9. **PD lead.** Because the actuator is a PD on position (Kp 40, Kd 1), producing torque `tau` at joint speed `qd` requires a position error `(tau + Kd qd)/Kp`. The "lead" columns are the target offset the TG+IK output must carry ahead of the nominal path; Table G gives the linear bandwidth of the same PD.
10. **Wheel.** The wheel is a velocity-controlled DC motor with `Kd = 0.5` whose target is clipped at 45 rad/s; its net ground torque is `14 (1 - w/45) - 0.2 - 0.0339 w`, zero at 40 rad/s, with a spin-up time constant of 32.5 ms. Contact friction 0.6 (`FULL_COLLISION`, condim 3, no rolling friction).
11. Not modelled: the abduction joint, touchdown impact transients, lateral/yaw dynamics, motor thermal limits, the delayed-actuator variant (1-4 step lag).

## 3. Results

### 3.1 Timing and policy steps (Table A)

At 3-4 Hz the cycle is 250-333 ms; stance `(1-s)/f` runs 75-150 ms (3.8-7.5 policy steps at 50 Hz) and swing 138-233 ms (6.9-11.7 steps). Each flight phase is `(s - 0.5)/f`: 13-17 ms at s = 0.55 (0.6-0.8 of one policy step), 25-33 ms at 0.60 (1.3-1.7 steps), 38-50 ms at 0.65, 50-67 ms at 0.70 (2.5-3.3 steps). A flight shorter than ~2 policy steps is invisible to the 50 Hz student except through the contact impulse, which argues for s >= 0.65 if the flight phase is meant to be a distinct state and for s <= 0.65 if the stance must stay >= 5 steps at 3.5-4 Hz. At 2.5 Hz (added rows) the stance is 120-180 ms (6-9 steps) and the flights 40-80 ms (2-4 steps). Ballistic requirements are small at every grid point: takeoff v_z 0.06-0.39 m/s, apex 0.2-7.8 mm. The hip height therefore barely moves (CoM dip 6-20 mm), so the stance can be planned at constant height.

### 3.2 Retraction, sweep and stance joint rates (Table A)

`v_ret = v - 3.44` is 0.56 / 1.06 / 1.56 / 2.06 m/s at 4.0 / 4.5 / 5.0 / 5.5 m/s. The stance sweep `S = v_ret t_st` at 5.0 m/s is 11.7-23.4 cm for 3-4 Hz and 18.7-28.1 cm at 2.5 Hz; at 5.5 m/s 15.5-30.9 cm. The thigh sweep rate in stance is `v_ret / L` = 1.6 / 3.0 / 4.4 / 5.8 rad/s, i.e. 8-31% of the 19.03 rad/s no-load speed, leaving 25-37 N.m of thigh torque available (Table A "avail"). The knee moves 1-2 rad/s in stance (the leg length varies 0.3545 -> 0.37 m over a 23 cm sweep), leaving 73-80 N.m. Geometrically the leg can sweep up to 0.44 m at stance height inside the soft knee limit (Table F), so every sweep in the grid is reachable, but a 28-31 cm sweep puts the thigh at 0.17-0.97 rad over the stance (default 0.65) and the knee near -1.23 rad at touchdown.

### 3.3 Vertical impulse, GRF and stance torque vs derating (Table A)

Per-leg impulse is `m g T / 4` (14.0 N s at 4 Hz, 18.7 N s at 3 Hz); the per-leg peak force depends only on the swing fraction: 196 N (0.87 BW) at s = 0.55, 221 N (0.98 BW) at 0.60, 252 N (1.12 BW) at 0.65, 294 N (1.31 BW) at 0.70. The knee carries this through its 0.157 m lever: 30 / 34 / 39 / 45 N.m at mid-stance (35-52 N.m with the 57% rear-leg share), against 77-80 N.m available at the stance knee speed. The thigh's Jacobian torque peaks at the sweep ends, 2-13 N.m, against 25-37 N.m available; the task's product-of-maxima estimate `F_pk S/2` is 6-23 N.m at 3-4 Hz and 27-36 N.m at 2.5 Hz, still inside the derated 40 N.m curve. **Stance is not the binding phase for any grid point at 5.0 m/s.** The knee torque does bind for a gallop at s >= 0.8 (per-leg peak 2.6 BW -> about 92 N.m, see 3.6).

### 3.4 Swing: the velocity reversal is the binding constraint (Tables B, B2, B3)

The body-frame swing must advance the foot by S and reverse its velocity from `-v_ret` to a forward peak and back. The peak forward foot speed is about `1.5 S / t_sw + 0.5 v_ret` = 1.8-2.7 m/s at 5.0 m/s (frequency-independent for a given s), i.e. 6-10 rad/s at the thigh. The accelerations scale as `v_ret f / s^2`: for the Hermite profile 57-123 m/s^2 at 3-4 Hz, 47-77 m/s^2 at 2.5 Hz.

The time-optimal check (Table B3, thigh alone, no lift) is the profile-independent verdict. At **5.0 m/s with the hub at 3.44**: t_min / t_sw is 0.62-0.91 at 3 Hz (0.80 at s = 0.60, 0.71 at 0.65, 0.62 at 0.70), 0.69-1.01 at 3.5 Hz, 0.76-1.10 at 4 Hz, 0.55-0.81 at 2.5 Hz, 0.48-0.71 at 2 Hz. The body speed at which t_min = t_sw is 5.5 m/s (3 Hz, s 0.60), 5.8 (3 Hz, 0.65), 5.1 (4 Hz, 0.60), 5.3 (4 Hz, 0.65), 5.9-6.2 (2.5 Hz, 0.60-0.65). With the hub at 3.0 m/s (thrust margin) every ratio rises by 0.15-0.25 and 3.5-4 Hz at s <= 0.65 becomes infeasible. At **4.0 and 4.5 m/s** the ratios are 0.24-0.54 and 0.36-0.83: comfortable at 3 Hz, marginal only at 4 Hz / s 0.55. At **5.5 m/s** (v_ret 2.06, computed separately with the same routine) the ratios are 0.78-1.13 at 3 Hz (0.99 at s 0.60, 0.88 at 0.65, 0.78 at 0.70), 0.69-1.00 at 2.5 Hz, 0.59-0.87 at 2 Hz and 0.87-1.25 at 3.5 Hz, with thigh peaks of 11-14 rad/s; only 2-2.5 Hz with s >= 0.65 or 3 Hz with s = 0.70 stays under 0.8. The thigh peak rate in the time-optimal swing is 9-12.5 rad/s, where the thigh has only 14-21 N.m of driving torque left; this is why the reversal, not the sweep, limits cadence.

Because the lift must fit inside the same swing, the practical design rule is **t_min / t_sw <= 0.8**: at 5.0 m/s that admits 3 Hz with s >= 0.60, 3.5 Hz with s >= 0.65, 4 Hz only with s = 0.70, and 2.5 Hz with s >= 0.55. The smooth Hermite profile (Table B) exceeds the thigh curve everywhere at touchdown (util 1.1-3.9 at (@) 0.99) because it puts the whole reversal in the last few percent of the swing; a profile closer to the time-optimal one (fast reversal at the ends, low acceleration near peak speed) is required and must be built into the TG, not left to the residual policy. The rest-to-rest cosine columns show what the published generators implicitly assume and why they would not transfer: with no boundary velocity the thigh utilisation is 0.3-0.9 and the knee becomes the limit, but the wheel would need 58 rad/s at touchdown.

### 3.5 Swing height and the knee (Tables B, B2, F)

Lifting the axle by h_s at x = 0 needs a knee excursion of -0.19 / -0.30 / -0.46 / -0.57 / -0.81 rad for 3 / 5 / 8 / 10 / 15 cm (calf from -1.44 to -1.63 ... -2.25) and a thigh excursion of +0.10 to +0.35 rad. The knee's profile-independent mean-speed bound `2 x range / t_sw` is 3.2-5.5 rad/s at 5 cm, 4.5-7.8 at 8 cm, 5.4-9.3 at 10 cm over the 3-4 Hz grid (the upper ends are s = 0.55 at 4 Hz); the Hermite-lift peak is 5.4-8.9 rad/s at 5 cm, 7.3-12.2 at 8 cm, 8.5-14.3 at 10 cm. Against 9.52 rad/s the knee therefore admits about 8.5-11.5 cm at 3 Hz / s >= 0.60, 8.5 cm at 4 Hz / s 0.70 (at 4 Hz with s <= 0.65 the rest-profile limit of 2.5-6.5 cm is set by the thigh, not the knee), and 12-14 cm at 2.5 Hz / s >= 0.65 (Table B2 "rest" columns, where the knee is the binding joint; the knee torque at those rates is 10-27 N.m, well inside its derated curve, so for the knee it is purely the no-load speed). The leg can fold to a 24.8 cm lift geometrically, which is irrelevant. For flat-ground running the clearance only has to cover the apex (< 1 cm) plus the stance dip (< 2 cm) plus terrain noise, so 3-5 cm is sufficient and 8 cm is the ceiling at 3 Hz.

### 3.6 Gait-specific items (Tables C, D)

- **Running trot (0, 0.5, 0.5, 0)** and **bound (0, 0, 0.5, 0.5)** share all timing and impulse numbers; flight fraction `2s - 1` with two flights per cycle.
- **Rotary gallop.** With the HOUND-derived offsets (0.7, 0.5, 0, 0.2) the within-pair lag of 0.2 cycle closes the gaps: the union of the four stance windows has **no flight for any s <= 0.70**, two flights at s = 0.75-0.80 (fraction 0.1-0.2) and four at 0.85. The flight fraction of a gallop is `2 max(0, s - 0.5 - delta)` where delta is the within-pair lag; with delta = 0.1 (0.6, 0.5, 0, 0.1) flight appears for s > 0.60 (0.1 at 0.65, 0.2 at 0.70). Per-leg stance at s = 0.75 is `0.25 T` = 83 ms at 3 Hz with the peak force 1.57 BW -> 55 N.m knee (69% of 80); at s = 0.85 it is 2.6 BW -> about 92 N.m, over the knee limit.
- **Pitch excitation (inferred rigid-body estimate).** A front-pair stance delivers `0.254 m x m g T / 2` of angular impulse about the CoM: the pitch rate swings 5.2 rad/s at 4 Hz, 6.9 at 3 Hz, 8.3 at 2.5 Hz, giving pitch amplitudes of about 0.08 / 0.14 / 0.21 rad and front-hip vertical excursions of 2 / 4 / 5 cm. These add to the knee range and eat the swing clearance; the trot has none of this. Bounding is therefore better at 3-3.5 Hz than at the 2.5 Hz the thigh prefers, which is a real conflict for the bound entry.

### 3.7 Wheel pre-spin and thrust (Table E)

With the hub at 3.44 m/s the wheel must be at exactly 40 rad/s at touchdown, which is the free-spin equilibrium and is approached only asymptotically (95% of the way in 97 ms, 39.6 rad/s after 150 ms from a standstill); a 100-230 ms swing can keep a wheel that left the ground at 40 rad/s there, but any slower start cannot reach it and a 0.5-1 rad/s mismatch (4-9 cm/s of slip) at each touchdown is unavoidable. At 40 rad/s the net wheel torque is zero, so the stance wheels neither brake nor propel: steady 5 m/s is sustainable, acceleration is not. Lowering the hub target to 3.2 / 3.0 / 2.8 m/s (37 / 35 / 33 rad/s) gives 11 / 20 / 30 N of thrust per stance wheel (about 1.4 m/s^2 of body acceleration at 3.0 with two wheels down 40% of the time **(inferred)**), is reachable from rest in 86 / 67 / 55 ms, but raises v_ret to 1.8 / 2.0 / 2.2 m/s at 5 m/s and pushes the thigh reversal over its limit at 3.5-4 Hz (Table B3). The nominal TG hub speed should sit at 3.2-3.44 m/s with the policy's wheel residual free to lower it transiently when accelerating.

### 3.8 PD bandwidth and target lead (Table G)

With Kp 40 on 0.168 kg m^2 the thigh is a 2.46 Hz second-order system with damping ratio 0.21: a 3 Hz sinusoidal target is tracked with gain 1.4 and 133 deg of lag, a 4 Hz target with gain 0.56 and 157 deg. The knee's natural frequency is 4.2 Hz, but its lift content sits at 5-7 Hz (gain 1.0-0.5, lag 116-146 deg). Feeding the TG+IK nominal straight into the PD, as 2601 does at 1.2 Hz, would produce a leg nearly in anti-phase with the clock at 3-4 Hz. The torque is available (3.4), but it has to be requested through a position error of `(tau + Kd qd)/Kp` = 1.0-1.5 rad at the reversals (Table B "lead"). The policy's 0.25-scale targets can represent that (|a| of 4-6), but it is far beyond the "small residual" regime, so the teacher should add a model-based feedforward target `q_nom + (M qdd_nom + (Kd + b) qd_nom)/Kp` **(inferred recommendation)** and let the residual correct the remainder.

### 3.9 Froude framing (Table H)

On L = 0.3545 m the body Froude number is 4.6 / 5.8 / 7.2 / 8.7 at 4.0 / 4.5 / 5.0 / 5.5 m/s (5.4 / 6.9 / 8.5 / 10.3 on the report's 0.30 m). The legs, however, only have to supply `v_ret`: their own Froude number is 0.09 / 0.32 / 0.70 / 1.22, a walking-to-trotting regime. The literature's 3-4 Hz, Fr > 5 running recipe exists because a point-foot leg must supply the whole speed in a stance shorter than the leg can sweep; here the wheel removes the sweep constraint, and what sets cadence is the velocity reversal of the thigh (3.4), which gets easier at lower frequency. The flight phase is still needed for the schedule to be a running gait with s > 0.5, but its ballistic demands are tiny.

## 4. Recommendation for the gait library

Inside the limits at 5.0 m/s (hub 3.44, time-optimal thigh ratio <= 0.8, knee speed <= 9.5 rad/s, stance torque inside the derated curves):

| entry | offsets (FR, FL, RR, RL) | frequency | swing fraction | swing height | retraction / hub | notes |
|---|---|---|---|---|---|---|
| running trot (primary) | (0, 0.5, 0.5, 0) | **2.5-3.0 Hz** (3.5 only with s >= 0.65; 4 Hz only with s = 0.70) | **0.60-0.70** | **3-5 cm nominal, 8 cm max** | v_ret = v - v_hub, v_hub 3.2-3.44 m/s (1.56-1.8 m/s at 5 m/s), sweep 16-25 cm | no pitch impulse; stance 100-160 ms = 5-8 steps; flight 33-80 ms |
| bound (secondary) | (0, 0, 0.5, 0.5) | 3.0-3.5 Hz | 0.60-0.65 | 3-5 cm | as trot | pitch amplitude 0.11-0.14 rad, hip dz 3-4 cm; thigh ratio 0.7-0.9 so no lift margin at 3.5 Hz |
| rotary gallop (tertiary) | (0.6, 0.5, 0, 0.1), i.e. within-pair lag 0.1 | 2.5-3.0 Hz | 0.70-0.75 | 3-5 cm | as trot | flight only for s > 0.6; s <= 0.75 keeps the knee under 55 N.m; the HOUND lag of 0.2 needs s > 0.7 |

Parameter ranges for the generator's randomisation: f in [2.5, 3.5] Hz (centre 3.0), s in [0.60, 0.70], h_s in [0.03, 0.08] m, phase offsets from the three binary patterns above (no continuous interpolation, per Siekmann's warning in the report), hub target in [3.0, 3.44] m/s, with the policy residuals on per-leg phase, foot offset and wheel velocity as in 2601. At 4.0-4.5 m/s the whole requested grid (3-4 Hz, 0.55-0.70) is inside the limits; at 5.5 m/s the thigh ratio stays under 0.8 only at 2-2.5 Hz with s >= 0.65 (sweep 25-36 cm) or 3 Hz with s = 0.70 (sweep 21 cm), with 11-12 rad/s thigh peaks and little lift margin, so 5.5 m/s should be treated as the ceiling of this leg, consistent with the 5.3 m/s the skating policy reaches in mjlab.

**Is the knee's 9.52 rad/s the binding constraint?** No. For swing heights up to 8 cm the binding constraint is the **thigh (hip-pitch) actuator's torque-speed curve during the velocity reversal of a velocity-matched swing**, which scales as `v_ret f / s^2` and rules out 3.5-4 Hz at s <= 0.65 for 5 m/s. The knee's no-load speed binds only when h_s reaches 8-10 cm at >= 3 Hz (6.5 cm at 4 Hz); knee torque binds only for a gallop at s >= 0.8. The stance phase never binds in the grid.

Two generator features follow directly and are more important than the parameter ranges: (a) the stance must retract at a constant `v - v_hub` and the swing must start and end at that retraction velocity (a Raibert-style forward landing with a rest-to-rest swing cannot be rolled onto a 40 rad/s wheel); (b) the TG must emit a feedforward position lead or the residual policy has to learn a 130-160 deg phase inversion of the clock.

## 5. Open questions

1. The time-optimal bound uses the default-pose thigh inertia 0.168 kg m^2 and freezes the knee; a folded leg (about 0.14 kg m^2) and a knee that shares the x-motion would lower t_min by 10-15%. A single-leg MuJoCo swing test with the actual DcMotor clip would settle the margin at 3-3.5 Hz.
2. Whether mjlab's contact (condim 3, friction 0.6) tolerates the unavoidable 0.5-1 rad/s wheel mismatch at touchdown without a visible braking impulse, and what the touchdown knee torque transient is (not modelled).
3. Whether the hub-speed / retraction split should be a TG parameter, a policy residual, or a function of commanded acceleration.
4. The bound's pitch estimate is a rigid-body impulse argument; the real amplitude depends on how the policy phases the front and rear forces.
5. Thermal / continuous torque: the DC model lets the thigh deliver 20-40 N.m at 10 rad/s every cycle indefinitely; hardware may not.
6. The abduction joint and lateral dynamics of the gallop were not analysed.

## 6. Generated tables

What follows is the verbatim output of `gait_feasibility.py` (also saved as `gait_feasibility_tables.md`).

## Table A. Two-beat gaits (running trot, bound): timing, retraction, impulse, stance torque

Assumptions: hub rolls at the 3.44 m/s ceiling for the whole stance; constant hip height in stance; half-sine vertical GRF; equal share per leg of each pair (see text for the 57/43 rear/front static split); front-leg inertia; stance torque = max over the stance of |J^T F| with F vertical; 'simple' = F_pk x sweep/2 as specified in the task (product of maxima, upper bound). 2.5 Hz rows are outside the requested grid and added because the swing analysis favours them.

| v | f | s | T | t_st | t_sw | fl.frac | t_f | steps st/sw/fl | v_ret | sweep | thigh w_st | F_pk/leg | F_pk/BW | tau_th,max | tau_kn,mid | tau_kn,max | avail th/kn | simple | apex | v_z,td | dip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4.0 | 2.5 | 0.55 | 400 ms | 180 ms | 220 ms | 0.10 | 20 ms | 9.0/11.0/1.00 | 0.56 | 10.1 cm | 1.6 | 196 N | 0.87 | 3.5 | 30.3 | 30.4 | 37/80 | 9.9 | 0.5 mm | 0.10 | 16.5 mm |
| 4.0 | 2.5 | 0.60 | 400 ms | 160 ms | 240 ms | 0.20 | 40 ms | 8.0/12.0/2.00 | 0.56 | 9.0 cm | 1.6 | 221 N | 0.98 | 3.5 | 34.1 | 34.2 | 37/80 | 9.9 | 2.0 mm | 0.20 | 18.6 mm |
| 4.0 | 2.5 | 0.65 | 400 ms | 140 ms | 260 ms | 0.30 | 60 ms | 7.0/13.0/3.00 | 0.56 | 7.8 cm | 1.6 | 252 N | 1.12 | 3.5 | 38.9 | 39.1 | 36/80 | 9.9 | 4.4 mm | 0.29 | 19.7 mm |
| 4.0 | 2.5 | 0.70 | 400 ms | 120 ms | 280 ms | 0.40 | 80 ms | 6.0/14.0/4.00 | 0.56 | 6.7 cm | 1.6 | 294 N | 1.31 | 3.5 | 45.4 | 45.5 | 37/80 | 9.9 | 7.8 mm | 0.39 | 19.8 mm |
| 4.0 | 3.0 | 0.55 | 333 ms | 150 ms | 183 ms | 0.10 | 17 ms | 7.5/9.2/0.83 | 0.56 | 8.4 cm | 1.6 | 196 N | 0.87 | 2.9 | 30.3 | 30.4 | 36/80 | 8.2 | 0.3 mm | 0.08 | 11.5 mm |
| 4.0 | 3.0 | 0.60 | 333 ms | 133 ms | 200 ms | 0.20 | 33 ms | 6.7/10.0/1.67 | 0.56 | 7.5 cm | 1.6 | 221 N | 0.98 | 2.9 | 34.1 | 34.2 | 36/80 | 8.2 | 1.4 mm | 0.16 | 12.9 mm |
| 4.0 | 3.0 | 0.65 | 333 ms | 117 ms | 217 ms | 0.30 | 50 ms | 5.8/10.8/2.50 | 0.56 | 6.5 cm | 1.6 | 252 N | 1.12 | 2.9 | 38.9 | 39.0 | 37/80 | 8.2 | 3.1 mm | 0.25 | 13.7 mm |
| 4.0 | 3.0 | 0.70 | 333 ms | 100 ms | 233 ms | 0.40 | 67 ms | 5.0/11.7/3.33 | 0.56 | 5.6 cm | 1.6 | 294 N | 1.31 | 2.9 | 45.4 | 45.5 | 37/80 | 8.2 | 5.4 mm | 0.33 | 13.8 mm |
| 4.0 | 3.5 | 0.55 | 286 ms | 129 ms | 157 ms | 0.10 | 14 ms | 6.4/7.9/0.71 | 0.56 | 7.2 cm | 1.6 | 196 N | 0.87 | 2.5 | 30.3 | 30.4 | 37/80 | 7.1 | 0.3 mm | 0.07 | 8.4 mm |
| 4.0 | 3.5 | 0.60 | 286 ms | 114 ms | 171 ms | 0.20 | 29 ms | 5.7/8.6/1.43 | 0.56 | 6.4 cm | 1.6 | 221 N | 0.98 | 2.5 | 34.1 | 34.1 | 37/80 | 7.1 | 1.0 mm | 0.14 | 9.5 mm |
| 4.0 | 3.5 | 0.65 | 286 ms | 100 ms | 186 ms | 0.30 | 43 ms | 5.0/9.3/2.14 | 0.56 | 5.6 cm | 1.6 | 252 N | 1.12 | 2.5 | 38.9 | 39.0 | 37/80 | 7.1 | 2.3 mm | 0.21 | 10.1 mm |
| 4.0 | 3.5 | 0.70 | 286 ms | 86 ms | 200 ms | 0.40 | 57 ms | 4.3/10.0/2.86 | 0.56 | 4.8 cm | 1.6 | 294 N | 1.31 | 2.5 | 45.4 | 45.5 | 37/80 | 7.1 | 4.0 mm | 0.28 | 10.1 mm |
| 4.0 | 4.0 | 0.55 | 250 ms | 112 ms | 138 ms | 0.10 | 13 ms | 5.6/6.9/0.63 | 0.56 | 6.3 cm | 1.6 | 196 N | 0.87 | 2.2 | 30.3 | 30.3 | 37/80 | 6.2 | 0.2 mm | 0.06 | 6.5 mm |
| 4.0 | 4.0 | 0.60 | 250 ms | 100 ms | 150 ms | 0.20 | 25 ms | 5.0/7.5/1.25 | 0.56 | 5.6 cm | 1.6 | 221 N | 0.98 | 2.2 | 34.1 | 34.1 | 37/80 | 6.2 | 0.8 mm | 0.12 | 7.3 mm |
| 4.0 | 4.0 | 0.65 | 250 ms | 88 ms | 162 ms | 0.30 | 38 ms | 4.4/8.1/1.88 | 0.56 | 4.9 cm | 1.6 | 252 N | 1.12 | 2.2 | 38.9 | 39.0 | 37/80 | 6.2 | 1.7 mm | 0.18 | 7.7 mm |
| 4.0 | 4.0 | 0.70 | 250 ms | 75 ms | 175 ms | 0.40 | 50 ms | 3.8/8.8/2.50 | 0.56 | 4.2 cm | 1.6 | 294 N | 1.31 | 2.2 | 45.4 | 45.5 | 37/80 | 6.2 | 3.1 mm | 0.25 | 7.7 mm |
| 4.5 | 2.5 | 0.55 | 400 ms | 180 ms | 220 ms | 0.10 | 20 ms | 9.0/11.0/1.00 | 1.06 | 19.1 cm | 3.0 | 196 N | 0.87 | 6.7 | 30.3 | 30.7 | 35/78 | 18.7 | 0.5 mm | 0.10 | 16.5 mm |
| 4.5 | 2.5 | 0.60 | 400 ms | 160 ms | 240 ms | 0.20 | 40 ms | 8.0/12.0/2.00 | 1.06 | 17.0 cm | 3.0 | 221 N | 0.98 | 6.7 | 34.1 | 34.5 | 33/79 | 18.7 | 2.0 mm | 0.20 | 18.6 mm |
| 4.5 | 2.5 | 0.65 | 400 ms | 140 ms | 260 ms | 0.30 | 60 ms | 7.0/13.0/3.00 | 1.06 | 14.8 cm | 3.0 | 252 N | 1.12 | 6.7 | 38.9 | 39.3 | 33/79 | 18.7 | 4.4 mm | 0.29 | 19.7 mm |
| 4.5 | 2.5 | 0.70 | 400 ms | 120 ms | 280 ms | 0.40 | 80 ms | 6.0/14.0/4.00 | 1.06 | 12.7 cm | 3.0 | 294 N | 1.31 | 6.7 | 45.4 | 45.7 | 33/79 | 18.7 | 7.8 mm | 0.39 | 19.8 mm |
| 4.5 | 3.0 | 0.55 | 333 ms | 150 ms | 183 ms | 0.10 | 17 ms | 7.5/9.2/0.83 | 1.06 | 15.9 cm | 3.0 | 196 N | 0.87 | 5.6 | 30.3 | 30.6 | 33/79 | 15.6 | 0.3 mm | 0.08 | 11.5 mm |
| 4.5 | 3.0 | 0.60 | 333 ms | 133 ms | 200 ms | 0.20 | 33 ms | 6.7/10.0/1.67 | 1.06 | 14.1 cm | 3.0 | 221 N | 0.98 | 5.6 | 34.1 | 34.4 | 33/79 | 15.6 | 1.4 mm | 0.16 | 12.9 mm |
| 4.5 | 3.0 | 0.65 | 333 ms | 117 ms | 217 ms | 0.30 | 50 ms | 5.8/10.8/2.50 | 1.06 | 12.4 cm | 3.0 | 252 N | 1.12 | 5.6 | 38.9 | 39.2 | 33/79 | 15.6 | 3.1 mm | 0.25 | 13.7 mm |
| 4.5 | 3.0 | 0.70 | 333 ms | 100 ms | 233 ms | 0.40 | 67 ms | 5.0/11.7/3.33 | 1.06 | 10.6 cm | 3.0 | 294 N | 1.31 | 5.6 | 45.4 | 45.7 | 34/80 | 15.6 | 5.4 mm | 0.33 | 13.8 mm |
| 4.5 | 3.5 | 0.55 | 286 ms | 129 ms | 157 ms | 0.10 | 14 ms | 6.4/7.9/0.71 | 1.06 | 13.6 cm | 3.0 | 196 N | 0.87 | 4.8 | 30.3 | 30.5 | 33/79 | 13.4 | 0.3 mm | 0.07 | 8.4 mm |
| 4.5 | 3.5 | 0.60 | 286 ms | 114 ms | 171 ms | 0.20 | 29 ms | 5.7/8.6/1.43 | 1.06 | 12.1 cm | 3.0 | 221 N | 0.98 | 4.8 | 34.1 | 34.3 | 33/79 | 13.4 | 1.0 mm | 0.14 | 9.5 mm |
| 4.5 | 3.5 | 0.65 | 286 ms | 100 ms | 186 ms | 0.30 | 43 ms | 5.0/9.3/2.14 | 1.06 | 10.6 cm | 3.0 | 252 N | 1.12 | 4.8 | 38.9 | 39.1 | 33/80 | 13.4 | 2.3 mm | 0.21 | 10.1 mm |
| 4.5 | 3.5 | 0.70 | 286 ms | 86 ms | 200 ms | 0.40 | 57 ms | 4.3/10.0/2.86 | 1.06 | 9.1 cm | 3.0 | 294 N | 1.31 | 4.8 | 45.4 | 45.6 | 34/80 | 13.4 | 4.0 mm | 0.28 | 10.1 mm |
| 4.5 | 4.0 | 0.55 | 250 ms | 112 ms | 138 ms | 0.10 | 13 ms | 5.6/6.9/0.63 | 1.06 | 11.9 cm | 3.0 | 196 N | 0.87 | 4.2 | 30.3 | 30.5 | 33/79 | 11.7 | 0.2 mm | 0.06 | 6.5 mm |
| 4.5 | 4.0 | 0.60 | 250 ms | 100 ms | 150 ms | 0.20 | 25 ms | 5.0/7.5/1.25 | 1.06 | 10.6 cm | 3.0 | 221 N | 0.98 | 4.2 | 34.1 | 34.2 | 33/80 | 11.7 | 0.8 mm | 0.12 | 7.3 mm |
| 4.5 | 4.0 | 0.65 | 250 ms | 88 ms | 162 ms | 0.30 | 38 ms | 4.4/8.1/1.88 | 1.06 | 9.3 cm | 3.0 | 252 N | 1.12 | 4.2 | 38.9 | 39.1 | 33/80 | 11.7 | 1.7 mm | 0.18 | 7.7 mm |
| 4.5 | 4.0 | 0.70 | 250 ms | 75 ms | 175 ms | 0.40 | 50 ms | 3.8/8.8/2.50 | 1.06 | 8.0 cm | 3.0 | 294 N | 1.31 | 4.2 | 45.4 | 45.6 | 33/80 | 11.7 | 3.1 mm | 0.25 | 7.7 mm |
| 5.0 | 2.5 | 0.55 | 400 ms | 180 ms | 220 ms | 0.10 | 20 ms | 9.0/11.0/1.00 | 1.56 | 28.1 cm | 4.4 | 196 N | 0.87 | 9.8 | 30.3 | 31.1 | 33/75 | 27.5 | 0.5 mm | 0.10 | 16.5 mm |
| 5.0 | 2.5 | 0.60 | 400 ms | 160 ms | 240 ms | 0.20 | 40 ms | 8.0/12.0/2.00 | 1.56 | 25.0 cm | 4.4 | 221 N | 0.98 | 9.8 | 34.1 | 34.9 | 33/76 | 27.5 | 2.0 mm | 0.20 | 18.6 mm |
| 5.0 | 2.5 | 0.65 | 400 ms | 140 ms | 260 ms | 0.30 | 60 ms | 7.0/13.0/3.00 | 1.56 | 21.8 cm | 4.4 | 252 N | 1.12 | 9.8 | 38.9 | 39.7 | 29/77 | 27.5 | 4.4 mm | 0.29 | 19.7 mm |
| 5.0 | 2.5 | 0.70 | 400 ms | 120 ms | 280 ms | 0.40 | 80 ms | 6.0/14.0/4.00 | 1.56 | 18.7 cm | 4.4 | 294 N | 1.31 | 9.8 | 45.4 | 46.1 | 30/78 | 27.5 | 7.8 mm | 0.39 | 19.8 mm |
| 5.0 | 3.0 | 0.55 | 333 ms | 150 ms | 183 ms | 0.10 | 17 ms | 7.5/9.2/0.83 | 1.56 | 23.4 cm | 4.4 | 196 N | 0.87 | 8.2 | 30.3 | 30.9 | 33/77 | 23.0 | 0.3 mm | 0.08 | 11.5 mm |
| 5.0 | 3.0 | 0.60 | 333 ms | 133 ms | 200 ms | 0.20 | 33 ms | 6.7/10.0/1.67 | 1.56 | 20.8 cm | 4.4 | 221 N | 0.98 | 8.2 | 34.1 | 34.6 | 29/77 | 23.0 | 1.4 mm | 0.16 | 12.9 mm |
| 5.0 | 3.0 | 0.65 | 333 ms | 117 ms | 217 ms | 0.30 | 50 ms | 5.8/10.8/2.50 | 1.56 | 18.2 cm | 4.4 | 252 N | 1.12 | 8.2 | 38.9 | 39.5 | 30/78 | 23.0 | 3.1 mm | 0.25 | 13.7 mm |
| 5.0 | 3.0 | 0.70 | 333 ms | 100 ms | 233 ms | 0.40 | 67 ms | 5.0/11.7/3.33 | 1.56 | 15.6 cm | 4.4 | 294 N | 1.31 | 8.2 | 45.4 | 45.9 | 30/78 | 23.0 | 5.4 mm | 0.33 | 13.8 mm |
| 5.0 | 3.5 | 0.55 | 286 ms | 129 ms | 157 ms | 0.10 | 14 ms | 6.4/7.9/0.71 | 1.56 | 20.1 cm | 4.4 | 196 N | 0.87 | 7.0 | 30.3 | 30.8 | 29/77 | 19.7 | 0.3 mm | 0.07 | 8.4 mm |
| 5.0 | 3.5 | 0.60 | 286 ms | 114 ms | 171 ms | 0.20 | 29 ms | 5.7/8.6/1.43 | 1.56 | 17.8 cm | 4.4 | 221 N | 0.98 | 7.0 | 34.1 | 34.5 | 32/78 | 19.7 | 1.0 mm | 0.14 | 9.5 mm |
| 5.0 | 3.5 | 0.65 | 286 ms | 100 ms | 186 ms | 0.30 | 43 ms | 5.0/9.3/2.14 | 1.56 | 15.6 cm | 4.4 | 252 N | 1.12 | 7.0 | 38.9 | 39.3 | 30/78 | 19.7 | 2.3 mm | 0.21 | 10.1 mm |
| 5.0 | 3.5 | 0.70 | 286 ms | 86 ms | 200 ms | 0.40 | 57 ms | 4.3/10.0/2.86 | 1.56 | 13.4 cm | 4.4 | 294 N | 1.31 | 7.0 | 45.4 | 45.8 | 30/79 | 19.7 | 4.0 mm | 0.28 | 10.1 mm |
| 5.0 | 4.0 | 0.55 | 250 ms | 112 ms | 138 ms | 0.10 | 13 ms | 5.6/6.9/0.63 | 1.56 | 17.6 cm | 4.4 | 196 N | 0.87 | 6.1 | 30.3 | 30.7 | 30/78 | 17.2 | 0.2 mm | 0.06 | 6.5 mm |
| 5.0 | 4.0 | 0.60 | 250 ms | 100 ms | 150 ms | 0.20 | 25 ms | 5.0/7.5/1.25 | 1.56 | 15.6 cm | 4.4 | 221 N | 0.98 | 6.1 | 34.1 | 34.4 | 30/78 | 17.2 | 0.8 mm | 0.12 | 7.3 mm |
| 5.0 | 4.0 | 0.65 | 250 ms | 88 ms | 162 ms | 0.30 | 38 ms | 4.4/8.1/1.88 | 1.56 | 13.7 cm | 4.4 | 252 N | 1.12 | 6.1 | 38.9 | 39.2 | 30/79 | 17.2 | 1.7 mm | 0.18 | 7.7 mm |
| 5.0 | 4.0 | 0.70 | 250 ms | 75 ms | 175 ms | 0.40 | 50 ms | 3.8/8.8/2.50 | 1.56 | 11.7 cm | 4.4 | 294 N | 1.31 | 6.1 | 45.4 | 45.7 | 30/79 | 17.2 | 3.1 mm | 0.25 | 7.7 mm |
| 5.5 | 2.5 | 0.55 | 400 ms | 180 ms | 220 ms | 0.10 | 20 ms | 9.0/11.0/1.00 | 2.06 | 37.1 cm | 5.8 | 196 N | 0.87 | 13.0 | 30.3 | 31.6 | 25/71 | 36.4 | 0.5 mm | 0.10 | 16.5 mm |
| 5.5 | 2.5 | 0.60 | 400 ms | 160 ms | 240 ms | 0.20 | 40 ms | 8.0/12.0/2.00 | 2.06 | 33.0 cm | 5.8 | 221 N | 0.98 | 13.0 | 34.0 | 35.3 | 25/72 | 36.4 | 2.0 mm | 0.20 | 18.6 mm |
| 5.5 | 2.5 | 0.65 | 400 ms | 140 ms | 260 ms | 0.30 | 60 ms | 7.0/13.0/3.00 | 2.06 | 28.8 cm | 5.8 | 252 N | 1.12 | 13.0 | 38.9 | 40.1 | 26/74 | 36.4 | 4.4 mm | 0.29 | 19.7 mm |
| 5.5 | 2.5 | 0.70 | 400 ms | 120 ms | 280 ms | 0.40 | 80 ms | 6.0/14.0/4.00 | 2.06 | 24.7 cm | 5.8 | 294 N | 1.31 | 13.0 | 45.4 | 46.5 | 31/75 | 36.4 | 7.8 mm | 0.39 | 19.8 mm |
| 5.5 | 3.0 | 0.55 | 333 ms | 150 ms | 183 ms | 0.10 | 17 ms | 7.5/9.2/0.83 | 2.06 | 30.9 cm | 5.8 | 196 N | 0.87 | 10.8 | 30.3 | 31.3 | 25/73 | 30.3 | 0.3 mm | 0.08 | 11.5 mm |
| 5.5 | 3.0 | 0.60 | 333 ms | 133 ms | 200 ms | 0.20 | 33 ms | 6.7/10.0/1.67 | 2.06 | 27.5 cm | 5.8 | 221 N | 0.98 | 10.8 | 34.1 | 35.0 | 26/74 | 30.3 | 1.4 mm | 0.16 | 12.9 mm |
| 5.5 | 3.0 | 0.65 | 333 ms | 117 ms | 217 ms | 0.30 | 50 ms | 5.8/10.8/2.50 | 2.06 | 24.0 cm | 5.8 | 252 N | 1.12 | 10.8 | 38.9 | 39.8 | 26/75 | 30.3 | 3.1 mm | 0.25 | 13.7 mm |
| 5.5 | 3.0 | 0.70 | 333 ms | 100 ms | 233 ms | 0.40 | 67 ms | 5.0/11.7/3.33 | 2.06 | 20.6 cm | 5.8 | 294 N | 1.31 | 10.8 | 45.4 | 46.2 | 26/76 | 30.3 | 5.4 mm | 0.33 | 13.8 mm |
| 5.5 | 3.5 | 0.55 | 286 ms | 129 ms | 157 ms | 0.10 | 14 ms | 6.4/7.9/0.71 | 2.06 | 26.5 cm | 5.8 | 196 N | 0.87 | 9.3 | 30.3 | 31.1 | 26/75 | 26.0 | 0.3 mm | 0.07 | 8.4 mm |
| 5.5 | 3.5 | 0.60 | 286 ms | 114 ms | 171 ms | 0.20 | 29 ms | 5.7/8.6/1.43 | 2.06 | 23.5 cm | 5.8 | 221 N | 0.98 | 9.3 | 34.1 | 34.8 | 26/76 | 26.0 | 1.0 mm | 0.14 | 9.5 mm |
| 5.5 | 3.5 | 0.65 | 286 ms | 100 ms | 186 ms | 0.30 | 43 ms | 5.0/9.3/2.14 | 2.06 | 20.6 cm | 5.8 | 252 N | 1.12 | 9.3 | 38.9 | 39.6 | 26/76 | 26.0 | 2.3 mm | 0.21 | 10.1 mm |
| 5.5 | 3.5 | 0.70 | 286 ms | 86 ms | 200 ms | 0.40 | 57 ms | 4.3/10.0/2.86 | 2.06 | 17.7 cm | 5.8 | 294 N | 1.31 | 9.3 | 45.4 | 46.0 | 26/77 | 26.0 | 4.0 mm | 0.28 | 10.1 mm |
| 5.5 | 4.0 | 0.55 | 250 ms | 112 ms | 138 ms | 0.10 | 13 ms | 5.6/6.9/0.63 | 2.06 | 23.2 cm | 5.8 | 196 N | 0.87 | 8.1 | 30.3 | 30.9 | 30/76 | 22.7 | 0.2 mm | 0.06 | 6.5 mm |
| 5.5 | 4.0 | 0.60 | 250 ms | 100 ms | 150 ms | 0.20 | 25 ms | 5.0/7.5/1.25 | 2.06 | 20.6 cm | 5.8 | 221 N | 0.98 | 8.1 | 34.1 | 34.6 | 26/76 | 22.7 | 0.8 mm | 0.12 | 7.3 mm |
| 5.5 | 4.0 | 0.65 | 250 ms | 88 ms | 162 ms | 0.30 | 38 ms | 4.4/8.1/1.88 | 2.06 | 18.0 cm | 5.8 | 252 N | 1.12 | 8.1 | 38.9 | 39.4 | 30/77 | 22.7 | 1.7 mm | 0.18 | 7.7 mm |
| 5.5 | 4.0 | 0.70 | 250 ms | 75 ms | 175 ms | 0.40 | 50 ms | 3.8/8.8/2.50 | 2.06 | 15.5 cm | 5.8 | 294 N | 1.31 | 8.1 | 45.4 | 45.9 | 26/78 | 22.7 | 3.1 mm | 0.25 | 7.7 mm |

## Table B (v = 5.0 m/s, hub 3.44 m/s, v_ret 1.56 m/s). Swing joint rates and DC-curve utilisation vs swing height

Swing = body-frame recovery of the stance sweep S = v_ret t_st. The foot leaves the ground retracting at v_ret and must touch down retracting at v_ret (velocity-matched) so the pre-spun wheel rolls without slip. x profile 'hm' = cubic Hermite with boundary velocity -v_ret (smooth; acceleration 6 (S + v_ret t_sw)/t_sw^2 concentrated at the low-speed ends, which suits a DC curve); 'rest' = rest-to-rest cosine that ignores the boundary velocity (physically wrong at touchdown, shown as the optimistic reference). z: 2601 Hermite lift of h_s. Rates from IK of the sampled path; required torque = M q.. + 0.1 q. + 0.2 sign + 2 N.m gravity margin, no Coriolis/coupling; util = max over the swing of required / available on the DcMotor curve (>1 infeasible, inf = joint speed above no-load); (@) = swing phase of the max; lead = max PD position error (tau + Kd q.)/Kp the joint target must carry (hm); knee mean = 2 x knee range / t_sw, a profile-independent lower bound on the knee peak speed (no-load 9.52). X marks rows where knee util > 1 or thigh util (hm) > 1.

| f | s | t_sw | sweep | h_s | foot v_pk hm | foot a_pk hm | thigh w_pk hm | thigh util hm (@) | thigh util rest | knee w_pk | knee mean | knee util | knee tau_pk | lead th/kn | knee range | thigh range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.0 | 0.55 | 275 ms | 35.1 cm | 3 cm | 2.69 m/s | 61 m/s2 | 9.2 | 1.54 (0.99) | 0.53 | 7.1 | 3.9 | 0.43 **X** | 17.3 | 1.22/0.52 rad | [-1.63, -1.09] | [-0.00, 1.05] |
| 2.0 | 0.55 | 275 ms | 35.1 cm | 5 cm | 2.69 m/s | 61 m/s2 | 9.8 | 1.62 (0.99) | 0.64 | 8.2 | 4.7 | 0.49 **X** | 19.4 | 1.28/0.59 rad | [-1.74, -1.10] | [0.00, 1.08] |
| 2.0 | 0.55 | 275 ms | 35.1 cm | 8 cm | 2.69 m/s | 61 m/s2 | 10.8 | 1.73 (0.99) | 0.84 | 9.8 | 5.8 | inf **X** | 22.7 | 1.36/0.68 rad | [-1.90, -1.11] | [0.01, 1.15] |
| 2.0 | 0.55 | 275 ms | 35.1 cm | 10 cm | 2.69 m/s | 61 m/s2 | 11.5 | 1.81 (0.99) | 0.99 | 10.8 | 6.5 | inf **X** | 25.0 | 1.41/0.74 rad | [-2.01, -1.11] | [0.01, 1.20] |
| 2.0 | 0.60 | 300 ms | 31.2 cm | 3 cm | 2.34 m/s | 51 m/s2 | 8.0 | 1.26 (0.99) | 0.38 | 5.9 | 3.2 | 0.28 **X** | 13.4 | 1.03/0.41 rad | [-1.63, -1.15] | [0.06, 1.03] |
| 2.0 | 0.60 | 300 ms | 31.2 cm | 5 cm | 2.34 m/s | 51 m/s2 | 8.5 | 1.32 (0.99) | 0.46 | 6.9 | 3.9 | 0.33 **X** | 15.0 | 1.08/0.46 rad | [-1.74, -1.16] | [0.06, 1.07] |
| 2.0 | 0.60 | 300 ms | 31.2 cm | 8 cm | 2.34 m/s | 51 m/s2 | 9.4 | 1.41 (0.99) | 0.60 | 8.4 | 4.9 | 0.49 **X** | 17.7 | 1.14/0.54 rad | [-1.90, -1.17] | [0.07, 1.14] |
| 2.0 | 0.60 | 300 ms | 31.2 cm | 10 cm | 2.34 m/s | 51 m/s2 | 10.0 | 1.48 (0.99) | 0.71 | 9.3 | 5.5 | 1.86 **X** | 19.5 | 1.19/0.59 rad | [-2.01, -1.17] | [0.07, 1.18] |
| 2.0 | 0.65 | 325 ms | 27.3 cm | 3 cm | 2.04 m/s | 44 m/s2 | 6.9 | 1.05 (0.99) | 0.30 | 4.9 | 2.6 | 0.19 **X** | 10.6 | 0.88/0.33 rad | [-1.63, -1.20] | [0.12, 1.02] |
| 2.0 | 0.65 | 325 ms | 27.3 cm | 5 cm | 2.04 m/s | 44 m/s2 | 7.4 | 1.10 (0.99) | 0.35 | 5.9 | 3.2 | 0.23 **X** | 11.9 | 0.92/0.37 rad | [-1.74, -1.21] | [0.12, 1.06] |
| 2.0 | 0.65 | 325 ms | 27.3 cm | 8 cm | 2.04 m/s | 44 m/s2 | 8.2 | 1.18 (0.99) | 0.44 | 7.2 | 4.2 | 0.28 **X** | 14.0 | 0.98/0.43 rad | [-1.90, -1.23] | [0.13, 1.12] |
| 2.0 | 0.65 | 325 ms | 27.3 cm | 10 cm | 2.04 m/s | 44 m/s2 | 8.7 | 1.23 (0.99) | 0.52 | 8.1 | 4.8 | 0.38 **X** | 15.5 | 1.02/0.47 rad | [-2.01, -1.23] | [0.13, 1.17] |
| 2.0 | 0.70 | 350 ms | 23.4 cm | 3 cm | 1.78 m/s | 38 m/s2 | 6.0 | 0.88 (0.99) | 0.24 | 4.1 | 2.1 | 0.14 | 8.6 | 0.77/0.26 rad | [-1.63, -1.25] | [0.17, 1.01] |
| 2.0 | 0.70 | 350 ms | 23.4 cm | 5 cm | 1.78 m/s | 38 m/s2 | 6.5 | 0.93 (0.99) | 0.27 | 5.0 | 2.7 | 0.16 | 9.6 | 0.80/0.29 rad | [-1.74, -1.26] | [0.18, 1.05] |
| 2.0 | 0.70 | 350 ms | 23.4 cm | 8 cm | 1.78 m/s | 38 m/s2 | 7.1 | 1.00 (0.99) | 0.34 | 6.2 | 3.6 | 0.20 | 11.3 | 0.85/0.35 rad | [-1.90, -1.27] | [0.19, 1.11] |
| 2.0 | 0.70 | 350 ms | 23.4 cm | 10 cm | 1.78 m/s | 38 m/s2 | 7.6 | 1.04 (0.99) | 0.39 | 7.0 | 4.1 | 0.24 **X** | 12.5 | 0.89/0.38 rad | [-2.01, -1.28] | [0.19, 1.15] |
| 2.5 | 0.55 | 220 ms | 28.1 cm | 3 cm | 2.69 m/s | 77 m/s2 | 9.2 | 1.84 (0.99) | 0.62 | 6.5 | 3.6 | 0.37 **X** | 18.2 | 1.46/0.54 rad | [-1.63, -1.22] | [0.15, 1.01] |
| 2.5 | 0.55 | 220 ms | 28.1 cm | 5 cm | 2.69 m/s | 77 m/s2 | 9.9 | 1.96 (0.99) | 0.77 | 8.0 | 4.6 | 0.48 **X** | 21.6 | 1.54/0.63 rad | [-1.74, -1.23] | [0.15, 1.04] |
| 2.5 | 0.55 | 220 ms | 28.1 cm | 8 cm | 2.69 m/s | 77 m/s2 | 10.9 | 2.13 (0.99) | 1.02 | 10.0 | 6.1 | inf **X** | 27.0 | 1.67/0.77 rad | [-1.90, -1.24] | [0.16, 1.10] |
| 2.5 | 0.55 | 220 ms | 28.1 cm | 10 cm | 2.69 m/s | 77 m/s2 | 11.6 | 2.24 (0.99) | 1.22 | 11.3 | 7.0 | inf **X** | 30.8 | 1.75/0.86 rad | [-2.01, -1.24] | [0.16, 1.14] |
| 2.5 | 0.60 | 240 ms | 25.0 cm | 3 cm | 2.34 m/s | 64 m/s2 | 8.0 | 1.52 (0.99) | 0.47 | 5.5 | 3.0 | 0.26 **X** | 14.3 | 1.23/0.42 rad | [-1.63, -1.26] | [0.20, 1.00] |
| 2.5 | 0.60 | 240 ms | 25.0 cm | 5 cm | 2.34 m/s | 64 m/s2 | 8.6 | 1.62 (0.99) | 0.56 | 6.8 | 3.9 | 0.32 **X** | 17.0 | 1.30/0.50 rad | [-1.74, -1.27] | [0.20, 1.03] |
| 2.5 | 0.60 | 240 ms | 25.0 cm | 8 cm | 2.34 m/s | 64 m/s2 | 9.5 | 1.76 (0.99) | 0.74 | 8.7 | 5.2 | 0.71 **X** | 21.4 | 1.41/0.62 rad | [-1.90, -1.28] | [0.21, 1.09] |
| 2.5 | 0.60 | 240 ms | 25.0 cm | 10 cm | 2.34 m/s | 64 m/s2 | 10.1 | 1.86 (0.99) | 0.88 | 9.9 | 6.1 | inf **X** | 24.5 | 1.48/0.69 rad | [-2.01, -1.28] | [0.21, 1.13] |
| 2.5 | 0.65 | 260 ms | 21.8 cm | 3 cm | 2.04 m/s | 55 m/s2 | 6.9 | 1.27 (0.99) | 0.37 | 4.6 | 2.5 | 0.19 **X** | 11.5 | 1.05/0.34 rad | [-1.63, -1.30] | [0.24, 0.98] |
| 2.5 | 0.65 | 260 ms | 21.8 cm | 5 cm | 2.04 m/s | 55 m/s2 | 7.5 | 1.35 (0.99) | 0.44 | 5.9 | 3.4 | 0.24 **X** | 13.6 | 1.12/0.40 rad | [-1.74, -1.30] | [0.25, 1.01] |
| 2.5 | 0.65 | 260 ms | 21.8 cm | 8 cm | 2.04 m/s | 55 m/s2 | 8.3 | 1.48 (0.99) | 0.56 | 7.6 | 4.6 | 0.35 **X** | 17.2 | 1.21/0.50 rad | [-1.90, -1.31] | [0.25, 1.07] |
| 2.5 | 0.65 | 260 ms | 21.8 cm | 10 cm | 2.04 m/s | 55 m/s2 | 8.8 | 1.56 (0.99) | 0.65 | 8.7 | 5.3 | 0.68 **X** | 19.8 | 1.27/0.56 rad | [-2.01, -1.31] | [0.26, 1.12] |
| 2.5 | 0.70 | 280 ms | 18.7 cm | 3 cm | 1.78 m/s | 47 m/s2 | 6.0 | 1.07 (0.99) | 0.30 | 3.9 | 2.1 | 0.14 **X** | 9.3 | 0.91/0.27 rad | [-1.63, -1.33] | [0.28, 0.97] |
| 2.5 | 0.70 | 280 ms | 18.7 cm | 5 cm | 1.78 m/s | 47 m/s2 | 6.5 | 1.15 (0.99) | 0.36 | 5.1 | 2.9 | 0.18 **X** | 11.1 | 0.97/0.33 rad | [-1.74, -1.33] | [0.29, 1.00] |
| 2.5 | 0.70 | 280 ms | 18.7 cm | 8 cm | 1.78 m/s | 47 m/s2 | 7.3 | 1.26 (0.99) | 0.44 | 6.7 | 4.0 | 0.25 **X** | 14.0 | 1.05/0.41 rad | [-1.90, -1.34] | [0.30, 1.06] |
| 2.5 | 0.70 | 280 ms | 18.7 cm | 10 cm | 1.78 m/s | 47 m/s2 | 7.8 | 1.33 (0.99) | 0.50 | 7.8 | 4.7 | 0.35 **X** | 16.2 | 1.11/0.46 rad | [-2.01, -1.34] | [0.30, 1.10] |
| 3.0 | 0.55 | 183 ms | 23.4 cm | 3 cm | 2.69 m/s | 92 m/s2 | 9.2 | 2.17 (0.99) | 0.74 | 6.3 | 3.6 | 0.37 **X** | 20.1 | 1.71/0.57 rad | [-1.63, -1.29] | [0.25, 0.97] |
| 3.0 | 0.55 | 183 ms | 23.4 cm | 5 cm | 2.69 m/s | 92 m/s2 | 9.9 | 2.33 (0.99) | 0.91 | 8.1 | 4.8 | 0.56 **X** | 25.2 | 1.83/0.71 rad | [-1.74, -1.30] | [0.25, 1.00] |
| 3.0 | 0.55 | 183 ms | 23.4 cm | 8 cm | 2.69 m/s | 92 m/s2 | 11.0 | 2.58 (0.99) | 1.25 | 10.6 | 6.5 | inf **X** | 33.2 | 2.02/0.90 rad | [-1.90, -1.30] | [0.25, 1.06] |
| 3.0 | 0.55 | 183 ms | 23.4 cm | 10 cm | 2.69 m/s | 92 m/s2 | 11.8 | 2.75 (0.99) | 1.50 | 12.2 | 7.6 | inf **X** | 38.6 | 2.14/1.03 rad | [-2.01, -1.30] | [0.26, 1.10] |
| 3.0 | 0.60 | 200 ms | 20.8 cm | 3 cm | 2.34 m/s | 77 m/s2 | 8.0 | 1.79 (0.99) | 0.58 | 5.4 | 3.0 | 0.27 **X** | 15.9 | 1.44/0.46 rad | [-1.63, -1.32] | [0.28, 0.96] |
| 3.0 | 0.60 | 200 ms | 20.8 cm | 5 cm | 2.34 m/s | 77 m/s2 | 8.6 | 1.94 (0.99) | 0.69 | 7.0 | 4.1 | 0.35 **X** | 20.0 | 1.55/0.57 rad | [-1.74, -1.33] | [0.29, 0.99] |
| 3.0 | 0.60 | 200 ms | 20.8 cm | 8 cm | 2.34 m/s | 77 m/s2 | 9.6 | 2.15 (0.99) | 0.91 | 9.3 | 5.7 | 2.53 **X** | 26.6 | 1.71/0.73 rad | [-1.90, -1.33] | [0.29, 1.05] |
| 3.0 | 0.60 | 200 ms | 20.8 cm | 10 cm | 2.34 m/s | 77 m/s2 | 10.3 | 2.29 (0.99) | 1.08 | 10.8 | 6.7 | inf **X** | 31.1 | 1.81/0.84 rad | [-2.01, -1.33] | [0.30, 1.09] |
| 3.0 | 0.65 | 217 ms | 18.2 cm | 3 cm | 2.04 m/s | 66 m/s2 | 6.9 | 1.50 (0.99) | 0.46 | 4.6 | 2.6 | 0.21 **X** | 12.8 | 1.23/0.37 rad | [-1.63, -1.34] | [0.32, 0.95] |
| 3.0 | 0.65 | 217 ms | 18.2 cm | 5 cm | 2.04 m/s | 66 m/s2 | 7.5 | 1.63 (0.99) | 0.56 | 6.1 | 3.6 | 0.27 **X** | 16.1 | 1.32/0.46 rad | [-1.74, -1.35] | [0.33, 0.98] |
| 3.0 | 0.65 | 217 ms | 18.2 cm | 8 cm | 2.04 m/s | 66 m/s2 | 8.4 | 1.81 (0.99) | 0.70 | 8.3 | 5.1 | 0.54 **X** | 21.7 | 1.46/0.60 rad | [-1.90, -1.35] | [0.33, 1.03] |
| 3.0 | 0.65 | 217 ms | 18.2 cm | 10 cm | 2.04 m/s | 66 m/s2 | 9.0 | 1.94 (0.99) | 0.81 | 9.6 | 6.0 | inf **X** | 25.5 | 1.56/0.69 rad | [-2.01, -1.36] | [0.33, 1.08] |
| 3.0 | 0.70 | 233 ms | 15.6 cm | 3 cm | 1.78 m/s | 57 m/s2 | 6.1 | 1.27 (0.99) | 0.37 | 4.0 | 2.2 | 0.16 **X** | 10.4 | 1.06/0.29 rad | [-1.63, -1.37] | [0.36, 0.93] |
| 3.0 | 0.70 | 233 ms | 15.6 cm | 5 cm | 1.78 m/s | 57 m/s2 | 6.6 | 1.38 (0.99) | 0.45 | 5.4 | 3.2 | 0.21 **X** | 13.1 | 1.15/0.37 rad | [-1.74, -1.37] | [0.36, 0.96] |
| 3.0 | 0.70 | 233 ms | 15.6 cm | 8 cm | 1.78 m/s | 57 m/s2 | 7.4 | 1.55 (0.99) | 0.58 | 7.4 | 4.5 | 0.34 **X** | 17.8 | 1.27/0.49 rad | [-1.90, -1.38] | [0.37, 1.02] |
| 3.0 | 0.70 | 233 ms | 15.6 cm | 10 cm | 1.78 m/s | 57 m/s2 | 7.9 | 1.66 (0.99) | 0.67 | 8.6 | 5.4 | 0.66 **X** | 21.1 | 1.35/0.57 rad | [-2.01, -1.38] | [0.37, 1.06] |
| 3.5 | 0.55 | 157 ms | 20.1 cm | 3 cm | 2.69 m/s | 107 m/s2 | 9.2 | 2.51 (0.99) | 0.89 | 6.3 | 3.7 | 0.39 **X** | 22.6 | 1.97/0.63 rad | [-1.63, -1.34] | [0.31, 0.94] |
| 3.5 | 0.55 | 157 ms | 20.1 cm | 5 cm | 2.69 m/s | 107 m/s2 | 10.1 | 2.74 (0.99) | 1.09 | 8.4 | 5.1 | 0.75 **X** | 29.8 | 2.14/0.81 rad | [-1.74, -1.34] | [0.32, 0.97] |
| 3.5 | 0.55 | 157 ms | 20.1 cm | 8 cm | 2.69 m/s | 107 m/s2 | 11.2 | 3.09 (0.99) | 1.51 | 11.4 | 7.1 | inf **X** | 40.6 | 2.41/1.07 rad | [-1.90, -1.34] | [0.32, 1.03] |
| 3.5 | 0.55 | 157 ms | 20.1 cm | 10 cm | 2.69 m/s | 107 m/s2 | 12.0 | 3.32 (0.99) | 1.81 | 13.3 | 8.4 | inf **X** | 47.8 | 2.58/1.25 rad | [-2.01, -1.34] | [0.32, 1.07] |
| 3.5 | 0.60 | 171 ms | 17.8 cm | 3 cm | 2.34 m/s | 90 m/s2 | 8.0 | 2.08 (0.99) | 0.70 | 5.4 | 3.2 | 0.30 **X** | 17.9 | 1.66/0.50 rad | [-1.63, -1.35] | [0.34, 0.93] |
| 3.5 | 0.60 | 171 ms | 17.8 cm | 5 cm | 2.34 m/s | 90 m/s2 | 8.8 | 2.28 (0.99) | 0.85 | 7.4 | 4.5 | 0.43 **X** | 23.8 | 1.81/0.65 rad | [-1.74, -1.36] | [0.35, 0.96] |
| 3.5 | 0.60 | 171 ms | 17.8 cm | 8 cm | 2.34 m/s | 90 m/s2 | 9.8 | 2.58 (0.99) | 1.11 | 10.1 | 6.3 | inf **X** | 32.9 | 2.03/0.88 rad | [-1.90, -1.36] | [0.35, 1.02] |
| 3.5 | 0.60 | 171 ms | 17.8 cm | 10 cm | 2.34 m/s | 90 m/s2 | 10.5 | 2.77 (0.99) | 1.32 | 11.8 | 7.5 | inf **X** | 38.9 | 2.18/1.02 rad | [-2.01, -1.36] | [0.36, 1.06] |
| 3.5 | 0.65 | 186 ms | 15.6 cm | 3 cm | 2.04 m/s | 77 m/s2 | 7.0 | 1.75 (0.99) | 0.56 | 4.7 | 2.7 | 0.23 **X** | 14.5 | 1.42/0.41 rad | [-1.63, -1.37] | [0.38, 0.92] |
| 3.5 | 0.65 | 186 ms | 15.6 cm | 5 cm | 2.04 m/s | 77 m/s2 | 7.7 | 1.92 (0.99) | 0.69 | 6.5 | 3.9 | 0.31 **X** | 19.3 | 1.55/0.53 rad | [-1.74, -1.38] | [0.38, 0.95] |
| 3.5 | 0.65 | 186 ms | 15.6 cm | 8 cm | 2.04 m/s | 77 m/s2 | 8.6 | 2.18 (0.99) | 0.89 | 9.0 | 5.6 | 1.19 **X** | 27.0 | 1.75/0.72 rad | [-1.90, -1.38] | [0.39, 1.01] |
| 3.5 | 0.65 | 186 ms | 15.6 cm | 10 cm | 2.04 m/s | 77 m/s2 | 9.2 | 2.35 (0.99) | 1.02 | 10.6 | 6.7 | inf **X** | 32.2 | 1.88/0.85 rad | [-2.01, -1.38] | [0.39, 1.05] |
| 3.5 | 0.70 | 200 ms | 13.4 cm | 3 cm | 1.78 m/s | 66 m/s2 | 6.1 | 1.48 (0.99) | 0.45 | 4.1 | 2.4 | 0.17 **X** | 11.8 | 1.22/0.33 rad | [-1.63, -1.39] | [0.41, 0.91] |
| 3.5 | 0.70 | 200 ms | 13.4 cm | 5 cm | 1.78 m/s | 66 m/s2 | 6.7 | 1.63 (0.99) | 0.57 | 5.8 | 3.5 | 0.24 **X** | 15.8 | 1.34/0.44 rad | [-1.74, -1.39] | [0.41, 0.94] |
| 3.5 | 0.70 | 200 ms | 13.4 cm | 8 cm | 1.78 m/s | 66 m/s2 | 7.6 | 1.86 (0.99) | 0.75 | 8.1 | 5.1 | 0.52 **X** | 22.4 | 1.51/0.60 rad | [-1.90, -1.39] | [0.42, 0.99] |
| 3.5 | 0.70 | 200 ms | 13.4 cm | 10 cm | 1.78 m/s | 66 m/s2 | 8.1 | 2.02 (0.99) | 0.86 | 9.6 | 6.1 | inf **X** | 26.8 | 1.63/0.71 rad | [-2.01, -1.39] | [0.42, 1.03] |
| 4.0 | 0.55 | 138 ms | 17.5 cm | 3 cm | 2.69 m/s | 123 m/s2 | 9.3 | 2.86 (0.99) | 1.05 | 6.5 | 3.8 | 0.42 **X** | 25.7 | 2.24/0.70 rad | [-1.63, -1.36] | [0.36, 0.92] |
| 4.0 | 0.55 | 138 ms | 17.5 cm | 5 cm | 2.69 m/s | 123 m/s2 | 10.2 | 3.17 (0.99) | 1.29 | 8.9 | 5.5 | 1.19 **X** | 35.1 | 2.48/0.93 rad | [-1.74, -1.36] | [0.36, 0.95] |
| 4.0 | 0.55 | 138 ms | 17.5 cm | 8 cm | 2.69 m/s | 123 m/s2 | 11.5 | 3.64 (0.99) | 1.82 | 12.3 | 7.8 | inf **X** | 49.2 | 2.83/1.28 rad | [-1.90, -1.37] | [0.37, 1.00] |
| 4.0 | 0.55 | 138 ms | 17.5 cm | 10 cm | 2.69 m/s | 123 m/s2 | 12.3 | 3.94 (0.99) | 2.19 | 14.5 | 9.3 | inf **X** | 58.6 | 3.07/1.51 rad | [-2.01, -1.37] | [0.37, 1.04] |
| 4.0 | 0.60 | 150 ms | 15.6 cm | 3 cm | 2.34 m/s | 103 m/s2 | 8.1 | 2.38 (0.99) | 0.83 | 5.6 | 3.3 | 0.32 **X** | 20.5 | 1.89/0.56 rad | [-1.63, -1.38] | [0.39, 0.91] |
| 4.0 | 0.60 | 150 ms | 15.6 cm | 5 cm | 2.34 m/s | 103 m/s2 | 8.9 | 2.65 (0.99) | 1.04 | 7.8 | 4.8 | 0.56 **X** | 28.4 | 2.09/0.76 rad | [-1.74, -1.38] | [0.39, 0.94] |
| 4.0 | 0.60 | 150 ms | 15.6 cm | 8 cm | 2.34 m/s | 103 m/s2 | 10.0 | 3.04 (0.99) | 1.35 | 11.0 | 7.0 | inf **X** | 40.2 | 2.39/1.05 rad | [-1.90, -1.38] | [0.40, 0.99] |
| 4.0 | 0.60 | 150 ms | 15.6 cm | 10 cm | 2.34 m/s | 103 m/s2 | 10.8 | 3.31 (0.99) | 1.60 | 13.0 | 8.3 | inf **X** | 48.0 | 2.60/1.24 rad | [-2.01, -1.38] | [0.40, 1.03] |
| 4.0 | 0.65 | 162 ms | 13.6 cm | 3 cm | 2.04 m/s | 88 m/s2 | 7.0 | 2.00 (0.99) | 0.66 | 4.9 | 2.9 | 0.25 **X** | 16.6 | 1.61/0.46 rad | [-1.63, -1.39] | [0.42, 0.90] |
| 4.0 | 0.65 | 162 ms | 13.6 cm | 5 cm | 2.04 m/s | 88 m/s2 | 7.8 | 2.23 (0.99) | 0.84 | 7.0 | 4.3 | 0.39 **X** | 23.2 | 1.79/0.62 rad | [-1.74, -1.39] | [0.42, 0.93] |
| 4.0 | 0.65 | 162 ms | 13.6 cm | 8 cm | 2.04 m/s | 88 m/s2 | 8.8 | 2.58 (0.99) | 1.11 | 9.9 | 6.3 | inf **X** | 33.2 | 2.05/0.87 rad | [-1.90, -1.39] | [0.43, 0.98] |
| 4.0 | 0.65 | 162 ms | 13.6 cm | 10 cm | 2.04 m/s | 88 m/s2 | 9.5 | 2.81 (0.99) | 1.29 | 11.7 | 7.5 | inf **X** | 39.9 | 2.23/1.03 rad | [-2.01, -1.39] | [0.43, 1.02] |
| 4.0 | 0.70 | 175 ms | 11.7 cm | 3 cm | 1.78 m/s | 76 m/s2 | 6.2 | 1.70 (0.99) | 0.54 | 4.3 | 2.6 | 0.20 **X** | 13.6 | 1.39/0.37 rad | [-1.63, -1.40] | [0.44, 0.88] |
| 4.0 | 0.70 | 175 ms | 11.7 cm | 5 cm | 1.78 m/s | 76 m/s2 | 6.8 | 1.91 (0.99) | 0.70 | 6.3 | 3.8 | 0.30 **X** | 19.2 | 1.55/0.51 rad | [-1.74, -1.40] | [0.45, 0.92] |
| 4.0 | 0.70 | 175 ms | 11.7 cm | 8 cm | 1.78 m/s | 76 m/s2 | 7.8 | 2.21 (0.99) | 0.93 | 9.0 | 5.7 | 1.09 **X** | 27.8 | 1.78/0.73 rad | [-1.90, -1.41] | [0.45, 0.97] |
| 4.0 | 0.70 | 175 ms | 11.7 cm | 10 cm | 1.78 m/s | 76 m/s2 | 8.4 | 2.41 (0.99) | 1.09 | 10.7 | 6.8 | inf **X** | 33.5 | 1.94/0.87 rad | [-2.01, -1.41] | [0.46, 1.01] |

## Table B2 (v = 5.0 m/s). Largest swing height with knee AND thigh utilisation <= 1.0 / <= 0.8

Velocity-matched Hermite x profile ('hm') and the rest-to-rest cosine reference ('rest', ignores the boundary velocity, optimistic). Two retraction designs: hub at the 3.44 m/s ceiling (zero thrust) and hub at 3.0 m/s (+20 N thrust per stance wheel, Table E). 'binding' names the joint that first exceeds util 1 as h_s grows (thigh@0.99 = at touchdown, the velocity reversal); 0.0 cm means infeasible even with no lift.

| f | s | t_sw | hub | sweep | hm: h_s max (<=1) | h_s max (<=0.8) | binding | rest: h_s max (<=1) | h_s max (<=0.8) | binding |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.0 | 0.55 | 275 ms | 3.44 | 35.1 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 9.5 cm | 7.0 cm | knee |
| 2.0 | 0.55 | 275 ms | 3.00 | 45.0 cm | 0.0 cm | 0.0 cm | both | 5.5 cm | 3.0 cm | both |
| 2.0 | 0.60 | 300 ms | 3.44 | 31.2 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 12.5 cm | 11.5 cm | knee |
| 2.0 | 0.60 | 300 ms | 3.00 | 40.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 9.0 cm | 7.5 cm | knee |
| 2.0 | 0.65 | 325 ms | 3.44 | 27.3 cm | 2.0 cm | 0.0 cm | thigh@0.99 | 15.0 cm | 15.0 cm | knee |
| 2.0 | 0.65 | 325 ms | 3.00 | 35.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 12.5 cm | 11.5 cm | knee |
| 2.0 | 0.70 | 350 ms | 3.44 | 23.4 cm | 9.0 cm | 0.0 cm | thigh@0.99 | 18.0 cm | 17.5 cm | knee |
| 2.0 | 0.70 | 350 ms | 3.00 | 30.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 16.0 cm | 15.5 cm | knee |
| 2.5 | 0.55 | 220 ms | 3.44 | 28.1 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 7.5 cm | 5.0 cm | thigh@0.44 |
| 2.5 | 0.55 | 220 ms | 3.00 | 36.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 4.0 cm | 1.5 cm | thigh@0.44 |
| 2.5 | 0.60 | 240 ms | 3.44 | 25.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 10.0 cm | 8.5 cm | knee |
| 2.5 | 0.60 | 240 ms | 3.00 | 32.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 8.0 cm | 5.5 cm | both |
| 2.5 | 0.65 | 260 ms | 3.44 | 21.8 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 12.0 cm | 12.0 cm | knee |
| 2.5 | 0.65 | 260 ms | 3.00 | 28.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 10.5 cm | 9.0 cm | knee |
| 2.5 | 0.70 | 280 ms | 3.44 | 18.7 cm | 1.5 cm | 0.0 cm | thigh@0.99 | 14.0 cm | 13.5 cm | knee |
| 2.5 | 0.70 | 280 ms | 3.00 | 24.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 13.0 cm | 12.5 cm | knee |
| 3.0 | 0.55 | 183 ms | 3.44 | 23.4 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 5.5 cm | 3.5 cm | thigh@0.45 |
| 3.0 | 0.55 | 183 ms | 3.00 | 30.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 2.5 cm | 1.0 cm | thigh@0.43 |
| 3.0 | 0.60 | 200 ms | 3.44 | 20.8 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 8.5 cm | 6.5 cm | knee |
| 3.0 | 0.60 | 200 ms | 3.00 | 26.7 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 6.0 cm | 4.0 cm | thigh@0.44 |
| 3.0 | 0.65 | 217 ms | 3.44 | 18.2 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 10.0 cm | 9.5 cm | knee |
| 3.0 | 0.65 | 217 ms | 3.00 | 23.3 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 9.0 cm | 7.0 cm | knee |
| 3.0 | 0.70 | 233 ms | 3.44 | 15.6 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 11.5 cm | 11.0 cm | knee |
| 3.0 | 0.70 | 233 ms | 3.00 | 20.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 10.5 cm | 10.5 cm | knee |
| 3.5 | 0.55 | 157 ms | 3.44 | 20.1 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 4.0 cm | 2.0 cm | thigh@0.45 |
| 3.5 | 0.55 | 157 ms | 3.00 | 25.7 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 2.0 cm | 0.0 cm | thigh@0.43 |
| 3.5 | 0.60 | 171 ms | 3.44 | 17.8 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 6.5 cm | 4.0 cm | thigh@0.47 |
| 3.5 | 0.60 | 171 ms | 3.00 | 22.9 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 4.5 cm | 2.5 cm | thigh@0.45 |
| 3.5 | 0.65 | 186 ms | 3.44 | 15.6 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 8.5 cm | 6.5 cm | knee |
| 3.5 | 0.65 | 186 ms | 3.00 | 20.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 7.5 cm | 5.0 cm | both |
| 3.5 | 0.70 | 200 ms | 3.44 | 13.4 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 9.5 cm | 9.0 cm | knee |
| 3.5 | 0.70 | 200 ms | 3.00 | 17.1 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 9.0 cm | 8.0 cm | knee |
| 4.0 | 0.55 | 138 ms | 3.44 | 17.5 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 2.5 cm | 0.5 cm | thigh@0.99 |
| 4.0 | 0.55 | 138 ms | 3.00 | 22.5 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 0.5 cm | 0.0 cm | thigh@0.99 |
| 4.0 | 0.60 | 150 ms | 3.44 | 15.6 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 4.5 cm | 2.5 cm | thigh@0.99 |
| 4.0 | 0.60 | 150 ms | 3.00 | 20.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 3.0 cm | 1.0 cm | thigh@0.99 |
| 4.0 | 0.65 | 162 ms | 3.44 | 13.6 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 6.5 cm | 4.5 cm | thigh@0.99 |
| 4.0 | 0.65 | 162 ms | 3.00 | 17.5 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 5.5 cm | 3.0 cm | thigh@0.99 |
| 4.0 | 0.70 | 175 ms | 3.44 | 11.7 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 8.5 cm | 6.0 cm | knee |
| 4.0 | 0.70 | 175 ms | 3.00 | 15.0 cm | 0.0 cm | 0.0 cm | thigh@0.99 | 8.0 cm | 5.5 cm | both |

## Table B3. Time-optimal velocity-matched thigh swing: minimum swing time vs available t_sw

Thigh alone (knee frozen, no lift, foot x = -L q with L = 0.3545, M = 0.168 kg m^2): starts retracting at v_ret, ends retracting at v_ret, net forward displacement S = v_ret t_st. Bang-bang on the DcMotor curve: full 40 N.m when braking, 40 (1 - |w|/19.03) when driving, losses 0.1 w + 0.2 + 2 N.m. No trajectory can beat t_min, so t_min / t_sw > 1 is infeasible for any TG profile and > 0.8 leaves no room for the lift. 'v_max' is the body speed at which t_min = t_sw for that (f, s), for hub 3.44 and hub 3.0 m/s.

| f | s | t_sw | v=5.0 hub 3.44: S | t_min | t_min/t_sw | w_pk | v=5.0 hub 3.0: S | t_min | t_min/t_sw | v=4.5 hub 3.44: t_min/t_sw | v=4.0 hub 3.44: t_min/t_sw | v_max (hub 3.44) | v_max (hub 3.0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.0 | 0.55 | 275 ms | 35.1 cm | 195 ms | 0.71 | 12.5 rad/s | 45.0 cm | 235 ms | 0.85 | 0.54 | 0.36 | 5.88 m/s | 5.44 m/s |
| 2.0 | 0.60 | 300 ms | 31.2 cm | 186 ms | 0.62 | 12.0 rad/s | 40.0 cm | 224 ms | 0.75 | 0.47 | 0.31 | 6.29 m/s | 5.85 m/s |
| 2.0 | 0.65 | 325 ms | 27.3 cm | 177 ms | 0.54 | 11.5 rad/s | 35.0 cm | 213 ms | 0.66 | 0.41 | 0.27 | 6.71 m/s | 6.27 m/s |
| 2.0 | 0.70 | 350 ms | 23.4 cm | 167 ms | 0.48 | 11.0 rad/s | 30.0 cm | 202 ms | 0.58 | 0.36 | 0.24 | 7.13 m/s | 6.69 m/s |
| 2.5 | 0.55 | 220 ms | 28.1 cm | 179 ms | 0.81 | 11.6 rad/s | 36.0 cm | 215 ms | 0.98 | 0.62 | 0.41 | 5.49 m/s | 5.05 m/s |
| 2.5 | 0.60 | 240 ms | 25.0 cm | 171 ms | 0.71 | 11.2 rad/s | 32.0 cm | 206 ms | 0.86 | 0.54 | 0.36 | 5.85 m/s | 5.41 m/s |
| 2.5 | 0.65 | 260 ms | 21.8 cm | 163 ms | 0.63 | 10.7 rad/s | 28.0 cm | 197 ms | 0.76 | 0.47 | 0.31 | 6.22 m/s | 5.78 m/s |
| 2.5 | 0.70 | 280 ms | 18.7 cm | 154 ms | 0.55 | 10.2 rad/s | 24.0 cm | 187 ms | 0.67 | 0.42 | 0.27 | 6.59 m/s | 6.15 m/s |
| 3.0 | 0.55 | 183 ms | 23.4 cm | 167 ms | 0.91 | 11.0 rad/s | 30.0 cm | 202 ms | 1.10 | 0.69 | 0.45 | 5.21 m/s | 4.77 m/s |
| 3.0 | 0.60 | 200 ms | 20.8 cm | 160 ms | 0.80 | 10.5 rad/s | 26.7 cm | 194 ms | 0.97 | 0.61 | 0.40 | 5.52 m/s | 5.08 m/s |
| 3.0 | 0.65 | 217 ms | 18.2 cm | 153 ms | 0.71 | 10.1 rad/s | 23.3 cm | 186 ms | 0.86 | 0.53 | 0.35 | 5.84 m/s | 5.40 m/s |
| 3.0 | 0.70 | 233 ms | 15.6 cm | 145 ms | 0.62 | 9.6 rad/s | 20.0 cm | 177 ms | 0.76 | 0.47 | 0.30 | 6.18 m/s | 5.74 m/s |
| 3.5 | 0.55 | 157 ms | 20.1 cm | 158 ms | 1.01 | 10.4 rad/s | 25.7 cm | 192 ms | 1.22 | 0.76 | 0.50 | 4.99 m/s | 4.55 m/s |
| 3.5 | 0.60 | 171 ms | 17.8 cm | 152 ms | 0.89 | 10.0 rad/s | 22.9 cm | 185 ms | 1.08 | 0.67 | 0.44 | 5.26 m/s | 4.82 m/s |
| 3.5 | 0.65 | 186 ms | 15.6 cm | 145 ms | 0.78 | 9.6 rad/s | 20.0 cm | 177 ms | 0.95 | 0.59 | 0.38 | 5.55 m/s | 5.11 m/s |
| 3.5 | 0.70 | 200 ms | 13.4 cm | 139 ms | 0.69 | 9.1 rad/s | 17.1 cm | 170 ms | 0.85 | 0.52 | 0.33 | 5.86 m/s | 5.42 m/s |
| 4.0 | 0.55 | 138 ms | 17.5 cm | 151 ms | 1.10 | 10.0 rad/s | 22.5 cm | 184 ms | 1.34 | 0.83 | 0.54 | 4.82 m/s | 4.38 m/s |
| 4.0 | 0.60 | 150 ms | 15.6 cm | 145 ms | 0.97 | 9.6 rad/s | 20.0 cm | 177 ms | 1.18 | 0.73 | 0.47 | 5.06 m/s | 4.62 m/s |
| 4.0 | 0.65 | 162 ms | 13.6 cm | 140 ms | 0.86 | 9.1 rad/s | 17.5 cm | 171 ms | 1.05 | 0.64 | 0.41 | 5.33 m/s | 4.89 m/s |
| 4.0 | 0.70 | 175 ms | 11.7 cm | 133 ms | 0.76 | 8.7 rad/s | 15.0 cm | 164 ms | 0.94 | 0.57 | 0.36 | 5.60 m/s | 5.16 m/s |

## Table C. Flight fraction by gait and swing fraction (numeric union of the four stance windows)

| gait (FR,FL,RR,RL offsets) | s | flight frac | # flights/cycle | longest flight (frac) | longest flight at 2.5 / 3 / 3.5 / 4 Hz |
|---|---|---|---|---|---|
| running trot (0.0, 0.5, 0.5, 0.0) | 0.55 | 0.10 | 2 | 0.050 | 20 / 17 / 14 / 12 ms |
| running trot (0.0, 0.5, 0.5, 0.0) | 0.60 | 0.20 | 2 | 0.100 | 40 / 33 / 29 / 25 ms |
| running trot (0.0, 0.5, 0.5, 0.0) | 0.65 | 0.30 | 2 | 0.150 | 60 / 50 / 43 / 38 ms |
| running trot (0.0, 0.5, 0.5, 0.0) | 0.70 | 0.40 | 2 | 0.200 | 80 / 67 / 57 / 50 ms |
| running trot (0.0, 0.5, 0.5, 0.0) | 0.75 | 0.50 | 2 | 0.250 | 100 / 83 / 71 / 62 ms |
| running trot (0.0, 0.5, 0.5, 0.0) | 0.80 | 0.60 | 2 | 0.300 | 120 / 100 / 86 / 75 ms |
| running trot (0.0, 0.5, 0.5, 0.0) | 0.85 | 0.70 | 2 | 0.350 | 140 / 117 / 100 / 88 ms |
| bound (0.0, 0.0, 0.5, 0.5) | 0.55 | 0.10 | 2 | 0.050 | 20 / 17 / 14 / 12 ms |
| bound (0.0, 0.0, 0.5, 0.5) | 0.60 | 0.20 | 2 | 0.100 | 40 / 33 / 29 / 25 ms |
| bound (0.0, 0.0, 0.5, 0.5) | 0.65 | 0.30 | 2 | 0.150 | 60 / 50 / 43 / 38 ms |
| bound (0.0, 0.0, 0.5, 0.5) | 0.70 | 0.40 | 2 | 0.200 | 80 / 67 / 57 / 50 ms |
| bound (0.0, 0.0, 0.5, 0.5) | 0.75 | 0.50 | 2 | 0.250 | 100 / 83 / 71 / 62 ms |
| bound (0.0, 0.0, 0.5, 0.5) | 0.80 | 0.60 | 2 | 0.300 | 120 / 100 / 86 / 75 ms |
| bound (0.0, 0.0, 0.5, 0.5) | 0.85 | 0.70 | 2 | 0.350 | 140 / 117 / 100 / 88 ms |
| rotary gallop d=0.1 (0.6, 0.5, 0.0, 0.1) | 0.55 | 0.00 | 0 | 0.000 | 0 / 0 / 0 / 0 ms |
| rotary gallop d=0.1 (0.6, 0.5, 0.0, 0.1) | 0.60 | 0.00 | 0 | 0.000 | 0 / 0 / 0 / 0 ms |
| rotary gallop d=0.1 (0.6, 0.5, 0.0, 0.1) | 0.65 | 0.10 | 2 | 0.050 | 20 / 17 / 14 / 12 ms |
| rotary gallop d=0.1 (0.6, 0.5, 0.0, 0.1) | 0.70 | 0.20 | 2 | 0.100 | 40 / 33 / 29 / 25 ms |
| rotary gallop d=0.1 (0.6, 0.5, 0.0, 0.1) | 0.75 | 0.30 | 2 | 0.150 | 60 / 50 / 43 / 38 ms |
| rotary gallop d=0.1 (0.6, 0.5, 0.0, 0.1) | 0.80 | 0.40 | 2 | 0.200 | 80 / 67 / 57 / 50 ms |
| rotary gallop d=0.1 (0.6, 0.5, 0.0, 0.1) | 0.85 | 0.50 | 2 | 0.250 | 100 / 83 / 71 / 62 ms |
| rotary gallop d=0.2 (HOUND) (0.7, 0.5, 0.0, 0.2) | 0.55 | 0.00 | 0 | 0.000 | 0 / 0 / 0 / 0 ms |
| rotary gallop d=0.2 (HOUND) (0.7, 0.5, 0.0, 0.2) | 0.60 | 0.00 | 0 | 0.000 | 0 / 0 / 0 / 0 ms |
| rotary gallop d=0.2 (HOUND) (0.7, 0.5, 0.0, 0.2) | 0.65 | 0.00 | 0 | 0.000 | 0 / 0 / 0 / 0 ms |
| rotary gallop d=0.2 (HOUND) (0.7, 0.5, 0.0, 0.2) | 0.70 | 0.00 | 0 | 0.000 | 0 / 0 / 0 / 0 ms |
| rotary gallop d=0.2 (HOUND) (0.7, 0.5, 0.0, 0.2) | 0.75 | 0.10 | 2 | 0.050 | 20 / 17 / 14 / 12 ms |
| rotary gallop d=0.2 (HOUND) (0.7, 0.5, 0.0, 0.2) | 0.80 | 0.20 | 2 | 0.100 | 40 / 33 / 29 / 25 ms |
| rotary gallop d=0.2 (HOUND) (0.7, 0.5, 0.0, 0.2) | 0.85 | 0.40 | 4 | 0.150 | 60 / 50 / 43 / 38 ms |

## Table D. Pitch excitation of bound / gallop (inferred, rigid-body estimate)

Angular impulse of one pair stance = x_hip * m g T / 2 about the CoM (front hips 0.254 m ahead, rear 0.193 m behind); pitch-rate swing = impulse / I_pitch (1.375 kg m^2); pitch amplitude ~ swing * T / 16 (alternating front/rear impulses); hip vertical excursion = amplitude * x_hip. A trot has no first-order pitch impulse (diagonal pair straddles the CoM).

| f | T | pair impulse | front ang. impulse | rear ang. impulse | pitch-rate swing (front) | pitch amp | front hip dz |
|---|---|---|---|---|---|---|---|
| 2.0 | 500 ms | 56.2 N s | 14.28 N m s | 10.84 N m s | 10.4 rad/s | 0.324 rad (18.6 deg) | 8.2 cm |
| 2.5 | 400 ms | 45.0 N s | 11.42 N m s | 8.67 N m s | 8.3 rad/s | 0.208 rad (11.9 deg) | 5.3 cm |
| 3.0 | 333 ms | 37.5 N s | 9.52 N m s | 7.23 N m s | 6.9 rad/s | 0.144 rad (8.3 deg) | 3.7 cm |
| 3.5 | 286 ms | 32.1 N s | 8.16 N m s | 6.19 N m s | 5.9 rad/s | 0.106 rad (6.1 deg) | 2.7 cm |
| 4.0 | 250 ms | 28.1 N s | 7.14 N m s | 5.42 N m s | 5.2 rad/s | 0.081 rad (4.6 deg) | 2.1 cm |

## Table E. Wheel at touchdown: pre-spin and thrust margin vs hub speed

Wheel: tau_net(w) = 14 (1 - w/45) - 0.2 - 0.0339 w  (zero at 40 rad/s); I = 0.0112 kg m^2; spin-up time constant I/(14/45 + 0.0339) = 32.5 ms. Required touchdown wheel speed w_td = v_hub / r; required retraction v_ret = v - v_hub.

| hub speed | w_td | tau_net | thrust/wheel | v_ret at 4.0/4.5/5.0/5.5 | sweep at 5.0, f=3, s=0.6 | spin-up 0->w_td | spin-up 30->w_td |
|---|---|---|---|---|---|---|---|
| 3.44 m/s | 40.0 rad/s | -0.00 N m | -0.0 N | 0.56/1.06/1.56/2.06 | 20.8 cm | never (95% of 40 in 97 ms) | never (asymptote) |
| 3.20 m/s | 37.2 rad/s | 0.96 N m | 11.2 N | 0.80/1.30/1.80/2.30 | 24.0 cm | 86 ms | 41 ms |
| 3.00 m/s | 34.9 rad/s | 1.77 N m | 20.5 N | 1.00/1.50/2.00/2.50 | 26.7 cm | 67 ms | 22 ms |
| 2.80 m/s | 32.6 rad/s | 2.57 N m | 29.9 N | 1.20/1.70/2.20/2.70 | 29.3 cm | 55 ms | 10 ms |
| 2.50 m/s | 29.1 rad/s | 3.77 N m | 43.8 N | 1.50/2.00/2.50/3.00 | 33.3 cm | 42 ms | 0 ms |

Numeric spin-up with Kd 0.5 velocity control, target 45 rad/s (clip), from 0: after 50 ms 31.4 rad/s, 100 ms 38.2, 150 ms 39.6, 200 ms 39.9.

## Table G. PD tracking bandwidth (Kp 40, Kd 1, joint damping 0.1) vs gait frequency

Linear second-order model M q.. + (Kd + b) q. + Kp q = Kp q_cmd per joint at the default pose. abs(H) and lag are the steady-state response to a sinusoidal target at the given frequency; the thigh moves once per cycle (content at f), the knee lifts and lowers inside the swing (dominant content near 1/t_sw = f/s, listed as 'knee content').

| joint | M | w_n | f_n | zeta | 2.5 Hz: abs(H), lag | 3 Hz | 3.5 Hz | 4 Hz | knee content 5 / 6 / 7 Hz |
|---|---|---|---|---|---|---|---|---|---|
| thigh (front) | 0.168 | 15.4 rad/s | 2.46 Hz | 0.21 | 2.31, 95 deg | 1.40, 133 deg | 0.84, 150 deg | 0.56, 157 deg | 0.31, 165 deg / 0.20, 168 deg / 0.14, 170 deg |
| knee | 0.058 | 26.3 rad/s | 4.19 Hz | 0.36 | 1.29, 34 deg | 1.40, 47 deg | 1.48, 63 deg | 1.43, 83 deg | 1.04, 116 deg / 0.68, 135 deg / 0.46, 146 deg |

## Table H. Froude numbers

| v | Fr on L = 0.3545 (hip-axle) | Fr on L = 0.30 (report) | leg-relative speed v_ret (hub 3.44) | Fr of v_ret on 0.3545 |
|---|---|---|---|---|
| 4.0 | 4.6 | 5.4 | 0.56 m/s | 0.09 |
| 4.5 | 5.8 | 6.9 | 1.06 m/s | 0.32 |
| 5.0 | 7.2 | 8.5 | 1.56 m/s | 0.70 |
| 5.5 | 8.7 | 10.3 | 2.06 m/s | 1.22 |

## Table F. Leg geometry envelope

- thigh soft range -1.502..2.361 rad; calf soft range -2.703..-0.957 rad
- leg length (hip->axle): nominal 0.3545 m; max at hard knee limit 0.428 m, at soft limit 0.418 m; min at soft limit 0.106 m
- max half-sweep at nominal hip height within the soft knee limit: 0.222 m (sweep 0.44 m)
- max swing height (leg fully folded to the soft limit): 0.248 m
- h_s = 3 cm at x=0: thigh 0.747, calf -1.625 rad (default front 0.65/-1.44, knee delta -0.185 rad)
- h_s = 5 cm at x=0: thigh 0.797, calf -1.740 rad (default front 0.65/-1.44, knee delta -0.300 rad)
- h_s = 8 cm at x=0: thigh 0.865, calf -1.902 rad (default front 0.65/-1.44, knee delta -0.462 rad)
- h_s = 10 cm at x=0: thigh 0.906, calf -2.006 rad (default front 0.65/-1.44, knee delta -0.566 rad)
- h_s = 15 cm at x=0: thigh 0.997, calf -2.251 rad (default front 0.65/-1.44, knee delta -0.811 rad)
- half-sweep 5 cm at stance height: touchdown thigh 0.516/calf -1.417; liftoff thigh 0.796/calf -1.417 (thigh delta -0.280 rad)
- half-sweep 8 cm at stance height: touchdown thigh 0.418/calf -1.382; liftoff thigh 0.862/calf -1.382 (thigh delta -0.444 rad)
- half-sweep 10 cm at stance height: touchdown thigh 0.350/calf -1.348; liftoff thigh 0.900/calf -1.348 (thigh delta -0.550 rad)
- half-sweep 12 cm at stance height: touchdown thigh 0.280/calf -1.307; liftoff thigh 0.933/calf -1.307 (thigh delta -0.653 rad)
- half-sweep 15 cm at stance height: touchdown thigh 0.171/calf -1.230; liftoff thigh 0.972/calf -1.230 (thigh delta -0.801 rad)


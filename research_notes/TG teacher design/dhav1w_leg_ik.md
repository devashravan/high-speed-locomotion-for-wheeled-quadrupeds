# DHAV-1W leg inverse kinematics (axle position -> hip / thigh / calf angles)

Scope: closed-form IK for the 3-DoF DHAV-1W leg, mapping a desired wheel-axle position
(the `<leg>_axle` site = wheel centre) expressed in a frame attached to the hip joint, to the
three leg joint angles, for all four legs. Derived from the MJCF, validated against MuJoCo
forward kinematics. Written as an input to the trajectory-generator (TG) teacher design
(arXiv 2601.10723 method: gait library -> phase clock -> TG axle targets -> IK -> joint targets).

Everything below is read from the files named; statements marked **[inferred]** are my own
conclusions, not something a file states.

Sources read in full / in part:

- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\xterra_loco\mjlab\assets\dhav1w\xmls\dhav1w.xml` (330 lines, read in full)
- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\xterra_loco\mjlab\assets\dhav1w\dhav1w_constants.py` (199 lines, read in full)
- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\xterra_loco\mjlab\tasks\velocity\config\dhav1w\env_cfgs.py` lines 1-100, 160-240
- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\xterra_loco\mjlab\tasks\velocity\config\dhav1w\rl_cfg.py` lines 33-72
- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Lib\site-packages\mjlab\envs\mdp\actions\actions.py` lines 150-230
- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\research_notes\Fast legged gait RL literature\pmtg_wheeled_paper_lineage.md` (for the paper's frame / IK conventions)

Validation scripts (throwaway, this folder):

- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\research_notes\TG teacher design\ik_check.py` -> output saved in `ik_check_output.txt`
- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\research_notes\TG teacher design\ik_check_basepose.py` -> output saved in `ik_check_basepose_output.txt`
- run from the repo root: `PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/ik_check.py"` (mujoco 3.10.0, numpy 2.4.6 in the venv)

---

## 1. Kinematic tree and constants (dhav1w.xml)

Body tree per leg (identical for the four legs up to the sign of the lateral offsets); all
`quat` attributes are absent, i.e. every body frame is parallel to its parent at zero joint angle
(confirmed: `model.body_quat` of each `*_hip_link` = `[1 0 0 0]`).

| Body / site | Parent | `pos` in parent frame | XML line |
|---|---|---|---|
| `base` | world | `0 0 0.6` (free joint `floating_base`, line 98) | 89 |
| `FL_hip_link` | base | `0.2235 0.0535 0` | 106 |
| `FR_hip_link` | base | `0.2235 -0.0535 0` | 135 |
| `RL_hip_link` | base | `-0.2235 0.0535 0` | 164 |
| `RR_hip_link` | base | `-0.2235 -0.0535 0` | 193 |
| `<leg>_thigh_link` | hip_link | `0 +0.09815 0` (FL/RL), `0 -0.09815 0` (FR/RR) | 111, 140, 169, 198 |
| `<leg>_calf_link` | thigh_link | `0 0 -0.25` | 117, 146, 175, 204 |
| `<leg>_axle` site | calf_link | `0 +0.04596966 -0.22088353` (FL/RL), `0 -0.04596966 -0.22088353` (FR/RR) | 124, 153, 182, 211 |
| `<leg>_wheel` body | calf_link | same `pos` as the axle site | 125, 154, 183, 212 |
| `<leg>` site (wheel centre, spinning) | wheel body | `0 0 0` | 130, 159, 188, 217 |

So the axle site and the wheel body origin coincide; the site is the non-spinning version
(env_cfgs.py lines 28-33 explain why the env uses the site).

Joint classes (XML lines 34-49). Note the class names do NOT match the joint names:

| XML class | Used by joints | `axis` | `range` [rad] | motor `ctrlrange` |
|---|---|---|---|---|
| `abduction` | `*_hip_joint` | `1 0 0` (body x, roll) | `-0.8378 0.8378` | +-40 N.m |
| `hip` | `*_thigh_joint` | `0 1 0` (body y, pitch) | `-1.7169 2.5758` | +-40 N.m |
| `knee` | `*_calf_joint` | `0 1 0` (pitch) | `-2.80 -0.86` | +-80 N.m |
| `wheel` | `*_wheel_joint` | `0 1 0` | unlimited | +-14 N.m (`actuatorfrcrange`) |

Link constants used by the IK (all from the table above):

```
L_hip_thigh  = 0.09815      lateral, hip joint -> thigh joint (sign = leg side)
L_calf_axle  = 0.04596966   lateral, calf joint -> axle (sign = leg side)
L_Y          = 0.14411966   = L_hip_thigh + L_calf_axle  (effective lateral offset, see section 6)
L2           = 0.25         thigh length (thigh joint -> calf joint, along -z of the thigh)
L3           = 0.22088353   calf joint -> axle, along -z of the calf
r_wheel      = 0.086        DHAV1W_WHEEL_RADIUS (dhav1w_constants.py line 191)
hip joint origins in base frame: (+-0.2235, +-0.0535, 0)
```

Default joint angles the env uses are `dhav1w_constants.INIT_STATE` (lines 118-139): hip 0.0 (all),
thigh 0.65 (FL, FR) / 0.87 (RL, RR), calf -1.44 (FL, FR) / -1.37528 (RL, RR), wheels 0. The XML
`stand` keyframe (lines 325-326: hip +-0.1, calf -1.33 everywhere) is a different, nose-down pose and
is NOT what the env resets to; `JointPositionAction` offsets are `default_joint_pos`, i.e. INIT_STATE.

## 2. Joint ordering and naming as the env uses them

Model `qpos` order (printed by `ik_check.py` from the compiled model): `floating_base` (qpos 0-6),
then, interleaved per leg,

```
idx  qposadr  joint            class       action slot / scale
 0      7     FL_hip_joint     abduction   Pos_FL[0]  scale 0.125
 1      8     FL_thigh_joint   hip         Pos_FL[1]  scale 0.25
 2      9     FL_calf_joint    knee        Pos_FL[2]  scale 0.25
 3     10     FL_wheel_joint   wheel       Vel_FL[0]  scale 5.0, clip +-45 rad/s
 4     11     FR_hip_joint     ...         Pos_FR[0]
 5     12     FR_thigh_joint               Pos_FR[1]
 6     13     FR_calf_joint                Pos_FR[2]
 7     14     FR_wheel_joint               Vel_FR[0]
 8     15     RL_hip_joint                 Pos_RL[0]
 9     16     RL_thigh_joint               Pos_RL[1]
10     17     RL_calf_joint                Pos_RL[2]
11     18     RL_wheel_joint               Vel_RL[0]
12     19     RR_hip_joint                 Pos_RR[0]
13     20     RR_thigh_joint               Pos_RR[1]
14     21     RR_calf_joint                Pos_RR[2]
15     22     RR_wheel_joint               Vel_RR[0]
```

- Actuators (XML lines 226-241) are in the same interleaved order `FL_hip, FL_thigh, FL_calf, FL_wheel, FR_..., RL_..., RR_...`.
- The env registers the action terms `Pos_FL, Vel_FL, Pos_FR, Vel_FR, Pos_RL, Vel_RL, Pos_RR, Vel_RR`
  (env_cfgs.py lines 168-191: `for leg in LEG_ORDER: cfg.actions[f"Pos_{leg}"] = JointPositionActionCfg(entity_name="robot", actuator_names=(f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"), scale=DHAV1W_ACTION_SCALE, use_default_offset=True)`, then `cfg.actions[f"Vel_{leg}"] = JointVelocityActionCfg(..., actuator_names=(f"{leg}_wheel_joint",), scale=DHAV1W_WHEEL_ACTION_SCALE, use_default_offset=True, clip={".*_wheel_joint": (-DHAV1W_WHEEL_VEL_LIMIT, DHAV1W_WHEEL_VEL_LIMIT)})`), with `LEG_ORDER = ("FL", "FR", "RL", "RR")` (line 71).
- `rl_cfg.py` lines 36-38 and 41-63 assert at runner start-up that the flat 16-vector is
  `[f"{leg}_{j}_joint" for leg in _LEG_ORDER for j in ("hip", "thigh", "calf", "wheel")]` and that
  `robot.joint_names` has the same order (obs blocks index joints in model order).
- Scales: `DHAV1W_ACTION_SCALE = {".*_hip_joint": 0.125, ".*_thigh_joint": 0.25, ".*_calf_joint": 0.25}`
  (dhav1w_constants.py lines 181-185) and `DHAV1W_WHEEL_ACTION_SCALE = {".*_wheel_joint": 5.0}` (line 187).
  Note: the hip (abduction) scale is 0.125, not 0.25 as the task brief says.
- Processing: `self._processed_actions = self._raw_actions * self._scale + self._offset`
  (mjlab actions.py line 157) with `self._offset = self._entity.data.default_joint_pos[:, self._target_ids].clone()`
  (line 219). So a TG teacher that produces absolute joint targets `q_des` must emit
  `raw = (q_des - q_default) / scale` per joint to drive the unchanged action terms, or bypass them
  with its own action term **[inferred: design consequence, not stated in the files]**.

## 3. Forward kinematics (derivation)

Notation: `s = +1` for left legs (FL, RL), `s = -1` for right legs (FR, RR). Joint angles
`th1` = `*_hip_joint` (abduction, about body x), `th2` = `*_thigh_joint` (pitch, about y),
`th3` = `*_calf_joint` (pitch, about y). `Rx`, `Ry` are the standard right-handed rotation matrices.

The axle in the hip_link frame, following the tree (joint rotation, then child body offset):

```
p_hip = Rx(th1) * ( (0, s*L_hip_thigh, 0) + Ry(th2) * ( (0, 0, -L2) + Ry(th3) * (0, s*L_calf_axle, -L3) ) )
```

Because both pitch joints rotate about y, the two y-offsets are invariant under `Ry(th2)` and
`Ry(th3)` and simply add. Expanding `Ry(th3)(0, s*L_calf_axle, -L3) = (-L3 sin th3, s*L_calf_axle, -L3 cos th3)`
and then `Ry(th2)`:

```
x' = -L2 sin(th2) - L3 sin(th2 + th3)
y' =  s * L_Y                                     (L_Y = L_hip_thigh + L_calf_axle = 0.14411966)
z' = -L2 cos(th2) - L3 cos(th2 + th3)
```

`(x', y', z')` is the axle in the *rotating* hip-link frame (the frame that turns with the
abduction joint). Applying the abduction rotation gives the axle in the **body-fixed hip frame**
(origin at the hip joint, axes parallel to the base):

```
x = x'
y = cos(th1) * y' - sin(th1) * z'
z = sin(th1) * y' + cos(th1) * z'
```

and in the base frame `p_base = p_hip_origin(leg) + (x, y, z)` with `p_hip_origin = (+-0.2235, +-0.0535, 0)`.
For a base with world pose `(p_base_w, R_wb)`, the IK input from world quantities is
`p_hip = R_wb^T (p_axle_w - p_base_w) - p_hip_origin(leg)` (validated under random base poses, section 7).

## 4. Inverse kinematics (closed form)

Input: desired axle `p = (px, py, pz)` in the body-fixed hip frame of the leg, side `s`.

Step 1, abduction. The rotation about x preserves `py^2 + pz^2 = y'^2 + z'^2`, and `y' = s*L_Y` is fixed, so

```
z' = -sqrt( py^2 + pz^2 - L_Y^2 )          (leg-down branch, see below)
th1 = wrap( atan2(pz, py) - atan2(z', s*L_Y) )
```

The target is unreachable (returns `ok = False`) when `py^2 + pz^2 < L_Y^2`, i.e. the axle cannot come
closer than 0.1441 m to the hip's x-axis.

Step 2, knee, from the planar 2-link law of cosines in the `(x', z')` plane, `x' = px`:

```
r^2 = x'^2 + z'^2 = L2^2 + L3^2 + 2 L2 L3 cos(th3)
c3  = (r^2 - L2^2 - L3^2) / (2 L2 L3)       reachable iff |c3| <= 1
th3 = -acos(c3)
```

Knee-sign branch: the calf joint range is `[-2.80, -0.86]`, entirely negative, so `th3 = -acos(c3)`
is the only branch inside the joint limits. The mirrored branch `+acos(c3)` (knee bent the other way)
would need `th3 in [0.86, 2.80]` and is never feasible on this robot. The planar reach set by the knee
range is `r in [0.0850, 0.4282]` m (`cos(-2.80) = -0.9422`, `cos(-0.86) = 0.6524`); the straight-leg
reach `L2 + L3 = 0.4709` is not attainable because the knee cannot extend past -0.86 rad.

Step 3, thigh. With `k1 = L2 + L3 cos(th3)`, `k2 = L3 sin(th3)`, the FK reads
`-x' = k1 sin th2 + k2 cos th2`, `-z' = k1 cos th2 - k2 sin th2`, hence

```
th2 = wrap( atan2(-x', -z') - atan2( L3 sin(th3), L2 + L3 cos(th3) ) )
```

Leg-up branch: `z' = +sqrt(...)` places the axle above the hip axis in the rotating frame. With
`thigh` range up to 2.5758 rad (147 deg) such configurations exist (27 % of uniformly sampled joint
configurations) and the leg-up branch recovers them exactly (section 7), but a locomotion TG never
commands them; `leg_ik(..., leg_down=True)` is the branch to use. Given the leg-down branch and the
negative knee branch, the solution is unique (the thigh range spans 4.29 rad < 2 pi, so the wrap is unambiguous).

Reference implementation (numpy, vectorised): `leg_fk` and `leg_ik` in `ik_check.py` (lines 32-61).

## 5. Sign table per leg

Numerically from `leg_fk` at the default pose, +0.1 rad applied to one joint (section "sign table"
in `ik_check_output.txt`), base-frame displacement of the axle in metres:

| Leg | `s` | hip origin (base) | +0.1 rad hip -> d(axle) | +0.1 rad thigh -> d(axle) | +0.1 rad calf -> d(axle) |
|---|---|---|---|---|---|
| FL | +1 | (+0.2235, +0.0535, 0) | (0, +0.0347, +0.0162) | (-0.0354, 0, +0.0012) | (-0.0163, 0, -0.0149) |
| FR | -1 | (+0.2235, -0.0535, 0) | (0, +0.0361, -0.0126) | (-0.0354, 0, +0.0012) | (-0.0163, 0, -0.0149) |
| RL | +1 | (-0.2235, +0.0535, 0) | (0, +0.0347, +0.0162) | (-0.0350, 0, +0.0102) | (-0.0198, 0, -0.0097) |
| RR | -1 | (-0.2235, -0.0535, 0) | (0, +0.0361, -0.0126) | (-0.0350, 0, +0.0102) | (-0.0198, 0, -0.0097) |

Reading of the table:

- Positive `hip` (abduction) moves the axle toward body +y on every leg (all four joints share the
  `1 0 0` axis). For the left legs that is outward (abduction); for the right legs it is inward
  (adduction). Outward on both sides is therefore `+th1` left / `-th1` right, matching the XML
  `stand` keyframe signs (0.1 / -0.1). Because the axle sits 0.144 m lateral of the hip axis, hip
  rotation also moves it vertically: +0.144 m/rad for left legs, -0.144 m/rad for right legs (Jacobian below).
- Positive `thigh` swings the axle backward (-x) on all legs, with a small vertical component whose sign
  depends on where the leg is (front default: axle 5.6 mm ahead of the hip; rear default: 84 mm behind).
- Positive `calf` (less negative = knee extending) moves the axle backward and DOWN at the default pose;
  negative calf (more flexion) lifts and advances it.
- The thigh and calf never move the axle laterally; only the hip does.

MuJoCo `mj_jacSite` of the axle at the default pose (rows x, y, z; columns hip, thigh, calf; m/rad):

```
FL: [[ 0      -0.3545  -0.1555]      FR: [[ 0      -0.3545  -0.1555]
     [ 0.3545  0        0     ]           [ 0.3545  0        0     ]
     [ 0.1441 -0.0056  -0.1569]]          [-0.1441 -0.0056  -0.1569]]
RL: [[ 0      -0.3545  -0.1933]      RR: [[ 0      -0.3545  -0.1933]
     [ 0.3545  0        0     ]           [ 0.3545  0        0     ]
     [ 0.1441  0.0842  -0.1069]]          [-0.1441  0.0842  -0.1069]]
```

## 6. Lateral geometry: which joint moves the axle sideways, how the offsets combine

- Only the hip abduction joint has a lateral (y) Jacobian entry (0.3545 m/rad at default). Thigh and
  calf rotate about y and leave `y' = s*L_Y` exactly constant: over 5000 random configurations per leg
  the axle's y in the rotating hip-link frame deviates from `s*0.14411966` by at most 1.4e-16 m.
- The 0.09815 m hip->thigh offset and the 0.04596966 m calf->axle offset are both along the pitch axis
  (y) and have the same sign on a given side (XML: FL thigh `y=+0.09815`, FL axle `y=+0.04596966`; FR
  both negative), so they simply add to a single effective offset `L_Y = 0.14411966` m. The IK does not
  need to know the split; it only matters for the wheel body and for collision geometry.
- From the body centreline, the axle at `hip = 0` is at `|y| = 0.0535 + 0.14412 = 0.19762` m
  (track 0.39524 m). To put a wheel directly under its hip joint (`y = 0` in the hip frame) at the
  default height requires `th1 = -0.4187` rad (left) / `+0.4187` rad (right) of adduction, with thigh
  +0.08 and calf -0.19 rad to keep the height (table in section 9). This is why the TG's nominal
  lateral target must be `s*L_Y`, not 0 **[inferred]**; the Yang repo does the same thing by placing
  its "hip frame" 0.095 m outboard of the Go1 hip joint (pmtg_wheeled_paper_lineage.md line 49).
- Moving the axle 5 cm outboard at constant height needs `th1 = +0.136` (left) plus thigh -0.07 /
  calf +0.16; 5 cm inboard needs `th1 = -0.144` plus thigh +0.05 / calf -0.11. Pure lateral motion at
  constant height is a 3-joint motion, not a hip-only motion.

## 7. Validation against MuJoCo (`ik_check.py`, `ik_check_basepose.py`)

Protocol: `mujoco.MjModel.from_xml_path(dhav1w.xml)`, base at the identity pose, 5000 joint triples
per leg drawn uniformly inside the full joint ranges (hip +-0.8378, thigh [-1.7169, 2.5758],
calf [-2.80, -0.86]), `mj_kinematics`, axle `site_xpos` minus `xpos[<leg>_hip_link]` as the IK input.

| Check (max over 4 legs x 5000 samples) | Result |
|---|---|
| closed-form FK vs MuJoCo axle position, max / mean | 2.49e-16 m / 6.8e-17 m |
| IK -> re-FK position error, all samples, max / mean | 4.39e-16 m / 8.9e-17 m |
| IK joint-angle error vs sampled joints, leg-down samples (z' < 0; 73 % of samples), max / mean | 1.44e-12 rad / 5.2e-16 rad |
| IK joint-angle error, leg-up samples with the `leg_down=False` branch, max | < 1e-6 rad (prints as 0 at 6 decimals) |
| IK `ok` flag | 100 % (every FK point is reachable, as expected) |
| IK (leg-down branch) solution inside joint limits | 100 % of leg-down samples; 82.6-82.9 % of all samples (the rest are leg-up configurations) |
| random base poses (2000 poses x 4 legs, thigh in [-0.6, 1.8]): IK re-FK error / joint error | 3.4e-15 m / 1.85e-12 rad |
| gravity-aligned frame built from projected gravity: world-up round trip error | 1.1e-15 |

Everything is at double-precision round-off; there is no approximation in the IK.

## 8. Default pose, standing height, workspace

Default pose (INIT_STATE), base at identity, axle positions:

| Leg | axle in base frame (m) | axle in body-fixed hip frame (m) |
|---|---|---|
| FL | (+0.229109, +0.19762, -0.354489) | (+0.005609, +0.14412, -0.354489) |
| FR | (+0.229109, -0.19762, -0.354489) | (+0.005609, -0.14412, -0.354489) |
| RL | (-0.307663, +0.19762, -0.354488) | (-0.084163, +0.14412, -0.354488) |
| RR | (-0.307663, -0.19762, -0.354488) | (-0.084163, -0.14412, -0.354488) |

- Standing height (base origin above ground, hip = 0 so the wheel's lowest point is axle z - 0.086):
  **0.44049 m**, matching the XML header comment (line 11-12) and the INIT_STATE comment
  (dhav1w_constants.py line 123). Front and rear axles are level to 4.5e-7 m (that is what the rear
  calf -1.37528 vs front -1.44 achieves). With the base placed at z = 0.44049 MuJoCo puts all four axle
  sites at world z = 0.08600 (1-2 um above r); the standalone XML has no floor so `ncon = 0` there.
- Wheelbase 0.53677 m, track 0.39524 m. The stance is fore-aft asymmetric: front axles 5.6 mm ahead
  of the front hips, rear axles 84 mm behind the rear hips; the four-axle centroid is at
  x = -0.0393 m in the base frame **[inferred arithmetic]**. A TG whose nominal stance is
  "axle under the hip" (x' = 0) would move the rear wheels 8.4 cm forward relative to today's stance.

Workspace (axle distance from the hip joint origin, body-fixed hip frame):

| Quantity | Value |
|---|---|
| analytic min / max radius from the hip origin | 0.1673 m (calf = -2.80) / 0.4518 m (calf = -0.86) |
| sampled min / max radius (5000 per leg, full ranges) | 0.1673-0.1674 m / 0.4517-0.4518 m |
| thigh-plane reach `r = |(x', z')|` | 0.0850 - 0.4282 m |
| x' = 0 column (axle under the virtual hip, hip = 0): reachable z' | [-0.4281, -0.0851] m, i.e. standing height 0.171 - 0.514 m |
| fore-aft reach at the default height z' = -0.3545 (joint limits included) | x' in [-0.2401, +0.2401] m |
| fore-aft reach at z' = -0.2945 (lift 6 cm) / -0.2545 (10 cm) / -0.2045 (15 cm) | +-0.3108 / +-0.3443 / +-0.3762 m |
| sampled x' range / z' range (full joint ranges) | [-0.427, +0.428] / [-0.427, +0.257] m |

## 9. Joint changes for lifts and sweeps from the default pose (inputs to the feasibility check)

Body-fixed hip frame, hip stays 0 for pure x/z moves. `dq = (d hip, d thigh, d calf)` in rad.
All rows are inside the joint limits.

| Leg | Move | new (hip, thigh, calf) | dq |
|---|---|---|---|
| FL | lift +0.06 m | (0, 0.8010, -1.7948) | (0, +0.1510, -0.3548) |
| FL | lift +0.10 m | (0, 0.8841, -2.0053) | (0, +0.2341, -0.5653) |
| FL | lift +0.15 m | (0, 0.9692, -2.2508) | (0, +0.3192, -0.8108) |
| FL | sweep x -0.10 m (axle back) | (0, 0.8896, -1.3584) | (0, +0.2396, +0.0816) |
| FL | sweep x +0.10 m (axle forward) | (0, 0.3304, -1.3376) | (0, -0.3196, +0.1024) |
| FL | x -0.10 and lift +0.10 | (0, 1.2264, -1.9183) | (0, +0.5764, -0.4783) |
| FL | x +0.10 and lift +0.10 | (0, 0.4691, -1.8968) | (0, -0.1809, -0.4568) |
| FL | lateral outboard 0.05 m | (+0.1364, 0.5806, -1.2833) | (+0.1364, -0.0694, +0.1567) |
| FL | lateral inboard 0.05 m | (-0.1443, 0.6971, -1.5482) | (-0.1443, +0.0471, -0.1082) |
| FL | wheel under hip joint (y = 0) | (-0.4187, 0.7315, -1.6285) | (-0.4187, +0.0815, -0.1885) |
| RL | lift +0.06 m | (0, 1.0708, -1.7298) | (0, +0.2008, -0.3545) |
| RL | lift +0.10 m | (0, 1.1978, -1.9360) | (0, +0.3278, -0.5607) |
| RL | lift +0.15 m | (0, 1.3593, -2.1711) | (0, +0.4893, -0.7959) |
| RL | sweep x -0.10 m | (0, 0.9996, -1.1183) | (0, +0.1296, +0.2570) |
| RL | sweep x +0.10 m | (0, 0.6203, -1.4380) | (0, -0.2497, -0.0627) |
| RL | x -0.10 and lift +0.10 | (0, 1.3998, -1.6852) | (0, +0.5298, -0.3099) |
| RL | x +0.10 and lift +0.10 | (0, 0.8431, -2.0031) | (0, -0.0269, -0.6279) |
| RL | lateral outboard 0.05 m | (+0.1364, 0.7843, -1.2160) | (+0.1364, -0.0857, +0.1593) |
| RL | lateral inboard 0.05 m | (-0.1443, 0.9300, -1.4843) | (-0.1443, +0.0600, -0.1090) |
| RL | wheel under hip joint (y = 0) | (-0.4187, 0.9752, -1.5646) | (-0.4187, +0.1052, -0.1893) |

FR / RR are the mirror of FL / RL: identical thigh and calf values, hip sign flipped.

Inferred joint-rate consequence **[inferred; assumes the paper's cubic-Hermite lift curve, whose peak
slope is 1.5x its mean over the lift-off half of the swing, lift-off half duration `DF_swing / (2 f)`;
ignores PD lag, kp = 40, kd = 1]**: for a straight 10 cm lift the knee must change by 0.565 rad. At
f = 3.5 Hz, DF_swing = 0.6 the lift-off half lasts 0.0857 s, so the mean knee rate is 6.6 rad/s and
the Hermite peak is 9.9 rad/s, above the knee no-load speed 9.52 rad/s (`KNEE_NO_LOAD_SPEED`,
dhav1w_constants.py line 35). The thigh needs only 2.7 / 4.1 rad/s against 19.03 no-load. Full table in
`ik_check_basepose_output.txt`; the knee peak stays under 9.52 rad/s only for lifts <= 6 cm at all of
3-4 Hz / DF 0.55-0.65, or 10 cm lifts at 3.0 Hz (any DF) and 3.5 Hz with DF 0.65. The combined
"x -0.10 and lift +0.10" move costs 0.58 rad of thigh and 0.48 rad of knee (front). This is a
kinematic-rate bound only; the torque/PD-tracking check is the feasibility step's job.

Stance retraction **[inferred]**: at a body speed v with the wheel commanded at hub speed
`w = v_hub / r` and a stance-phase axle retraction speed `v_ret = v - v_hub` relative to the body, the
thigh rate is about `v_ret / 0.3545` (from the x-row of the Jacobian). For v = 5 m/s and v_hub = 3.44
m/s (40 rad/s x 0.086), `v_ret = 1.56 m/s` -> about 4.4 rad/s on the thigh, well inside 19.03 rad/s.

## 10. Recommended hip-frame definition for the TG

Three frames are in play; keep them distinct in the implementation:

1. **IK frame** (what `leg_ik` consumes): body-fixed, origin at the hip joint (`<leg>_hip_link` origin,
   base coordinates `(+-0.2235, +-0.0535, 0)`), axes parallel to the base. This is forced by the
   derivation (the abduction axis is the base x-axis) and is independent of the base pose.
2. **TG frame** (where the nominal trajectory is written): I recommend the paper's choice, the
   **yaw-free, gravity-aligned "horizontal hip frame"** (Lee 2020 / arXiv 2601.10723), with origin at the
   *virtual hip* = hip joint origin shifted laterally by `s*L_Y` so that the nominal stance target is
   `(x_n, 0, -h_b)` and the conversion to the IK frame is `p_IK = R_bH p_H + (0, s*L_Y, 0)`.
   Axes expressed in the body frame, built directly from the projected-gravity unit vector `g_b`
   (available noise-free in sim; it is also actor obs term `projected_gravity`, env_cfgs.py line ~214):
   ```
   z_H = -g_b
   x_H = normalize( e_x - (e_x . z_H) z_H )      e_x = body x-axis; undefined only if the body x-axis is vertical
   y_H = z_H x x_H
   R_bH = [x_H | y_H | z_H]                      maps H -> body
   ```
   Validated: `R_wb R_bH e_z = world up` to 1.1e-15 over 2000 random base orientations. The Yang
   repo's `Rx(roll) Ry(pitch)` with yaw zeroed is the same frame under its Euler convention
   **[inferred]**; building it from `g_b` avoids any Euler-convention mismatch and uses an observation
   the deploy contract already carries.
3. **Body-fixed TG frame** as a configuration switch. Reason to keep the option: with a gravity-aligned
   frame, a body pitch of 10 / 15 / 20 deg moves the body-frame x of a stance target at `h = 0.3545`
   by 6.2 / 9.2 / 12.1 cm (`h sin(pitch)`, computed in `ik_check_basepose_output.txt`). For bounding
   or galloping gaits with large pitch excursions that is a large implicit fore-aft foot placement
   change that the residuals must absorb; for a trot it is the right stabilising behaviour
   **[inferred]**. Recommend starting gravity-aligned (paper-faithful) and A/B-ing body-fixed if the
   bound/gallop entries of the gait library show pitch-coupled instabilities.

Why not the rotating hip-link frame: its y is a constant (`s*L_Y`), which is convenient for the
math, but it rotates with the abduction joint, so a TG target written in it would move with the
policy's own hip residual; the body-fixed hip frame is the right input to the IK.

## 11. Things a TG implementer must not get wrong (checklist)

- `*_hip_joint` is the abduction (roll) joint and uses the XML class named `abduction`; the XML class
  named `hip` belongs to `*_thigh_joint`. Do not read the class name as the joint name.
- Positive abduction is toward body +y on all four legs; "outward" is `+` left / `-` right.
- Nominal lateral target in the IK frame is `s*0.14412`, never 0 (0 needs 0.42 rad of adduction).
- Knee is always `-acos(...)`; clip `c3` to [-1, 1] and flag `|c3| > 1` and `py^2 + pz^2 < L_Y^2`
  as unreachable rather than letting NaNs through.
- The default stance is asymmetric (front x' = +0.0056, rear x' = -0.0842); choose whether the TG's
  nominal `x_n` per leg reproduces this (safe start from the known 0.44049 m stance) or is
  symmetric (`x_n = 0` on all legs gives a 0.447 m wheelbase = 2 x 0.2235, versus today's 0.537 m,
  i.e. the rear wheels move 8.4 cm forward and the front ones 0.6 cm back).
- Joint targets must be converted to the action convention `raw = (q_des - q_default) / scale`
  (scale 0.125 hip, 0.25 thigh/calf) if the existing `Pos_<leg>` terms are reused.
- Reach limits at the default height are x' in +-0.24 m; the policy residual clip should stay well
  inside that (the Yang repo clips xyz residuals at +-0.3 m, which on this leg would exceed the
  workspace; see pmtg_wheeled_paper_lineage.md line 90 for the same remark on Go1).

## 12. Open questions for the next step

- Should the TG's nominal stance x per leg reproduce the asymmetric default (front +0.0056, rear
  -0.0842 m) or use a symmetric value, and what is `h_b` (0.3545 m reproduces today's 0.44049 m stance)?
- Swing lift height: 10 cm lifts at 3.5-4 Hz push the knee past its 9.52 rad/s no-load speed on the
  cubic-Hermite profile (inferred, kinematic only); 6 cm is safe at all considered frequencies. The
  feasibility check should confirm with the actual PD loop and torque limits.
- Which frame (gravity-aligned vs body-fixed) for the bound / gallop entries of the library.
- Residual clipping ranges for `(dx, dy, dz)` given the +-0.24 m fore-aft reach at default height and
  the +-0.05 m lateral moves needing 0.14 rad of hip.

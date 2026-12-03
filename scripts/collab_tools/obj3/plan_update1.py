p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj3_stance_cot_plan.md"
s = open(p, encoding="utf-8").read()
s += """
## Autopilot update before implementation (3 Dec ~12:35), from the model geometry (`collab/obj3/geom.py`)
- **The hip lever is built into the leg.** In the default pose each wheel sits 144 mm sideways from its hip axis
  (hip axis at y = +-53.5 mm, wheel at +-197.6 mm), so the hip holds about normal force x 0.144 m whenever the robot
  stands; a hip angle of 0 does not remove it. Tucking the hip IN shortens the lever (0.02 rad moves the wheel 7 mm),
  so "hip at 0" (xTerra's stability remark) and lower hip torque pull in opposite directions. The probes therefore
  include a hip tuck-in variant (h_ref -0.05 rad) next to centring, and the hip result is reported as a trade-off.
- **Fore-aft: the front wheel sits under its thigh joint (+5.6 mm) in the default pose, the rear wheel 84 mm behind
  its thigh joint.** In motion (1 m/s, m18v) all wheels sit further back: front -53 mm, rear -183 mm. The rear thigh
  carries the larger lever, so the main X candidate is **rear wheels forward**.
- First local smoke (1 m/s, 1 seed): rear +60 mm moved the rear wheel from -183 to -91 mm, rear-thigh copper proxy
  -34 %, total copper -8 %, but achieved speed 0.92 vs 1.00 m/s. So energy is compared **per metre**, and **cruise
  speed tracking** is a gate (paired achieved speed at 1 / 3 m/s within noise).
- Operator implementation: `collab/obj3/stance.py` (H: hip toward h_ref with gain kappa and cap; X: Jacobian offsets
  for dx_f / dx_r at constant height; gated on |vx cmd| <= 3.5 (off at 4.0) and straight commands, so sprints, turns
  and sideways driving stay exactly the parent's). Panel: `collab/obj3/spanel3.py`, probes `collab/obj3/probe1.py`.
"""
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")

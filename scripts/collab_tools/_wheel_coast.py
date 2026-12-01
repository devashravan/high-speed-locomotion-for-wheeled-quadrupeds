"""Laptop (1 Dec): is a wheel on a MuJoCo heightfield braked by the contact model itself? A two-wheel axle (the robot's
wheel geom: cylinder 0.086 x 0.027, condim 6, friction mu 0.02 0.01, priority 1; 16.5 kg = half the robot) is released
rolling at 3.5 m/s on (a) the plane, (b) a perfectly flat heightfield, (c) a flat box; options as the robot model
(elliptic cone, impratio 100, RK4, 0.5 ms). Deceleration = drag / mass. Also with multiccd, and with a capsule /
ellipsoid / sphere wheel on the heightfield for comparison.
Usage: python _wheel_coast.py"""
import mujoco
import numpy as np

R, HW, M, V0 = 0.086, 0.027, 16.5, 3.5


def scene(ground, wheel="cylinder", flags="", roll=0.01, cell=0.05):
    if ground == "plane":
        g = '<geom name="floor" type="plane" size="0 0 0.05"/>'
        asset = ""
    elif ground == "hfield":
        n = int(40 / cell) + 1
        asset = (f'<asset><hfield name="h" nrow="{int(2 / cell) + 1}" ncol="{n}" size="20 1 0.01 0.05" '
                 f'elevation="{" ".join(["0"] * (n * (int(2 / cell) + 1)))}"/></asset>')
        g = '<geom name="floor" type="hfield" hfield="h" pos="18 0 0"/>'
    else:
        asset = ""
        g = '<geom name="floor" type="box" size="20 1 0.05" pos="18 0 -0.05"/>'
    if wheel == "cylinder":
        wg = f'type="cylinder" size="{R} {HW}" quat="0.707107 0.707107 0 0"'
    elif wheel == "capsule":
        wg = f'type="capsule" size="{R} 0.001" quat="0.707107 0.707107 0 0"'
    elif wheel == "ellipsoid":
        wg = f'type="ellipsoid" size="{R} {HW} {R}"'
    else:
        wg = f'type="sphere" size="{R}"'
    return f'''<mujoco>
  <option cone="elliptic" impratio="100" timestep="0.0005" integrator="RK4">{flags}</option>
  {asset}
  <worldbody>
    {g}
    <body name="axle" pos="0 0 {R + 0.0005}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{M}" diaginertia="0.3 0.06 0.3"/>
      <geom name="wl" {wg} pos="0 0.2 0" condim="6" friction="0.5 0.02 {roll}" priority="1" mass="0"/>
      <geom name="wr" {wg} pos="0 -0.2 0" condim="6" friction="0.5 0.02 {roll}" priority="1" mass="0"/>
    </body>
  </worldbody>
</mujoco>'''


def coast(xml, T=2.0):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(400):                       # settle 0.2 s at rest
        mujoco.mj_step(m, d)
    d.qvel[0] = V0
    d.qvel[4] = V0 / R                         # spin about the axle (body y)
    ncon, v, z = [], [], []
    n = int(T / m.opt.timestep)
    for k in range(n):
        mujoco.mj_step(m, d)
        ncon.append(d.ncon)
        v.append(d.qvel[0])
        z.append(d.qpos[2])
    v = np.array(v)
    t = np.arange(n) * m.opt.timestep
    dec = -np.polyfit(t[200:], v[200:], 1)[0]
    return dec, v[-1], float(np.mean(ncon)), float(np.std(np.array(z)[200:]) * 1000)


print(f"axle {M} kg, wheels r {R} m, released at {V0} m/s; rolling friction 0.01 m = {0.01 / R:.3f} of the load -> expected {0.01 / R * 9.81:.2f} m/s2")
print("ground   wheel      flags                 rolling coef | deceleration m/s2  speed after 2 s  contacts/step  height wobble mm")
for ground, wheel, flags, roll in (
        ("plane", "cylinder", "", 0.01), ("hfield", "cylinder", "", 0.01), ("box", "cylinder", "", 0.01),
        ("hfield", "cylinder", '<flag multiccd="enable"/>', 0.01), ("box", "cylinder", '<flag multiccd="enable"/>', 0.01),
        ("hfield", "cylinder", '<flag nativeccd="disable"/>', 0.01),
        ("plane", "cylinder", "", 0.0), ("hfield", "cylinder", "", 0.0), ("box", "cylinder", "", 0.0),
        ("plane", "capsule", "", 0.01), ("hfield", "capsule", "", 0.01), ("hfield", "ellipsoid", "", 0.01),
        ("hfield", "sphere", "", 0.01), ("plane", "sphere", "", 0.01)):
    try:
        dec, vend, nc, wob = coast(scene(ground, wheel, flags, roll))
        print(f"{ground:8s} {wheel:10s} {flags:28s} {roll:5.3f}     |   {dec:7.3f}          {vend:6.3f}         {nc:5.2f}        {wob:6.3f}")
    except Exception as e:
        print(f"{ground:8s} {wheel:10s} {flags:28s} failed: {str(e)[:80]}")

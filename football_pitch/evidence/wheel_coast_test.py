"""Laptop (1 Dec): contact check for the dome-based football model. The same two-wheel axle as _wheel_coast.py
(robot wheel geom, 16.5 kg, released rolling at 3.5 m/s, robot's simulator options) coasts on
  plane          the evaluator's floor
  flat sphere    a sphere of radius 5 km whose top is the ground (flat to 1 mm over the 6 m of the test)
  flat hfield    the old model's surface type, perfectly flat
  dome field     plane + the football model's broad domes (20 mm grade) - here the height changes, so the speed is
                 compared through the total energy (kinetic + m g z), which only friction may remove
Deceleration from a line fit of the speed (flat cases) and of sqrt(2 E / m_eff) (dome field).
Usage: python _wheel_coast2.py"""
import sys

import mujoco
import numpy as np

sys.path.insert(0, r"D:\inter iit\rith-eval-local\scripts")
import _track_builder as tb  # noqa: E402

R, HW, M, V0, IY = 0.086, 0.027, 16.5, 3.5, 0.06


def scene(ground):
    asset = ""
    if ground == "plane":
        g = '<geom type="plane" size="0 0 0.05"/>'
    elif ground == "flat sphere":
        g = '<geom type="sphere" size="5000" pos="3 0 -5000"/>'
    elif ground == "flat hfield":
        n, nr = 801, 41
        asset = f'<asset><hfield name="h" nrow="{nr}" ncol="{n}" size="20 1 0.01 0.05" elevation="{" ".join(["0"] * (n * nr))}"/></asset>'
        g = '<geom type="hfield" hfield="h" pos="18 0 0"/>'
    else:
        domes, _ = tb.football_domes(30.0, 4.0, 0.020, np.random.default_rng((0, 7, 0)))
        g = '<geom type="plane" size="0 0 0.05"/>' + "".join(
            f'<geom type="sphere" size="{(a * a + h * h) / (2 * h):.4f}" pos="{cx - 1.0:.3f} {cy:.3f} {h - (a * a + h * h) / (2 * h):.5f}"/>'
            for cx, cy, a, h, _ in domes)
    wg = f'type="cylinder" size="{R} {HW}" quat="0.707107 0.707107 0 0" condim="6" friction="0.5 0.02 0.01" priority="1" mass="0"'
    return f'''<mujoco><option cone="elliptic" impratio="100" timestep="0.0005" integrator="RK4"/>{asset}
  <worldbody>{g}
    <body name="axle" pos="0 0 {R + 0.03}"><freejoint/>
      <inertial pos="0 0 0" mass="{M}" diaginertia="0.3 {IY} 0.3"/>
      <geom name="wl" {wg} pos="0 0.2 0"/><geom name="wr" {wg} pos="0 -0.2 0"/>
    </body></worldbody></mujoco>'''


print("ground        | deceleration m/s2 (energy-based for the dome field) | speed after 1.5 s | wheel contacts per step")
for ground in ("plane", "flat sphere", "flat hfield", "dome field"):
    m = mujoco.MjModel.from_xml_string(scene(ground))
    d = mujoco.MjData(m)
    for _ in range(600):
        mujoco.mj_step(m, d)
    d.qvel[0], d.qvel[4] = V0, V0 / R
    n = int(1.5 / m.opt.timestep)
    t, v, e, nc = np.arange(n) * m.opt.timestep, [], [], []
    for _ in range(n):
        mujoco.mj_step(m, d)
        vv = float(np.linalg.norm(d.qvel[:3]))
        w = float(d.qvel[4])
        v.append(d.qvel[0])
        e.append(0.5 * M * vv * vv + 0.5 * IY * w * w + M * 9.81 * d.qpos[2])
        nc.append(d.ncon)
    v, e = np.array(v), np.array(e)
    meff = M + IY / R ** 2
    veq = np.sqrt(np.maximum(2 * (e - M * 9.81 * R) / meff, 0.0))          # the speed a flat roll with this energy has
    dec_v = -np.polyfit(t[200:], v[200:], 1)[0]
    dec_e = -np.polyfit(t[200:], veq[200:], 1)[0]
    print(f"{ground:13s} |   {dec_v:6.3f} (speed fit)   {dec_e:6.3f} (energy fit)        |   {v[-1]:5.3f}   |  {np.mean(nc):.2f}")

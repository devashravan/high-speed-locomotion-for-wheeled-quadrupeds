"""Football-pitch terrain for MuJoCo (DHAV-Hy evaluations), standalone. Model v6 of 1 Dec 2026.

The pitch is the ground PLANE plus SPHERE geoms (domes): MuJoCo resolves a wheel (cylinder) against a plane and a
sphere with exact formulas. Do NOT build it as an hfield: a cylinder wheel on an hfield goes through MuJoCo's general
convex contact routine and the driven wheel loses thrust even on a perfectly flat hfield (see README.md).

Grade = the largest gap under a 3 m straightedge (95th percentile over 5 lines along the strip), the standard pitch
evenness measure: 0.010 m FIFA-grade surface, 0.020 m ordinary natural pitch, 0.035 m worn community ground.
Friction is the WHEEL's sliding friction in your evaluator: 0.5 dry grass, 0.35 damp, 0.2 wet.

Use:
  python football_pitch.py --grade 0.020 --out pitch_geoms.xml                 # geoms to paste into <worldbody>
  python football_pitch.py --grade 0.020 --scene my_scene.xml --out pitch_scene.xml   # copy of your scene with the pitch
  python football_pitch.py --grade 0.020 --scene my_scene.xml --out pitch_scene.xml --check   # + measure it by rays
Options: --length 105 (m of pitch along +x) --x0 3 (where it starts; keep a flat run-up) --width 4 (m, centred on y = 0)
         --seed 0 (another layout: 1, 2, ...)
"""
import argparse
import re

import numpy as np

CELL = 0.05   # grid used only to measure the straightedge gap while scaling (m)


def straightedge_gap(z, dx, edge=3.0):
    """Largest gap under a straightedge of length ``edge`` laid on profile ``z`` (spacing ``dx``), windows every 0.5 m.
    The edge rests on the high points (upper convex hull); gap = hull minus ground."""
    n = int(round(edge / dx)) + 1
    xs = np.arange(n) * dx
    out = []
    for i in range(0, len(z) - n, max(1, int(round(0.5 / dx)))):
        w = z[i:i + n]
        hull = [0]
        for k in range(1, n):
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                if (w[b] - w[a]) * (xs[k] - xs[a]) <= (w[k] - w[a]) * (xs[b] - xs[a]):
                    hull.pop()
                else:
                    break
            hull.append(k)
        out.append(float(np.max(np.interp(xs, xs[hull], w[hull]) - w)))
    return np.asarray(out)


def football_domes(length, width, grade, rng):
    """List of domes (cx, cy, footprint radius a, height h, kind 0 = broad undulation / 1 = tuft), heights scaled so the
    3 m straightedge gap (95th percentile, 5 lines) equals ``grade``; plus statistics."""
    d = CELL
    nx, ny = int(round(length / d)) + 1, int(round(width / d)) + 1
    x, y = np.arange(nx) * d, np.arange(ny) * d - width / 2.0
    domes = []
    area, target = 0.0, 0.7 * length * width
    while area < target:                                   # broad undulation: 1.5-4 m across, ~70 % cover
        a = 0.5 * rng.uniform(1.5, 4.0)
        domes.append([rng.uniform(1.0, length), rng.uniform(-width / 2, width / 2), a, rng.uniform(0.3, 1.0), 0])
        area += np.pi * a * a
    n_big = len(domes)
    for _ in range(int(round(1.2 * length * width))):      # tufts: 12-30 cm across, 1.2 per m2
        a = 0.5 * rng.uniform(0.12, 0.30)
        domes.append([rng.uniform(1.0, length), rng.uniform(-width / 2, width / 2), a, rng.uniform(0.1, 0.3), 1])

    def surface(scale):
        z = np.zeros((ny, nx))
        for cx, cy, a, hrel, _ in domes:
            h = hrel * scale
            r = (a * a + h * h) / (2.0 * h)
            i0, i1 = max(int((cx - a) / d), 0), min(int((cx + a) / d) + 2, nx)
            j0, j1 = max(int((cy - a + width / 2) / d), 0), min(int((cy + a + width / 2) / d) + 2, ny)
            if i1 <= i0 or j1 <= j0:
                continue
            gx, gy = np.meshgrid(x[i0:i1] - cx, y[j0:j1] - cy)
            cap = np.sqrt(np.maximum(r * r - gx * gx - gy * gy, 0.0)) - (r - h)
            z[j0:j1, i0:i1] = np.maximum(z[j0:j1, i0:i1], cap)
        return z

    scale = grade
    for _ in range(3):
        z = surface(scale)
        g = np.concatenate([straightedge_gap(z[j, int(2.0 / d):], d) for j in np.linspace(0, ny - 1, 5).astype(int)])
        scale *= grade / max(float(np.percentile(g, 95)), 1e-9)
    z = surface(scale)
    i2 = int(2.0 / d)
    gaps = np.concatenate([straightedge_gap(z[j, i2:], d) for j in np.linspace(0, ny - 1, 5).astype(int)])
    stats = {"straightedge_gap_p95_mm": 1000 * float(np.percentile(gaps, 95)), "height_max_mm": 1000 * float(z.max()),
             "height_std_mm": 1000 * float(z[:, i2:].std()), "broad_domes": n_big, "tufts": len(domes) - n_big}
    return [(cx, cy, a, hrel * scale, kind) for cx, cy, a, hrel, kind in domes], stats


def pitch_geoms(grade, length=105.0, width=4.0, x0=3.0, seed=0, prefix="pitch"):
    """MJCF <geom> lines (spheres whose caps stick out of the z = 0 plane) and statistics."""
    domes, stats = football_domes(length, width, grade, np.random.default_rng((seed, 7, 0)))
    lines = []
    for n, (cx, cy, a, h, kind) in enumerate(domes):
        r = (a * a + h * h) / (2.0 * h)
        rgba = "0.24 0.50 0.22 1" if kind == 0 else "0.20 0.44 0.18 1"
        lines.append(f'    <geom name="{prefix}_dome_{n}" type="sphere" size="{r:.4f}" pos="{x0 + cx:.3f} {cy:.3f} {h - r:.5f}"'
                     f' rgba="{rgba}" contype="1" conaffinity="1"/>')
    return lines, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grade", type=float, default=0.020)
    ap.add_argument("--length", type=float, default=105.0)
    ap.add_argument("--width", type=float, default=4.0)
    ap.add_argument("--x0", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", default="", help="existing MJCF scene with a ground plane; the domes go into its <worldbody>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="measure the built surface by rays (needs mujoco and --scene)")
    a = ap.parse_args()
    lines, stats = pitch_geoms(a.grade, a.length, a.width, a.x0, a.seed)
    print(f"grade {1000 * a.grade:.0f} mm: {len(lines)} domes;", {k: round(v, 1) if isinstance(v, float) else v for k, v in stats.items()})
    if not a.scene:
        open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("wrote", a.out, "(paste inside <worldbody>, next to the ground plane)")
        return
    s = open(a.scene, encoding="utf-8").read()
    i = s.rfind("</worldbody>")
    assert i > 0, "no </worldbody> in the scene"
    s = s[:i] + "\n".join(lines) + "\n  " + s[i:]
    # file paths inside the scene (meshdir, include) stay relative to the scene's folder: write the output next to it
    open(a.out, "w", encoding="utf-8").write(s)
    print("wrote", a.out)
    if a.check:
        import mujoco
        m = mujoco.MjModel.from_xml_path(a.out)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        gid = np.zeros(1, dtype=np.int32)
        xs = np.arange(a.x0 + 3.0, a.x0 + a.length - 2.0, CELL)
        for yline in (-0.6, 0.0, 0.6):
            prof = np.array([2.0 - mujoco.mj_ray(m, d, np.array([x, yline, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, gid) for x in xs])
            g = straightedge_gap(prof, CELL)
            print(f"  ray line y = {yline:+.1f}: height std {1000 * prof.std():.1f} mm, max {1000 * prof.max():.1f} mm,"
                  f" straightedge gap p95 {1000 * np.percentile(g, 95):.1f} mm")


if __name__ == "__main__":
    main()

"""One-off (1 Dec): football terrain v6 in the LOCAL evaluator copy = the DEFAULT football model from now on.

Why: the heightfield model (v1-v5) is not usable. A perfectly flat heightfield already holds m14 at 4.1-4.4 m/s
(plane: 6.26 at the same friction), with either convex-collision pipeline (tools/football_ablate.txt, _wheel_coast.py):
MuJoCo resolves a cylinder wheel on a heightfield with its general convex routine, on the plane and on spheres with exact
formulas, and the driven wheel loses thrust on the former. The 4 m/s "pitch" numbers were this artefact.

v6 builds the pitch from shapes with exact wheel contact: the ground plane plus spherical domes.
  * undulation: broad domes, footprint 1.5-4 m across, 30-100 % of the grade tall, covering ~70 % of the strip
  * tufts / fine roughness: small domes 12-30 cm across, 10-30 % of the grade tall, 1.2 per m2
The heights are scaled so that the largest gap under a 3 m straightedge (95th percentile along 5 lines of the finished
surface) equals the grade (`--terrain-height`: 0.010 FIFA turf, 0.020 natural turf, 0.035 worn ground). Hollows below
the plane (divots) and the 1 % cross-fall cannot be represented with these shapes and are left out.
XT_FB_MODEL=hfield keeps the old heightfield model for comparison. Usage: python _patch_football6.py"""
P = r"D:\inter iit\rith-eval-local\scripts\_track_builder.py"
s = open(P, encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)


GEN = '''
def football_domes(length, width, evenness, rng):
    """Spherical domes on the plane for a natural-grass pitch strip: list of (cx, cy, footprint radius a, height h) and
    statistics. Heights scaled so that the 3 m straightedge gap (95th percentile, 5 lines) equals ``evenness``."""
    d = FOOTBALL_CELL
    nx, ny = int(round(length / d)) + 1, int(round(width / d)) + 1
    x, y = np.arange(nx) * d, np.arange(ny) * d - width / 2.0
    domes = []
    area, target = 0.0, 0.7 * length * width
    while area < target:                                   # broad undulation
        a = 0.5 * rng.uniform(1.5, 4.0)
        domes.append([rng.uniform(1.0, length), rng.uniform(-width / 2, width / 2), a, rng.uniform(0.3, 1.0), 0])
        area += np.pi * a * a
    n_big = len(domes)
    for _ in range(int(round(1.2 * length * width))):      # tufts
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

    scale = evenness
    for _ in range(3):
        z = surface(scale)
        g = np.concatenate([straightedge_gap(z[j, int(2.0 / d):], d) for j in np.linspace(0, ny - 1, 5).astype(int)])
        scale *= evenness / max(float(np.percentile(g, 95)), 1e-9)
    z = surface(scale)
    i2 = int(2.0 / d)
    gaps = np.concatenate([straightedge_gap(z[j, i2:], d) for j in np.linspace(0, ny - 1, 5).astype(int)])
    mid = z[ny // 2, i2:]
    stats = {"evenness_3m_p95_mm": 1000 * float(np.percentile(gaps, 95)), "evenness_3m_max_mm": 1000 * float(gaps.max()),
             "height_max_mm": 1000 * float(z.max()), "height_std_mm": 1000 * float(z[:, i2:].std()),
             "slope_along_p95_pct": 100 * float(np.percentile(np.abs(np.diff(mid)) / d, 95)),
             "broad_domes": n_big, "tufts": len(domes) - n_big, "tuft_height_mm": f"{100 * scale:.1f}-{300 * scale:.1f}"}
    return [(cx, cy, a, hrel * scale, kind) for cx, cy, a, hrel, kind in domes], stats

'''
rep('\ndef _mu_rgba(mu: float) -> str:', GEN + '\ndef _mu_rgba(mu: float) -> str:')
rep('''        elif kind == "football":
            heights[kind] = h
            if len(cfg.terrains) != 1:''', '''        elif kind == "football" and __import__("os").environ.get("XT_FB_MODEL", "domes") != "hfield":
            heights[kind] = h
            domes, fstats = football_domes(x1 - x0, cfg.width, h, np.random.default_rng((cfg.seed, 7, k)))
            heights.update({f"football_{kk}": vv for kk, vv in fstats.items()})
            for n, (cx, cy, a, hh, big) in enumerate(domes):
                r = (a * a + hh * hh) / (2.0 * hh)
                geoms.append(f'    <geom name="{tag}_dome_{n}" type="sphere" size="{r:.4f}"'
                             f' pos="{x0 + cx:.3f} {cy:.3f} {hh - r:.5f}"'
                             f' rgba="{"0.24 0.50 0.22 1" if big == 0 else "0.20 0.44 0.18 1"}" contype="1" conaffinity="1"/>')
        elif kind == "football":
            heights[kind] = h
            if len(cfg.terrains) != 1:''')
compile(s, P, "exec")
open(P, "w", encoding="utf-8").write(s)
print("patched v6")

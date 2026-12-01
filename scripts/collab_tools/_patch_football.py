"""One-off (1 Dec): add the 'football' terrain (natural-grass pitch heightfield) to the LOCAL evaluator copy's
scripts/_track_builder.py. Backup: _track_builder.py.pre_football. Usage: python _patch_football.py"""
import shutil

P = r"D:\inter iit\rith-eval-local\scripts\_track_builder.py"
shutil.copy(P, P + ".pre_football")
s = open(P, encoding="utf-8").read()
assert '"football"' not in s, "already patched"

GEN = '''
FOOTBALL_CELL = 0.05          # heightfield cell [m]
FOOTBALL_CROSSFALL = 0.01     # 1 % lateral fall (FIFA: profile 0.5-1 %, crowned along the long axis)


def straightedge_gap(z, dx, edge=3.0):
    """Largest gap under a straightedge of length ``edge`` laid on the profile ``z`` (spacing ``dx``), for windows
    stepped every 0.5 m: the edge rests on the high points (upper convex hull), the gap is hull minus ground."""
    n = int(round(edge / dx)) + 1
    xs = np.arange(n) * dx
    out = []
    for i in range(0, len(z) - n, max(1, int(round(0.5 / dx)))):
        w = z[i:i + n]
        hull = [0]
        for k in range(1, n):                      # upper hull, left to right
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                if (w[b] - w[a]) * (xs[k] - xs[a]) <= (w[k] - w[a]) * (xs[b] - xs[a]):
                    hull.pop()
                else:
                    break
            hull.append(k)
        out.append(float(np.max(np.interp(xs, xs[hull], w[hull]) - w)))
    return np.asarray(out)


def football_field(length, width, evenness, rng):
    """Height map [ny, nx] (m, min 0) of a natural-grass football pitch strip, ``FOOTBALL_CELL`` cells.

    ``evenness`` = the largest gap under a 3 m straightedge, 95th percentile over the strip (m): FIFA football turf
    < 0.010, natural turf (Sport England / GMA) 0.020, a worn community / college ground 0.030-0.040.
      * undulation: band-limited noise, wavelengths 2-12 m, scaled to that straightedge figure
      * fine roughness: wavelengths 0.15-0.6 m, rms = 15 % of ``evenness`` (tufts, stud marks)
      * divots / worn spots: Gaussian pits 8-25 mm deep, 6-12 cm radius, 1 per 20 m2 at 20 mm evenness (scaled with it)
      * cross-fall FOOTBALL_CROSSFALL (one half of a crowned pitch), tapered in over the first 1.5 m with the rest
    """
    d = FOOTBALL_CELL
    nx, ny = int(round(length / d)) + 1, int(round(width / d)) + 1
    fx, fy = np.fft.rfftfreq(nx, d), np.fft.fftfreq(ny, d)
    f = np.sqrt(fx[None, :] ** 2 + fy[:, None] ** 2)

    def band(lo_wl, hi_wl):
        spec = np.fft.rfft2(rng.standard_normal((ny, nx)))
        keep = (f >= 1.0 / hi_wl) & (f <= 1.0 / lo_wl)
        spec = spec * keep / np.maximum(f, 1e-6) ** 1.5       # more power in the long waves, as real ground
        z = np.fft.irfft2(spec, s=(ny, nx))
        return z / max(float(z.std()), 1e-12)

    und = band(2.0, 12.0)
    lines = [straightedge_gap(und[j], d) for j in np.linspace(0, ny - 1, 5).astype(int)]
    und *= evenness / max(float(np.percentile(np.concatenate(lines), 95)), 1e-9)
    z = und + band(0.15, 0.6) * (0.15 * evenness)
    x = np.arange(nx) * d
    y = np.arange(ny) * d - width / 2.0
    n_div = int(round(length * width / 20.0 * (evenness / 0.020)))
    for _ in range(n_div):
        cx, cy = rng.uniform(2.0, length - 0.5), rng.uniform(-width / 2, width / 2)
        depth, rad = rng.uniform(0.008, 0.025), rng.uniform(0.06, 0.12)
        i0, i1 = max(int((cx - 4 * rad) / d), 0), min(int((cx + 4 * rad) / d) + 1, nx)
        j0, j1 = max(int((cy + width / 2 - 4 * rad) / d), 0), min(int((cy + width / 2 + 4 * rad) / d) + 1, ny)
        gx, gy = np.meshgrid(x[i0:i1] - cx, y[j0:j1] - cy)
        z[j0:j1, i0:i1] -= depth * np.exp(-(gx ** 2 + gy ** 2) / (2 * rad ** 2))
    z = z + FOOTBALL_CROSSFALL * (y[:, None] + width / 2.0)
    z = z - float(z.min()) + 0.002
    taper = np.clip(x / 1.5, 0.0, 1.0)
    z = z * (taper * taper * (3 - 2 * taper))[None, :]
    i2 = int(2.0 / d)
    mid = z[ny // 2, i2:]
    gaps = straightedge_gap(mid, d)
    stats = {"evenness_3m_p95_mm": 1000 * float(np.percentile(gaps, 95)), "evenness_3m_max_mm": 1000 * float(gaps.max()),
             "height_range_mm": 1000 * float(z[:, i2:].max() - z[:, i2:].min()),
             "slope_along_p95_pct": 100 * float(np.percentile(np.abs(np.diff(mid)) / d, 95)),
             "crossfall_pct": 100 * FOOTBALL_CROSSFALL, "divots": n_div}
    return z, stats

'''

BRANCH = '''        elif kind == "football":
            heights[kind] = h
            z, fstats = football_field(x1 - x0, cfg.width, h, np.random.default_rng((cfg.seed, 7, k)))
            heights.update({f"football_{kk}": vv for kk, vv in fstats.items()})
            zmax = float(z.max())
            rows = "  ".join(" ".join(f"{v:.4f}" for v in row) for row in (z / zmax)[::-1])   # text row 0 = +y
            hfields.append(f'    <hfield name="{tag}" nrow="{z.shape[0]}" ncol="{z.shape[1]}"'
                           f' size="{(x1 - x0) / 2:.4f} {hw:.4f} {zmax:.5f} 0.05" elevation="{rows}"/>')
            geoms.append(f'    <geom name="{tag}_field" type="hfield" hfield="{tag}" pos="{(x0 + x1) / 2:.4f} 0 0"'
                         f' rgba="0.22 0.47 0.20 1" contype="1" conaffinity="1"/>')
'''


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


rep('TERRAINS = ("flat", "uneven", "bars", "blocks", "step", "slope")',
    'TERRAINS = ("flat", "uneven", "bars", "blocks", "step", "slope", "football")')
rep('DEFAULT_HEIGHT = {"uneven": 0.06, "bars": 0.10, "blocks": 0.10, "step": 0.10}',
    'DEFAULT_HEIGHT = {"uneven": 0.06, "bars": 0.10, "blocks": 0.10, "step": 0.10, "football": 0.020}')
rep('\ndef _mu_rgba(mu: float) -> str:', GEN + '\ndef _mu_rgba(mu: float) -> str:')
rep('    geoms: list[str] = []\n    segments: list[tuple[str, float, float]] = [("runup", 0.0, cfg.runup)]',
    '    geoms: list[str] = []\n    hfields: list[str] = []\n    segments: list[tuple[str, float, float]] = [("runup", 0.0, cfg.runup)]')
rep('        elif kind == "slope":\n', BRANCH + '        elif kind == "slope":\n')
rep('        f"{scenebuild._SCENE_VISUAL}{scenebuild._SCENE_ASSETS}"\n',
    '        f"{scenebuild._SCENE_VISUAL}{scenebuild._SCENE_ASSETS}"\n'
    '        + ("  <asset>\\n" + "\\n".join(hfields) + "\\n  </asset>\\n" if hfields else "") +\n')
compile(s, P, "exec")
open(P, "w", encoding="utf-8").write(s)
print("patched", P)

"""Straight test TRACK scene for the DHAV-1W scenario evaluation.

One MJCF with a flat run-up at the spawn and a strip of terrain laid along +x,
long enough for a timed dash. ``eval_scenario_dhav1w.py`` runs it; this module
only builds the geometry and reports where each segment is.

Terrain kinds (``TERRAINS``), each filling its segment across ``width``::

    flat    nothing but the ground plane
    uneven  half-buried spheres, peak ``height`` (the eval's bump field), plus
            potholes ``pothole_depth`` deep (default: as deep as the bumps are tall)
    bars    bars across the track every ``spacing`` m, ``height`` tall
    blocks  random boxes up to ``height`` tall
    step    platforms ``height`` tall: a kerb up, then a kerb down
    slope   hills: ramp up at ``slope_deg``, a plateau, ramp down

MuJoCo's ground plane cannot have holes cut in it, so a segment with potholes is
a low deck, ``pothole_depth`` tall, entered and left over a gentle ramp: the
potholes are gaps in that deck. The bumps sit on top of it.

Several kinds can be chained: they cycle along the track, ``segment_len`` each.
Outside the strip the ground is the flat world plane, so a robot that drifts off
it shows up as lateral deviation, not a crash.

Geometry reuses :mod:`_scene_builder` (robot include, lighting, ground plane)
and is written next to the robot XML like every other scene, so the robot's
``meshdir`` keeps resolving.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import _scene_builder as scenebuild

TERRAINS = ("flat", "uneven", "bars", "blocks", "step", "slope", "football")

# Obstacle height used when TrackCfg.height is None [m]. The problem statement
# asks for uneven ground and obstacles up to ~10 cm.
DEFAULT_HEIGHT = {"uneven": 0.06, "bars": 0.10, "blocks": 0.10, "step": 0.10, "football": 0.020}


@dataclass
class TrackCfg:
    terrains: tuple[str, ...] = ("flat",)
    length: float = 30.0          # terrain length after the run-up [m]
    runup: float = 3.0            # flat ground between the spawn and the terrain [m]
    width: float = 4.0            # terrain strip width [m]
    segment_len: float = 10.0     # length of each kind when several are chained [m]
    height: float | None = None   # bump / obstacle height [m]; None = DEFAULT_HEIGHT
    pothole_depth: float | None = None   # uneven: pothole depth [m]; None = the bump height, 0 = no potholes
    pothole_len: tuple[float, float] = (0.25, 0.50)    # pothole size along the track [m]
    pothole_width: tuple[float, float] = (0.40, 1.00)  # pothole size across the track [m]
    pothole_gap: float = 1.0      # mean solid ground between two rows of potholes [m]
    spacing: float = 2.0          # bars: gap between bars; step: platform and gap length [m]
    bar_depth: float = 0.05       # bars: size along the track [m]
    block_size: tuple[float, float] = (0.30, 0.60)
    block_density: float = 0.30   # blocks: fraction of the strip covered
    slope_deg: float = 10.0
    slope_ramp: float = 2.0       # slope: horizontal length of each ramp [m]
    slope_plateau: float = 1.0    # slope: plateau length, and the gap between hills [m]
    seed: int = 0
    # (x0, x1, y0, y1, mu) friction patches drawn on the ground, clipped to the
    # track width. Visual only: the wheel geoms carry contact priority, so the
    # eval sets friction on the wheels, not the ground.
    friction_patches: tuple[tuple[float, float, float, float, float], ...] = ()


@dataclass
class Track:
    xml: str
    path: Path | None
    segments: list[tuple[str, float, float]]  # (kind, x_start, x_end)
    half_width: float
    x_end: float
    heights: dict[str, float] = field(default_factory=dict)  # kind -> obstacle height used


def _box(name, half, pos, euler_y=None, rgba=None):
    rot = f' euler="0 {euler_y:.6f} 0"' if euler_y is not None else ""
    look = f'rgba="{rgba}"' if rgba else 'material="stair"'
    return (f'    <geom name="{name}" type="box" {look} contype="1" conaffinity="1"'
            f' size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}"'
            f' pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"{rot}/>')


def _ramp(name, x0, length, rise, hw, up: bool, thickness=0.04):
    """Sloped slab whose top surface runs from the ground to ``rise`` (``up``)
    or back down, over ``length`` m of track starting at ``x0``."""
    theta = math.atan2(rise, length)
    t = thickness / 2.0
    half_len = length / (2.0 * math.cos(theta))
    # Top-surface midpoint, moved half a thickness along the inward normal.
    sign = 1.0 if up else -1.0
    cx = x0 + length / 2.0 + sign * t * math.sin(theta)
    cz = rise / 2.0 - t * math.cos(theta)
    # MuJoCo's y rotation maps +x to (cos a, 0, -sin a): a = -theta lifts the far end.
    return _box(name, (half_len, hw, t), (cx, 0.0, cz), euler_y=-sign * theta)


def _pothole_deck(geoms, tag, x0, x1, hw, depth, cfg: TrackCfg, rng):
    """Deck ``depth`` tall over ``[x0, x1]`` with potholes; returns the pothole
    rectangles ``(xa, xb, ya, yb)``, or None if the segment is too short for one.

    Solid stretches alternate with rows of 2-3 potholes. A solid stretch is ONE
    box across the whole width, so the only seams a wheel crosses are pothole
    edges. Each pothole is 50-100 % of ``depth`` deep (a filler box raises its
    floor above the ground plane).
    """
    ramp = max(1.0, 10.0 * depth)  # at most ~5.7 deg
    if x1 - x0 < 2 * ramp + cfg.pothole_gap + cfg.pothole_len[1]:
        return None
    geoms.append(_ramp(f"{tag}_ramp_in", x0, ramp, depth, hw, up=True))
    geoms.append(_ramp(f"{tag}_ramp_out", x1 - ramp, ramp, depth, hw, up=False))
    holes = []
    x, end, n = x0 + ramp, x1 - ramp, 0

    def deck(xa, xb, ya, yb, top=depth):
        nonlocal n
        geoms.append(_box(f"{tag}_deck_{n}", ((xb - xa) / 2, (yb - ya) / 2, top / 2),
                          ((xa + xb) / 2, (ya + yb) / 2, top / 2),
                          rgba=None if top == depth else "0.22 0.22 0.26 1"))  # pothole floors are dark
        n += 1

    while x < end - 1e-6:
        solid = rng.uniform(0.5, 1.5) * cfg.pothole_gap
        length = rng.uniform(*cfg.pothole_len)
        if x + solid + length > end - 0.3:
            deck(x, end, -hw, hw)  # no room for another row: solid to the ramp
            break
        deck(x, x + solid, -hw, hw)
        x += solid
        # One pothole per lane, 2-3 lanes across the width.
        lanes = int(rng.integers(2, 4))
        lane_w = 2 * hw / lanes
        y = -hw
        for lane in range(lanes):
            w = min(rng.uniform(*cfg.pothole_width), lane_w - 0.1)
            if w < 0.1:
                continue
            ya = -hw + lane * lane_w + rng.uniform(0.05, lane_w - w - 0.05)
            deck(x, x + length, y, ya)
            floor = depth * (1.0 - rng.uniform(0.5, 1.0))
            if floor > 0.005:
                deck(x, x + length, ya, ya + w, top=floor)
            holes.append((x, x + length, ya, ya + w))
            y = ya + w
        deck(x, x + length, y, hw)
        x += length
    return holes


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
    """Height map [ny, nx] (m, zero at x = 0, the centre line averages 0) of a natural-grass football pitch strip, ``FOOTBALL_CELL`` cells.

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
    import os as _os
    k_fine, k_und = float(_os.environ.get("XT_FB_FINE", 0.15)), float(_os.environ.get("XT_FB_UND", 1.0))
    k_div, cross = float(_os.environ.get("XT_FB_DIV", 1.0)), float(_os.environ.get("XT_FB_CROSS", FOOTBALL_CROSSFALL))
    wl0 = float(_os.environ.get("XT_FB_WL", 0.15))
    core = k_und * und + band(wl0, max(0.6, 2 * wl0)) * (k_fine * evenness)
    z = np.zeros_like(core)                                # the divots, added to the scaled core below
    x = np.arange(nx) * d
    y = np.arange(ny) * d - width / 2.0
    n_div = int(round(k_div * length * width / 20.0 * (evenness / 0.020)))
    for _ in range(n_div):
        cx, cy = rng.uniform(2.0, length - 0.5), rng.uniform(-width / 2, width / 2)
        depth, rad = rng.uniform(0.008, 0.025), rng.uniform(0.06, 0.12)
        i0, i1 = max(int((cx - 4 * rad) / d), 0), min(int((cx + 4 * rad) / d) + 1, nx)
        j0, j1 = max(int((cy + width / 2 - 4 * rad) / d), 0), min(int((cy + width / 2 + 4 * rad) / d) + 1, ny)
        gx, gy = np.meshgrid(x[i0:i1] - cx, y[j0:j1] - cy)
        z[j0:j1, i0:i1] -= depth * np.exp(-(gx ** 2 + gy ** 2) / (2 * rad ** 2))
    scale = 1.0
    for _ in range(3 if k_und > 0 else 0):                 # the finished surface meets the straightedge figure
        g = np.concatenate([straightedge_gap((scale * core + z)[j], d) for j in np.linspace(0, ny - 1, 5).astype(int)])
        scale *= evenness / max(float(np.percentile(g, 95)), 1e-9)
    z = scale * core + z
    z = z + cross * y[:, None]                             # cross-fall about the centre line
    z = z - float(z[ny // 2].mean())                       # the centre line averages the run-up level
    taper = np.clip(x / 1.5, 0.0, 1.0)
    z = z * (taper * taper * (3 - 2 * taper))[None, :]
    i2 = int(2.0 / d)
    mid = z[ny // 2, i2:]
    gaps = straightedge_gap(mid, d)
    stats = {"evenness_3m_p95_mm": 1000 * float(np.percentile(gaps, 95)), "evenness_3m_max_mm": 1000 * float(gaps.max()),
             "height_range_mm": 1000 * float(z[:, i2:].max() - z[:, i2:].min()),
             "slope_along_p95_pct": 100 * float(np.percentile(np.abs(np.diff(mid)) / d, 95)),
             "crossfall_pct": 100 * cross, "divots": n_div, "fine_rms_mm": 1000 * k_fine * evenness * (scale if k_und > 0 else 1.0)}
    return z, stats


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


def _mu_rgba(mu: float) -> str:
    """Blue (slippery) to orange (grippy), for the friction strip overlays."""
    k = float(np.clip(mu / 1.2, 0.0, 1.0))
    return f"{0.15 + 0.8 * k:.2f} {0.45 + 0.1 * k:.2f} {0.95 - 0.8 * k:.2f} 0.55"


def build_track(cfg: TrackCfg | None = None, robot: str = "dhav1w") -> Track:
    cfg = cfg or TrackCfg()
    for kind in cfg.terrains:
        if kind not in TERRAINS:
            raise ValueError(f"unknown terrain {kind!r}; choose from {TERRAINS}")
    rng = np.random.default_rng(cfg.seed)
    hw = cfg.width / 2.0
    x_end = cfg.runup + cfg.length
    geoms: list[str] = []
    hfields: list[str] = []
    segments: list[tuple[str, float, float]] = [("runup", 0.0, cfg.runup)]
    heights: dict[str, float] = {}

    seg_len = cfg.length if len(cfg.terrains) == 1 else cfg.segment_len
    x, k = cfg.runup, 0
    while x < x_end - 1e-6:
        kind = cfg.terrains[k % len(cfg.terrains)]
        x0, x1 = x, min(x + seg_len, x_end)
        h = cfg.height if cfg.height is not None else DEFAULT_HEIGHT.get(kind, 0.0)
        tag = f"{kind}{k}"
        if kind == "uneven":
            heights[kind] = h
            depth = h if cfg.pothole_depth is None else cfg.pothole_depth
            # Own random stream, so the bump layout is the same with and without potholes.
            holes = _pothole_deck(geoms, tag, x0, x1, hw, depth, cfg,
                                  np.random.default_rng((cfg.seed, 1, k))) if depth > 0 else None
            ramp = max(1.0, 10.0 * depth) if holes is not None else 0.0
            base = depth if holes is not None else 0.0  # the bumps sit on the deck
            if holes is not None:
                heights["potholes"] = depth
            spacing, n = 0.55, 0
            for xi in np.arange(x0 + ramp + 0.3, x1 - ramp - 0.3, spacing):
                for yi in np.arange(-hw + 0.2, hw - 0.2, spacing):
                    bx = xi + rng.uniform(-0.35, 0.35) * spacing
                    by = yi + rng.uniform(-0.35, 0.35) * spacing
                    rise = rng.uniform(0.35, 1.0) * h
                    r = 0.28 * rng.uniform(0.8, 1.4)
                    # No bump over a pothole: its cap would bridge the hole.
                    cap = math.sqrt(max(r * r - (r - rise) ** 2, 0.0))
                    if h <= 0 or any(xa - cap < bx < xb + cap and ya - cap < by < yb + cap
                           for xa, xb, ya, yb in holes or ()):
                        continue
                    geoms.append(f'    <geom name="{tag}_bump_{n}" type="sphere" size="{r:.3f}"'
                                 f' pos="{bx:.3f} {by:.3f} {base + rise - r:.4f}" material="stair"'
                                 f' contype="1" conaffinity="1"/>')
                    n += 1
        elif kind == "bars":
            heights[kind] = h
            for n, xb in enumerate(np.arange(x0 + 1.0, x1 - 0.5, cfg.spacing)):
                geoms.append(_box(f"{tag}_bar_{n}", (cfg.bar_depth / 2, hw, h / 2), (xb, 0.0, h / 2)))
        elif kind == "blocks":
            heights[kind] = h
            mean_side = sum(cfg.block_size) / 2
            n_blocks = int(cfg.block_density * (x1 - x0) * cfg.width / mean_side ** 2)
            for n in range(n_blocks):
                sx, sy = rng.uniform(*cfg.block_size, size=2)
                bh = rng.uniform(0.5, 1.0) * h
                if x1 - x0 <= sx + 0.4:
                    break
                cx = rng.uniform(x0 + sx / 2 + 0.2, x1 - sx / 2 - 0.2)
                cy = rng.uniform(-hw + sy / 2, hw - sy / 2)
                geoms.append(_box(f"{tag}_block_{n}", (sx / 2, sy / 2, bh / 2), (cx, cy, bh / 2)))
        elif kind == "step":
            heights[kind] = h
            n, xp = 0, x0 + 1.0
            while xp + cfg.spacing <= x1 - 0.5:
                geoms.append(_box(f"{tag}_deck_{n}", (cfg.spacing / 2, hw, h / 2),
                                  (xp + cfg.spacing / 2, 0.0, h / 2)))
                xp += 2 * cfg.spacing
                n += 1
        elif kind == "football" and __import__("os").environ.get("XT_FB_MODEL", "domes") != "hfield":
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
            if len(cfg.terrains) != 1:
                raise ValueError("the football terrain cannot be chained with other terrains (it replaces the floor)")
            margin, wfield = 4.0, cfg.width + 2.0
            zf, fstats = football_field(x1 - x0, wfield, h, np.random.default_rng((cfg.seed, 7, k)))
            heights.update({f"football_{kk}": vv for kk, vv in fstats.items()})
            n0 = int(round((x0 + margin) / FOOTBALL_CELL))                 # flat cells before the pitch (run-up)
            n1 = int(round(margin / FOOTBALL_CELL))                        # the last column held past the end
            z = np.concatenate((np.zeros((zf.shape[0], n0)), zf, np.repeat(zf[:, -1:], n1, axis=1)), axis=1)
            base = -float(z.min())             # data minimum 0 (MuJoCo normalises the elevation to [0, 1]); the
            #                                    geom is lowered by `base`, so the run-up surface is exactly z = 0
            z = z + base
            zmax = float(z.max())
            lx = (z.shape[1] - 1) * FOOTBALL_CELL
            rows = "  ".join(" ".join(f"{v:.5f}" for v in row) for row in (z / zmax)[::-1])   # text row 0 = +y
            hfields.append(f'    <hfield name="{tag}" nrow="{z.shape[0]}" ncol="{z.shape[1]}"'
                           f' size="{lx / 2:.4f} {wfield / 2:.4f} {zmax:.5f} 0.05" elevation="{rows}"/>')
            geoms.append(f'    <geom name="{tag}_field" type="hfield" hfield="{tag}"'
                         f' pos="{-margin + lx / 2:.4f} 0 {-base:.5f}"'
                         f' rgba="0.22 0.47 0.20 1" contype="1" conaffinity="1"/>')
        elif kind == "slope":
            rise = cfg.slope_ramp * math.tan(math.radians(cfg.slope_deg))
            heights[kind] = rise
            hill = 2 * cfg.slope_ramp + cfg.slope_plateau
            n, xp = 0, x0 + 1.0
            while xp + hill <= x1 - 0.5:
                top = xp + cfg.slope_ramp
                geoms.append(_ramp(f"{tag}_up_{n}", xp, cfg.slope_ramp, rise, hw, up=True))
                geoms.append(_box(f"{tag}_top_{n}", (cfg.slope_plateau / 2, hw, rise / 2),
                                  (top + cfg.slope_plateau / 2, 0.0, rise / 2)))
                geoms.append(_ramp(f"{tag}_down_{n}", top + cfg.slope_plateau, cfg.slope_ramp, rise, hw, up=False))
                xp += hill + cfg.slope_plateau
                n += 1
        segments.append((kind, x0, x1))
        x, k = x1, k + 1

    # Friction strips: thin overlays in geom group 1, so they render but neither
    # collide nor block the ground-height ray (which reads group 0 only).
    # Lanes (narrower than the track) sit a hair above full-width strips so they show.
    for n, (s0, s1, y0, y1, mu) in enumerate(cfg.friction_patches):
        full = y0 <= -hw and y1 >= hw
        y0, y1 = max(y0, -hw), min(y1, hw)
        s0, s1 = max(s0, 0.0), min(s1, x_end)
        if y1 <= y0 or s1 <= s0:
            continue
        z = 0.0005 if full else 0.0015
        geoms.append(f'    <geom name="mu_patch_{n}" type="box" contype="0" conaffinity="0" group="1"'
                     f' size="{(s1 - s0) / 2:.4f} {(y1 - y0) / 2:.4f} 0.0005"'
                     f' pos="{(s0 + s1) / 2:.4f} {(y0 + y1) / 2:.4f} {z:.4f}"'
                     f' rgba="{_mu_rgba(mu)}"/>')

    xml = (
        f'<mujoco model="{robot}_track">\n'
        f'  <include file="{scenebuild.ROBOTS[robot][1]}"/>\n'
        f"{scenebuild._SCENE_VISUAL}{scenebuild._SCENE_ASSETS}"
        + ("  <asset>\n" + "\n".join(hfields) + "\n  </asset>\n" if hfields else "")
        + ('  <option><flag nativeccd="disable"/></option>\n'
           if hfields and __import__("os").environ.get("XT_FB_CCD", "libccd") != "native" else "") +
        "  <worldbody>\n" + scenebuild._SCENE_LIGHT
        + (scenebuild._FLOOR_GEOM if not hfields else scenebuild._FLOOR_GEOM.replace('type="plane"', 'type="plane" pos="0 0 -3"'))
        + "\n".join(geoms) + ("\n" if geoms else "") + "  </worldbody>\n</mujoco>\n"
    )
    return Track(xml=xml, path=None, segments=segments, half_width=hw, x_end=x_end, heights=heights)


def write_track(track: Track, name: str | None = None, robot: str = "dhav1w") -> Path:
    """Write the track next to the robot XML. The default name carries a hash of
    the MJCF, so two evals with different tracks running at once can never load
    each other's geometry, and the same track is written once."""
    if name is None:
        name = f"scene_track_{hashlib.sha1(track.xml.encode()).hexdigest()[:8]}.xml"
    # Atomic write (rith-run, 17 Nov): the sweep runs many cases in parallel and
    # cases with the same track share this file name. A plain write truncates the
    # file while another process may be reading it ("ParseXML: empty file", seen
    # on A/dash_flat). Skip the write if the file already holds this track;
    # otherwise write a private temp file and rename it into place.
    import os
    import tempfile
    out_dir = scenebuild.ROBOTS[robot][0]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    try:
        same = path.read_text() == track.xml
    except OSError:
        same = False
    if not same:
        fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=out_dir)
        with os.fdopen(fd, "w") as fh:
            fh.write(track.xml)
        os.replace(tmp, path)
    track.path = path
    return track.path


if __name__ == "__main__":
    t = build_track(TrackCfg(terrains=TERRAINS, length=60.0))
    p = write_track(t)
    print(f"wrote {p}")
    for kind, s0, s1 in t.segments:
        print(f"  {kind:<7} x = {s0:6.2f} .. {s1:6.2f} m")

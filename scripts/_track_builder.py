"""Straight test TRACK scene for the DHAV-1W scenario evaluation.

One MJCF with a flat run-up at the spawn and a strip of terrain laid along +x,
long enough for a timed dash. ``eval_scenario_dhav1w.py`` runs it; this module
only builds the geometry and reports where each segment is.

Terrain kinds (``TERRAINS``), each filling its segment across ``width``::

    flat    nothing but the ground plane
    uneven  rolling ground (a heightfield): crests up to ``height`` and troughs
            ``trough_depth`` deep (default: as deep as the crests are tall) at
            random points, each with its own width and so its own steepness
            (capped at ``uneven_max_slope_deg``), on a gentle long swell
    bars    bars across the track every ``spacing`` m, ``height`` tall
    blocks  random boxes up to ``height`` tall
    step    platforms ``height`` tall: a kerb up, then a kerb down
    slope   hills: ramp up at ``slope_deg``, a plateau, ramp down
    football  natural-grass pitch: the ground plane plus shallow sphere caps
            (broad undulation + tufts), scaled so the 95th-percentile gap under
            a 3 m straightedge equals ``height`` (0.010 FIFA, 0.020 ordinary
            pitch, 0.035 worn ground). Plane and sphere have exact wheel-contact
            formulas; an hfield does not (see football_pitch/README.md)

MuJoCo's ground plane cannot have holes cut in it, so the uneven heightfield's
mean level sits ``trough_depth`` above the plane and the troughs dip down to it.
The surface blends into the plane over a gentle ramp at both ends of the segment
and on shoulders just outside the track width, so a robot that drives on or off
it meets no edge.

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
import os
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
    height: float | None = None   # crest / obstacle height [m]; None = DEFAULT_HEIGHT
    trough_depth: float | None = None   # uneven: trough depth [m]; None = the crest height, 0 = crests only
    uneven_max_slope_deg: float = 20.0  # uneven: steepest flank of a single crest / trough [deg]
    uneven_width: tuple[float, float] = (0.12, 0.5)  # uneven: crest / trough std across its narrow axis [m]
    uneven_density: float = 4.0   # uneven: crests + troughs per m^2
    uneven_swell: float = 0.2     # uneven: long-wave swell amplitude, as a fraction of the relief
    uneven_ripple: float = 0.002  # uneven: fine surface ripple amplitude [m]
    uneven_res: float = 0.04      # uneven: heightfield grid spacing [m]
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
    heights: dict[str, float] = field(default_factory=dict)  # kind -> obstacle height used (+ uneven trough depth, max slope)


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


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _waves(X, Y, rng, n, wl):
    """Sum of ``n`` plane waves with random wavelengths in ``wl``, directions and
    phases, scaled to a peak of 1."""
    z = np.zeros_like(X)
    for _ in range(n):
        k = 2.0 * math.pi / rng.uniform(*wl)
        a = rng.uniform(0.0, 2.0 * math.pi)
        z += rng.uniform(0.5, 1.0) * np.sin(k * (X * math.cos(a) + Y * math.sin(a)) + rng.uniform(0, 2 * math.pi))
    return z / max(np.abs(z).max(), 1e-9)


# Uneven ground look: the floor plane's blue checker (same colours as
# _scene_builder's "groundplane"), in ~0.5 m squares.
# A flat colour shows the relief only through shading, which the scene light
# washes out; the checker squares bend over every crest and trough.
_UNEVEN_MATERIAL = (
    '    <texture type="2d" name="uneven_sand" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4"'
    ' rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="512" height="512"/>\n'
    '    <material name="uneven_sand" texture="uneven_sand" texuniform="true" texrepeat="4 4"'
    ' specular="0.2" shininess="0.2"/>'
)


def _uneven_hfield(tag, x0, x1, hw, crest, trough, cfg: TrackCfg, rng):
    """Rolling ground over ``[x0, x1]`` as a MuJoCo heightfield.

    Crests and troughs are anisotropic Gaussians (ridges and hollows) at random
    points with random amplitude, width and orientation. A feature's width is
    never below what keeps its steepest flank under ``uneven_max_slope_deg``
    (a Gaussian's peak slope is ``0.607 * amp / std``), so tall features are
    wide and small ones may be sharp. The summed relief is rescaled so its
    highest crest is ``crest`` and its deepest trough ``trough``, a long swell
    and a fine ripple are added, and the whole is laid ``trough`` above the
    ground plane and faded into it at the edges.

    Returns ``(asset_xml, geom_xml, max_slope_deg)``.
    """
    res = cfg.uneven_res
    tan_max = math.tan(math.radians(cfg.uneven_max_slope_deg))
    # Fade length: a smoothstep's peak slope is 1.5 * rise / length; keep the
    # fade to half the slope cap. Along x it fits inside the segment; across,
    # it is a shoulder outside the track, so the whole width keeps full relief.
    fade_len = max(1.0, 3.0 * (trough + crest) / tan_max)
    ramp = min(fade_len, (x1 - x0) / 3.0)
    yw = hw + fade_len
    nx = int(round((x1 - x0) / res)) + 1
    ny = int(round(2 * yw / res)) + 1
    # MuJoCo hfield: row 0 is at -y, columns run along +x.
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(-yw, yw, ny))

    crests, troughs = np.zeros_like(X), np.zeros_like(X)
    n_feat = rng.poisson(cfg.uneven_density * (x1 - x0) * 2 * hw)
    for _ in range(n_feat):
        up = trough <= 0 or rng.random() < 0.5
        amp = rng.uniform(0.3, 1.0) * (crest if up else trough)
        if amp <= 0:
            continue
        s_min = max(cfg.uneven_width[0], 0.607 * amp / tan_max)
        # Narrow axis, log-uniform so sharp and broad features are equally common: sets the steepness.
        s1 = math.exp(rng.uniform(math.log(s_min), math.log(max(s_min, cfg.uneven_width[1]))))
        s2 = s1 * rng.uniform(1.0, 2.5)                           # long axis: ridge / hollow length
        cx, cy = rng.uniform(x0, x1), rng.uniform(-hw, hw)
        a = rng.uniform(0.0, math.pi)
        u = (X - cx) * math.cos(a) + (Y - cy) * math.sin(a)
        v = -(X - cx) * math.sin(a) + (Y - cy) * math.cos(a)
        g = amp * np.exp(-0.5 * ((u / s1) ** 2 + (v / s2) ** 2))
        # Overlaps take the larger feature instead of stacking, so a crest is
        # as tall as drawn and one tall pile-up cannot shrink the rest in `fit`.
        if up:
            np.maximum(crests, g, out=crests)
        else:
            np.maximum(troughs, g, out=troughs)

    relief = max(crest, trough)
    z = crests - troughs + cfg.uneven_swell * relief * _waves(X, Y, rng, 3, (3.0, 8.0))
    ripple_wl = (0.3, 0.8)
    ripple = cfg.uneven_ripple * _waves(X, Y, rng, 12, ripple_wl)

    def fit(z):
        """Crests up to exactly `crest`, troughs down to exactly `trough`."""
        if z.max() > 0:
            z = np.where(z > 0, z * (crest / z.max()), z)
        if z.min() < 0:
            z = np.where(z < 0, z * (trough / -z.min()) if trough > 0 else 0.0, z)
        return z

    # Where a crest meets a trough their flanks add up, so the sum can be
    # steeper than any one feature: smooth it until the cap holds (leaving the
    # ripple's share of the slope budget).
    budget = tan_max - cfg.uneven_ripple * 2.0 * math.pi / ripple_wl[0]
    z = fit(z)
    for _ in range(200):
        gy, gx = np.gradient(z, res)
        if np.sqrt(gx ** 2 + gy ** 2).max() <= budget:
            break
        zp = np.pad(z, 1, mode="edge")
        z = fit(0.25 * (zp[1:-1, :-2] + zp[1:-1, 2:] + zp[:-2, 1:-1] + zp[2:, 1:-1]))
    z = z + ripple

    # Fade into the plane: the mean level rises from 0 to `trough` and the
    # relief grows in, over `ramp` at the ends and the shoulders at the sides.
    fade = (_smoothstep((X - x0) / ramp) * _smoothstep((x1 - X) / ramp)
            * _smoothstep((yw - np.abs(Y)) / fade_len))
    elev = np.maximum(fade * (trough + z), 0.0)

    gy, gx = np.gradient(elev, res)
    max_slope = math.degrees(math.atan(float(np.sqrt(gx ** 2 + gy ** 2).max())))
    ztop = max(float(elev.max()), 1e-4)
    # The compiler rescales `elevation` to [0, 1] (min -> 0, max -> 1); the
    # fade puts the minimum at 0, so `ztop` is the true peak height.
    data = " ".join(f"{h:.5f}" for h in elev.ravel())
    asset = (f'    <hfield name="{tag}_hf" nrow="{ny}" ncol="{nx}"'
             f' size="{(x1 - x0) / 2:.4f} {yw:.4f} {ztop:.5f} 0.05" elevation="{data}"/>')
    geom = (f'    <geom name="{tag}_ground" type="hfield" hfield="{tag}_hf" material="uneven_sand"'
            f' pos="{(x0 + x1) / 2:.4f} 0 0" contype="1" conaffinity="1"/>')
    return asset, geom, max_slope


FOOTBALL_CELL = 0.05  # grid used only to measure the straightedge gap while scaling [m]


def straightedge_gap(z, dx, edge=3.0):
    """Largest gap under a straightedge of length ``edge`` laid on the profile ``z`` (spacing ``dx``), for windows
    stepped every 0.5 m: the edge rests on the high points (upper convex hull), the gap is hull minus ground."""
    n = int(round(edge / dx)) + 1
    xs = np.arange(n) * dx
    out = []
    for i in range(0, len(z) - n, max(1, int(round(0.5 / dx)))):
        w = z[i:i + n]
        hull = [0]
        for k in range(1, n):  # upper hull, left to right
            while len(hull) >= 2:
                a, b = hull[-2], hull[-1]
                if (w[b] - w[a]) * (xs[k] - xs[a]) <= (w[k] - w[a]) * (xs[b] - xs[a]):
                    hull.pop()
                else:
                    break
            hull.append(k)
        out.append(float(np.max(np.interp(xs, xs[hull], w[hull]) - w)))
    return np.asarray(out)


def football_domes(length, width, evenness, rng):
    """Spherical domes on the plane for a natural-grass pitch strip: list of (cx, cy, footprint radius a, height h,
    kind 0 = broad undulation / 1 = tuft) and statistics. Heights are scaled so that the 3 m straightedge gap (95th
    percentile, 5 lines) equals ``evenness``."""
    d = FOOTBALL_CELL
    nx, ny = int(round(length / d)) + 1, int(round(width / d)) + 1
    x, y = np.arange(nx) * d, np.arange(ny) * d - width / 2.0
    domes = []
    area, target = 0.0, 0.7 * length * width
    while area < target:  # broad undulation: 1.5-4 m across, ~70 % cover
        a = 0.5 * rng.uniform(1.5, 4.0)
        domes.append([rng.uniform(1.0, length), rng.uniform(-width / 2, width / 2), a, rng.uniform(0.3, 1.0), 0])
        area += np.pi * a * a
    n_big = len(domes)
    for _ in range(int(round(1.2 * length * width))):  # tufts: 12-30 cm across, 1.2 per m^2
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

    lines = np.linspace(0, ny - 1, 5).astype(int)
    i2 = int(2.0 / d)
    scale = evenness
    for _ in range(3):
        z = surface(scale)
        g = np.concatenate([straightedge_gap(z[j, i2:], d) for j in lines])
        scale *= evenness / max(float(np.percentile(g, 95)), 1e-9)
    z = surface(scale)
    gaps = np.concatenate([straightedge_gap(z[j, i2:], d) for j in lines])
    mid = z[ny // 2, i2:]
    stats = {"evenness_3m_p95_mm": 1000 * float(np.percentile(gaps, 95)),
             "evenness_3m_max_mm": 1000 * float(gaps.max()),
             "height_max_mm": 1000 * float(z.max()), "height_std_mm": 1000 * float(z[:, i2:].std()),
             "slope_along_p95_pct": 100 * float(np.percentile(np.abs(np.diff(mid)) / d, 95)),
             "broad_domes": n_big, "tufts": len(domes) - n_big}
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
    assets: list[str] = []  # heightfields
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
            trough = h if cfg.trough_depth is None else cfg.trough_depth
            asset, geom, slope = _uneven_hfield(tag, x0, x1, hw, h, trough, cfg, rng)
            if not assets:
                assets.append(_UNEVEN_MATERIAL)
            assets.append(asset)
            geoms.append(geom)
            heights[kind] = h
            heights["troughs"] = trough
            heights["uneven_max_slope_deg"] = max(slope, heights.get("uneven_max_slope_deg", 0.0))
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
        elif kind == "football":
            heights[kind] = h
            domes, fstats = football_domes(x1 - x0, cfg.width, h, np.random.default_rng((cfg.seed, 7, k)))
            heights.update({f"football_{kk}": vv for kk, vv in fstats.items()})
            for n, (cx, cy, a, hh, kd) in enumerate(domes):
                r = (a * a + hh * hh) / (2.0 * hh)
                rgba = "0.24 0.50 0.22 1" if kd == 0 else "0.20 0.44 0.18 1"
                geoms.append(f'    <geom name="{tag}_dome_{n}" type="sphere" size="{r:.4f}"'
                             f' pos="{x0 + cx:.3f} {cy:.3f} {hh - r:.5f}" rgba="{rgba}" contype="1" conaffinity="1"/>')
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
        + ("  <asset>\n" + "\n".join(assets) + "\n  </asset>\n" if assets else "")
        + "  <worldbody>\n" + scenebuild._SCENE_LIGHT + scenebuild._FLOOR_GEOM
        + "\n".join(geoms) + ("\n" if geoms else "") + "  </worldbody>\n</mujoco>\n"
    )
    return Track(xml=xml, path=None, segments=segments, half_width=hw, x_end=x_end, heights=heights)


def write_track(track: Track, name: str | None = None, robot: str = "dhav1w") -> Path:
    """Write the track next to the robot XML. The default name carries a hash of
    the MJCF, so two evals with different tracks running at once can never load
    each other's geometry, and the same track is written once."""
    if name is None:
        name = f"scene_track_{hashlib.sha1(track.xml.encode()).hexdigest()[:8]}.xml"
    # Write to a per-process temp file and rename it into place: parallel runs of
    # the same track would otherwise read the file while another run truncates it.
    out_dir = scenebuild.ROBOTS[robot][0]
    tmp = scenebuild.write_scene(track.xml, f".{name}.{os.getpid()}.tmp", robot=robot)
    track.path = out_dir / name
    os.replace(tmp, track.path)
    return track.path


if __name__ == "__main__":
    t = build_track(TrackCfg(terrains=TERRAINS, length=60.0))
    p = write_track(t)
    print(f"wrote {p}")
    for kind, s0, s1 in t.segments:
        print(f"  {kind:<7} x = {s0:6.2f} .. {s1:6.2f} m")

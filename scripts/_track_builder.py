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

TERRAINS = ("flat", "uneven", "bars", "blocks", "step", "slope")

# Obstacle height used when TrackCfg.height is None [m]. The problem statement
# asks for uneven ground and obstacles up to ~10 cm.
DEFAULT_HEIGHT = {"uneven": 0.06, "bars": 0.10, "blocks": 0.10, "step": 0.10}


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
        "  <worldbody>\n" + scenebuild._SCENE_LIGHT + scenebuild._FLOOR_GEOM
        + "\n".join(geoms) + ("\n" if geoms else "") + "  </worldbody>\n</mujoco>\n"
    )
    return Track(xml=xml, path=None, segments=segments, half_width=hw, x_end=x_end, heights=heights)


def write_track(track: Track, name: str | None = None, robot: str = "dhav1w") -> Path:
    """Write the track next to the robot XML. The default name carries a hash of
    the MJCF, so two evals with different tracks running at once can never load
    each other's geometry, and the same track is written once."""
    if name is None:
        name = f"scene_track_{hashlib.sha1(track.xml.encode()).hexdigest()[:8]}.xml"
    # Atomic write (speed-run, 17 Nov): the sweep runs many cases in parallel and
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

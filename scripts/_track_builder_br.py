"""Blade Runner test terrains: ground types, ridges and inclines on top of ``_track_builder``.

``_track_builder`` (the scenario sweep) is imported unchanged. A track whose kinds are all
the team evaluator's (flat, uneven, bars, blocks, step, slope) is built by it exactly as in the sweep.
A track that uses one of the new kinds below is built here; it can chain new kinds and
``flat``, ``segment_len`` each.

New kinds. Each is a SHAPE built from primitive geoms (sphere caps, tilted boxes,
half-buried capsules) over the middle 3 m of its segment, like the team evaluator's uneven ground,
plus a SURFACE over the whole 4 m width: the contact the wheels see there (sliding
friction varied in patches, rolling resistance, contact softness for sinking ground).
MuJoCo has no deformable or loose ground; soft contact (``solref`` / ``solimp``) gives
the sinkage and the energy loss, and the geoms give the shape. (A MuJoCo height field
is not used: it gives a wheel ~50 contacts at once and brakes it.)

    grass        football ground: 0.5-1.5 cm tufts every 0.3 m over 1-2 cm undulation; mu 0.55-0.75,
                 rolling x2, slightly soft
    grass_wet    the same ground wet: mu 0.30-0.45
    rubble       broken stone: rotated slabs 8-36 cm across, tilted up to 8 deg, 35-100 % of
                 ``height`` (8 cm; a tilted corner adds up to 2.5 cm), covering 25 %, plus
                 1-3 cm loose stones; mu 0.7-0.9, hard
    gravel       granular ground: 0.8-2 cm pebbles every 0.25 m over 1 cm waves; mu 0.45-0.65,
                 rolling x2.5, soft (about 1 cm sinkage)
    sand         dunes (1.5-3.5 cm, 6-12 m across) and 6 mm ripples; mu 0.40-0.55, rolling x4,
                 very soft (2-3 cm sinkage)
    concrete     3 m slabs with 0-6 mm faulting and 2 cm expansion grooves; mu 1.0,
                 rolling x0.8, stiff
    ridges       rounded ridges across the track, ``height`` (5 cm) tall, 0.35 m wide,
                 every 0.6-1.5 m
    ridges_diag  the same ridges at +-30 deg to the track: one wheel at a time
    ruts         three berms along the track, ``height`` tall, wandering +-0.3 m sideways

Inclines are not geometry: the evaluator tilts gravity (``gravity_dir``), which is an
infinite inclined plane under the whole run, with the policy's projected-gravity
observation computed from the tilted gravity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import _scene_builder as scenebuild
import _track_builder as tb
from _track_builder import Track, TrackCfg, write_track  # noqa: F401  (re-exported)

HF_KINDS = ("grass", "grass_wet", "rubble", "gravel", "sand", "concrete", "ridges", "ridges_diag", "ruts")
TERRAINS_ALL = tb.TERRAINS + HF_KINDS
HF_DEFAULT_HEIGHT = {"rubble": 0.08, "ridges": 0.05, "ridges_diag": 0.05, "ruts": 0.05}

# Wheel contact per surface: (mu range, mu patch length [m], rolling-friction scale,
# solref (timeconst, dampratio), solimp (dmin, dmax, width)). None = the MJCF contact.
SURFACES = {
    "grass":     ((0.55, 0.75), 2.0, 2.0, (0.03, 1.0), (0.80, 0.95, 0.010)),
    "grass_wet": ((0.30, 0.45), 2.0, 2.0, (0.03, 1.0), (0.80, 0.95, 0.010)),
    "rubble":    ((0.70, 0.90), 2.0, 1.0, None, None),
    "gravel":    ((0.45, 0.65), 1.0, 2.5, (0.04, 1.0), (0.60, 0.90, 0.015)),
    "sand":      ((0.40, 0.55), 2.0, 4.0, (0.06, 1.0), (0.40, 0.85, 0.030)),
    "concrete":  ((1.00, 1.00), 3.0, 0.8, (0.012, 1.0), (0.95, 0.99, 0.001)),
    "ridges":    ((0.75, 0.85), 2.0, 1.2, None, None),
    "ridges_diag": ((0.75, 0.85), 2.0, 1.2, None, None),
    "ruts":      ((0.60, 0.80), 2.0, 1.5, (0.03, 1.0), (0.80, 0.95, 0.010)),
}
RGBA = {"grass": "0.25 0.55 0.2 1", "grass_wet": "0.2 0.45 0.25 1", "rubble": "0.5 0.47 0.43 1",
        "gravel": "0.6 0.58 0.52 1", "sand": "0.85 0.75 0.5 1", "concrete": "0.7 0.7 0.7 1",
        "ridges": "0.55 0.4 0.28 1", "ridges_diag": "0.55 0.4 0.28 1", "ruts": "0.45 0.33 0.22 1"}


@dataclass
class TrackBR(Track):
    hfields: list = field(default_factory=list)    # (name, nrow, ncol, data normalised to [0, 1])
    surfaces: list = field(default_factory=list)   # (x0, x1, kind, [(x0, x1, mu), ...])


# --------------------------------------------------------------------------- #
# Shapes: primitive geoms only (spheres, boxes, capsules), as the team evaluator's uneven ground.
# A MuJoCo height field gives a wheel cylinder ~50 contacts at once and brakes it
# (a flat height field cost p16g_700 40 % of its speed), so none is used.
# --------------------------------------------------------------------------- #
TEX_HW = 1.5          # textures cover |y| <= this; the surface contact covers the whole width


def _cap(name, r, rise, x, y, base=0.0):
    """Sphere cap: a sphere of radius r whose top is ``rise`` above ``base``."""
    return (f'    <geom name="{name}" type="sphere" size="{r:.4f}" pos="{x:.4f} {y:.4f} {base + rise - r:.4f}"'
            f' material="stair" contype="1" conaffinity="1"/>')


def _capsule(name, p0, p1, r, rgba):
    return (f'    <geom name="{name}" type="capsule" size="{r:.4f}" fromto="{p0[0]:.4f} {p0[1]:.4f} {p0[2]:.4f}'
            f' {p1[0]:.4f} {p1[1]:.4f} {p1[2]:.4f}" rgba="{rgba}" contype="1" conaffinity="1"/>')


def _grid(rng, x0, x1, hw, spacing, jitter=0.4):
    for xi in np.arange(x0 + spacing / 2, x1 - spacing / 2, spacing):
        for yi in np.arange(-hw + spacing / 2, hw - spacing / 2 + 1e-9, spacing):
            yield xi + rng.uniform(-jitter, jitter) * spacing, yi + rng.uniform(-jitter, jitter) * spacing


def _mounds(geoms, tag, rng, x0, x1, hw, r_rng, rise_rng, per_m2):
    n = int((x1 - x0) * 2 * hw * per_m2)
    for i in range(n):
        geoms.append(_cap(f"{tag}_mound_{i}", rng.uniform(*r_rng), rng.uniform(*rise_rng),
                          rng.uniform(x0, x1), rng.uniform(-hw, hw)))


def _ridge_r(h: float, w: float) -> float:
    """Radius of a half-buried cylinder that stands h tall over a base w wide."""
    return (w * w / 4 + h * h) / (2 * h)


def _shape(kind: str, rng, x0: float, x1: float, h: float, hw: float, tag: str) -> list[str]:
    g: list[str] = []
    a, b = x0 + 0.5, x1 - 0.5
    if a >= b:
        return g
    th = min(TEX_HW, hw)
    if kind in ("grass", "grass_wet"):
        _mounds(g, tag, rng, a, b, th, (2.0, 4.0), (0.008, 0.02), 0.4)           # field undulation
        for i, (x, y) in enumerate(_grid(rng, a, b, th, 0.3)):                    # tufts
            g.append(_cap(f"{tag}_tuft_{i}", rng.uniform(0.03, 0.06), rng.uniform(0.005, 0.015), x, y))
    elif kind == "gravel":
        _mounds(g, tag, rng, a, b, th, (1.5, 3.0), (0.006, 0.012), 0.3)
        for i, (x, y) in enumerate(_grid(rng, a, b, th, 0.25, 0.45)):            # pebbles
            g.append(_cap(f"{tag}_pebble_{i}", rng.uniform(0.02, 0.04), rng.uniform(0.008, 0.02), x, y))
    elif kind == "sand":
        _mounds(g, tag, rng, a, b, th, (3.0, 6.0), (0.015, 0.035), 0.25)          # dunes
        x, i, yaw = a, 0, rng.uniform(-0.3, 0.3)
        r = _ridge_r(0.006, 0.06)
        while x < b:                                                              # ripples
            dx = th * math.tan(yaw)
            g.append(_capsule(f"{tag}_ripple_{i}", (x - dx, -th, 0.006 - r), (x + dx, th, 0.006 - r), r, RGBA[kind]))
            x, i = x + rng.uniform(0.12, 0.20), i + 1
    elif kind == "rubble":
        area = (b - a) * 2 * th
        for i in range(int(0.25 * area / 0.045)):                                 # slabs and rocks
            sx, sy = rng.uniform(0.04, 0.18, 2)
            top = rng.uniform(0.35, 1.0) * h
            hz = top / 2 + 0.02
            cx, cy = rng.uniform(a, b), rng.uniform(-th, th)
            eu = np.radians((rng.uniform(-8, 8), rng.uniform(-8, 8), rng.uniform(0, 180)))   # the robot MJCF sets angle="radian"
            g.append(f'    <geom name="{tag}_rock_{i}" type="box" size="{sx:.4f} {sy:.4f} {hz:.4f}"'
                     f' pos="{cx:.4f} {cy:.4f} {top - hz:.4f}" euler="{eu[0]:.4f} {eu[1]:.4f} {eu[2]:.4f}"'
                     f' rgba="{RGBA[kind]}" contype="1" conaffinity="1"/>')
        for i, (x, y) in enumerate(_grid(rng, a, b, th, 0.3, 0.45)):              # loose stones
            g.append(_cap(f"{tag}_stone_{i}", rng.uniform(0.02, 0.04), rng.uniform(0.01, 0.03), x, y))
    elif kind == "concrete":
        top = 0.012
        g.append(tb._ramp(f"{tag}_in", a - 0.5, 0.5, top, hw, up=True))
        g.append(tb._ramp(f"{tag}_out", b, 0.5, top, hw, up=False))
        x, i = a, 0
        while x < b - 1e-6:                                                       # 3 m slabs, 2 cm joints
            xe = min(x + 3.0, b)
            for y0, y1 in ((-hw, -0.01), (0.01, hw)):
                t = top + rng.uniform(-0.003, 0.003)
                xa, xb = x + (0.01 if i else 0.0), xe - (0.01 if xe < b else 0.0)
                g.append(tb._box(f"{tag}_slab_{i}", ((xb - xa) / 2, (y1 - y0) / 2, t / 2),
                                 ((xa + xb) / 2, (y0 + y1) / 2, t / 2), rgba=RGBA[kind]))
                i += 1
            x = xe
    elif kind in ("ridges", "ridges_diag"):
        x, i, s = a + 0.5, 0, 1.0
        while x < b - 0.5:
            hh = h * rng.uniform(0.7, 1.0)
            r = _ridge_r(hh, 0.35)
            dx = hw * math.tan(math.radians(30)) * s if kind == "ridges_diag" else 0.0
            g.append(_capsule(f"{tag}_ridge_{i}", (x - dx, -hw, hh - r), (x + dx, hw, hh - r), r, RGBA[kind]))
            x += rng.uniform(0.6, 1.5) if kind == "ridges" else rng.uniform(0.8, 1.6)
            i, s = i + 1, -s
    elif kind == "ruts":
        r = _ridge_r(h, 0.4)
        lam, ph = rng.uniform(6.0, 10.0), rng.uniform(0, 2 * np.pi)
        xs = np.arange(a, b + 1e-9, 0.5)
        wy = 0.3 * np.sin(2 * np.pi * xs / lam + ph)
        for j, yc in enumerate((-0.6, 0.0, 0.6)):
            for i in range(len(xs) - 1):
                g.append(_capsule(f"{tag}_berm{j}_{i}", (xs[i], yc + wy[i], h - r), (xs[i + 1], yc + wy[i + 1], h - r),
                                  r, RGBA[kind]))
    else:
        raise ValueError(kind)
    return g


# --------------------------------------------------------------------------- #
# Track.
# --------------------------------------------------------------------------- #
def build_track(cfg: TrackCfg | None = None, robot: str = "dhav1w") -> Track:
    cfg = cfg or TrackCfg()
    for kind in cfg.terrains:
        if kind not in TERRAINS_ALL:
            raise ValueError(f"unknown terrain {kind!r}; choose from {TERRAINS_ALL}")
    if all(k in tb.TERRAINS for k in cfg.terrains):
        return tb.build_track(cfg, robot)          # the team evaluator's terrains: its builder, unchanged
    bad = [k for k in cfg.terrains if k not in HF_KINDS + ("flat",)]
    if bad:
        raise ValueError(f"{bad} cannot be chained with the Blade Runner kinds {HF_KINDS}; run them alone")

    hw = cfg.width / 2.0
    x_end = cfg.runup + cfg.length
    seg_len = cfg.length if len(cfg.terrains) == 1 else cfg.segment_len
    geoms, surfaces = [], []
    segments: list[tuple[str, float, float]] = [("runup", 0.0, cfg.runup)]
    heights: dict[str, float] = {}
    x, k = cfg.runup, 0
    while x < x_end - 1e-6:
        kind = cfg.terrains[k % len(cfg.terrains)]
        x0, x1 = x, min(x + seg_len, x_end)
        if kind != "flat":
            rng = np.random.default_rng((cfg.seed, 7, k))
            h = cfg.height if cfg.height is not None else HF_DEFAULT_HEIGHT.get(kind, 0.0)
            geoms += _shape(kind, rng, x0, x1, h, hw, f"br_{kind}{k}")
            heights[kind] = h
            mu_lo, mu_hi = SURFACES[kind][0]
            plen = SURFACES[kind][1]
            prng = np.random.default_rng((cfg.seed, 8, k))
            mus = [(float(a), float(min(a + plen, x1)), float(prng.uniform(mu_lo, mu_hi)))
                   for a in np.arange(x0, x1, plen)]
            surfaces.append((x0, x1, kind, mus))
        segments.append((kind, x0, x1))
        x, k = x1, k + 1

    for n, (s0, s1, y0, y1, mu) in enumerate(cfg.friction_patches):
        y0, y1 = max(y0, -hw), min(y1, hw)
        s0, s1 = max(s0, 0.0), min(s1, x_end)
        if y1 <= y0 or s1 <= s0:
            continue
        geoms.append(f'    <geom name="mu_patch_{n}" type="box" contype="0" conaffinity="0" group="1"'
                     f' size="{(s1 - s0) / 2:.4f} {(y1 - y0) / 2:.4f} 0.0005"'
                     f' pos="{(s0 + s1) / 2:.4f} {(y0 + y1) / 2:.4f} 0.0015" rgba="{tb._mu_rgba(mu)}"/>')
    # Surface tint (visual only, group 1): which ground is where.
    for n, (s0, s1, kind, _) in enumerate(surfaces):
        geoms.append(f'    <geom name="br_tint_{n}" type="box" contype="0" conaffinity="0" group="1"'
                     f' size="{(s1 - s0) / 2:.4f} {hw:.4f} 0.0004" pos="{(s0 + s1) / 2:.4f} 0 0.0004"'
                     f' rgba="{RGBA[kind]}"/>')

    xml = (
        f'<mujoco model="{robot}_track_br">\n'
        f'  <include file="{scenebuild.ROBOTS[robot][1]}"/>\n'
        f"{scenebuild._SCENE_VISUAL}{scenebuild._SCENE_ASSETS}"
        "  <worldbody>\n" + scenebuild._SCENE_LIGHT + scenebuild._FLOOR_GEOM
        + "\n".join(geoms) + ("\n" if geoms else "") + "  </worldbody>\n</mujoco>\n"
    )
    return TrackBR(xml=xml, path=None, segments=segments, half_width=hw, x_end=x_end, heights=heights,
                   surfaces=surfaces)


def fill_hfields(model, track: Track) -> None:
    """Write height-field data into a compiled model (none is used now; kept for the evaluator)."""
    import mujoco
    for name, nrow, ncol, data in getattr(track, "hfields", []):
        hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, name)
        adr = model.hfield_adr[hid]
        assert model.hfield_nrow[hid] == nrow and model.hfield_ncol[hid] == ncol
        model.hfield_data[adr:adr + nrow * ncol] = data.reshape(-1)


def gravity_dir(pitch_up_deg: float, roll_left_deg: float) -> np.ndarray:
    """Unit gravity for an infinite incline: ``pitch_up_deg`` > 0 = +x (the travel direction
    of a forward run) is uphill; ``roll_left_deg`` > 0 = the +y side (the robot's left on a
    forward run) is downhill."""
    p, r = math.radians(pitch_up_deg), math.radians(roll_left_deg)
    return np.array([-math.sin(p), math.sin(r) * math.cos(p), -math.cos(p) * math.cos(r)])


class SurfaceMap:
    """Per-wheel contact by world position: the surface of the segment under the wheel
    (friction patch, rolling resistance, softness), the MJCF contact elsewhere."""

    def __init__(self, model, wheel_gids, track: Track):
        self.surfaces = list(getattr(track, "surfaces", []))
        self.base = {g: (model.geom_friction[g].copy(), model.geom_solref[g].copy(), model.geom_solimp[g].copy())
                     for g in wheel_gids}

    def __bool__(self) -> bool:
        return bool(self.surfaces)

    def apply(self, model, g: int, x: float, y: float) -> float:
        fr, sr, si = self.base[g]
        for x0, x1, kind, mus in self.surfaces:
            if x0 <= x < x1:
                _, _, roll, solref, solimp = SURFACES[kind]
                mu = next((m for a, b, m in mus if a <= x < b), mus[-1][2])
                model.geom_friction[g] = (mu, fr[1], fr[2] * roll)
                model.geom_solref[g] = solref if solref is not None else sr
                model.geom_solimp[g, :3] = solimp if solimp is not None else si[:3]
                return mu
        model.geom_friction[g] = fr
        model.geom_solref[g] = sr
        model.geom_solimp[g] = si
        return float(fr[0])


if __name__ == "__main__":
    import sys
    kinds = tuple(sys.argv[1:]) or HF_KINDS
    t = build_track(TrackCfg(terrains=kinds, length=10.0 * len(kinds), segment_len=10.0))
    p = write_track(t)
    print(f"wrote {p}")
    for kind, s0, s1 in t.segments:
        print(f"  {kind:<12} x = {s0:6.2f} .. {s1:6.2f} m  top {t.heights.get(kind, 0):.3f} m")

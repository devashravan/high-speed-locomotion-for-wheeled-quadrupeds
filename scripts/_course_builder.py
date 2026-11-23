"""Continuous obstacle COURSE scene for the DHAV-1W evaluation.

One MJCF with every terrain laid end to end, so a single rollout drives from a
standing start through all of them and is graded on the transitions as well as
on each surface. ``eval_course_dhav1w.py`` runs it; this module only builds the
geometry and reports where each section is.

Layout (defaults; every size is a :class:`CourseCfg` field)::

    start -> uneven -> blocks -> stairs up -> deck + drop -> hurdles
          -> push zone -> walled corridor with a 90 deg left turn -> finish

The track runs along +x from the spawn at the origin, turns left (+y) inside
the corridor and finishes along +y. Obstacles span ``track_width`` across the
centre line; outside it the ground is the flat world plane, so a robot that
drifts off the line is visible as lateral deviation, not a crash.

Geometry reuses :mod:`_scene_builder` (header, robot include, lighting, ground
plane, the ``uneven`` half-buried-sphere bumps) and is written next to the
robot XML like every other scene, so the robot's ``meshdir`` keeps resolving.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import _scene_builder as scenebuild

SECTIONS = ("start", "uneven", "blocks", "stairs", "drop", "hurdles", "push",
            "corridor", "finish")


@dataclass
class CourseCfg:
    track_width: float = 5.0  # obstacle strip width; wide enough that going around is a choice, not a shortcut
    start_len: float = 4.0
    # uneven: the eval's half-buried spheres
    uneven_len: float = 8.0
    uneven_height: float = 0.08
    # blocks: random boxes the wheels cannot roll over (radius 0.086 m)
    blocks_len: float = 6.0
    block_height: tuple[float, float] = (0.10, 0.20)
    block_size: tuple[float, float] = (0.30, 0.60)
    block_density: float = 0.35  # fraction of the strip covered
    # stairs up onto a deck; the deck edge is the drop (drop = deck height)
    stairs_runup: float = 1.0
    stair_steps: int = 3
    stair_height: float = 0.10
    stair_tread: float = 0.30
    deck_len: float = 3.0
    landing_len: float = 2.0
    # hurdles: bars across the track to step over
    hurdle_count: int = 4
    hurdle_height: float = 0.12
    hurdle_depth: float = 0.05
    hurdle_spacing: float = 2.0
    hurdle_runup: float = 1.0
    # push zone (flat); the push itself is applied by the eval
    push_len: float = 6.0
    # corridor: straight leg, 90 deg left turn, exit leg
    corridor_width: float = 1.4
    corridor_entry_len: float = 4.0
    corridor_exit_len: float = 5.0
    wall_height: float = 0.3
    wall_thickness: float = 0.10
    turn: str = "l"  # "l" (sharp 90 deg corner) or "curve" (quarter circle)
    turn_radius: float = 2.0  # centre-line radius for turn="curve"
    finish_len: float = 4.0
    seed: int = 0
    sections: tuple[str, ...] = SECTIONS


HARD = dict(uneven_height=0.10, block_height=(0.15, 0.25), stair_steps=4,
            stair_height=0.12, hurdle_height=0.18, corridor_width=1.2)


@dataclass
class Course:
    xml: str
    path: Path | None
    centerline: np.ndarray            # (N, 2) polyline, spawn first
    sections: list[tuple[str, float, float]]  # (name, s_start, s_end) along the polyline
    push_s: float | None              # arc length where the push zone starts
    wall_geoms: list[str] = field(default_factory=list)
    ground_z: list[tuple[float, float, float]] = field(default_factory=list)  # (s0, s1, floor z)
    track_half_width: float = 1.5     # obstacles span |lateral| <= this

    @property
    def length(self) -> float:
        d = np.diff(self.centerline, axis=0)
        return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def _box(name, half, pos, material="stair", euler_z=None):
    rot = f' euler="0 0 {euler_z:.6f}"' if euler_z is not None else ""
    return (f'    <geom name="{name}" type="box" material="{material}" contype="1" conaffinity="1"'
            f' size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}"'
            f' pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"{rot}/>')


def _wall(name, p0, p1, cfg: CourseCfg):
    """Thin wall box from p0 to p1 (xy), standing on the ground."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    yaw = math.atan2(y1 - y0, x1 - x0)
    return _box(name, (length / 2 + cfg.wall_thickness / 2, cfg.wall_thickness / 2, cfg.wall_height / 2),
                ((x0 + x1) / 2, (y0 + y1) / 2, cfg.wall_height / 2), material="wall", euler_z=yaw)


def build_course(cfg: CourseCfg | None = None, robot: str = "dhav1w") -> Course:
    cfg = cfg or CourseCfg()
    for s in cfg.sections:
        if s not in SECTIONS:
            raise ValueError(f"unknown section {s!r}; choose from {SECTIONS}")
    rng = np.random.default_rng(cfg.seed)
    hw = cfg.track_width / 2.0
    geoms: list[str] = []
    walls: list[str] = []
    sections: list[tuple[str, float, float]] = []
    ground: list[tuple[float, float, float]] = []
    push_s = None
    x = 0.0  # running arc length along +x (the corridor turn is handled at its section)

    def add(name, length, z=0.0):
        nonlocal x
        sections.append((name, x, x + length))
        ground.append((x, x + length, z))
        x += length

    for sec in cfg.sections:
        if sec == "start":
            add("start", cfg.start_len)
        elif sec == "uneven":
            x0 = x
            spacing, n = 0.55, 0
            for xi in np.arange(x0 + 0.3, x0 + cfg.uneven_len - 0.3, spacing):
                for yi in np.arange(-hw + 0.2, hw - 0.2, spacing):
                    bx = xi + rng.uniform(-0.35, 0.35) * spacing
                    by = yi + rng.uniform(-0.35, 0.35) * spacing
                    h = rng.uniform(0.35, 1.0) * cfg.uneven_height
                    r = 0.28 * rng.uniform(0.8, 1.4)
                    geoms.append(f'    <geom name="bump_{n}" type="sphere" size="{r:.3f}"'
                                 f' pos="{bx:.3f} {by:.3f} {h - r:.4f}" material="stair"'
                                 f' contype="1" conaffinity="1"/>')
                    n += 1
            add("uneven", cfg.uneven_len)
        elif sec == "blocks":
            x0 = x
            area = cfg.blocks_len * cfg.track_width
            mean_side = sum(cfg.block_size) / 2
            n_blocks = int(cfg.block_density * area / mean_side ** 2)
            for k in range(n_blocks):
                sx, sy = rng.uniform(*cfg.block_size, size=2)
                h = rng.uniform(*cfg.block_height)
                cx = rng.uniform(x0 + sx / 2 + 0.2, x0 + cfg.blocks_len - sx / 2 - 0.2)
                cy = rng.uniform(-hw + sy / 2, hw - sy / 2)
                geoms.append(_box(f"block_{k}", (sx / 2, sy / 2, h / 2), (cx, cy, h / 2)))
            add("blocks", cfg.blocks_len)
        elif sec == "stairs":
            x0 = x + cfg.stairs_runup
            for k in range(1, cfg.stair_steps + 1):
                top = k * cfg.stair_height
                geoms.append(_box(f"stair_{k}", (cfg.stair_tread / 2, hw, top / 2),
                                  (x0 + (k - 0.5) * cfg.stair_tread, 0.0, top / 2)))
            # Floor reference 0 over the steps (the lowest surface under the
            # robot), so the fall check never fires early on a rising stair.
            add("stairs", cfg.stairs_runup + cfg.stair_steps * cfg.stair_tread)
        elif sec == "drop":
            if "stairs" not in cfg.sections:
                raise ValueError("section 'drop' needs 'stairs' (the stairs lead up onto the deck)")
            top = cfg.stair_steps * cfg.stair_height
            geoms.append(_box("deck", (cfg.deck_len / 2, hw, top / 2), (x + cfg.deck_len / 2, 0.0, top / 2)))
            sections.append(("drop", x, x + cfg.deck_len + cfg.landing_len))
            ground.append((x, x + cfg.deck_len, top))
            ground.append((x + cfg.deck_len, x + cfg.deck_len + cfg.landing_len, 0.0))
            x += cfg.deck_len + cfg.landing_len
        elif sec == "hurdles":
            x0 = x + cfg.hurdle_runup
            for k in range(cfg.hurdle_count):
                geoms.append(_box(f"hurdle_{k}", (cfg.hurdle_depth / 2, hw, cfg.hurdle_height / 2),
                                  (x0 + k * cfg.hurdle_spacing, 0.0, cfg.hurdle_height / 2)))
            add("hurdles", cfg.hurdle_runup + (cfg.hurdle_count - 1) * cfg.hurdle_spacing + 1.5)
        elif sec == "push":
            push_s = x + 1.5
            add("push", cfg.push_len)
        elif sec in ("corridor", "finish"):
            pass  # laid out after the straight part, below

    # ---- corridor (turns left) + finish, both after the straight run ----
    pts = [(0.0, 0.0)]
    w = cfg.corridor_width / 2.0
    if "corridor" in cfg.sections:
        cs = x
        xe = x + cfg.corridor_entry_len  # where the straight leg ends
        if cfg.turn == "l":
            xc = xe + w  # corner of the centre line
            pts += [(xc, 0.0), (xc, w + cfg.corridor_exit_len)]
            walls += [
                _wall("wall_in_a", (cs, w), (xc - w, w), cfg),
                _wall("wall_in_b", (xc - w, w), (xc - w, w + cfg.corridor_exit_len), cfg),
                _wall("wall_out_a", (cs, -w), (xc + w, -w), cfg),
                _wall("wall_out_b", (xc + w, -w), (xc + w, w + cfg.corridor_exit_len), cfg),
            ]
            corr_len = (xc - cs) + w + cfg.corridor_exit_len
            end_xy = (xc, w + cfg.corridor_exit_len)
        elif cfg.turn == "curve":
            R = cfg.turn_radius
            if R <= w:
                raise ValueError("turn_radius must exceed half the corridor width")
            cxy = (xe, R)  # arc centre
            walls += [_wall("wall_in_a", (cs, w), (xe, w), cfg),
                      _wall("wall_out_a", (cs, -w), (xe, -w), cfg)]
            n_seg = 12
            arc = [(cxy[0] + math.sin(t) * 1.0, cxy[1] - math.cos(t) * 1.0)
                   for t in np.linspace(0.0, math.pi / 2, n_seg + 1)]
            for i in range(n_seg):
                (ax, ay), (bx, by) = arc[i], arc[i + 1]
                for tag, rr in (("in", R - w), ("out", R + w)):
                    p0 = (cxy[0] + (ax - cxy[0]) * rr, cxy[1] + (ay - cxy[1]) * rr)
                    p1 = (cxy[0] + (bx - cxy[0]) * rr, cxy[1] + (by - cxy[1]) * rr)
                    walls.append(_wall(f"wall_{tag}_arc_{i}", p0, p1, cfg))
            ex = xe + R
            walls += [_wall("wall_in_b", (ex - w, R), (ex - w, R + cfg.corridor_exit_len), cfg),
                      _wall("wall_out_b", (ex + w, R), (ex + w, R + cfg.corridor_exit_len), cfg)]
            pts += [(xe, 0.0)] + [(cxy[0] + (ax - cxy[0]) * R, cxy[1] + (ay - cxy[1]) * R) for ax, ay in arc[1:]]
            pts += [(ex, R + cfg.corridor_exit_len)]
            corr_len = cfg.corridor_entry_len + R * math.pi / 2 + cfg.corridor_exit_len
            end_xy = (ex, R + cfg.corridor_exit_len)
        else:
            raise ValueError(f"turn must be 'l' or 'curve', got {cfg.turn!r}")
        sections.append(("corridor", cs, cs + corr_len))
        ground.append((cs, cs + corr_len, 0.0))
        s_end = cs + corr_len
        if "finish" in cfg.sections:
            pts.append((end_xy[0], end_xy[1] + cfg.finish_len))
            sections.append(("finish", s_end, s_end + cfg.finish_len))
            ground.append((s_end, s_end + cfg.finish_len, 0.0))
    else:
        if "finish" in cfg.sections:
            add("finish", cfg.finish_len)
        pts.append((x, 0.0))
    centerline = np.asarray(pts, dtype=np.float64)

    assets = scenebuild._SCENE_ASSETS.replace(
        "  </asset>\n", '    <material name="wall" rgba="0.75 0.35 0.25 1"/>\n  </asset>\n')
    xml = (
        f'<mujoco model="{robot}_course">\n'
        f'  <include file="{scenebuild.ROBOTS[robot][1]}"/>\n'
        f"{scenebuild._SCENE_VISUAL}{assets}"
        "  <worldbody>\n" + scenebuild._SCENE_LIGHT + scenebuild._FLOOR_GEOM
        + "\n".join(geoms + walls) + "\n  </worldbody>\n</mujoco>\n"
    )
    wall_names = [ln.split('name="')[1].split('"')[0] for ln in walls]
    return Course(xml=xml, path=None, centerline=centerline, sections=sections,
                  push_s=push_s, wall_geoms=wall_names, ground_z=ground, track_half_width=hw)


def write_course(course: Course, name: str | None = None, robot: str = "dhav1w") -> Path:
    """Write the course next to the robot XML. The default name carries a hash
    of the MJCF, so two evals with different courses (sections, sizes, seed)
    running at once can never load each other's geometry."""
    if name is None:
        import hashlib
        name = f"scene_course_{hashlib.sha1(course.xml.encode()).hexdigest()[:8]}.xml"
    course.path = scenebuild.write_scene(course.xml, name, robot=robot)
    return course.path


if __name__ == "__main__":
    c = build_course()
    p = write_course(c)
    print(f"wrote {p}  length {c.length:.1f} m")
    for n, s0, s1 in c.sections:
        print(f"  {n:<9} s = {s0:6.2f} .. {s1:6.2f} m")

"""One-off (1 Dec): football terrain v2 in the LOCAL evaluator copy. v1 lifted the whole field above the floor plane,
which put a 45-90 mm ramp in the first 1.5 m of the pitch. v2: the heightfield covers the run-up too (flat, exactly
z = 0 at the spawn) and the pitch undulates around that level (zero mean); the floor plane is lowered out of the way.
The football terrain must then be the only terrain of the track. Usage: python _patch_football2.py"""
P = r"D:\inter iit\rith-eval-local\scripts\_track_builder.py"
s = open(P, encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)


# 1. generator: zero-mean field, tapered from 0; no "+ min" shift
rep('''    z = z + FOOTBALL_CROSSFALL * (y[:, None] + width / 2.0)
    z = z - float(z.min()) + 0.002
    taper = np.clip(x / 1.5, 0.0, 1.0)''', '''    z = z + FOOTBALL_CROSSFALL * y[:, None]                # cross-fall about the centre line
    z = z - float(z[ny // 2].mean())                       # the centre line averages the run-up level
    taper = np.clip(x / 1.5, 0.0, 1.0)''')
rep('    """Height map [ny, nx] (m, min 0) of a natural-grass', '    """Height map [ny, nx] (m, zero at x = 0, the centre line averages 0) of a natural-grass')

# 2. track: one heightfield from 4 m behind the spawn to 4 m past the end, flat over the run-up
rep('''            z, fstats = football_field(x1 - x0, cfg.width, h, np.random.default_rng((cfg.seed, 7, k)))
            heights.update({f"football_{kk}": vv for kk, vv in fstats.items()})
            zmax = float(z.max())
            rows = "  ".join(" ".join(f"{v:.4f}" for v in row) for row in (z / zmax)[::-1])   # text row 0 = +y
            hfields.append(f'    <hfield name="{tag}" nrow="{z.shape[0]}" ncol="{z.shape[1]}"'
                           f' size="{(x1 - x0) / 2:.4f} {hw:.4f} {zmax:.5f} 0.05" elevation="{rows}"/>')
            geoms.append(f'    <geom name="{tag}_field" type="hfield" hfield="{tag}" pos="{(x0 + x1) / 2:.4f} 0 0"'
                         f' rgba="0.22 0.47 0.20 1" contype="1" conaffinity="1"/>')
''', '''            if len(cfg.terrains) != 1:
                raise ValueError("the football terrain cannot be chained with other terrains (it replaces the floor)")
            margin, wfield = 4.0, cfg.width + 2.0
            zf, fstats = football_field(x1 - x0, wfield, h, np.random.default_rng((cfg.seed, 7, k)))
            heights.update({f"football_{kk}": vv for kk, vv in fstats.items()})
            n0 = int(round((x0 + margin) / FOOTBALL_CELL))                 # flat cells before the pitch (run-up)
            n1 = int(round(margin / FOOTBALL_CELL))                        # the last column held past the end
            z = np.concatenate((np.zeros((zf.shape[0], n0)), zf, np.repeat(zf[:, -1:], n1, axis=1)), axis=1)
            base = 0.05 - float(z.min())                                   # the run-up surface sits at exactly z = 0
            z = z + base
            zmax = float(z.max())
            lx = (z.shape[1] - 1) * FOOTBALL_CELL
            rows = "  ".join(" ".join(f"{v:.5f}" for v in row) for row in (z / zmax)[::-1])   # text row 0 = +y
            hfields.append(f'    <hfield name="{tag}" nrow="{z.shape[0]}" ncol="{z.shape[1]}"'
                           f' size="{lx / 2:.4f} {wfield / 2:.4f} {zmax:.5f} 0.05" elevation="{rows}"/>')
            geoms.append(f'    <geom name="{tag}_field" type="hfield" hfield="{tag}"'
                         f' pos="{-margin + lx / 2:.4f} 0 {-base:.5f}"'
                         f' rgba="0.22 0.47 0.20 1" contype="1" conaffinity="1"/>')
''')

# 3. floor plane lowered when a heightfield replaces it
rep('''        "  <worldbody>\\n" + scenebuild._SCENE_LIGHT + scenebuild._FLOOR_GEOM
''', '''        "  <worldbody>\\n" + scenebuild._SCENE_LIGHT
        + (scenebuild._FLOOR_GEOM if not hfields else scenebuild._FLOOR_GEOM.replace('type="plane"', 'type="plane" pos="0 0 -3"'))
''')
compile(s, P, "exec")
open(P, "w", encoding="utf-8").write(s)
print("patched v2")

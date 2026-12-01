"""One-off (1 Dec): football terrain v3 in the LOCAL evaluator copy. (a) MuJoCo normalises the elevation data to
[0, 1] (subtracts the minimum), so the data minimum must be 0 for the run-up to sit at z = 0; (b) the straightedge figure
is calibrated on the finished surface (undulation + fine roughness + divots), not on the undulation alone.
Usage: python _patch_football3.py"""
P = r"D:\inter iit\rith-eval-local\scripts\_track_builder.py"
s = open(P, encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)


rep('''    und = band(2.0, 12.0)
    lines = [straightedge_gap(und[j], d) for j in np.linspace(0, ny - 1, 5).astype(int)]
    und *= evenness / max(float(np.percentile(np.concatenate(lines), 95)), 1e-9)
    z = und + band(0.15, 0.6) * (0.15 * evenness)
''', '''    und = band(2.0, 12.0)
    lines = [straightedge_gap(und[j], d) for j in np.linspace(0, ny - 1, 5).astype(int)]
    und *= evenness / max(float(np.percentile(np.concatenate(lines), 95)), 1e-9)
    core = und + band(0.15, 0.6) * (0.15 * evenness)
    z = np.zeros_like(core)                                # the divots, added to the scaled core below
''')
rep('''    z = z + FOOTBALL_CROSSFALL * y[:, None]                # cross-fall about the centre line
''', '''    scale = 1.0
    for _ in range(3):                                     # the finished surface meets the straightedge figure
        g = np.concatenate([straightedge_gap((scale * core + z)[j], d) for j in np.linspace(0, ny - 1, 5).astype(int)])
        scale *= evenness / max(float(np.percentile(g, 95)), 1e-9)
    z = scale * core + z
    z = z + FOOTBALL_CROSSFALL * y[:, None]                # cross-fall about the centre line
''')
rep('''            base = 0.05 - float(z.min())                                   # the run-up surface sits at exactly z = 0
''', '''            base = -float(z.min())             # data minimum 0 (MuJoCo normalises the elevation to [0, 1]); the
            #                                    geom is lowered by `base`, so the run-up surface is exactly z = 0
''')
compile(s, P, "exec")
open(P, "w", encoding="utf-8").write(s)
print("patched v3")

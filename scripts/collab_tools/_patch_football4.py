"""One-off (1 Dec): football terrain v4 in the LOCAL evaluator copy: ablation switches (environment), defaults = v3.
  XT_FB_FINE   fine roughness rms as a share of the grade (default 0.15; 0 = none)
  XT_FB_UND    undulation on / off (default 1; 0 = none, then the surface is NOT rescaled to the straightedge figure)
  XT_FB_DIV    divot count multiplier (default 1)
  XT_FB_CROSS  cross-fall (default 0.01)
  XT_FB_WL     shortest wavelength of the fine roughness in m (default 0.15)
Usage: python _patch_football4.py"""
P = r"D:\inter iit\rith-eval-local\scripts\_track_builder.py"
s = open(P, encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)


rep('''    core = und + band(0.15, 0.6) * (0.15 * evenness)
''', '''    import os as _os
    k_fine, k_und = float(_os.environ.get("XT_FB_FINE", 0.15)), float(_os.environ.get("XT_FB_UND", 1.0))
    k_div, cross = float(_os.environ.get("XT_FB_DIV", 1.0)), float(_os.environ.get("XT_FB_CROSS", FOOTBALL_CROSSFALL))
    wl0 = float(_os.environ.get("XT_FB_WL", 0.15))
    core = k_und * und + band(wl0, max(0.6, 2 * wl0)) * (k_fine * evenness)
''')
rep('''    n_div = int(round(length * width / 20.0 * (evenness / 0.020)))
''', '''    n_div = int(round(k_div * length * width / 20.0 * (evenness / 0.020)))
''')
rep('''    for _ in range(3):                                     # the finished surface meets the straightedge figure
''', '''    for _ in range(3 if k_und > 0 else 0):                 # the finished surface meets the straightedge figure
''')
rep('''    z = z + FOOTBALL_CROSSFALL * y[:, None]                # cross-fall about the centre line
''', '''    z = z + cross * y[:, None]                             # cross-fall about the centre line
''')
rep('''             "crossfall_pct": 100 * FOOTBALL_CROSSFALL, "divots": n_div}''',
    '''             "crossfall_pct": 100 * cross, "divots": n_div, "fine_rms_mm": 1000 * k_fine * evenness * (scale if k_und > 0 else 1.0)}''')
compile(s, P, "exec")
open(P, "w", encoding="utf-8").write(s)
print("patched v4")

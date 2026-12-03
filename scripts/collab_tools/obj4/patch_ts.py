"""sweep4.py: S4_TS=1 keeps timeseries; m22_check.sh: trace block rewritten (autopilot 3 Dec)."""
import os
H = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(H, "sweep4.py")
s = open(p, encoding="utf-8").read()
a = '"--leg-curve", "measured", "--no-plot", "--no-timeseries", "--out", out] + CELLS[cell] + args'
b = '"--leg-curve", "measured", "--no-plot", "--out", out] + ([] if os.environ.get("S4_TS", "0") == "1" else ["--no-timeseries"]) + CELLS[cell] + args'
assert s.count(a) == 1
open(p, "w", encoding="utf-8", newline="\n").write(s.replace(a, b))
p = os.path.join(H, "m22_check.sh")
c = open(p, encoding="utf-8").read()
i = c.index("S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=3 S4_KEEP=1")
j = c.index("echo CHECK_DONE")
new = (
    "S4_TS=1 S4_PY=$PY S4_EV=$H/rith_slope S4_JOBS=6 S4_KEEP=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY -W ignore - >> m22_check.log 2>&1 <<'EOF'\n"
    "from concurrent.futures import ThreadPoolExecutor\n"
    "import sweep4 as S\n"
    "C = \"/home/mars/claude_stab/ckpt\"\n"
    "jobs = [(\"m22ts\", C + \"/pkg_m22\", \"cjit100\", c, s) for c, s in ((\"dash\", 0), (\"push\", 0), (\"brake\", 1))]\n"
    "jobs += [(\"m20bts\", C + \"/pkg_m20b_5033\", \"cjit100\", c, s) for c, s in ((\"dash\", 0), (\"push\", 0), (\"brake\", 1))]\n"
    "with ThreadPoolExecutor(6) as ex:\n"
    "    for r in ex.map(S._run, jobs):\n"
    "        print(\"TRACE\", r)\n"
    "EOF\n")
c = c[:i] + new + c[j:]
open(p, "w", encoding="utf-8", newline="\n").write(c)
print("ok")

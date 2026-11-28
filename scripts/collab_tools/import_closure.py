"""Relative-import closure of a dhav1w config module inside own-fast (25 Nov, commit planning).
Usage: import_closure.py <start module file name, e.g. phase4_arm21_env_cfg.py>"""
import os
import re
import sys

D = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w"
seen, todo = set(), [sys.argv[1]]
while todo:
    f = todo.pop()
    if f in seen:
        continue
    seen.add(f)
    src = open(os.path.join(D, f), encoding="utf-8").read()
    for m in re.finditer(r"^\s*from \.(\w+) import", src, re.M):
        g = m.group(1) + ".py"
        if os.path.exists(os.path.join(D, g)):
            todo.append(g)
print(len(seen), "files:", " ".join(sorted(seen)))

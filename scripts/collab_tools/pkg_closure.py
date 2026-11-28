"""Import closure inside own-fast's xterra_loco package (25 Nov, clean-commit planning). Follows relative imports
(from .x / from ..x) and absolute 'xterra_loco.' imports, starting from the given files; prints every file in the
closure with its git status (tracked-clean / modified / untracked). Usage: pkg_closure.py <repo> <start file> [...]"""
import os
import re
import subprocess
import sys

repo = sys.argv[1]
status = {}
for line in subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=all"], capture_output=True,
                           text=True).stdout.splitlines():
    status[line[3:].strip().replace("\\", "/")] = line[:2].strip()


def resolve(cur, mod, level):
    if level:
        base = os.path.dirname(cur)
        for _ in range(level - 1):
            base = os.path.dirname(base)
        parts = mod.split(".") if mod else []
        p = os.path.join(base, *parts)
    else:
        p = os.path.join(repo, *mod.split("."))
    for cand in (p + ".py", os.path.join(p, "__init__.py")):
        if os.path.exists(cand):
            return cand
    return None


SKIP = {os.path.normpath(os.path.join(repo, 'xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py'))}
seen, todo = set(SKIP), [os.path.join(repo, f) for f in sys.argv[2:]]
while todo:
    f = os.path.normpath(todo.pop())
    if f in seen:
        continue
    seen.add(f)
    src = open(f, encoding="utf-8").read()
    for m in re.finditer(r"^\s*from (\.+)([\w.]*) import ([^\n]+)", src, re.M):
        lvl, mod = len(m.group(1)), m.group(2)
        g = resolve(f, mod, lvl)
        if g:
            todo.append(g)
        if not mod:                      # from . import a, b
            for name in re.findall(r"\w+", m.group(3)):
                g = resolve(f, name, lvl)
                if g:
                    todo.append(g)
    for m in re.finditer(r"^\s*(?:from|import) (xterra_loco[\w.]*)", src, re.M):
        g = resolve(f, m.group(1), 0)
        if g:
            todo.append(g)
    # package __init__ of every directory on the way
    d = os.path.dirname(f)
    while d.startswith(os.path.join(repo, "xterra_loco")):
        i = os.path.join(d, "__init__.py")
        if os.path.exists(i):
            todo.append(i)
        d = os.path.dirname(d)
for f in sorted(seen - SKIP):
    rel = os.path.relpath(f, repo).replace("\\", "/")
    print(f"{status.get(rel, 'clean'):3s} {rel}")

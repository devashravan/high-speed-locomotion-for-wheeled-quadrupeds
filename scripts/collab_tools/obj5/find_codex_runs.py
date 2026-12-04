"""Find what Codex 249 ran: evaluator output dirs and created policy files mentioned in its run log, and recently
modified dirs under collab (last 3 hours)."""
import os, re, time
C = r"D:\inter iit\collab"
s = open(os.path.join(C, "249_codex_run.log"), encoding="utf-8", errors="replace").read()
for pat in (r"--out\s+\S+", r"policy\s+\S+", r"rt_runs[\\/][\w\\/.-]+", r"[\w.-]+\.pt\b", r"earlier|ret0\w*|xret\w*"):
    hits = sorted(set(re.findall(pat, s)))
    print(pat, "->", hits[:20])
now = time.time()
for root, dirs, files in os.walk(C):
    if root.count(os.sep) - C.count(os.sep) > 4:
        continue
    for d in dirs:
        p = os.path.join(root, d)
        try:
            if now - os.path.getmtime(p) < 3 * 3600 and "rt_runs" not in p and "z5_runs" not in p:
                print("recent dir", p)
        except OSError:
            pass

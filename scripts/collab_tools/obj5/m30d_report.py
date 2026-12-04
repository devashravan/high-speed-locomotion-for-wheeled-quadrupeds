"""Training-side fold map from the m30d diagnostic (last cumulative M30D line): per category value, exposure (env steps),
own calf-hip hits, hits per 10k exposed steps, and share of all hits."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "m30d_last.txt"), encoding="utf-8").read().strip()
d = json.loads(s.split(" ", 1)[1])
for cat in ("lag", "b4", "W", "mirror", "load", "cmd", "terr"):
    if cat not in d:
        continue
    tot = sum(v[1] for v in d[cat].values()) or 1
    labels = {"lag": "x5 ms", "W": "bin <30/30-33/33-35/>35", "cmd": "bin <1/1-3/3-5/5-6/>=6"}.get(cat, "")
    print(f"== {cat} {labels}")
    for k, (e, h) in sorted(d[cat].items(), key=lambda kv: -kv[1][1]):
        print(f"   {k:>22s}: exposure {e:>10d}  hits {h:>6d}  per 10k {1e4 * h / max(e, 1):6.2f}  share {100 * h / tot:5.1f} %")

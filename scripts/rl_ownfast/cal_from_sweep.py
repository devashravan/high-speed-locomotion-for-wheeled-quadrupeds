"""Per-delay command calibration json (r5 / r14 format) from run_cmdsweep results: mean held speed per command, one
(label, delay ms) source per delay; non-increasing points are dropped so the inverse curve is monotonic.
    python scripts/rl_ownfast/cal_from_sweep.py <out.json> <label>:<ms> [<label>:<ms> ...]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "analysis" / "cmdsweep"
out, srcs = sys.argv[1], sys.argv[2:]
lags = {}
for s in srcs:
    lab, ms = s.rsplit(":", 1)
    pts = {}
    for p in (ROOT / lab / "flip").glob(f"c*_lat{ms}_s*/metrics.json"):
        c = float(p.parent.name.split("_")[0][1:])
        pts.setdefault(c, []).append(json.loads(p.read_text())["metrics"]["vx_held"])
    spd, cmd = [], []
    for c in sorted(pts):
        v = float(np.mean(pts[c]))
        if not spd or v > spd[-1] + 1e-3:
            spd.append(round(v, 4))
            cmd.append(c)
    assert len(spd) >= 2, (s, pts)
    lags[str(int(ms) // 5)] = {"speed": spd, "cmd": cmd, "source": s}
    print(f"{s} -> lag {int(ms) // 5}: " + " ".join(f"{c:g}->{v:.2f}" for c, v in zip(cmd, spd)))
Path(out).write_text(json.dumps({"source": srcs, "lags": lags}, indent=1))
print("wrote", out)

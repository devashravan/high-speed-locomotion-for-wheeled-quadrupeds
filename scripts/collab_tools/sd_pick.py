"""Pick gait, launch and posture numbers out of stride_diag diag.json files. Usage: python sd_pick.py <dir> [...]"""
import json
import sys

KEYS = ("launch", "reach", "t_to", "d_to", "posture", "pitch", "roll_mean", "duty", "flight", "order", "label",
        "stride", "contact_ms", "air_ms", "height", "offset", "run_time", "finish", "vx_mean", "top", "held",
        "peak", "grf", "force", "cot")


def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(o, list) and len(o) <= 8 and all(not isinstance(x, (dict, list)) for x in o):
        yield path, o
    elif not isinstance(o, list):
        yield path, o


for d in sys.argv[1:]:
    J = json.load(open(d.rstrip("/") + "/diag.json"))
    print("####", d)
    for p, v in walk(J):
        low = p.lower()
        if "gate" in low or "pl10" in low and "dash_pl10" not in low:
            continue
        if any(k in low for k in KEYS):
            if isinstance(v, float):
                v = round(v, 3)
            elif isinstance(v, list):
                v = [round(x, 3) if isinstance(x, float) else x for x in v]
            print(f"  {p} = {v}")

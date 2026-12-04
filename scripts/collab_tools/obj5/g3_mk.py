"""Make a gear-3 takeover config: python g3_mk.py <out.json> <pattern.json> [fb=none|hold] [v_on=5.8] [k=v ...]
k=v pairs go into "knobs" (floats); 'morph=0.5' sets morph_s, 't0=2.5' the earliest takeover."""
import json, sys
out, pat = sys.argv[1], sys.argv[2]
cfg = {"pattern": json.load(open(pat)), "knobs": {}, "fb": [0.0] * 15, "v_on": 5.8, "t0": 2.5, "morph_s": 0.0}
HOLD = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\analysis\speed_limit\results\hold_c_mid.json"
for a in sys.argv[3:]:
    k, v = a.split("=")
    if k == "fb":
        cfg["fb"] = json.load(open(HOLD))["gains"] if v == "hold" else [0.0] * 15
    elif k == "v_on":
        cfg["v_on"] = float(v)
    elif k == "morph":
        cfg["morph_s"] = float(v)
    elif k == "t0":
        cfg["t0"] = float(v)
    else:
        cfg["knobs"][k] = float(v)
json.dump(cfg, open(out, "w"), indent=1)
print("wrote", out, cfg["knobs"], "fb", "on" if any(cfg["fb"]) else "off")

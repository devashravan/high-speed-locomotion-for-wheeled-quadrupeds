"""Which strong-derating runs of the A1 checkpoints fell, when and how (from the stop_eval folders)."""
import glob
import json
import os

S = os.path.expanduser("~/claude_stab/speed/a1_stops")
for d in sorted(glob.glob(f"{S}/a1_*_d1_s*")):
    m = json.load(open(f"{d}/metrics.json"))["metrics"]
    if m.get("fell"):
        print(os.path.basename(d), "| fell at t =", m.get("fall_time_s", m.get("t_end")), "| cause", m.get("fall_cause"),
              "| end", m.get("end_reason"), "| distance", round(float(m.get("distance_m", float("nan"))), 1),
              "| vx peak", round(float(m.get("vx_peak", float("nan"))), 2),
              "| pitch peak", m.get("pitch_peak_deg"), "| roll peak", m.get("roll_peak_deg"))

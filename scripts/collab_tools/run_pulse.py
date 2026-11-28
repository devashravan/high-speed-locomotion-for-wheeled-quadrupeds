"""The night's pulse of a run from TensorBoard: dash speed (dash_v_sum / dash_cnt), speed exam and its at-cap error,
fall fraction, mean terrain level, the contact penalty, and the termination counts, at chosen updates.

    python run_pulse.py <run_dir> [step,step,...]       default: every 25 updates"""
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0})
ea.Reload()
have = set(ea.Tags()["scalars"])


def s(tag):
    return {p.step: p.value for p in ea.Scalars(tag)} if tag in have else {}


dv, dc = s("Metrics/twist/dash_v_sum"), s("Metrics/twist/dash_cnt")
cols = {"exam": s("Curriculum/speed_levels/speed_cap_x"), "err": s("Curriculum/speed_levels/atcap_abs_err"),
        "fell": s("Episode_Termination/fell_over"), "self_t": s("Episode_Termination/self_contact"),
        "terrain": s("Curriculum/terrain_levels/mean"), "limb_r": s("Episode_Reward/limb_contact"),
        "clear_r": s("Episode_Reward/wheel_clearance_fore_aft"), "gait_r": s("Episode_Reward/gait_template"),
        "cap_rough": s("Curriculum/terrain_target_caps/cap/random_rough"),
        "cap_obst": s("Curriculum/terrain_target_caps/cap/obstacles"),
        "cap_slope": s("Curriculum/terrain_target_caps/cap/hf_pyramid_slope")}
last = max(dc) if dc else 0
steps = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(0, last + 1, 25))
print("step  dash_v " + " ".join(f"{k:>9s}" for k in cols))
for st in steps:
    if st not in dc:
        continue
    v = dv[st] / dc[st] if dc[st] else float("nan")
    print(f"{st:4d}  {v:6.2f} " + " ".join(f"{c[st]:9.3f}" if st in c else f"{'-':>9s}" for c in cols.values()))

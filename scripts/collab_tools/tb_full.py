"""Full training dashboard for one run dir (TensorBoard events): one row per `every` updates.

    python tb_full.py <run_dir> [every=50] [--last N]

Sections: curriculum (terrain mean/max/promote/demote, falls per terrain, speed cap + exam,
hazard target caps), behaviour (dash speed, episode length, terminations), learning (KL, LR,
value loss, action std), and the main reward terms. Values are the mean over each block of
`every` updates (NaN-aware), so a row reads "what happened in updates [i, i+every)".
"""
import math
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COLS = [
    ("row",   "Curriculum/terrain_levels/mean", "{:5.2f}"),
    ("rowmx", "Curriculum/terrain_levels/max", "{:5.1f}"),
    ("prom",  "Curriculum/terrain_levels/promoted_frac", "{:4.2f}"),
    ("dem",   "Curriculum/terrain_levels/demoted_frac", "{:4.2f}"),
    ("fFlat", "Curriculum/terrain_levels/fall_frac/flat", "{:4.2f}"),
    ("fRgh",  "Curriculum/terrain_levels/fall_frac/random_rough", "{:4.2f}"),
    ("fObs",  "Curriculum/terrain_levels/fall_frac/obstacles", "{:4.2f}"),
    ("rowO",  "Curriculum/terrain_levels/row_mean/obstacles", "{:5.2f}"),
    ("fOccO", "Curriculum/terrain_levels/fall_frac_occ/obstacles", "{:4.2f}"),
    ("fOccF", "Curriculum/terrain_levels/fall_frac_occ/flat", "{:4.2f}"),
    ("sev",   "Curriculum/payload_severity/severity", "{:4.2f}"),
    ("ldFal", "Curriculum/payload_severity/loaded_fall_frac", "{:4.2f}"),
    ("ulFal", "Curriculum/payload_severity/unloaded_fall_frac", "{:4.2f}"),
    ("gate",  "Curriculum/payload_severity/full_ok", "{:3.1f}"),
    ("cap",   "Curriculum/speed_levels/speed_cap_x", "{:4.2f}"),
    ("exErr", "Curriculum/speed_levels/atcap_abs_err", "{:5.2f}"),
    ("exFal", "Curriculum/speed_levels/atcap_fall_frac", "{:4.2f}"),
    ("exPas", "Curriculum/speed_exam/pass_frac", "{:4.2f}"),
    ("capO",  "Curriculum/terrain_target_caps/cap/obstacles", "{:4.2f}"),
    ("capR",  "Curriculum/terrain_target_caps/cap/random_rough", "{:4.2f}"),
    ("hzO",   "Curriculum/terrain_target_caps/hazard/obstacles", "{:4.2f}"),
    ("hzRef", "Curriculum/terrain_target_caps/hazard_ref", "{:4.2f}"),
    ("dashV", None, "{:4.2f}"),                       # dash_v_sum / dash_cnt
    ("epLen", "Train/mean_episode_length", "{:5.0f}"),
    ("fell",  "Episode_Termination/fell_over", "{:4.2f}"),
    ("base",  "Episode_Termination/base_contact", "{:4.2f}"),
    ("kl",    "Loss/kl_total", "{:.4f}"),
    ("lr",    "Loss/learning_rate", "{:.1e}"),
    ("vloss", "Loss/value", "{:5.3f}"),
    ("std",   "Policy/mean_std", "{:4.2f}"),
    ("rProg", "Episode_Reward/directional_progress", "{:5.2f}"),
    ("rCrs",  "Episode_Reward/straight_course_error", "{:6.3f}"),
    ("rLimb", "Episode_Reward/limb_contact", "{:6.3f}"),
    ("rYaw",  "Episode_Reward/yaw_rate_bias", "{:6.3f}"),
]


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run, every = args[0], int(args[1]) if len(args) > 1 else 50
    last = None
    if "--last" in sys.argv:
        last = int(sys.argv[sys.argv.index("--last") + 1])
    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags()["scalars"])
    series = {t: {e.step: e.value for e in ea.Scalars(t)} for t in tags}
    steps = sorted(series.get("Loss/learning_rate", {}).keys())
    if not steps:
        print("no data yet"); return
    blocks = list(range(0, steps[-1] + 1, every))
    if last:
        blocks = blocks[-last:]

    def mean(tag, lo, hi):
        s = series.get(tag)
        if not s:
            return float("nan")
        v = [x for k, x in s.items() if lo <= k < hi and not math.isnan(x)]
        return sum(v) / len(v) if v else float("nan")

    hdr = "  upd  " + " ".join(f"{c[0]:>6s}" for c in COLS)
    print(hdr)
    for b in blocks:
        hi = b + every
        row = []
        for name, tag, fmt in COLS:
            if name == "dashV":
                # r39: with launch profiles the mixed dash speed is not comparable; use the step dashes
                if "Metrics/twist/dash_v_step_cnt" in tags:
                    cnt, vs = mean("Metrics/twist/dash_v_step_cnt", b, hi), mean("Metrics/twist/dash_v_step_sum", b, hi)
                else:
                    cnt, vs = mean("Metrics/twist/dash_cnt", b, hi), mean("Metrics/twist/dash_v_sum", b, hi)
                val = vs / cnt if cnt and cnt == cnt and cnt > 0 else float("nan")
            else:
                val = mean(tag, b, hi) if tag in tags else float("nan")
            row.append(f"{(fmt.format(val) if val == val else 'nan'):>6s}")
        print(f"{b:5d}  " + " ".join(row))
    print(f"(last update {steps[-1]}; rows = mean over each block of {every} updates)")


if __name__ == "__main__":
    main()

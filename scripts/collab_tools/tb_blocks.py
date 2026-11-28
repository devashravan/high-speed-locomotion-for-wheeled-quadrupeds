"""TensorBoard scalars of one run as block means, one row per scalar, one column per block of updates.

    python tb_blocks.py <run_dir> <tag suffix,tag suffix,...> <a:b,a:b,...>      (blocks are half-open)
    python tb_blocks.py <run_dir> GAIT 25                                        (preset tags, blocks of 25)

A tag is matched by its ending, so "gait_stats/stance_ms" finds "Curriculum/gait_stats/stance_ms"."""
import math
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

GAIT = ("gait_stats/stance_ms,gait_stats/loaded_ms,gait_stats/td_ahead_cm,gait_stats/stroke_cm,gait_stats/stride_ms,"
        "gait_stats/strides_per_wheel_s,gait_stats/touchdown_share,gait_stats/valid_share,gait_stats/q_stance,"
        "gait_stats/q_place,gait_stats/q_stroke,gait_stats/q_period,gait_stats/q_sync,gait_stats/q_alt,"
        "gait_stats/bounces_per_step,gait_stats/flight_excess,gait_stats/load_excess,gait_stats/overdue,"
        "gait_stats/gate_mean,gait_stats/gate_full_share,gait_stats/sprint_speed,gait_stats/sprint_share,"
        "Episode_Reward/standing_launch_pitch,Episode_Reward/gait_stance,Episode_Reward/gait_place,"
        "Episode_Reward/gait_bounce,Episode_Reward/gait_load,Episode_Reward/gait_flight,Episode_Reward/gait_overdue,"
        "Episode_Reward/directional_progress,Episode_Reward/track_lin_vel_x,Episode_Reward/flat_orientation,"
        "Train/mean_reward,Train/mean_episode_length,Episode_Termination/fell_over,Curriculum/terrain_levels/mean,"
        "Loss/kl_total,Loss/value,Policy/mean_std")


def main() -> None:
    run, tags, blocks = sys.argv[1], sys.argv[2], sys.argv[3]
    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    have = ea.Tags()["scalars"]
    if tags == "GAIT":
        tags = GAIT
    if ":" not in blocks:
        step = int(blocks)
        last = max((e.step for t in have[:1] for e in ea.Scalars(t)), default=0)
        blocks = ",".join(f"{a}:{a + step}" for a in range(0, last + 1, step))
    bl = [tuple(int(x) for x in b.split(":")) for b in blocks.split(",")]
    print(f"{'scalar':40s} " + " ".join(f"{str(a) + '-' + str(b):>9s}" for a, b in bl))
    for t in tags.split(","):
        full = [x for x in have if x.endswith(t)]
        if not full:
            continue
        ev = ea.Scalars(full[0])
        row = []
        for a, b in bl:
            v = [e.value for e in ev if a <= e.step < b and math.isfinite(e.value)]
            row.append(f"{sum(v) / len(v):9.4f}" if v else f"{'-':>9s}")
        print(f"{t[-40:]:40s} " + " ".join(row))


if __name__ == "__main__":
    main()

"""Mirror a short list of key TensorBoard scalars into a separate log dir.

A second TensorBoard pointed at the output shows only the curves worth
checking every time, while the first one keeps every graph:

    python scripts/tb_key_scalars.py --src logs/him_rsl_rl/mjlab/dhav1w --out logs/tb_key
    tensorboard --logdir logs/tb_key --port 6007 --bind_all

It polls every ``--interval`` seconds, follows new runs as they appear, and
appends only steps it has not written yet. Read-only on ``--src``. The tag
list (``--tags``, regexes) defaults to the stability-stage dashboard below.
"""

from __future__ import annotations

import argparse
import os
import re
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

KEY_TAGS = [
    # speed: the fleet cap must hold, flat tracking must not degrade
    r"^Curriculum/speed_levels/(speed_cap_x|atcap_rel_err|atcap_fall_frac)$",
    r"^Episode_Reward/track_lin_vel_x$",
    # obstacles: the obstacle-column speed cap and what it costs
    r"^Curriculum/obstacle_speed/",
    r"^Curriculum/terrain_levels/(mean|fall_frac/(blocks|curb_rings|stairs|flat|obstacles))$",
    r"^Curriculum/terrain_levels/(fall_rate|gate)/",
    # robust stage: severity gate, self-contact, clearance loss, thigh share
    r"^Curriculum/robust_severity/",
    r"^Episode_Termination/self_contact$",
    r"^Episode_Metrics/self_contact$",
    r"^Episode_Reward/(thigh_stroke_share|calf_speed_over_reserve|failure_penalty)$",
    r"^Loss/clearance",
    # climbing vs hopping
    r"^Episode_Reward/lift_limb_on_face$",
    r"^Episode_Metrics/(face_contact|face_speed_deficit|flight|base_high)$",
    # health
    r"^Episode_Termination/fell_over$",
    r"^Train/(mean_reward|mean_episode_length)$",
    r"^Policy/mean_std$",
    r"^Loss/(learning_rate|value)$",
    r"^Metrics/nonfinite_obs_envs$",
]


def _runs(src: str) -> list[str]:
    out = []
    for root, _dirs, files in os.walk(src):
        if any(f.startswith("events.out.tfevents") for f in files):
            out.append(root)
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Log dir to read (searched recursively for event files).")
    ap.add_argument("--out", required=True, help="Log dir to write the key scalars to.")
    ap.add_argument("--tags", nargs="+", default=KEY_TAGS, help="Regexes of tags to keep.")
    ap.add_argument("--interval", type=float, default=60.0, help="Seconds between polls.")
    ap.add_argument("--once", action="store_true", help="One pass, then exit.")
    args = ap.parse_args()
    pats = [re.compile(p) for p in args.tags]
    acc: dict[str, EventAccumulator] = {}
    writers: dict[str, SummaryWriter] = {}
    last: dict[tuple[str, str], int] = {}
    while True:
        for run in _runs(args.src):
            if os.path.abspath(run).startswith(os.path.abspath(args.out)):
                continue
            if run not in acc:
                acc[run] = EventAccumulator(run, size_guidance={"scalars": 0})
                rel = os.path.relpath(run, args.src)
                writers[run] = SummaryWriter(os.path.join(args.out, rel))
            ea = acc[run]
            ea.Reload()
            n_new = 0
            for tag in ea.Tags().get("scalars", []):
                if not any(p.search(tag) for p in pats):
                    continue
                done = last.get((run, tag), -1)
                for ev in ea.Scalars(tag):
                    if ev.step > done:
                        writers[run].add_scalar(tag, ev.value, ev.step, walltime=ev.wall_time)
                        done = ev.step
                        n_new += 1
                last[(run, tag)] = done
            writers[run].flush()
            if n_new:
                print(f"[tb_key] {os.path.relpath(run, args.src)}: +{n_new} points", flush=True)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

"""Text snapshot of a run's TensorBoard curves for ChatGPT (it cannot reach the TensorBoard itself).
Reads the TensorBoard HTTP API (laptop tunnel 127.0.0.1:6016) and writes one table: rows = updates (every K-th and
the last), columns = the chosen tags. Usage: tb_snapshot.py <run> <out.txt> [every=10]"""
import json
import sys
import urllib.parse
import urllib.request

RUN, OUT = sys.argv[1], sys.argv[2]
EVERY = int(sys.argv[3]) if len(sys.argv) > 3 else 10
B = "http://127.0.0.1:6016/data/plugin/scalars/"
COLS = [("reward", "Train/mean_reward"), ("ep_len", "Train/mean_episode_length"), ("std", "Policy/mean_std"),
        ("lr", "Loss/learning_rate"), ("kl", "Loss/kl_ppo"), ("cap_flat", "Curriculum/cs_speed/cap/flat"),
        ("cap_rough", "Curriculum/cs_speed/cap/random_rough"), ("cap_obst", "Curriculum/cs_speed/cap/obstacles"),
        ("cap_pay", "Curriculum/cs_speed/cap/payload"), ("yaw_cap", "Curriculum/cs_speed/yaw_cap"),
        ("flat_err", "Curriculum/cs_speed/exam_rel/flat"), ("flat_fall", "Curriculum/cs_speed/exam_fall/flat"),
        ("dash_cmd", "Curriculum/cs_stats/dash_cmd"), ("dash_vx", "Curriculum/cs_stats/dash_vx"),
        ("wheel_cmd", "Curriculum/cs_stats/wheel_cmd_rad_s"), ("row_mean", "Curriculum/cs_terrain_levels/mean"),
        ("robot_con", "Curriculum/cs_stats/robot_contact_step_frac"),
        ("gnd_con", "Curriculum/cs_stats/ground_contact_step_frac"), ("stand_h", "Curriculum/cs_stats/stand_height"),
        ("dip_deg", "Curriculum/cs_stats/launch_dip_deg"), ("gap_min_mm", "Curriculum/cs_stats/gap_min_mm"),
        ("trk_x_lin", "Episode_Reward/track_lin_vel_x_lin"), ("trk_yaw", "Episode_Reward/track_ang_vel_z")]
have = set(json.load(urllib.request.urlopen(B + "tags"))[RUN])
data = {}
for name, tag in COLS:
    if tag in have:
        pts = json.load(urllib.request.urlopen(B + "scalars?run=" + RUN + "&tag=" + urllib.parse.quote(tag, safe="")))
        data[name] = {int(s): v for _, s, v in pts}
names = [n for n, _ in COLS if n in data]
steps = sorted(set().union(*(d.keys() for d in data.values())))
last = steps[-1]
rows = [s for s in steps if s % EVERY == 0] + ([last] if last % EVERY else [])
lines = [f"TensorBoard snapshot, run {RUN}, updates 0-{last} (every {EVERY}th and the last). Rewards per second.",
         "update " + " ".join(f"{n:>10}" for n in names)]
for s in rows:
    lines.append(f"{s:6d} " + " ".join(f"{data[n][s]:10.4g}" if s in data[n] else f"{'':>10}" for n in names))
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print("\n".join(lines[-4:]))

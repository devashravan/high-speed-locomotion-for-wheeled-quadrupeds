"""Per-iteration curves of a distillation run from its log (same numbers TensorBoard plots).
Usage: a1_curves.py <run.log> [every=5]"""
import re
import sys

KEYS = ["kg_beta", "kg_teacher_step_frac", "kg_label_changed", "kg_bc_all", "kg_bc_thigh_calf", "kg_bc_changed_legs",
        "mean reward", "mean episode length", "fell_over", "time_out", "joint_pos_limits", "track_lin_vel_x_lin",
        "track_ang_vel_z_lin", "a20g_min_gap", "soft_landing", "wheel_air_dwell", "mean action std",
        "a20g_stats/track_rear_flat_mm", "a16b_margin_stats/ep_min_clear_mm_obstacles", "Steps per second"]
txt = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="ignore").read())
every = int(sys.argv[2]) if len(sys.argv) > 2 else 5
blocks = re.split(r"Learning iteration (\d+)/\d+", txt)
rows = []
for i in range(1, len(blocks) - 1, 2):
    it, body = int(blocks[i]), blocks[i + 1]
    r = {"it": it}
    for k in KEYS:
        m = re.search(r"^\s*(?:mean )?" + re.escape(k.replace("mean ", "")) + r"(?: loss)?:\s*([-0-9.,e+]+)", body, re.M)
        if k.startswith("mean ") or k == "Steps per second":
            m = re.search(r"^\s*" + re.escape(k) + r":\s*([-0-9.,e+]+)", body, re.M)
        r[k] = float(m.group(1).replace(",", "")) if m else float("nan")
    rows.append(r)
print(f"iterations {rows[0]['it']} .. {rows[-1]['it']}  ({len(rows)} updates)")
hdr = ["it", "beta", "tchr", "chg", "bc_all", "bc_leg", "bc_chg", "reward", "ep_len", "fell", "tout", "jlim", "trk_x",
       "trk_wz", "mingap", "softl", "airdw", "std", "rearTr", "obsClr", "sps"]
print(" ".join(f"{h:>7s}" for h in hdr))
for n, r in enumerate(rows):
    if n % every and n != len(rows) - 1:
        continue
    v = [r["it"]] + [r[k] for k in KEYS]
    print(" ".join(f"{x:7.0f}" if j in (0, 7, 8, 18, 19, 20) else f"{x:7.4f}" for j, x in enumerate(v)))

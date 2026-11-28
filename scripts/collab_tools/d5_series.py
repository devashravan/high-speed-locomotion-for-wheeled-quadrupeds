"""Training series of an Objective D2 run from its console log: one row every N-th update for a fixed list of keys.
Usage: d5_series.py <run>.log [every N, default 10]"""
import re
import sys

KEYS = ["actor_frozen", "kl_ppo", "jbc_grad_ratio", "jbc_grad_cos", "d2_rmse_sprint_legs", "d2_rmse_sprint_wheels",
        "d2_rmse_stand_legs", "d2_rmse_turn_legs", "d2_rmse_free_legs", "d2_rmse_rest_legs", "d2_frac_sprint",
        "d2_frac_turn", "d2_frac_free", "mean reward", "d_track", "d_lin", "d_over", "d_brake", "d_pitch", "d2_stats/ramp_share",
        "d2_stats/ramp_ahead_mps", "d2_stats/slowing_share", "d2_stats/slowing_pitch_deg",
        "d2_stats/slowing_pitch_over15_share", "d2_stats/resample_stop_of_cohort", "d_yaw", "d_calf", "d_tuckx", "d_trackw",
        "track_lin_vel_x", "track_ang_vel_z", "directional_progress", "fell_over", "b1_contact",
        "d2_stats/cohort_share", "d2_stats/k1_vx_over_cmd", "d2_stats/k1_abs_err", "d2_stats/k2_vx_over_cmd",
        "d2_stats/k2_abs_err", "d2_stats/k3_abs_err", "d2_stats/k4_vx_over_cmd", "d2_stats/k4_abs_err",
        "d2_stats/k5_wz_over_cmd", "d2_stats/k5_vx_over_cmd", "d2_stats/k6_wz_over_cmd", "d2_stats/k6_vx_over_cmd",
        "d2_stats/over_cost", "d2_stats/over_wide_share", "d2_stats/over_wide_excess_mps",
        "d2_stats/over_wide_cost_lag2", "d2_stats/over_wide_cost_lag4", "d2_stats/over_wide_cost_lag6", "d2_stats/calf_cost_turning", "d2_stats/calf_margin_straight_min_rad",
        "d2_stats/midstraight_calf_past_stop_share", "d2_stats/midstraight_calf_margin_min_deg", "d2_stats/calf_on_share",
        "d2_stats/tuck4_front_axle_behind_nominal_mm", "d2_stats/fastturn_calf_margin_min_deg",
        "d2_stats/fastturn_calf_past_stop_share", "d2_stats/fastturn_share",
        "d2_stats/band_front_axle_x_mm", "d2_stats/band_track_front_mm", "d2_stats/band_track_rear_mm",
        "d_scrub", "d_dwell", "d_guard", "d2_stats/d6_share", "d2_stats/d6_scrub_mps", "d2_stats/sprint_scrub_mps",
        "d2_stats/d6_scrub_cost", "d2_stats/sprint_scrub_cost", "d2_stats/d6_dwell_cost", "d2_stats/sprint_dwell_cost",
        "d2_stats/d6_lifts_per_s_wheel", "d2_stats/sprint_lifts_per_s_wheel", "d2_stats/d6_wheel_over_0p4s_share",
        "d2_stats/sprint_wheel_over_0p4s_share", "d2_stats/d6_wz_over_cmd", "d2_stats/d6_vx_over_cmd",
        "d2_stats/d6_vx_mps", "d2_stats/d6_guard",
        "e_flat_frac", "anchor_frac", "anchor_dev", "e_lim", "e_over", "e_speed", "e_fa", "e_trk", "e_wheel_excess_action", "e_wheel_over_bound_frac",
        "d2_stats/e_parity_nm", "d2_stats/e_parity_nm_lag0", "d2_stats/e_parity_nm_lag6", "d2_stats/e_substeps_per_step",
        "d2_stats/e_sprint_vx", "d2_stats/e_sprint_share", "d2_stats/e_mid_share",
        "d2_stats/e_share95_wheel", "d2_stats/e_share95_calf", "d2_stats/e_share95_thigh", "d2_stats/e_share95_hip",
        "d2_stats/e_share985_wheel", "d2_stats/e_share985_calf", "d2_stats/e_share985_thigh",
        "d2_stats/e_lam95_wheel", "d2_stats/e_lam95_calf", "d2_stats/e_lam95_thigh",
        "d2_stats/e_lam985_wheel", "d2_stats/e_lam985_calf", "d2_stats/e_lam985_thigh",
        "d2_stats/e_sprint_c95_wheel", "d2_stats/e_sprint_c95_calf", "d2_stats/e_sprint_c95_thigh",
        "d2_stats/e_sprint_wheel_over", "d2_stats/e_sprint_fa_min_mm", "d2_stats/e_sprint_track_min_mm",
        "d2_stats/cmd_mismatch_twist","s_stats/s_sprint_frac", "arm10_episodes/falls/flat", "arm10_episodes/episodes/flat"]
every = int(sys.argv[2]) if len(sys.argv) > 2 else 10
rows, cur, it = [], {}, None
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"Learning iteration (\d+)/", line)
    if m:
        if it is not None:
            rows.append((it, cur))
        it, cur = int(m.group(1)), {}
        continue
    m = re.match(r"\s*(?:mean\s+)?(.+?)(?:\s+loss)?:\s+(-?[\d.]+(?:e-?\d+)?)\s*$", line)
    if m and it is not None:
        cur[m.group(1).strip()] = float(m.group(2))
if it is not None:
    rows.append((it, cur))
sel = [r for i, r in enumerate(rows) if i % every == every - 1 or i in (0, 10, 11, len(rows) - 1)]
print("update".ljust(40) + " ".join(f"{i:>9d}" for i, _ in sel))
for k in KEYS:
    kk = k.replace("mean reward", "reward")
    vals = [c.get(k, c.get(kk)) for _, c in sel]
    if all(v is None for v in vals):
        continue
    print(k.ljust(40) + " ".join("        -" if v is None else f"{v:9.4f}" for v in vals))

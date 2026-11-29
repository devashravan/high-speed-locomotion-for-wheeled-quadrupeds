"""Reduce every battery run to one row of analysis/all_obj_critique/all_runs.csv.

    python analysis/all_obj_critique/analyze.py

Reads runs/<group>/<case>/{metrics.json, timeseries.npz}. Besides the evaluator's own
metrics it adds what the review meet asked about: posture (height, wheel placement, hip
spread, knee clearance), smoothness, and how hard each motor family works.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
HIP, THIGH, CALF, WHEEL = [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
FAM = {"hip": HIP, "thigh": THIGH, "calf": CALF, "wheel": WHEEL}
PEAK = {"hip": 40.0, "thigh": 40.0, "calf": 80.0, "wheel": 14.0}
# joint ranges from dhav1w.xml (hip, thigh, calf) per leg; wheels unlimited
import mujoco  # noqa: E402
_M = mujoco.MjModel.from_xml_path(str(HERE.parents[1] / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
_JN = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
JRANGE = np.array([_M.jnt_range[mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in _JN])
KEEP = ("fell", "fall_cause", "completed", "end_reason", "run_time_s", "distance_m", "vx_mean", "vy_mean", "wz_mean",
        "vx_peak", "vx_held", "vx_err_rms", "vy_err_rms", "wz_err_rms", "speed_mean", "speed_peak", "dash_time_s",
        "accel_t90_s", "height_mean", "height_min", "height_max", "roll_mean_deg", "roll_peak_deg", "pitch_mean_deg",
        "pitch_peak_deg", "tilt_peak_deg", "power_mean_W", "power_peak_W", "cot", "cot_steady", "cot_worst_1s",
        "heading_err_final_deg", "heading_err_peak_deg", "lateral_final_m", "lateral_peak_m", "wheel_speed_peak",
        "wheel_over_max_frac", "leg_tau_peak", "wheel_tau_peak", "leg_sat_frac", "wheel_sat_frac",
        "leg_speed_peak_frac", "action_rate_mean", "wheel_slip_mean", "grf_foot_peak_bw", "self_collision",
        "self_collision_s", "min_clearance_m", "body_contact", "body_contact_s", "stand_joint_dev_rms",
        "stand_joint_dev_max", "stand_creep_m", "stand_speed_rms", "push_count", "push_survived",
        "push_recover_s_max", "push_peak_lateral_m", "push_peak_tilt_deg")


def extra(ts, settle=1.0, transient=2.0):
    t = ts["t"]
    tp = t - settle
    prof = tp >= 0
    st = tp >= transient
    if st.sum() < 10:
        st = prof
    o = {}
    wb, hb = ts["wheel_b"], ts["hip_b"]
    # wheel placement in the base frame (FL, FR, RL, RR)
    o["track_front_mm"] = 1e3 * float((wb[st, 0, 1] - wb[st, 1, 1]).mean())
    o["track_rear_mm"] = 1e3 * float((wb[st, 2, 1] - wb[st, 3, 1]).mean())
    o["track_front_min_mm"] = 1e3 * float((wb[prof, 0, 1] - wb[prof, 1, 1]).min())
    o["track_rear_min_mm"] = 1e3 * float((wb[prof, 2, 1] - wb[prof, 3, 1]).min())
    o["track_front_max_mm"] = 1e3 * float((wb[prof, 0, 1] - wb[prof, 1, 1]).max())
    o["track_rear_max_mm"] = 1e3 * float((wb[prof, 2, 1] - wb[prof, 3, 1]).max())
    # + = wheel ahead of its hip
    o["front_wheel_ahead_hip_mm"] = 1e3 * float((wb[st, :2, 0] - hb[st, :2, 0]).mean())
    o["rear_wheel_ahead_hip_mm"] = 1e3 * float((wb[st, 2:, 0] - hb[st, 2:, 0]).mean())
    o["front_wheel_ahead_hip_min_mm"] = 1e3 * float((wb[prof, :2, 0] - hb[prof, :2, 0]).min())
    o["front_wheel_x_mm"] = 1e3 * float(wb[st, :2, 0].mean())
    o["rear_wheel_x_mm"] = 1e3 * float(wb[st, 2:, 0].mean())
    o["wheelbase_mm"] = o["front_wheel_x_mm"] - o["rear_wheel_x_mm"]
    o["wheelbase_min_mm"] = 1e3 * float((wb[prof, :2, 0].min(axis=1) - wb[prof, 2:, 0].max(axis=1)).min())
    # same-side front-rear wheel centre distance
    d = np.minimum(np.linalg.norm(wb[:, 0] - wb[:, 2], axis=1), np.linalg.norm(wb[:, 1] - wb[:, 3], axis=1))
    o["same_side_wheel_dist_min_mm"] = 1e3 * float(d[prof].min())
    jp = ts["jpos"]
    for nm, cols in (("hip", HIP), ("thigh", THIGH), ("calf", CALF)):
        marg = np.minimum(jp[prof][:, cols] - JRANGE[cols, 0], JRANGE[cols, 1] - jp[prof][:, cols])
        o[f"{nm}_limit_margin_min"] = float(marg.min())
    o["hip_abs_p95_rad"] = float(np.percentile(np.abs(jp[st][:, HIP]), 95))
    o["height_p95_p5_mm"] = 1e3 * float(np.percentile(ts["height"][st], 95) - np.percentile(ts["height"][st], 5))
    o["roll_abs_p95_deg"] = float(np.degrees(np.percentile(np.abs(ts["roll"][st]), 95)))
    o["pitch_abs_p95_deg"] = float(np.degrees(np.percentile(np.abs(ts["pitch"][st]), 95)))
    o["foot_force_p95_N"] = float(np.percentile(ts["grf_foot_max"][st], 95))
    o["track_front_p5_mm"] = 1e3 * float(np.percentile((wb[st, 0, 1] - wb[st, 1, 1]), 5))
    o["track_rear_p5_mm"] = 1e3 * float(np.percentile((wb[st, 2, 1] - wb[st, 3, 1]), 5))
    o["front_wheel_ahead_hip_worst_mm"] = 1e3 * float((wb[st, :2, 0] - hb[st, :2, 0]).mean(axis=0).min())
    o["hip_abs_mean_rad"] = float(np.abs(jp[st][:, HIP]).mean())
    o["hip_abs_max_rad"] = float(np.abs(jp[prof][:, HIP]).max())
    # outward spread: FL/RL hips positive = outward (left legs), FR/RR negative = outward
    sgn = np.array([1, -1, 1, -1])
    o["hip_outward_mean_rad"] = float((jp[st][:, HIP] * sgn).mean())
    for nm, cols in (("thigh_f", [1, 5]), ("thigh_r", [9, 13]), ("calf_f", [2, 6]), ("calf_r", [10, 14])):
        o[f"{nm}_mean"] = float(jp[st][:, cols].mean())
        o[f"{nm}_range"] = float((jp[st][:, cols].max(axis=0) - jp[st][:, cols].min(axis=0)).mean())
    # knee height above the track plane (world z; only meaningful on flat ground)
    kz = ts["knee_z"]
    o["knee_front_min_m"] = float(kz[prof, :2].min())
    o["knee_rear_min_m"] = float(kz[prof, 2:].min())
    o["knee_front_mean_m"] = float(kz[st, :2].mean())
    o["knee_rear_mean_m"] = float(kz[st, 2:].mean())
    h = ts["height"]
    o["height_std_mm"] = 1e3 * float(h[st].std())
    o["height_range_mm"] = 1e3 * float(h[prof].max() - h[prof].min())
    o["pitch_std_deg"] = float(np.degrees(ts["pitch"][st].std()))
    o["roll_std_deg"] = float(np.degrees(ts["roll"][st].std()))
    # launch: most nose-down / nose-up pitch in the first 2 s after the command (pitch + = nose down)
    first = prof & (tp < 2.0)
    if first.sum() > 3:
        o["launch_pitch_max_deg"] = float(np.degrees(ts["pitch"][first].max()))
        o["launch_pitch_min_deg"] = float(np.degrees(ts["pitch"][first].min()))
        o["launch_height_min_m"] = float(h[first].min())
    dt = float(np.median(np.diff(t))) if len(t) > 2 else 0.02
    # smoothness
    jv = ts["jvel"]
    legs = HIP + THIGH + CALF
    o["leg_vel_rms"] = float(np.sqrt((jv[st][:, legs] ** 2).mean()))
    acc = np.diff(jv[:, legs], axis=0) / dt
    o["leg_acc_rms"] = float(np.sqrt((acc[st[1:]] ** 2).mean()))
    az = np.diff(ts["pz"], n=2) / dt ** 2
    o["base_az_rms"] = float(np.sqrt((az[st[2:]] ** 2).mean()))
    o["base_rollrate_rms"] = float(np.sqrt(((np.diff(ts["roll"]) / dt)[st[1:]] ** 2).mean()))
    o["base_pitchrate_rms"] = float(np.sqrt(((np.diff(ts["pitch"]) / dt)[st[1:]] ** 2).mean()))
    a = ts["actions"]
    o["act_rate_leg"] = float(np.abs(np.diff(a[:, legs], axis=0))[st[1:]].mean())
    o["act_rate_wheel"] = float(np.abs(np.diff(a[:, WHEEL], axis=0))[st[1:]].mean())
    o["wheel_air_frac"] = float(ts["wheel_air"][st].mean())
    o["all_wheels_ground_frac"] = float((ts["wheel_air"][st] < 0.5).all(axis=1).mean())
    # motors
    util, sat, tm = ts["util_j"], ts["sat_j"], ts["taumax_j"]
    for nm, cols in FAM.items():
        o[f"{nm}_sat_frac"] = float(sat[st][:, cols].mean())
        o[f"{nm}_sat_any_frac"] = float((sat[st][:, cols] > 0).any(axis=1).mean())
        o[f"{nm}_util95_frac"] = float((util[st][:, cols] >= 0.95).mean())
        o[f"{nm}_tau_rms"] = float(np.sqrt((ts["tau"][st][:, cols] ** 2).mean()))
        o[f"{nm}_tau_rms_frac_peak"] = o[f"{nm}_tau_rms"] / PEAK[nm]
        o[f"{nm}_tau_over50_frac"] = float((tm[st][:, cols] > 0.5 * PEAK[nm]).mean())
        o[f"{nm}_tau_peak"] = float(tm[prof][:, cols].max())
        o[f"{nm}_speed_peak"] = float(np.abs(jv[prof][:, cols]).max())
        # motor envelope (dhav1w_constants.py / README s5): zero-torque speed and the speed where the plateau ends
        zero = {"hip": 24.3, "thigh": 24.3, "calf": 12.15, "wheel": 45.0}[nm]
        corner = {"hip": 9.94, "thigh": 9.94, "calf": 4.97, "wheel": 40.0}[nm]  # wheel: free-spin speed
        plateau = {"hip": 38.71, "thigh": 38.71, "calf": 77.42, "wheel": 14.0}[nm]
        sp = np.abs(jv[st][:, cols])
        o[f"{nm}_speed_peak_frac_zero"] = float(np.abs(jv[prof][:, cols]).max() / zero)
        o[f"{nm}_over_zero_speed_frac"] = float((sp > zero).any(axis=1).mean())
        o[f"{nm}_over_corner_speed_frac"] = float((sp > corner).any(axis=1).mean())
        o[f"{nm}_tau_p95_frac_plateau"] = float(np.percentile(tm[st][:, cols], 95) / plateau)
        o[f"{nm}_tau_peak_frac_plateau"] = float(tm[prof][:, cols].max() / plateau)
        o[f"{nm}_speed_p99"] = float(np.percentile(np.abs(jv[st][:, cols]), 99))
    o["wheel_speed_mean"] = float(np.abs(jv[st][:, WHEEL]).mean())
    o["wheel_over40_frac"] = float((np.abs(jv[prof][:, WHEEL]) > 40).any(axis=1).mean())
    o["knee_speed_over_12p15_frac"] = float((np.abs(jv[prof][:, CALF]) > 12.15).any(axis=1).mean())
    o["speed_ss_std"] = float(ts["vx"][st].std())
    o["wz_ss_std"] = float(ts["wz"][st].std())
    return o


def main():
    rows = []
    for mj in sorted(RUNS.glob("*/*/metrics.json")):
        rep = json.loads(mj.read_text())
        m = rep.get("metrics", {})
        row = {"group": mj.parent.parent.name, "case": mj.parent.name}
        row.update({k: m.get(k) for k in KEEP})
        row["mass_total"] = rep["meta"]["mass_total_kg"]
        a = rep["meta"]["args"]
        row["settle_s"] = a.get("settle_s", 1.0)
        ts_path = mj.parent / "timeseries.npz"
        if ts_path.exists() and "run_time_s" in m:
            try:
                ts = np.load(ts_path)
                row.update(extra(ts, settle=row["settle_s"]))
            except Exception as e:  # noqa: BLE001
                row["extra_error"] = repr(e)
        bad = []
        if m.get("fell"):
            bad.append(f"fell:{m.get('fall_cause')}")
        if not m.get("completed"):
            bad.append(f"incomplete:{m.get('end_reason')}")
        if m.get("self_collision"):
            bad.append("self_collision")
        row["fail"] = ";".join(bad)
        row["passed"] = not bad
        row["self_pairs"] = ";".join(f"{k}={v}" for k, v in (rep.get("contacts", {}).get("self_pairs") or {}).items())
        row["body_geoms"] = ";".join(f"{k}={v}" for k, v in (rep.get("contacts", {}).get("body_geoms") or {}).items())
        row["pushes"] = json.dumps(rep.get("pushes", []))
        row["segments"] = json.dumps(rep.get("segments", []))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "all_runs.csv", index=False)
    print(f"{len(df)} runs -> {HERE / 'all_runs.csv'}")
    g = df.groupby("group")["passed"].agg(["sum", "count"])
    print(g)


if __name__ == "__main__":
    main()

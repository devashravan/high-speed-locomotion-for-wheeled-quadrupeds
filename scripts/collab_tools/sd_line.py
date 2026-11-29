"""One line per stride_diag result: the gait and launch numbers that matter for Phase4-Gait.
Usage: python sd_line.py <diag_dir> [...]   (dirs written by teammate A's scripts/stride_diag_dhav1w.py --only dash)"""
import json
import os
import sys

print(f"{'label':22s} | 100m s | vx    | stance/air ms | strides/s | flight share, longest ms | bounce | "
      f"axle x TD/LO cm | pitch mean, launch max | t to 3 / 5 m/s | rear calf past stop | peak wheel N")
for d in sys.argv[1:]:
    try:
        J = json.load(open(os.path.join(d, "diag.json")))
    except Exception as e:
        print(f"{os.path.basename(d):22s} | no diag ({e})")
        continue
    D = J.get("dash", {})
    g = D.get("gait", {})
    cg = g.get("contact_gait", {})
    L = D.get("launch", {})
    b = D.get("budget", D.get("stance_budget", {})) or {}

    def f(x, fmt="{:.2f}"):
        return fmt.format(x) if isinstance(x, (int, float)) else "  -"
    td = b.get("axle_x_td", g.get("axle_x_td"))
    lo = b.get("axle_x_lo", g.get("axle_x_lo"))
    print(f"{J.get('label', os.path.basename(d)):22s} | {f(D.get('finish_s'))} | {f(g.get('vx_mean'))} | "
          f"{f(cg.get('contact_ms_p50'), '{:.0f}'):>4s} / {f(cg.get('air_ms_p50'), '{:.0f}'):>4s}   | "
          f"{f(cg.get('strides_per_s'))}      | {f(cg.get('flight_share'))}, {f((cg.get('longest_flight_s') or 0) * 1e3, '{:.0f}'):>4s}"
          f"               | {f(cg.get('bounce_share', g.get('bounce_share')))}   | "
          f"{f((td or 0) * 100, '{:+.1f}') if td is not None else '  -'} / {f((lo or 0) * 100, '{:+.1f}') if lo is not None else '  -'}"
          f"   | {f(g.get('pitch_mean_deg'), '{:+.1f}')}, {f(D.get('pitch_max_deg'), '{:.1f}')}"
          f"          | {f(L.get('t_to_3'))} / {f(L.get('t_to_5'))}    | {f(g.get('rear_calf_past_stop_share'))}"
          f"                | {f(g.get('fn_peak_n', g.get('grf_peak_n')), '{:.0f}')}")

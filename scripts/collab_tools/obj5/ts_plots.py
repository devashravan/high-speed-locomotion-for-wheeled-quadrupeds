"""Torque study of m36b @6997 vs action delay (5 Dec). Reads physics-rate logs rt_runs/m36b_6997/subon_w34_l<L>_s<S>/
(sub.npz: applied torque, instantaneous limits, joint speed, contact forces; metrics.json; timeseries.npz) for
L in 0 / 5 / 10 / 15 / 20 ms, seeds 1-2 (command 7 = deploy max, W 34, measured leg curve, mirrored braking).
Window = the dash (command step -> 100 m). "At limit" = applied torque >= 95 % of the signed instantaneous limit
(the team lead's rule metric, same as rt_rules.py). Writes PNGs + summary.csv to <out dir>.
Usage: python ts_plots.py <out dir>"""
import json, os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"D:\inter iit\collab\obj5\rt_runs\m36b_6997"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
LATS, SEEDS = [0, 5, 10, 15, 20], [1, 2]
SEQ = {0: "#84b9f3", 5: "#519ced", 10: "#257de0", 15: "#1b64be", 20: "#0e3d7e"}   # ordinal blue, light -> dark
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
JN = ["hip", "thigh", "knee", "wheel"]
GROUPS = [("Front hip", [0, 4]), ("Front thigh", [1, 5]), ("Front knee", [2, 6]), ("Front wheel", [3, 7]),
          ("Rear hip", [8, 12]), ("Rear thigh", [9, 13]), ("Rear knee", [10, 14]), ("Rear wheel", [11, 15])]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def load(L, S):
    d = os.path.join(BASE, f"subon_w34_l{L}_s{S}")
    z = np.load(os.path.join(d, "sub.npz"), allow_pickle=True)
    import glob
    ts = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
    m = json.load(open(glob.glob(os.path.join(d, "**", "metrics.json"), recursive=True)[0]))["metrics"]
    t0 = float(ts["t"][np.argmax(ts["cmd_vx"] > 0.1)])
    w = z["t"] >= t0
    t = z["t"][w]; dt = float(np.median(np.diff(t)))
    k = max(1, int(round(0.025 / dt)))
    con = np.stack([np.convolve(z["F"][w][:, i, 2], np.ones(k) / k, mode="same") for i in range(4)], 1) > 20.0
    return dict(t=t - t[0], tau=z["tau"][w], lo=z["tau_lo"][w], hi=z["tau_hi"][w], dq=z["dq"][w], con=con,
                vx=z["base_v"][w][:, 0], peak=m.get("vx_peak"), t100=m.get("dash_time_s"), gap=m.get("wheel_gap_min_mm"),
                fell=m.get("fell"))


def at_limit(r):
    tau, lo, hi = r["tau"], r["lo"], r["hi"]
    return ((tau >= 0.95 * hi) & (tau > 0.5)) | ((tau <= 0.95 * lo) & (tau < -0.5))


R = {(L, S): load(L, S) for L in LATS for S in SEEDS
     if os.path.exists(os.path.join(BASE, f"subon_w34_l{L}_s{S}", "sub.npz"))}
lats = sorted({L for L, _ in R})
print("runs:", sorted(R))

# ---- per-joint stats -------------------------------------------------------------------------------------------
rows = []
stat = {}
for L in lats:
    rs = [R[(L, S)] for S in SEEDS if (L, S) in R]
    sat = np.concatenate([at_limit(r) for r in rs]); tau = np.concatenate([r["tau"] for r in rs])
    dq = np.concatenate([r["dq"] for r in rs]); con = np.concatenate([r["con"] for r in rs])
    st = {}
    for name, cols in GROUPS:
        legs = [c // 4 for c in cols]
        s = np.concatenate([sat[:, c] for c in cols]); ta = np.concatenate([tau[:, c] for c in cols])
        sp = np.concatenate([dq[:, c] for c in cols]); stc = np.concatenate([con[:, lg] for lg in legs])
        st[name] = dict(share=100 * s.mean(), share_stance=100 * (s & stc).mean(), share_swing=100 * (s & ~stc).mean(),
                        rms=float(np.sqrt(np.mean(ta ** 2))), p99=float(np.percentile(np.abs(ta), 99)),
                        peak=float(np.abs(ta).max()), dq99=float(np.percentile(np.abs(sp), 99)))
        rows.append(dict(latency_ms=L, joint=name, **{k: round(v, 3) for k, v in st[name].items()}))
    stat[L] = dict(st=st, peak=np.mean([r["peak"] for r in rs]), t100=np.mean([r["t100"] for r in rs]),
                   gap=min(r["gap"] for r in rs), n=len(rs), fell=sum(bool(r["fell"]) for r in rs))
with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def bars(key, ylabel, title, fname, rule=None):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    n = len(lats); bw = 0.8 / n
    x = np.arange(len(GROUPS))
    for i, L in enumerate(lats):
        v = [stat[L]["st"][g][key] for g, _ in GROUPS]
        ax.bar(x - 0.4 + bw * (i + 0.5), v, bw - 0.02, color=SEQ[L], label=f"{L} ms", zorder=3)
    if rule is not None:
        ax.axhline(rule, color=INK2, lw=1.2, ls="--", zorder=4)
        ax.text(len(GROUPS) - 0.45, rule + 0.8, f"rule {rule:.0f} %", color=INK2, ha="right", va="bottom", fontsize=9)
    ax.set_xticks(x, [g for g, _ in GROUPS])
    ax.set_ylabel(ylabel); ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.legend(title="action delay", ncol=len(lats), loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9,
              title_fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=34)
    fig.savefig(os.path.join(OUT, fname)); plt.close(fig)


bars("share", "share of the dash at >= 95 % of the torque limit [%]",
     "m36b @6997, 100 m dash at command 7 (W 34): time at the torque limit per joint vs action delay",
     "1_time_at_limit_vs_delay.png", rule=35)
bars("rms", "RMS torque [N m]", "RMS torque per joint vs action delay (dash window)", "3_rms_torque_vs_delay.png")
bars("p99", "99th percentile |torque| [N m]", "99th-percentile |torque| per joint vs action delay",
     "4_p99_torque_vs_delay.png")

# ---- stance / swing split of the limit time for the busiest joints ----------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, g in zip(axs, ["Front thigh", "Front knee", "Rear knee", "Rear wheel"]):
    for key, col, lab in (("share_stance", "#257de0", "in stance"), ("share_swing", "#f47230", "in swing")):
        ax.plot(lats, [stat[L]["st"][g][key] for L in lats], "-o", color=col, lw=2, ms=6, label=lab)
    ax.set_title(g, loc="left", fontsize=10, color=INK); ax.set_xticks(lats); ax.set_xlabel("action delay [ms]")
axs[0].set_ylabel("share of dash at >= 95 % limit [%]")
axs[0].legend(loc="upper left", fontsize=9)
fig.suptitle("Where the limit time is spent: stance (push) vs swing (leg return)", x=0.01, ha="left", fontsize=11)
fig.savefig(os.path.join(OUT, "2_limit_time_stance_vs_swing.png")); plt.close(fig)

# ---- torque-speed operating points vs the motor envelope, 0 vs 20 ms --------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
for row, side, base in ((0, "Front", 0), (1, "Rear", 8)):
    for col, (j, name) in enumerate(((1, "thigh"), (2, "knee"), (3, "wheel"))):
        ax = axs[row, col]
        for L, colr, lab in ((lats[0], "#257de0", f"{lats[0]} ms"), (lats[-1], "#f47230", f"{lats[-1]} ms")):
            r = R.get((L, 1)) or R.get((L, 2))
            cols = [base + j, base + 4 + j]
            dq = np.concatenate([r["dq"][:, c] for c in cols]); ta = np.concatenate([r["tau"][:, c] for c in cols])
            idx = np.arange(0, len(dq), 20)
            ax.scatter(dq[idx], ta[idx], s=2, alpha=0.25, color=colr, label=lab, rasterized=True)
        r = R.get((lats[0], 1))
        dq = np.concatenate([r["dq"][:, c] for c in (base + j, base + 4 + j)])
        hi = np.concatenate([r["hi"][:, c] for c in (base + j, base + 4 + j)])
        lo = np.concatenate([r["lo"][:, c] for c in (base + j, base + 4 + j)])
        o = np.argsort(dq)
        ax.plot(dq[o][::50], hi[o][::50], color=INK, lw=1.2, label="torque limit")
        ax.plot(dq[o][::50], lo[o][::50], color=INK, lw=1.2)
        ax.set_title(f"{side} {name}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("joint speed [rad/s]"); ax.set_ylabel("applied torque [N m]")
fig.suptitle("Operating points on the motor torque-speed envelope (seed 1, every 20th physics step), 0 vs 20 ms delay",
             x=0.01, ha="left", fontsize=11)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=3, fontsize=9, markerscale=4)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(OUT, "5_torque_speed_envelope_0_vs_20ms.png")); plt.close(fig)

# ---- rear knee time series in the sprint ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for ax, L in zip(axs, (lats[0], lats[-1])):
    r = R.get((L, 1)) or R.get((L, 2))
    m = (r["t"] >= 8.0) & (r["t"] < 9.0)
    c = 10
    ax.fill_between(r["t"][m], r["lo"][m, c], r["hi"][m, c], color="#e8f1fd", lw=0, label="available torque")
    ax.plot(r["t"][m], r["tau"][m, c], color="#1b64be", lw=1.5, label="applied torque (rear-left knee)")
    s = at_limit(r)[m, c]
    ax.scatter(r["t"][m][s][::10], r["tau"][m][s, c][::10], s=8, color="#ec4647", zorder=5, label=">= 95 % of limit")
    st = r["con"][m, 2]
    ax.fill_between(r["t"][m], -90, -85, where=st, color="#9e9e9e", lw=0, label="wheel on ground")
    ax.set_ylim(-92, 92); ax.set_ylabel("torque [N m]")
    ax.set_title(f"{L} ms action delay", loc="left", fontsize=10, color=INK)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.02))
axs[1].set_xlabel("time since the command step [s]")
fig.suptitle("Rear knee in the sprint: when it hits its limit (1 s window)", x=0.01, ha="left", fontsize=11)
fig.savefig(os.path.join(OUT, "6_rear_knee_timeseries.png")); plt.close(fig)

# ---- joint speed vs no-load ----------------------------------------------------------------------------------------
bars("dq99", "99th percentile |joint speed| [rad/s]",
     "Joint speed per joint vs action delay (leg no-load: hip / thigh 24.3, knee 12.2 rad/s; wheel W 34)",
     "7_joint_speed_vs_delay.png")

# ---- speed and gap vs delay (three separate panels, one axis each) ---------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, key, lab in zip(axs, ("peak", "t100", "gap"), ("peak speed [m/s]", "100 m time [s]", "same-side wheel gap min [mm]")):
    ax.plot(lats, [stat[L][key] for L in lats], "-o", color="#257de0", lw=2, ms=7)
    for L in lats:
        ax.annotate(f"{stat[L][key]:.2f}" if key != "gap" else f"{stat[L][key]:.0f}", (L, stat[L][key]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=INK2)
    ax.set_xticks(lats); ax.set_xlabel("action delay [ms]"); ax.set_title(lab, loc="left", fontsize=10, color=INK)
fig.suptitle("Speed and wheel clearance vs action delay (mean of seeds; gap = worst seed)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "8_speed_gap_vs_delay.png")); plt.close(fig)

print("wrote", sorted(os.listdir(OUT)))
for L in lats:
    s = stat[L]
    worst = max(s["st"].items(), key=lambda kv: kv[1]["share"])
    print(f"{L:2d} ms: peak {s['peak']:.2f} t100 {s['t100']:.2f} gap {s['gap']:.0f} falls {s['fell']}/{s['n']} | "
          + " ".join(f"{g} {s['st'][g]['share']:.0f}" for g, _ in GROUPS) + f" | worst {worst[0]}")

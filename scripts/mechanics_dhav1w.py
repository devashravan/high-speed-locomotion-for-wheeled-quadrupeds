"""Gait mechanics of one DHAV-1W policy: footfall chart, energy breakdown, hip
joints in stance, and a push battery for nosedives, in MuJoCo through
``eval_scenario_dhav1w.py``.

    python scripts/mechanics_dhav1w.py --policy logs/.../model_300_jit.pt --label a4_300 --v 5.7
    python scripts/mechanics_dhav1w.py --policy ... --label a4_300 --v 5.7 --push-battery
    python scripts/mechanics_dhav1w.py --policy ... --label a4_300_pl10 --v 4.5 \\
        --scenario-args "--payload-kg 10 --latency-ms 10 --terrain uneven"

Every rollout is a normal ``eval_scenario_dhav1w.py`` run (same policy loader,
observation builder, DC-motor clip from ``deploy.yaml``, PD gains, pushes,
terrain and sim-to-real options; ``--scenario-args`` passes any of its flags
through), with a hook on ``mujoco.mj_step`` that logs, every ``--every``
physics steps: base pose and velocity, each wheel's ground contact and normal
force, and the 16 joints' position, speed and applied torque
(``qfrc_actuator``), in the policy joint order.

Run (one constant forward command ``--v`` from standing, ``--duration`` s):
  * ``footfall.png``: per wheel, a bar while it is on the ground; grey bands
    where no wheel is down; red bands while a push acts; speed and nose
    height underneath. Summary: duty per wheel, no-wheel-down share, stride
    rate (touchdowns after > 40 ms of air), bounce share (10-40 ms of air, as
    the leaderboard), chatter share (< 10 ms), and the
    contact correlations that tell the gait apart: diagonal pairs (FL-RR,
    FR-RL; high = trot), front / rear pairs (FL-FR, RL-RR; high = bound or
    gallop) and same-side pairs (FL-RL, FR-RR; high = pace).
  * ``energy.png``: positive and negative mechanical work per joint group
    (hip, thigh, calf, wheel), front and rear, in J per metre travelled over
    the steady window, and the cost of transport split by group
    (positive work / (m g distance)).
  * ``hip_stance.png``: each hip (abduction) joint's angle against its
    default with stance shaded, and per stance its mean angle and its change
    from touchdown to lift-off. Summary per leg: stance mean and spread,
    in-stance change, swing mean, and the drift of the stance mean over the
    run (a hip walking outward or inward).

Push battery (``--push-battery``): one push per rollout (``--push-force`` N for
0.1 s), in every ``--push-dirs`` direction (body frame: front, back, left,
right) at ``--push-phases`` instants spread over one stride after
``--push-at`` s, i.e. at different points of the gait cycle. Per rollout: fall,
the nose drop (front hips' height minus rear hips', lowest value minus its
pre-push mean; negative = nose down), peak pitch and roll change, the front
hips' lowest height, the speed lost and the time to recover 90 % of the
pre-push speed. ``push_battery.png``: nose drop and speed loss by direction
and phase, and the nose-height traces per direction.

Writes ``analysis/mechanics/<label>/`` (``summary.json``, the figures, and
each rollout's eval_scenario output under ``runs/``).
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import eval_scenario_dhav1w as es  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

LEGS = ("FL", "FR", "RL", "RR")
GROUPS = ("hip", "thigh", "calf", "wheel")
JOINTS = list(drv.POLICY_JOINT_NAMES)
MASS_KG = 22.914
G = 9.81
CONTACT_N = 10.0  # N, as the training contact sensor
BOUNCE_AIR_S = (0.010, 0.040)  # s, as the leaderboard: a re-touch, not a stride


def _col(leg: str, group: str) -> int:
    return JOINTS.index(f"{leg}_{group}_joint")


# --------------------------------------------------------------------------- #
# Physics-rate recorder
# --------------------------------------------------------------------------- #
class Recorder:
    """Every ``every`` physics steps: t, base (x, y, z, yaw, pitch, roll),
    forward speed along the heading, front / rear hip heights, push active,
    per wheel contact (0/1) and normal force, and q, dq, tau of the 16
    joints in the policy order."""

    def __init__(self, every: int):
        self.every = max(int(every), 1)
        self.model = None
        self.rows: list[np.ndarray] = []
        self._k = 0

    def _bind(self, model):
        self.model = model
        n = lambda t, s: mujoco.mj_name2id(model, t, s)  # noqa: E731
        self.base = n(mujoco.mjtObj.mjOBJ_BODY, "base")
        self.hips = [n(mujoco.mjtObj.mjOBJ_BODY, f"{leg}_thigh_link") for leg in LEGS]
        jid = [n(mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
        self.qadr = np.array([int(model.jnt_qposadr[j]) for j in jid])
        self.dadr = np.array([int(model.jnt_dofadr[j]) for j in jid])
        self.geom_to_wheel = {n(mujoco.mjtObj.mjOBJ_GEOM, g): i for i, g in enumerate(drv.FOOT_GEOM_NAMES)}
        self.force6 = np.zeros(6)
        self.rows, self._k = [], 0

    def __call__(self, model, data):
        if model is not self.model:
            self._bind(model)
        self._k += 1
        if self._k % self.every:
            return
        q = data.xquat[self.base]
        w, x, y, z = q
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, self.base, vel, 0)
        vx = vel[3] * np.cos(yaw) + vel[4] * np.sin(yaw)
        hz = data.xpos[self.hips, 2]
        con = np.zeros(4)
        fn = np.zeros(4)
        for c in range(data.ncon):
            ct = data.contact[c]
            for g, other in ((ct.geom1, ct.geom2), (ct.geom2, ct.geom1)):
                i = self.geom_to_wheel.get(int(g))
                if i is not None and model.geom_bodyid[other] == 0:
                    mujoco.mj_contactForce(model, data, c, self.force6)
                    fn[i] += abs(self.force6[0])
        con[:] = fn > CONTACT_N
        push = float(np.any(data.xfrc_applied[self.base, :3] != 0.0))
        self.rows.append(np.concatenate((
            [data.time, data.xpos[self.base, 0], data.xpos[self.base, 1], data.xpos[self.base, 2],
             yaw, pitch, roll, vx, hz[:2].mean(), hz[2:].mean(), push],
            con, fn, data.qpos[self.qadr], data.qvel[self.dadr], data.qfrc_actuator[self.dadr])))

    def frame(self) -> dict:
        a = np.asarray(self.rows)
        nj = len(JOINTS)
        o = 11
        return {
            "t": a[:, 0], "x": a[:, 1], "y": a[:, 2], "z": a[:, 3], "yaw": a[:, 4], "pitch": a[:, 5],
            "roll": a[:, 6], "vx": a[:, 7], "hz_front": a[:, 8], "hz_rear": a[:, 9], "push": a[:, 10] > 0,
            "con": a[:, o:o + 4] > 0, "fn": a[:, o + 4:o + 8],
            "q": a[:, o + 8:o + 8 + nj], "dq": a[:, o + 8 + nj:o + 8 + 2 * nj],
            "tau": a[:, o + 8 + 2 * nj:o + 8 + 3 * nj],
        }


class _MujocoProxy:
    def __init__(self, rec: Recorder):
        self._rec = rec

    def __getattr__(self, name):
        return getattr(mujoco, name)

    def mj_step(self, model, data, *a, **k):
        mujoco.mj_step(model, data, *a, **k)
        self._rec(model, data)


def rollout(rec: Recorder, policy: str, out: Path, v: float, duration: float, extra: list[str],
            settle: float = 1.0) -> tuple[dict, dict]:
    """One eval_scenario rollout with the recorder hooked in; returns (frame, metrics)."""
    rec.model = None
    argv = ["eval_scenario_dhav1w.py", "--policy", policy, "--cmd-vel", f"{v:g}", "0", "0",
            "--duration", f"{duration:g}", "--settle-s", f"{settle:g}", "--no-plot", "--out", str(out)] + extra
    saved, sys.argv = sys.argv, argv
    try:
        es.main()
    finally:
        sys.argv = saved
    F = rec.frame()
    F["t"] = F["t"] - settle  # 0 = command start, as eval_scenario's times
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    return F, metrics


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of True runs."""
    m = np.concatenate(([False], mask, [False])).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def footfall_stats(F: dict, win: np.ndarray) -> dict:
    t, con = F["t"], F["con"]
    dt = float(np.median(np.diff(t)))
    c = con[win]
    out = {"duty": {leg: float(c[:, i].mean()) for i, leg in enumerate(LEGS)},
           "no_wheel_down": float((c.sum(1) == 0).mean()),
           "all_wheels_down": float((c.sum(1) == 4).mean()),
           "mean_wheels_down": float(c.sum(1).mean())}
    secs = win.sum() * dt
    td, bounces, chatter, strides = 0, 0, 0, 0
    for i in range(4):
        st = _runs(c[:, i])
        td += max(len(st) - 1, 0)
        for k in range(1, len(st)):
            air = (st[k][0] - st[k - 1][1]) * dt
            if air < BOUNCE_AIR_S[0]:
                chatter += 1
            elif air <= BOUNCE_AIR_S[1]:
                bounces += 1
            else:
                strides += 1
    out["touchdowns_per_wheel_s"] = td / 4 / max(secs, 1e-6)
    out["strides_per_s"] = strides / 4 / max(secs, 1e-6)  # touchdowns after > 40 ms of air
    out["bounce_share"] = bounces / max(td, 1)  # 10-40 ms of air, as the leaderboard
    out["chatter_share"] = chatter / max(td, 1)  # < 10 ms of air
    cf = c.astype(float)

    def corr(a, b):
        x, y = cf[:, a], cf[:, b]
        if x.std() < 1e-9 or y.std() < 1e-9:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    out["corr"] = {"diagonal (trot)": np.nanmean([corr(0, 3), corr(1, 2)]),
                   "front/rear pairs (bound, gallop)": np.nanmean([corr(0, 1), corr(2, 3)]),
                   "same side (pace)": np.nanmean([corr(0, 2), corr(1, 3)])}
    out["corr"] = {k: float(v) for k, v in out["corr"].items()}
    return out


def energy_stats(F: dict, win: np.ndarray) -> dict:
    dt = float(np.median(np.diff(F["t"])))
    p = F["tau"][win] * F["dq"][win]
    dist = max(float(np.hypot(np.diff(F["x"][win]), np.diff(F["y"][win])).sum()), 1e-6)
    out = {"distance_m": dist, "groups": {}}
    tot_pos = 0.0
    for g in GROUPS:
        res = {}
        for end, legs in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
            cols = [_col(leg, g) for leg in legs]
            pp = p[:, cols]
            res[end] = {"pos_J_per_m": float(np.clip(pp, 0, None).sum() * dt / dist),
                        "neg_J_per_m": float(np.clip(pp, None, 0).sum() * dt / dist)}
        pos = res["front"]["pos_J_per_m"] + res["rear"]["pos_J_per_m"]
        res["cot_share"] = pos / (MASS_KG * G)
        tot_pos += pos
        out["groups"][g] = res
    out["cot_pos_work"] = tot_pos / (MASS_KG * G)
    return out


def hip_stats(F: dict, win: np.ndarray, default_q: np.ndarray) -> dict:
    t = F["t"]
    out = {}
    for i, leg in enumerate(LEGS):
        j = _col(leg, "hip")
        dq0 = F["q"][:, j] - default_q[j]
        stances = [(a, b) for a, b in _runs(F["con"][:, i]) if win[a] and b - a >= 3]
        means = np.array([dq0[a:b].mean() for a, b in stances]) if stances else np.array([np.nan])
        change = np.array([dq0[b - 1] - dq0[a] for a, b in stances]) if stances else np.array([np.nan])
        tmid = np.array([t[(a + b) // 2] for a, b in stances]) if stances else np.array([np.nan])
        swing = win & ~F["con"][:, i]
        drift = float(np.polyfit(tmid, means, 1)[0]) if len(stances) > 3 else float("nan")
        out[leg] = {"stance_mean_rad": float(np.nanmean(means)), "stance_mean_sd_rad": float(np.nanstd(means)),
                    "in_stance_change_rad": float(np.nanmean(change)),
                    "in_stance_change_absmax_rad": float(np.nanmax(np.abs(change))),
                    "swing_mean_rad": float(dq0[swing].mean()) if swing.any() else float("nan"),
                    "stance_drift_rad_per_s": drift, "n_stances": len(stances)}
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _bands(ax, t, mask, color, alpha, label=None):
    for k, (a, b) in enumerate(_runs(mask)):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=alpha, lw=0, label=label if k == 0 else None)


def plot_footfall(F: dict, path: Path, title: str, t0: float | None = None, t1: float | None = None):
    plt = _plt()
    t = F["t"]
    m = np.ones_like(t, bool)
    if t0 is not None:
        m &= t >= t0
    if t1 is not None:
        m &= t <= t1
    tt, con = t[m], F["con"][m]
    fig, axs = plt.subplots(3, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    ax = axs[0]
    _bands(ax, tt, con.sum(1) == 0, "0.6", 0.35, "no wheel down")
    _bands(ax, tt, F["push"][m], "red", 0.25, "push")
    colors = ("tab:blue", "tab:orange", "tab:green", "tab:purple")
    for i, leg in enumerate(LEGS):
        for a, b in _runs(con[:, i]):
            ax.barh(3 - i, tt[min(b, len(tt) - 1)] - tt[a], left=tt[a], height=0.6, color=colors[i])
    ax.set_yticks(range(4))
    ax.set_yticklabels(LEGS[::-1])
    ax.set_ylabel("wheel on ground")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title, fontsize=10)
    axs[1].plot(tt, F["vx"][m], lw=1)
    axs[1].set_ylabel("vx [m/s]")
    axs[2].plot(tt, (F["hz_front"] - F["hz_rear"])[m] * 100, lw=1, color="tab:red")
    axs[2].set_ylabel("nose height\nfront-rear hips [cm]")
    axs[2].set_xlabel("time since the command started [s]")
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_energy(E: dict, path: Path, title: str):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(GROUPS))
    for k, (end, off) in enumerate((("front", -0.18), ("rear", 0.18))):
        pos = [E["groups"][g][end]["pos_J_per_m"] for g in GROUPS]
        neg = [E["groups"][g][end]["neg_J_per_m"] for g in GROUPS]
        axs[0].bar(x + off, pos, 0.34, color=("tab:blue", "tab:green")[k], label=f"{end} +")
        axs[0].bar(x + off, neg, 0.34, color=("tab:blue", "tab:green")[k], alpha=0.45, label=f"{end} -")
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(GROUPS)
    axs[0].set_ylabel("mechanical work [J per m travelled]")
    axs[0].legend(fontsize=8)
    axs[0].set_title("positive (solid) / negative (light) work", fontsize=10)
    shares = [E["groups"][g]["cot_share"] for g in GROUPS]
    axs[1].bar(GROUPS, shares, color="tab:gray")
    for i, s in enumerate(shares):
        axs[1].text(i, s, f"{s:.3f}", ha="center", va="bottom", fontsize=9)
    axs[1].set_ylabel("cost of transport share  (pos. work / m g d)")
    axs[1].set_title(f"total CoT (positive work) {E['cot_pos_work']:.3f}", fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_hips(F: dict, H: dict, default_q: np.ndarray, path: Path, title: str, t0: float, t1: float):
    plt = _plt()
    t = F["t"]
    m = (t >= t0) & (t <= t1)
    fig, axs = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    for i, leg in enumerate(LEGS):
        ax = axs[i]
        j = _col(leg, "hip")
        d = (F["q"][:, j] - default_q[j]) * 180 / np.pi
        _bands(ax, t[m], F["con"][m, i], "tab:green", 0.15, "stance")
        _bands(ax, t[m], F["push"][m], "red", 0.25, "push")
        ax.plot(t[m], d[m], lw=1, color="k")
        h = H[leg]
        ax.set_ylabel(f"{leg} hip\n[deg from default]", fontsize=9)
        ax.set_title(f"{leg}: stance mean {np.degrees(h['stance_mean_rad']):+.2f} deg (sd {np.degrees(h['stance_mean_sd_rad']):.2f}),"
                     f" change in stance {np.degrees(h['in_stance_change_rad']):+.2f} deg,"
                     f" swing mean {np.degrees(h['swing_mean_rad']):+.2f} deg,"
                     f" drift {np.degrees(h['stance_drift_rad_per_s']):+.3f} deg/s", fontsize=9)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("time since the command started [s]")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Push battery
# --------------------------------------------------------------------------- #
def push_effect(F: dict, t_push: float, recover_frac: float = 0.9) -> dict:
    t = F["t"]
    nose = F["hz_front"] - F["hz_rear"]
    pre = (t >= t_push - 0.5) & (t < t_push)
    post = (t >= t_push) & (t <= t_push + 2.0)
    if not pre.any() or not post.any():
        return {}
    v0 = float(F["vx"][pre].mean())
    vmin = float(F["vx"][post].min())
    rec = np.flatnonzero(post & (t > t_push + 0.1) & (F["vx"] >= recover_frac * v0))
    return {
        "nose_drop_cm": float((nose[post].min() - nose[pre].mean()) * 100),
        "nose_rise_cm": float((nose[post].max() - nose[pre].mean()) * 100),
        "pitch_change_deg": float(np.degrees(np.abs(F["pitch"][post] - F["pitch"][pre].mean()).max())),
        "roll_change_deg": float(np.degrees(np.abs(F["roll"][post] - F["roll"][pre].mean()).max())),
        "front_hip_min_m": float(F["hz_front"][post].min()),
        "speed_before": v0,
        "speed_lost": v0 - vmin,
        "recover_s": float(t[rec[0]] - t_push) if rec.size else float("nan"),
    }


def plot_battery(results: list[dict], traces: dict, path: Path, title: str, dirs: list[str], phases: list[float]):
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for k, (key, lab) in enumerate((("nose_drop_cm", "nose drop [cm] (negative = nose down)"),
                                    ("speed_lost", "speed lost [m/s]"))):
        ax = axs[0][k]
        grid = np.full((len(dirs), len(phases)), np.nan)
        for r in results:
            if key in r:
                grid[dirs.index(r["dir"]), phases.index(r["phase_s"])] = r[key]
        im = ax.imshow(grid, aspect="auto", cmap="coolwarm_r" if key == "nose_drop_cm" else "viridis")
        for i in range(len(dirs)):
            for j in range(len(phases)):
                fell = any(r["dir"] == dirs[i] and r["phase_s"] == phases[j] and r["fell"] for r in results)
                txt = "FALL" if fell else (f"{grid[i, j]:.1f}" if np.isfinite(grid[i, j]) else "-")
                ax.text(j, i, txt, ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(phases)))
        ax.set_xticklabels([f"+{p * 1000:.0f} ms" for p in phases], fontsize=8)
        ax.set_yticks(range(len(dirs)))
        ax.set_yticklabels(dirs)
        ax.set_title(lab, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.04)
    for k, d in enumerate(dirs[:4]):
        ax = axs[1][0] if k < 2 else axs[1][1]
        for ph, (tt, nose) in traces.get(d, {}).items():
            ax.plot(tt, nose, lw=1, label=f"{d} +{ph * 1000:.0f} ms")
    for ax in axs[1]:
        ax.axvline(0, color="r", lw=0.8)
        ax.set_xlabel("time since the push [s]")
        ax.set_ylabel("nose height change [cm]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def _default_q(policy: str) -> np.ndarray:
    cfg = drv._resolve_deploy_cfg(policy, None)
    dj = cfg.get("default_joint_pos") or cfg.get("default_joint_positions")
    if isinstance(dj, dict):
        return np.array([float(dj.get(j, 0.0)) for j in JOINTS])
    if dj is not None and len(dj) == len(JOINTS):
        names = cfg.get("joint_names") or JOINTS
        by_name = dict(zip(names, (float(v) for v in dj)))
        return np.array([by_name[j] for j in JOINTS])
    raise KeyError("default joint positions not found in deploy.yaml")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--v", type=float, default=5.0, help="forward command [m/s]")
    ap.add_argument("--duration", type=float, default=12.0, help="seconds after the settle")
    ap.add_argument("--window-start", type=float, default=4.0, help="steady window starts here [s]")
    ap.add_argument("--plot-span", type=float, default=3.0, help="seconds of footfall / hip trace shown")
    ap.add_argument("--every", type=int, default=4, help="log every N physics steps")
    ap.add_argument("--scenario-args", default="", help="extra eval_scenario_dhav1w.py flags, quoted")
    ap.add_argument("--push-battery", action="store_true", help="run the push battery instead of one run")
    ap.add_argument("--push-dirs", nargs="+", default=["front", "back", "left", "right"], choices=es.SIDES)
    ap.add_argument("--push-phases", type=int, default=4, help="push instants over one stride")
    ap.add_argument("--push-at", type=float, default=5.0, help="first push instant [s after command]")
    ap.add_argument("--stride-s", type=float, default=0.25, help="stride period the phases span [s]")
    ap.add_argument("--push-force", type=float, default=250.0)
    ap.add_argument("--push-dur", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "mechanics" / args.label
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    extra = shlex.split(args.scenario_args)
    rec = Recorder(args.every)
    es.mujoco = _MujocoProxy(rec)
    default_q = _default_q(args.policy)
    summary = {"label": args.label, "policy": args.policy, "v": args.v, "scenario_args": args.scenario_args}

    if not args.push_battery:
        F, M = rollout(rec, args.policy, out_dir / "runs" / "run", args.v, args.duration, extra)
        win = F["t"] >= args.window_start
        if M["metrics"].get("fell"):
            win &= F["t"] <= (M["metrics"].get("fall_time_s") or F["t"][-1])
        S = {"fell": bool(M["metrics"].get("fell")), "fall_cause": M["metrics"].get("fall_cause"),
             "vx_mean_window": float(F["vx"][win].mean()),
             "footfall": footfall_stats(F, win), "energy": energy_stats(F, win),
             "hip": hip_stats(F, win, default_q)}
        summary["run"] = S
        t0 = args.window_start
        plot_footfall(F, out_dir / "footfall.png", f"{args.label}: cmd {args.v:g} m/s, footfall", t0, t0 + args.plot_span)
        plot_footfall(F, out_dir / "footfall_full.png", f"{args.label}: cmd {args.v:g} m/s, whole run")
        plot_energy(S["energy"], out_dir / "energy.png", f"{args.label}: cmd {args.v:g} m/s, steady window from {t0:g} s")
        plot_hips(F, S["hip"], default_q, out_dir / "hip_stance.png", f"{args.label}: hip joints in stance", t0, t0 + args.plot_span)
        ff, en = S["footfall"], S["energy"]
        print(f"[mech] {args.label} v{args.v:g}: vx {S['vx_mean_window']:.2f}  strides/s {ff['strides_per_s']:.2f}  "
              f"bounce {ff['bounce_share']:.2f}  chatter {ff['chatter_share']:.2f}  no-wheel-down {ff['no_wheel_down']:.2f}  "
              f"corr diag/pairs/side {ff['corr']['diagonal (trot)']:.2f}/"
              f"{ff['corr']['front/rear pairs (bound, gallop)']:.2f}/{ff['corr']['same side (pace)']:.2f}  "
              f"CoT(pos) {en['cot_pos_work']:.3f} = " + " + ".join(
                  f"{g} {en['groups'][g]['cot_share']:.3f}" for g in GROUPS))
        for leg in LEGS:
            h = S["hip"][leg]
            print(f"       hip {leg}: stance mean {np.degrees(h['stance_mean_rad']):+.2f} deg, sd "
                  f"{np.degrees(h['stance_mean_sd_rad']):.2f}, change in stance "
                  f"{np.degrees(h['in_stance_change_rad']):+.2f} deg, drift "
                  f"{np.degrees(h['stance_drift_rad_per_s']):+.3f} deg/s")
    else:
        phases = [round(k * args.stride_s / args.push_phases, 4) for k in range(args.push_phases)]
        results, traces = [], {}
        for d in args.push_dirs:
            for ph in phases:
                t_push = args.push_at + ph
                key = f"{d}_{int(round(ph * 1000))}ms"
                push_args = ["--push-force", f"{args.push_force:g}", "--push-dur", f"{args.push_dur:g}",
                             "--push-times", f"{t_push:g}", "--push-side", d]
                dur = max(args.duration, t_push + 3.0)
                F, M = rollout(rec, args.policy, out_dir / "runs" / key, args.v, dur, push_args + extra)
                r = {"dir": d, "phase_s": ph, "t_push": t_push, "fell": bool(M["metrics"].get("fell")),
                     "fall_cause": M["metrics"].get("fall_cause"), **push_effect(F, t_push)}
                results.append(r)
                m = (F["t"] >= t_push - 0.3) & (F["t"] <= t_push + 1.5)
                nose = F["hz_front"] - F["hz_rear"]
                pre = (F["t"] >= t_push - 0.5) & (F["t"] < t_push)
                traces.setdefault(d, {})[ph] = (F["t"][m] - t_push, (nose[m] - nose[pre].mean()) * 100)
                print(f"[push] {key:12s} {'FELL ' + str(r['fall_cause']) if r['fell'] else 'ok':16s} "
                      f"nose drop {r.get('nose_drop_cm', float('nan')):+6.1f} cm  pitch {r.get('pitch_change_deg', float('nan')):5.1f} deg  "
                      f"roll {r.get('roll_change_deg', float('nan')):5.1f} deg  speed lost {r.get('speed_lost', float('nan')):.2f} m/s  "
                      f"recover {r.get('recover_s', float('nan')):.2f} s", flush=True)
        summary["push_battery"] = {"force_N": args.push_force, "dur_s": args.push_dur, "results": results}
        plot_battery(results, traces, out_dir / "push_battery.png",
                     f"{args.label}: {args.push_force:g} N x {args.push_dur:g} s pushes at cmd {args.v:g} m/s",
                     list(args.push_dirs), phases)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(f"[mech] wrote {out_dir}")


if __name__ == "__main__":
    main()

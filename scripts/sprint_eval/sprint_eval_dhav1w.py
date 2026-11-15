"""100 m sprint on every training terrain type, in plain MuJoCo (sim2sim).

    python scripts/sprint_eval_dhav1w.py -p <run>/model_N_jit.pt --vmax 6.0
    python scripts/sprint_eval_dhav1w.py -p ... --vmax 6.0 --flat-speeds 4 5 6 6.5 --difficulty 0.5 1.0 --seeds 3
    mjpython scripts/sprint_eval_dhav1w.py -p ... --vmax 6.0 --viewer --only rubble_d0.5_s0

Each run: full stick (vx = vmax, vy = wz = 0) from standing until 100 m of
displacement, a fall, or the time limit. Reported per run: fell, distance,
average speed (distance / time), top speed, sideways drift and heading change.

The terrains are the Phase8 training types rebuilt as a 112 m x 24 m strip
starting 3 m ahead of the robot (24 m wide, so a drifting robot stays on it) (heightfield at 0.1 m; stairs as boxes), at a
curriculum difficulty d in [0, 1] (0.5 = row 10, 1.0 = row 19, the hardest).
Reuses the simulator, policy runtime and fall rules of ``custom_eval_dhav1w.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

import custom_eval_dhav1w as ce  # noqa: E402

X0, LEN, WID, RES = 3.0, 112.0, 24.0, 0.1
TERRAINS = ("flat", "random_rough", "slope", "obstacles", "stairs", "waves", "perlin", "steps",
            "washboard", "rubble", "side_slope", "ridges")


def _lerp(a: float, b: float, d: float) -> float:
    return a + d * (b - a)


def _smooth_noise(rng, nx, ny, cell_m: float) -> np.ndarray:
    """Bilinear value noise in [-1, 1] with features ``cell_m`` wide."""
    gx, gy = max(2, int(nx * RES / cell_m) + 2), max(2, int(ny * RES / cell_m) + 2)
    g = rng.uniform(-1.0, 1.0, size=(gx, gy))
    xi = np.linspace(0, gx - 1.001, nx)
    yi = np.linspace(0, gy - 1.001, ny)
    x0, y0 = xi.astype(int), yi.astype(int)
    fx, fy = (xi - x0)[:, None], (yi - y0)[None, :]
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = g[x0][:, y0]
    b = g[x0 + 1][:, y0]
    c = g[x0][:, y0 + 1]
    e = g[x0 + 1][:, y0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + e * fx) * fy


def terrain_heights(kind: str, d: float, seed: int) -> np.ndarray | None:
    """Heights [m] >= 0, shape (nx, ny); None for flat and stairs (boxes)."""
    rng = np.random.default_rng(1000 + seed)
    nx, ny = int(LEN / RES), int(WID / RES)
    x = (np.arange(nx) + 0.5) * RES
    y = (np.arange(ny) + 0.5) * RES - WID / 2
    if kind in ("flat", "stairs"):
        return None
    if kind in ("random_rough", "rubble"):
        amp = _lerp(0.005, 0.12, d) if kind == "random_rough" else _lerp(0.02, 0.18, d)
        cell = 0.2 if kind == "random_rough" else 0.6
        cx, cy = int(LEN / cell) + 1, int(WID / cell) + 1
        coarse = rng.uniform(-0.5 * amp, 0.5 * amp, size=(cx, cy))
        if kind == "rubble":
            h = amp * 0.5 * _smooth_noise(rng, nx, ny, cell)
        else:
            h = coarse[(x / cell).astype(int)][:, ((y + WID / 2) / cell).astype(int)]
    elif kind == "slope":                       # pyramid cross-section: 8 m up, 8 m down
        tan = _lerp(0.0, 0.466, d)
        tri = 1.0 - np.abs(((x / 8.0) % 2.0) - 1.0)
        h = np.repeat((tan * 8.0 * tri)[:, None], ny, axis=1)
    elif kind in ("obstacles", "steps"):
        hi = _lerp(0.02, 0.18, d) if kind == "obstacles" else _lerp(0.03, 0.15, d)
        w_lo, w_hi = (0.3, 1.0) if kind == "obstacles" else (1.0, 3.0)
        n = int((200 if kind == "obstacles" else 45) / 576.0 * LEN * WID)
        h = np.zeros((nx, ny))
        for _ in range(n):
            w, l = rng.uniform(w_lo, w_hi), rng.uniform(w_lo, w_hi)
            cx, cy = rng.uniform(1.0, LEN), rng.uniform(-WID / 2, WID / 2)
            height = rng.choice([-hi, -hi / 2, hi / 2, hi])
            m = (np.abs(x - cx)[:, None] <= l / 2) & (np.abs(y - cy)[None, :] <= w / 2)
            h[m] = height
    elif kind in ("waves", "washboard"):
        amp = _lerp(0.02, 0.15, d) if kind == "waves" else _lerp(0.01, 0.07, d)
        lam = 24.0 / (6 if kind == "waves" else 16)
        k = 2 * np.pi / lam
        h = 0.5 * amp * (np.sin(k * x)[:, None] + np.cos(k * y)[None, :])
    elif kind == "perlin":
        top = _lerp(0.0, 0.22, d)
        n = sum((0.5 ** o) * _smooth_noise(rng, nx, ny, 4.0 / (2 ** o)) for o in range(4))
        n = (n - n.min()) / max(n.max() - n.min(), 1e-9)
        h = top * n
    elif kind == "side_slope":                  # robot drives along the slope: one side low
        tan = _lerp(0.03, 0.27, d)
        tri = (2.0 / np.pi) * np.arcsin(np.sin(2.0 * np.pi * y / 8.0))
        h = np.repeat((tan * 2.0 * tri)[None, :], nx, axis=0)
        h = h + rng.uniform(-0.5, 0.5, size=h.shape) * _lerp(0.0, 0.03, d)
    elif kind == "ridges":
        height = _lerp(0.02, 0.11, d)
        h = np.zeros((nx, ny))
        pos = 1.0
        while pos < LEN - 1.0:
            w = rng.uniform(0.4, 0.8)
            u = (x - pos) / w
            bump = np.where((u >= 0) & (u <= 1), np.sin(np.pi * np.clip(u, 0, 1)), 0.0)
            h += height * rng.uniform(0.6, 1.0) * bump[:, None]
            pos += w + rng.uniform(0.8, 2.5)
        h = h + rng.uniform(-0.5, 0.5, size=h.shape) * _lerp(0.0, 0.02, d)
    else:
        raise ValueError(kind)
    h = h - h.min()
    # 1.5 m entry/exit ramps and 0.5 m side ramps down to the floor (z = 0)
    ramp = np.ones((nx, ny))
    ex, ey = int(1.5 / RES), int(0.5 / RES)
    fx = np.minimum(np.arange(nx), np.arange(nx)[::-1]) / ex
    fy = np.minimum(np.arange(ny), np.arange(ny)[::-1]) / ey
    ramp = np.minimum(np.clip(fx, 0, 1)[:, None], np.clip(fy, 0, 1)[None, :]) if kind != "side_slope" \
        else np.repeat(np.clip(fx, 0, 1)[:, None], ny, axis=1)
    return h * ramp


def _stair_geoms(d: float, seed: int) -> list[str]:
    """Stair hills along x: N risers up, landing, N risers down, gap (as in training)."""
    rng = np.random.default_rng(2000 + seed)
    n = 1 + int(round(3 * d))
    hstep = _lerp(0.05, 0.15, d)
    out, x, k = [], X0 + 1.0, 0
    while x < X0 + LEN - 6.0:
        tread = float(rng.uniform(0.2, 0.4))
        levels = list(range(1, n + 1)) + list(range(n - 1, 0, -1))
        for i, lv in enumerate(levels):
            depth = 1.2 if lv == n else tread
            z = lv * hstep
            out.append(f'    <geom name="st_{k}" type="box" material="stair" contype="1" conaffinity="1"'
                       f' size="{depth / 2:.3f} {WID / 2:.3f} {z / 2:.4f}" pos="{x + depth / 2:.3f} 0 {z / 2:.4f}"/>')
            x += depth
            k += 1
        x += 1.5
    return out


def scene_xml(kind: str, d: float, seed: int) -> str:
    import _scene_builder as sb
    head = sb._scene_header(f"dhav1w_sprint_{kind}")
    body = "  <worldbody>\n" + sb._SCENE_LIGHT + sb._FLOOR_GEOM
    h = terrain_heights(kind, d, seed)
    asset = ""
    if h is not None:
        top = max(float(h.max()), 1e-3)
        elev = " ".join(f"{v:.4f}" for v in (h / top).T.flatten())      # rows along y
        asset = (f'  <asset>\n    <hfield name="strip" nrow="{h.shape[1]}" ncol="{h.shape[0]}"'
                 f' size="{LEN / 2:.3f} {WID / 2:.3f} {top:.4f} 0.05" elevation="{elev}"/>\n  </asset>\n')
        body += (f'    <geom name="strip" type="hfield" hfield="strip" pos="{X0 + LEN / 2:.3f} 0 0"'
                 ' material="stair" contype="1" conaffinity="1"/>\n')
    elif kind == "stairs":
        body += "\n".join(_stair_geoms(d, seed)) + "\n"
    return head + asset + body + "  </worldbody>\n</mujoco>\n"


def build_jobs(args) -> list[dict]:
    import _scene_builder as sb
    jobs = []

    def add(name, kind, d, seed, v):
        xml = scene_xml(kind, d, seed)
        tag = hashlib.sha1(xml.encode()).hexdigest()[:8]
        path = sb.write_scene(xml, f"scene_sprint_{kind}_{tag}.xml")
        dur = min(args.max_time, 100.0 / max(0.35 * v, 0.3) + 6.0)
        sc = ce.Scenario(name, "terrain" if kind != "flat" else "speed",
                         f"{kind} d={d:g} seed {seed}, full stick {v:g} m/s", duration=dur,
                         segments=[(0.0, v, 0.0, 0.0)], stop_distance=100.0, grade="dash", seed=seed)
        jobs.append({"scenario": sc, "scene_path": str(path), "sim_timestep": None, "course": None,
                     "kind": kind, "d": d, "v": v})

    for v in args.flat_speeds:
        add(f"flat_v{v:g}", "flat", 0.0, 0, float(v))
    for kind in TERRAINS[1:]:
        for d in args.difficulty:
            for s in range(args.seeds):
                add(f"{kind}_d{d:g}_s{s}", kind, float(d), s, float(args.vmax))
    if args.only:
        jobs = [j for j in jobs if j["scenario"].name in set(args.only)]
    return jobs


class _Recorder:
    """Stands in for the passive viewer in ``ce.simulate``: renders offscreen to an mp4 (25 fps, sim time)."""

    realtime = False

    def __init__(self, model, data, path: str, title: str, width: int = 960, height: int = 540):
        import imageio
        import mujoco
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
        self.model, self.data, self.title = model, data, title
        self.r = mujoco.Renderer(model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.cam.trackbodyid = self.base
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 3.0, -18.0, 120.0
        self.w = imageio.get_writer(path, fps=25, codec="libx264", quality=6, macro_block_size=8)
        self.n, self.p0, self.prev, self.top = 0, data.xpos[self.base][:2].copy(), None, 0.0
        self.t0 = None                       # first frame: the go signal of the dash
        self.hist: list[tuple[float, np.ndarray]] = []
        try:
            from PIL import ImageFont
            self.font = ImageFont.load_default(size=22)
        except Exception:
            self.font = None

    def is_running(self) -> bool:
        return True

    def sync(self) -> None:
        self.n += 1
        if self.n % 2:                       # policy runs at 50 Hz -> 25 fps
            return
        self.r.update_scene(self.data, self.cam)
        img = self.r.render()
        p = self.data.xpos[self.base][:2].copy()
        t = float(self.data.time)
        if self.t0 is None:
            self.t0 = t
        v = 0.0 if self.prev is None else float(np.linalg.norm(p - self.prev[0]) / max(t - self.prev[1], 1e-6))
        self.prev = (p, t)
        # forward speed from the trunk's own velocity (body x), instantaneous
        vx = v
        try:
            import mujoco
            v6 = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base, v6, 1)
            vx = float(v6[3])                # local frame: x = forward
        except Exception:
            pass
        # 1 s average from positions (what the leaderboard's top_speed_1s measures)
        self.hist.append((t, p))
        while self.hist and t - self.hist[0][0] > 1.0 + 1e-6:
            self.hist.pop(0)
        v1 = (float(np.linalg.norm(p - self.hist[0][1]) / (t - self.hist[0][0]))
              if t - self.hist[0][0] > 0.95 else float("nan"))
        if np.isfinite(v1):
            self.top = max(self.top, v1)
        dist = float(np.linalg.norm(p - self.p0))
        avg = dist / max(t - self.t0, 1e-6)
        if self.font is not None:
            from PIL import Image, ImageDraw
            im = Image.fromarray(img)
            ImageDraw.Draw(im).text(
                (14, 10), f"{self.title}\nt {t - self.t0:5.2f} s   dist {dist:6.2f} m\n"
                          f"vx now {vx:5.2f} m/s   1 s avg {v1:5.2f}   best 1 s {self.top:5.2f}\n"
                          f"average so far (dist / t) {avg:5.2f} m/s", fill=(255, 255, 255), font=self.font,
                stroke_width=2, stroke_fill=(0, 0, 0))
            img = np.asarray(im)
        self.w.append_data(img)

    def close(self) -> None:
        self.w.close()
        self.r.close()


def _run_job_video(job: dict) -> dict:
    """``ce._run_job`` with an offscreen recorder in place of the viewer."""
    t0 = time.perf_counter()
    opened = []

    def factory(model, data):
        rec = _Recorder(model, data, job["video"], job["title"])
        opened.append(rec)
        return rec

    try:
        res = ce.simulate(job["scenario"], job["scene_path"], ce._W["rt"], ce._W["deploy_cfg"],
                          job["sim_timestep"], job["course"], viewer_factory=factory)
        res["error"] = None
    except Exception as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    finally:
        for rec in opened:
            rec.close()
    res["name"] = job["scenario"].name
    res["wall_s"] = time.perf_counter() - t0
    return res


def row_of(job: dict, r: dict) -> dict:
    m, log = r.get("metrics") or {}, r.get("log") or {}
    out = {"run": job["scenario"].name, "terrain": job["kind"], "difficulty": job["d"], "stick_mps": job["v"],
           "error": r.get("error")}
    if not m:
        return out
    t = log.get("t")
    T = float(t[-1] - t[0]) if t is not None and len(t) > 1 else float("nan")
    dist = float(m.get("distance_m") or 0.0)
    finished = dist >= 99.9
    px, py, yaw = log.get("px"), log.get("py"), log.get("yaw")
    out.update(
        fell=bool(m.get("fell")), trunk=m.get("trunk_contact_at_s") is not None,
        finished=finished, distance_m=round(dist, 1), time_s=round(T, 1),
        avg_speed_mps=round(dist / T, 2) if T > 0 else None,
        top_speed_mps=round(float(m.get("top_speed_mps") or 0.0), 2),
        drift_m=round(float(abs(py[-1] - py[0])), 1) if py is not None and len(py) else None,
        yaw_deg=round(float(np.degrees(np.unwrap(yaw)[-1] - yaw[0])), 0) if yaw is not None and len(yaw) else None,
        max_pitch_deg=round(float(np.degrees(np.abs(log["pitch"]).max())), 0) if "pitch" in log else None,
        max_roll_deg=round(float(np.degrees(np.abs(log["roll"]).max())), 0) if "roll" in log else None,
    )
    if px is not None and len(px) and job["kind"] != "flat":
        on = (px >= X0) & (px <= X0 + LEN) & (np.abs(py) <= WID / 2)
        out["on_terrain_frac"] = round(float(on.mean()), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--policy", required=True)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--vmax", type=float, default=6.0, help="full-stick command on the terrain strips")
    ap.add_argument("--flat-speeds", type=float, nargs="*", default=[4.0, 5.0, 6.0, 6.5])
    ap.add_argument("--difficulty", type=float, nargs="*", default=[0.5, 1.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-time", type=float, default=75.0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=None, help="folder for one mp4 per run (offscreen, no window)")
    args = ap.parse_args()

    policy = Path(args.policy).resolve()
    deploy = ce.resolve_deploy(policy, args.deploy_cfg)
    jobs = build_jobs(args)
    out = Path(args.out) if args.out else ce.REPO / "analysis" / "sprint_eval" / f"{policy.parent.name}_{policy.stem}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[sprint] policy {policy}\n[sprint] {len(jobs)} runs -> {out}", flush=True)

    rows = []
    t0 = time.perf_counter()

    def report(job, r):
        row = row_of(job, r)
        rows.append(row)
        st = ("ERROR " + str(row["error"]) if row.get("error") else "FELL" if row.get("fell")
              else "TRUNK" if row.get("trunk") else "ok" if row.get("finished") else "slow")
        print(f"  {row['run']:26s} {st:6s} dist {row.get('distance_m', 0):6.1f} m  avg {row.get('avg_speed_mps') or 0:5.2f}"
              f"  top {row.get('top_speed_mps') or 0:5.2f} m/s  drift {row.get('drift_m') or 0:5.1f} m"
              f"  yaw {row.get('yaw_deg') or 0:5.0f} deg", flush=True)

    plain = [{k: j[k] for k in ("scenario", "scene_path", "sim_timestep", "course")} for j in jobs]
    if args.video:
        vdir = Path(args.video).expanduser()
        vdir.mkdir(parents=True, exist_ok=True)
        for j, p in zip(jobs, plain):
            p["video"] = str(vdir / f"{j['scenario'].name}.mp4")
            p["title"] = f"{policy.stem}  {j['scenario'].desc}"
        with ProcessPoolExecutor(max_workers=max(1, args.jobs), initializer=ce._worker_init,
                                 initargs=(str(policy), str(deploy), True)) as ex:
            for j, r in zip(jobs, ex.map(_run_job_video, plain)):
                report(j, r)
    elif args.viewer or args.jobs <= 1:
        ce._worker_init(str(policy), str(deploy), quiet=True)
        for j, p in zip(jobs, plain):
            report(j, ce._run_job(p, viewer=args.viewer))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=ce._worker_init,
                                 initargs=(str(policy), str(deploy), True)) as ex:
            for j, r in zip(jobs, ex.map(ce._run_job, plain)):
                report(j, r)

    keys = ["run", "terrain", "difficulty", "stick_mps", "fell", "trunk", "finished", "distance_m", "time_s",
            "avg_speed_mps", "top_speed_mps", "drift_m", "yaw_deg", "max_pitch_deg", "max_roll_deg", "on_terrain_frac", "error"]
    with open(out / "sprints.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    (out / "sprints.json").write_text(json.dumps(rows, indent=1, default=str))
    ok = [r for r in rows if not r.get("error")]
    falls = sum(1 for r in ok if r.get("fell") or r.get("trunk"))
    print(f"[sprint] {len(ok)} runs, {falls} falls, {time.perf_counter() - t0:.0f} s -> {out / 'sprints.csv'}")


if __name__ == "__main__":
    main()

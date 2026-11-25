#!/usr/bin/env python3
"""What gait and what launch a policy shows in the TRAINING simulation, in the terms of ``mdp/gait_rewards.py``.

Builds a Phase4-Gait env (measured leg law, stride and launch terms), makes every flat-column robot dash, rolls a
TorchScript policy and reports. Sampling follows Codex rounds 43-44: everything is read where the rewards are
computed (before the auto-reset and before the next command); each completed stride is counted once, per wheel;
robots are split into loaded / unloaded by their live mass; ``fell_over`` is counted apart from the other
terminations; every standing launch is followed from its first step (the settle time only applies to the
steady-state gait numbers).
The adoption report uses 320 ms windows during straight flat dashes at or above 3.5 m/s.
(``scripts/gait_probe.py`` is the same question on xTerra's evaluator driver.)

    python scripts/gait_train_probe.py runs/stab2_250_cap6/model_250_jit.pt --base fast
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
ADOPTION_MIN_SPEED = 3.5


class GaitAdoptionProbe:
    def __init__(self, num_envs, window_ticks, device):
        self.history = torch.zeros(num_envs, window_ticks, 4, device=device)
        self.age = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.cursor = 0
        self.wheel_counts = torch.zeros(5, dtype=torch.long, device=device)
        self.windows = []
        self.peaks = []

    def record(self, contact, up_force, body_weight, eligible, ended):
        """Collect [env, wheel, substep] samples before the simulator resets."""
        loaded = contact[eligible].sum(dim=1)
        self.wheel_counts += torch.bincount(loaded.flatten(), minlength=5)
        self.peaks.append(up_force[eligible].amax(dim=2).clamp_min(0) / body_weight[eligible, None])

        self.history[:, self.cursor] = contact.float().mean(dim=2)
        self.cursor = (self.cursor + 1) % self.history.shape[1]
        self.age.add_(1).masked_fill_(~eligible, 0)
        ready = self.age == self.history.shape[1]
        # The scorer tests all cyclic phases, so it accepts the ring in storage order.
        self.windows.append(self.history[ready])
        self.age.masked_fill_(ready | ended, 0)

    def summarize(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_night56_env_cfg as night

        # FL, FR, RL, RR onset ticks. Trot spans the exchange with 8 stance ticks;
        # the other prototypes use Night56's 6. Keep the two half-bound leads distinct.
        fl, fr, rl, rr = night.HALF_BOUND
        templates = (
            ("trot", night.FLYING_TROT, 8, True),
            ("flying_trot", night.FLYING_TROT, 6, True),
            ("pace", (0, 8, 0, 8), 6, True),
            ("bound", (8, 8, 0, 0), 6, True),
            ("half_bound_FL_first", night.HALF_BOUND, 6, False),
            ("half_bound_FR_first", (fr, fl, rr, rl), 6, False),
            ("rotary_gallop", (10, 8, 0, 2), 6, True),
            ("transverse_gallop", (8, 10, 0, 2), 6, True),
        )
        windows = torch.cat(self.windows) if self.windows else self.history[:0]
        scores = torch.stack([
            night.score_template(windows, night.template_weights(onsets, windows.device, stance_ticks=stance,
                                                               mirror=mirror))
            for _, onsets, stance, mirror in templates
        ], dim=1).cpu()
        best, winners = scores.max(dim=1)
        tied = torch.isclose(scores, best[:, None], atol=1e-6, rtol=0).sum(dim=1) > 1
        winners[tied] = len(templates)
        names = tuple(name for name, *_ in templates)
        peaks = torch.cat(self.peaks).cpu() if self.peaks else torch.empty(0, 4)
        return names, scores, winners, self.wheel_counts.cpu(), peaks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("--base", default="fast", choices=("fast", "fast70", "stab2"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--settle", type=int, default=100, help="steps before the steady-state statistics start")
    ap.add_argument("--payload", action="store_true", help="keep the env's payload events (loaded / unloaded split)")
    ap.add_argument("--seed", type=int, default=7, help="same seed = same resets, commands and payloads")
    ap.add_argument("--dash", type=float, default=None,
                    help="command every dash at this speed [m/s] and open the sprint mask from 0.25 m/s below it")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_gait_env_cfg import _gait_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_night56_env_cfg import TEMPLATE_STEP_DT, TEMPLATE_TICKS
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr

    cfg = _gait_env_cfg(False, a.base, "both")
    cfg.seed = a.seed
    cfg.scene.num_envs = a.envs
    if a.base != "stab2":            # the Stab2 reset event aims robots at fixed terrain rows: keep its full grid
        cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.events.pop("push_force", None)
    if not a.payload:
        inertia = cfg.events["base_inertia"]
        inertia.params = {**inertia.params, "zero_frac": 1.0,
                          **({"corner_frac": 0.0} if "corner_frac" in inertia.params else {})}
        for k in ("payload_full_cases", "payload_ps_uniform"):
            cfg.events.pop(k, None)
    cfg.commands["twist"].rel_dash_envs = 1.0
    spec = gr.GAIT_SPEC
    if a.dash is not None:
        import dataclasses
        spec = dataclasses.replace(gr.GAIT_SPEC, cmd_min=a.dash - 0.25)
        cfg.commands["twist"].dash_range = (a.dash, a.dash)
        for k in gr.SCORES + gr.PENALTIES:
            cfg.rewards[f"gait_{k}"].params = {**cfg.rewards[f"gait_{k}"].params, "spec": spec}
        cfg.curriculum.pop("gait_stats", None)              # it reports with the default spec
    torch.manual_seed(a.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = ManagerBasedRlEnv(cfg, device=a.device)
    policy = torch.jit.load(str(a.policy), map_location=a.device).eval()
    obs, _ = env.reset()
    dev, n_env, dt = env.device, env.num_envs, float(env.step_dt)
    if abs(dt - TEMPLATE_STEP_DT) > 1e-6:
        raise ValueError("Gait template timing requires a 20 ms policy step")
    adoption = GaitAdoptionProbe(n_env, TEMPLATE_TICKS, dev)
    twist = env.command_manager.get_term("twist")
    launch_cfg = env.reward_manager.get_term_cfg("standing_launch_pitch")
    launch, launch_cmd = launch_cfg.func, launch_cfg.params["command_name"]
    tr = gr.gait_tracker(env, spec)
    robot = env.scene["robot"]
    default_kg = float(env.sim.get_default_field("body_mass")[robot.indexing.body_ids].sum())
    fh = env.scene[spec.sensor_name].data.force_history
    print(f"env {a.base}, seed {a.seed}: {n_env} robots, control step {dt * 1e3:.0f} ms, force history {tuple(fh.shape)} "
          f"-> substep {dt / fh.shape[2] * 1e3:.1f} ms; default robot mass {default_kg:.2f} kg")

    acc = {k: [] for k in ("w", "dur", "loaded", "x_td", "stroke", "valid", "td", "period", "has_p", "heavy", "full")}
    step_acc = {k: [] for k in gr.SCORES + gr.DENSE + gr.PENALTIES + ("vx", "gate", "track", "peak_bw", "heavy", "duty")}
    cnt = {"robot_steps": 0, "fell": [0, 0], "other_end": [0, 0], "sprint_steps_by": [0, 0]}
    seen = torch.zeros(n_env, dtype=torch.bool, device=dev)
    pattern: list[str] = []
    state = {"on": False}
    wheel = torch.arange(4, device=dev).unsqueeze(0).expand(n_env, 4)
    # launches, followed by the probe's own clock from the step the launch term latched
    inf = float("inf")
    L = {"t": torch.full((n_env,), inf, device=dev), "peak": torch.zeros(n_env, device=dev),
         "t3": torch.full((n_env,), inf, device=dev), "t5": torch.full((n_env,), inf, device=dev),
         "goal": torch.zeros(n_env, device=dev), "heavy": torch.zeros(n_env, dtype=torch.bool, device=dev)}
    launches: list[tuple] = []          # (goal, heavy, seconds followed, peak pitch, t3, t5, fell)
    PEAK_S, FOLLOW_S = 2.5, 4.0

    def collect() -> None:
        """Runs right after the reward terms: the tracker holds this step, nothing has been reset or resampled."""
        mask, gate, out = tr.mask, tr.gate, tr.out
        mass = gr.robot_mass(env)
        heavy = (mass - default_kg) > 0.5
        v = gr.heading_speed(env)
        fell = env.termination_manager.get_term("fell_over")
        ended = env.termination_manager.terminated | env.termination_manager.time_outs
        g_x = robot.data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)
        pitch = torch.rad2deg(torch.asin(g_x))
        # ---- launches (all steps, also during the settle time)
        act = torch.isfinite(L["t"])
        L["t"] = torch.where(act, L["t"] + dt, L["t"])
        L["peak"] = torch.where(act & (L["t"] <= PEAK_S), torch.maximum(L["peak"], pitch), L["peak"])
        L["t3"] = torch.where(act & (v >= 3.0), torch.minimum(L["t3"], L["t"]), L["t3"])
        L["t5"] = torch.where(act & (v >= 5.0), torch.minimum(L["t5"], L["t"]), L["t5"])
        flat = gr.on_flat(env, launch_cmd, "flat")
        off = torch.zeros_like(act) if flat is None else ~flat
        just = launch.timer == 0.0
        fin = act & ((L["t"] >= FOLLOW_S) | ended | off | just)
        for i in fin.nonzero().flatten().tolist():
            launches.append((float(L["goal"][i]), bool(L["heavy"][i]), float(L["t"][i]), float(L["peak"][i]),
                             float(L["t3"][i]), float(L["t5"][i]), bool(fell[i])))
        L["t"] = torch.where(fin, torch.full_like(L["t"], inf), L["t"])
        if bool(just.any()):
            goal = env.command_manager.get_command(launch_cmd)[:, 0]
            L["t"] = torch.where(just, torch.full_like(L["t"], dt), L["t"])
            L["peak"] = torch.where(just, pitch, L["peak"])
            L["t3"] = torch.where(just, torch.full_like(L["t3"], inf), L["t3"])
            L["t5"] = torch.where(just, torch.full_like(L["t5"], inf), L["t5"])
            L["goal"] = torch.where(just, goal, L["goal"])
            L["heavy"] = torch.where(just, heavy, L["heavy"])
        # ---- steady state
        if not state["on"]:
            return
        cnt["robot_steps"] += n_env
        contact, load, _x, _dt = gr.read_wheels(env, spec)
        w = mass * 9.81
        eligible = twist.is_dash_env & gr.sprint_mask(env, cmd_min=ADOPTION_MIN_SPEED) & (v >= ADOPTION_MIN_SPEED)
        # Use the same force buffer as read_wheels. Its newest-first order does not affect the peak.
        adoption.record(contact, -env.scene[spec.sensor_name].data.force_history[..., 2], w, eligible, ended)
        if not bool(mask.any()):
            return
        track = gr.track_gate(env, mask=mask)                       # at the commanded speed (no launch window)
        seen.logical_or_(mask)
        for j, sel in enumerate((~heavy, heavy)):
            cnt["fell"][j] += int((fell & mask & sel).sum())
            cnt["other_end"][j] += int((ended & ~fell & mask & sel).sum())
            cnt["sprint_steps_by"][j] += int((mask & sel).sum())
        for k in gr.SCORES + gr.DENSE + gr.PENALTIES:
            step_acc[k].append(out[k][mask])
        step_acc["vx"].append(v[mask])
        step_acc["gate"].append(gate[mask])
        step_acc["track"].append(track[mask])
        step_acc["heavy"].append(heavy[mask])
        step_acc["duty"].append(contact[mask].float().mean(dim=(1, 2)))
        step_acc["peak_bw"].append(load[mask].amax(dim=(1, 2)) / w[mask])
        ev = tr.published & mask.unsqueeze(1)                       # each completed stride once
        if bool(ev.any()):
            acc["w"].append(wheel[ev])
            for k in ("dur", "loaded", "x_td", "stroke", "period"):
                acc[k].append(tr.ev[k][ev])
            acc["valid"].append(tr.valid_last[ev])
            acc["td"].append(tr.td_last[ev])
            acc["has_p"].append(tr.ev_has_p[ev])
            acc["heavy"].append(heavy.unsqueeze(1).expand(-1, 4)[ev])
            acc["full"].append((track > 0.99).unsqueeze(1).expand(-1, 4)[ev])
        if len(pattern) < 30:
            i = int(mask.nonzero()[0])
            pattern.append("".join("".join("#" if contact[i, w_, s] else "." for s in range(contact.shape[2])) + " "
                                   for w_ in range(4)))

    compute = env.reward_manager.compute

    def compute_and_collect(dt):          # mjlab calls reward_manager.compute(dt=...)
        r = compute(dt=dt)
        collect()
        return r
    env.reward_manager.compute = compute_and_collect

    for step in range(a.steps):
        state["on"] = step >= a.settle
        with torch.no_grad():
            act = policy(obs["actor"])
        obs, *_ = env.step(act)

    ev = {k: torch.cat(v).cpu() if v else torch.zeros(0) for k, v in acc.items()}
    st = {k: torch.cat(v).float().cpu() if v else torch.zeros(0) for k, v in step_acc.items()}
    n = int(st["vx"].numel())
    secs = (a.steps - a.settle) * dt

    def q(x, p):
        x = torch.as_tensor(x, dtype=torch.float32)
        return float(torch.quantile(x, p)) if x.numel() else float("nan")

    def mean(x):
        return float(x.float().mean()) if x.numel() else float("nan")

    # ---- launches
    print(f"standing launches followed: {len(launches)} (pitch + = nose down; peak within {PEAK_S} s; times from the command)")
    for label, pick in ((f"goal >= {spec.cmd_min:g} m/s, unloaded", lambda r: r[0] >= spec.cmd_min and not r[1]),
                        (f"goal >= {spec.cmd_min:g} m/s, loaded", lambda r: r[0] >= spec.cmd_min and r[1]),
                        (f"goal < {spec.cmd_min:g} m/s", lambda r: r[0] < spec.cmd_min)):
        rows = [r for r in launches if pick(r)]
        full = [r for r in rows if r[2] >= PEAK_S]
        t3 = [r[4] for r in rows if r[4] < inf]
        t5 = [r[5] for r in rows if r[5] < inf]
        if not rows:
            print(f"  launch {label:26s} none")
            continue
        print(f"  launch {label:26s} n {len(rows):3d} (followed {PEAK_S} s: {len(full):3d})  peak pitch median "
              f"{q([r[3] for r in full], .5):+5.1f} p90 {q([r[3] for r in full], .9):+5.1f} max "
              f"{max([r[3] for r in full], default=float('nan')):+5.1f} deg  t to 3 m/s median {q(t3, .5):4.2f} (n {len(t3)})  "
              f"t to 5 m/s median {q(t5, .5):4.2f} (n {len(t5)})  fell {sum(r[6] for r in rows)}")

    names, scores, winners, wheel_counts, vertical_peaks = adoption.summarize()
    print(f"gait adoption: straight flat dash, target and heading speed >= {ADOPTION_MIN_SPEED:g} m/s; "
          f"{len(winners)} complete 320 ms robot-windows")
    if winners.numel():
        hist = torch.bincount(winners, minlength=len(names) + 1)
        for i, name in enumerate(names):
            print(f"  {name:20s} best {hist[i]:5d} ({100 * hist[i] / len(winners):5.1f} %)  "
                  f"mean template score {scores[:, i].mean():.3f}")
        print(f"  {'tied':20s} best {hist[-1]:5d} ({100 * hist[-1] / len(winners):5.1f} %)")
    if vertical_peaks.numel():
        share = (100 * wheel_counts / wheel_counts.sum()).tolist()
        print(f"  substeps airborne {share[0]:.1f} %; wheels loaded: "
              + ", ".join(f"{i} {share[i]:.1f} %" for i in range(1, 5)))
        p50, p99 = torch.quantile(vertical_peaks, torch.tensor([.50, .99]), dim=0)
        print(f"  per-wheel peak upward force (BW, p50 / p99 over {len(vertical_peaks)} robot-steps): "
              + "  ".join(f"{leg} {p50[i]:.2f} / {p99[i]:.2f}" for i, leg in enumerate(gr.LEG_ORDER)))
    else:
        print("  no eligible robot-steps")

    print(f"steady window {secs:.1f} s; robots that held a sprint command on the flat column: {int(seen.sum())} of {n_env}; "
          f"robot-steps under it: {n} of {cnt['robot_steps']} ({100.0 * n / max(cnt['robot_steps'], 1):.0f} %)")
    if not n:
        env.close()
        return
    print(f"speed along the heading: mean {mean(st['vx']):.2f} m/s, median {q(st['vx'], .5):.2f}; bonus gate mean "
          f"{mean(st['gate']):.2f}; within 0.15 m/s of the command on {100 * mean(st['track'] > 0.99):.0f} % of those steps")
    print("stride quality paid (0..1): " + "  ".join(f"{k} {mean(st[k]):.2f}" for k in gr.SCORES))
    print("cost magnitudes:            " + "  ".join(f"{k} {mean(st[k]):.3f}" for k in gr.PENALTIES))
    print("dense terms (target trot 1): " + "  ".join(f"{k} {mean(st[k]):.3f}" for k in gr.DENSE)
          + f"; paid after the gate: qualities {mean(st['gate'] * torch.stack([st[k] for k in gr.SCORES]).mean(dim=0)):.3f}"
          + "  " + "  ".join(f"{k} {mean(st['gate'] * st[k]):.3f}" for k in gr.DENSE))
    print(f"share of substeps a wheel is loaded {mean(st['duty']):.2f}; peak wheel load per step, median "
          f"{q(st['peak_bw'], .5):.2f} / p99 {q(st['peak_bw'], .99):.2f} of the robot's own weight")
    ne = int(ev["dur"].numel())
    print(f"completed strides: {ne} ({ne / max(n, 1) / dt / 4:.2f} per wheel per second; target "
          f"{1.0 / spec.stride_s:.2f}); with a touchdown (run >= {spec.tap_run_s * 1e3:.0f} ms) {100 * mean(ev['td']):.0f} %, "
          f"with a full run (>= {spec.min_run_s * 1e3:.0f} ms) {100 * mean(ev['valid']):.0f} %")

    def table(sel, label):
        m = int(sel.sum())
        if not m:
            print(f"  {label:22s} no strides")
            return
        p = sel & ev["has_p"].bool()
        print(f"  {label:22s} n {m:5d}  td {100 * mean(ev['td'][sel]):3.0f} % full {100 * mean(ev['valid'][sel]):3.0f} %  "
              f"run ms {q(ev['dur'][sel], .1) * 1e3:4.0f} {q(ev['dur'][sel], .5) * 1e3:4.0f} {q(ev['dur'][sel], .9) * 1e3:4.0f}  "
              f"loaded ms {q(ev['loaded'][sel], .5) * 1e3:4.0f}  interval ms {q(ev['period'][p], .1) * 1e3:4.0f} "
              f"{q(ev['period'][p], .5) * 1e3:4.0f} {q(ev['period'][p], .9) * 1e3:4.0f}  start cm {q(ev['x_td'][sel], .1) * 100:+5.1f} "
              f"{q(ev['x_td'][sel], .5) * 100:+5.1f} {q(ev['x_td'][sel], .9) * 100:+5.1f}  stroke cm {q(ev['stroke'][sel], .1) * 100:5.1f} "
              f"{q(ev['stroke'][sel], .5) * 100:5.1f} {q(ev['stroke'][sel], .9) * 100:5.1f}")
    print("  (p10 median p90; run = longest continuous support of the stride, start / stroke = that run's; targets: "
          "run 125 ms, interval 298 ms, start >= +12 cm, stroke >= 20 cm)")
    table(torch.ones(ne, dtype=torch.bool), "all strides")
    table(ev["td"].bool(), "with a touchdown")
    table(ev["full"].bool(), "at the commanded speed")
    for i, leg in enumerate(gr.LEG_ORDER):
        table(ev["w"] == i, f"wheel {leg}")
    heavy_e = ev["heavy"].bool()
    for j, (label, sel_e) in enumerate((("unloaded robots", ~heavy_e), ("loaded robots", heavy_e))):
        table(sel_e, label)
        ss = cnt["sprint_steps_by"][j]
        if ss:
            sel_s = st["heavy"].bool() if j else ~st["heavy"].bool()
            print(f"  {'':22s} robot-seconds {ss * dt:7.1f}  speed {mean(st['vx'][sel_s]):.2f} m/s  fell over {cnt['fell'][j]} "
                  f"({cnt['fell'][j] / (ss * dt) * 60:.1f} per robot-minute), other episode ends {cnt['other_end'][j]}")
    print("contact per substep, one robot, wheels FL FR RL RR (# = loaded), one line per control step:")
    for line in pattern:
        print("   " + line)
    env.close()


if __name__ == "__main__":
    main()

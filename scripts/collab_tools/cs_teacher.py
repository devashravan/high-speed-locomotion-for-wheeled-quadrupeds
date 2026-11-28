"""Targeted transfer of turning / lateral skills from a teacher (20d @370, 6-frame history) into a CleanScratch student
(12-frame history), ChatGPT Round 61. Teacher and student share every observation term, scale, joint order, action
scale and default pose (checked with cmp_deploy.py); only the history differs, and both output the FULL action (the
student's wheel feed-forward is inside its network). So the teacher's input is the newest 6 frames of each term of the
student's own observation of the same physical state, and its action is directly a student action target.

Modes (Mars, from ~/claude_stab, PYTHONPATH=$HOME/claude_stab):
  check   <teacher_jit> [n]                      teacher drives in the CleanScratch env: attainment vs the evaluator
  collect <teacher_jit> <student_jit> <out.pt>   100k filtered teacher transitions + 100k student rehearsal
  bc      <student_ckpt.pt> <student_jit> <data.pt> <out_dir>   BC of the student's actor MLP, a checkpoint per epoch
  eval    <policy_jit> [label]                   attainment / translation / safety on the turning commands"""
import importlib
import math
import os
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
est = importlib.import_module("xterra_loco.mjlab.rl.estimator")
dev = "cuda:0"
TERMS = est.ACTOR_TERMS
H_STUDENT, H_TEACHER = 12, 6


def teacher_obs(x: torch.Tensor) -> torch.Tensor:
    """Newest H_TEACHER frames of every term (term-major, oldest first) of a 12-frame actor vector."""
    parts, off = [], 0
    for _, d in TERMS:
        blk = x[:, off:off + d * H_STUDENT]
        parts.append(blk[:, d * (H_STUDENT - H_TEACHER):])
        off += d * H_STUDENT
    return torch.cat(parts, dim=1)


def make_env(n: int, rows: int = 3, seed: int = 31):
    from mjlab.envs import ManagerBasedRlEnv
    cfg = cs.clean_scratch_env_cfg(play=False)
    cfg.seed = seed
    cfg.scene.num_envs = n
    cfg.scene.terrain.terrain_generator.num_rows = rows
    cfg.commands["twist"].resampling_time_range = (1000.0, 1000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = ManagerBasedRlEnv(cfg, device=dev)
    st = cs.cs_state(env)
    for k in cs.CLASSES:
        st["exams"][k]["cap"] = 2.5
    st["peak"] = 2.5
    return env


def force(env, tw):
    for a in ("hold", "is_standing_env", "is_heading_env", "is_dash_env", "is_free", "is_challenge", "is_step",
              "row_exam", "is_extreme"):
        getattr(tw, a)[:] = False
    tw.stand_until[:] = 0.0


def rollout(env, policy, cmds, steps=400, skip=100, teacher=False, record=False, cmds2=None, switch_at=200):
    """Every robot gets its row of ``cmds`` [N, 3] for ``steps``. Returns per-robot stats and, with ``record``, the
    (student observation, action) pairs from ``skip`` on."""
    tw = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    obs, _ = env.reset()
    force(env, tw)
    n = env.num_envs
    flat = env.scene.terrain.terrain_types == tw.flat_col
    ok = flat.clone()
    fell_any = torch.zeros(n, dtype=torch.bool, device=dev)
    rc_any = torch.zeros(n, dtype=torch.bool, device=dev)
    s = {k: torch.zeros(n, device=dev) for k in ("vx", "vy", "wz", "cnt", "clip")}
    start = None
    gap_min = torch.full((n,), 9.0, device=dev)
    contact = torch.zeros(n, dtype=torch.bool, device=dev)
    rec_o, rec_a, rec_i = [], [], []
    wheel_geoms = cs._wheel_ids(env)
    lim = env.action_manager.get_term("Pos_FL")
    with torch.no_grad():
        for k in range(steps):
            tw.request[:] = cmds if (cmds2 is None or k < switch_at) else cmds2
            x = obs["actor"]
            a = policy(teacher_obs(x) if teacher else x)
            if record and k >= 2:                           # from the start: the student must see how a turn begins
                rec_o.append(x.half().cpu())
                rec_a.append(a.float().cpu())
                rec_i.append(torch.arange(n))
            obs, *_ = env.step(a)
            hit = env.termination_manager.get_term("cs_self_contact")
            fell = env.termination_manager.terminated
            fell_any |= fell & ~hit & ok
            rc_any |= hit & ok
            ok &= ~(fell | hit)
            contact |= tw.contact_steps > 0
            if k == skip:
                start = robot.data.root_link_pos_w[:, :2].clone()
            if k >= skip:
                v = robot.data.root_link_lin_vel_b
                s["vx"] += v[:, 0]
                s["vy"] += v[:, 1]
                s["wz"] += robot.data.root_link_ang_vel_b[:, 2]
                s["cnt"] += 1
                s["clip"] += (a[:, [i for i in range(16) if i not in est.WHEEL_ACTION_COLS]].abs() > 25.0).float().mean(1)
                pw = robot.data.geom_pos_w[:, wheel_geoms]
                gap_min = torch.minimum(gap_min, torch.minimum((pw[:, 0] - pw[:, 1]).norm(dim=1),
                                                               (pw[:, 2] - pw[:, 3]).norm(dim=1)))
    c = s["cnt"].clamp_min(1)
    out = {"vx": s["vx"] / c, "vy": s["vy"] / c, "wz": s["wz"] / c, "ok": ok, "gap_min": gap_min, "contact": contact,
           "clip": s["clip"] / c, "drift": (robot.data.root_link_pos_w[:, :2] - start).norm(dim=1), "flat": flat,
           "fell": fell_any, "rc": rc_any, "height": robot.data.root_link_pos_w[:, 2]}
    if record:
        out["obs"] = torch.stack(rec_o, 1)           # [N, T, 720] half
        out["act"] = torch.stack(rec_a, 1)           # [N, T, 16]
    return out


REGIMES = {"roll05": (0.5, 0.0, 0.5), "roll10": (1.0, 0.0, 0.5), "roll20": (2.0, 0.0, 0.5), "yaw04": (0.0, 0.0, 0.4),
           "yaw08": (0.0, 0.0, 0.8), "yaw10": (0.0, 0.0, 1.0), "lat05": (0.0, 0.5, 0.0)}
CHECKS = {"fwd05": (0.5, 0.0, 0.0), "fwd10": (1.0, 0.0, 0.0), "fwd20": (2.0, 0.0, 0.0), "stand": (0.0, 0.0, 0.0)}


def regime_cmds(n, regime):
    c = torch.tensor({**REGIMES, **CHECKS}[regime], device=dev).repeat(n, 1)
    sign = torch.where(torch.arange(n, device=dev) % 2 == 0, 1.0, -1.0)   # both directions equally
    c[:, 1:] *= sign[:, None]
    return c


def attainment(r, regime):
    vx, vy, wz = {**REGIMES, **CHECKS}[regime]
    if not (vy or wz):
        return r["vx"] / vx if vx else -r["drift"]
    sign = torch.where(torch.arange(len(r["wz"]), device=dev) % 2 == 0, 1.0, -1.0)
    if wz:
        return r["wz"] * sign / wz
    return r["vy"] * sign / vy


TRANSITIONS = {"straight>turn": ((1.0, 0.0, 0.0), (1.0, 0.0, 0.5)), "turn>straight": ((1.0, 0.0, 0.5), (1.0, 0.0, 0.0)),
               "stand>yaw": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.8)), "yaw>stand": ((0.0, 0.0, 0.8), (0.0, 0.0, 0.0)),
               "lat>fwd": ((0.0, 0.5, 0.0), (1.0, 0.0, 0.0)), "turn>brake": ((1.0, 0.0, 0.5), (0.0, 0.0, 0.0)),
               "fwd2>turn": ((2.0, 0.0, 0.0), (2.0, 0.0, 0.5))}


def report_transitions(label, policy, teacher, n):
    env = make_env(n)
    for name, (c1, c2) in TRANSITIONS.items():
        sign = torch.where(torch.arange(n, device=dev) % 2 == 0, 1.0, -1.0)[:, None]
        a = torch.tensor(c1, device=dev).repeat(n, 1)
        b = torch.tensor(c2, device=dev).repeat(n, 1)
        a[:, 1:] *= sign
        b[:, 1:] *= sign
        r = rollout(env, policy, a, steps=400, skip=50, teacher=teacher, cmds2=b, switch_at=200)
        m = r["flat"]
        print(f"{label:10s} {name:14s} falls {int(r['fell'][m].sum())} robot-robot {int(r['rc'][m].sum())} of {int(m.sum())}"
              f"  gap min {1000 * float(r['gap_min'][m].min()):.0f} mm  leg contact {100 * float(r['contact'][m].float().mean()):.1f} %",
              flush=True)
    env.close()


def report(label, policy, teacher, n):
    env = make_env(n)
    for regime in (*REGIMES, *CHECKS):
        r = rollout(env, policy, regime_cmds(n, regime), teacher=teacher)
        m = r["flat"]
        att = attainment(r, regime)[m]
        good = (r["ok"] & r["flat"])
        print(f"{label:10s} {regime:7s} attainment {100 * float(att.mean()):5.1f} % (p25 {100 * float(att.quantile(0.25)):5.1f})"
              f"  vx {float(r['vx'][m].mean()):+.2f}  drift {float(r['drift'][m].mean()):.2f} m  failed {100 * float(1 - good.sum() / m.sum()):.1f} %"
              f"  gap min {1000 * float(r['gap_min'][m].min()):.0f} mm  leg contact {100 * float(r['contact'][m].float().mean()):.1f} %"
              f"  falls {int(r['fell'][m].sum())} robot-robot {int(r['rc'][m].sum())} of {int(m.sum())}"
              f"  height {float(r['height'][m].mean()):.3f}", flush=True)
    env.close()


def collect(teacher_path, student_path, out_path, n=1024):
    teacher = torch.jit.load(teacher_path, map_location=dev).eval()
    student = torch.jit.load(student_path, map_location=dev).eval()
    env = make_env(n)
    quota = {"roll05": 15000, "roll10": 15000, "roll20": 15000, "yaw04": 13000, "yaw08": 14000, "yaw10": 13000,
             "lat05": 15000}
    obs_t, act_t, log = [], [], []
    for regime, q in quota.items():
        got = 0
        tries = 0
        while got < q and tries < 4:
            tries += 1
            r = rollout(env, teacher, regime_cmds(n, regime), teacher=True, record=True)
            att = attainment(r, regime)
            keep = r["ok"] & r["flat"] & (r["gap_min"] > 0.30) & ~r["contact"] & (r["clip"] < 0.02)
            if regime.startswith("yaw"):      # prefer high attainment and low translation: the best half
                score = att - 0.5 * r["drift"] / 6.0
                thr = score[keep].quantile(0.5) if keep.any() else 0.0
                keep &= score >= thr
            elif regime.startswith("lat"):
                keep &= att >= 0.25
            else:
                keep &= att >= 0.5
            idx = keep.nonzero().flatten().cpu()
            o = r["obs"][idx].reshape(-1, r["obs"].shape[-1])
            a = r["act"][idx].reshape(-1, 16)
            take = min(q - got, o.shape[0])
            perm = torch.randperm(o.shape[0])[:take]
            obs_t.append(o[perm])
            act_t.append(a[perm])
            got += take
            log.append(f"{regime}: try {tries} kept {len(idx)}/{n} robots, mean attainment kept "
                       f"{100 * float(att[keep].mean()) if keep.any() else 0:.1f} %, took {take} -> {got}/{q}")
            print(log[-1], flush=True)
    teach_o, teach_a = torch.cat(obs_t), torch.cat(act_t)
    # rehearsal: the student under the ordinary command generator on every terrain, its own deterministic actions
    from mjlab.envs import ManagerBasedRlEnv  # noqa: F401
    env.close()
    env2 = make_env(n, rows=20, seed=37)
    st = cs.cs_state(env2)
    for k, c in zip(cs.CLASSES, (2.0, 2.0, 1.25, 1.0)):
        st["exams"][k]["cap"] = c
    st["peak"] = 2.0
    terrain = env2.scene.terrain
    terrain.terrain_levels[:] = torch.randint(0, 12, (n,), device=dev)
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env2.cfg.commands["twist"].resampling_time_range = (4.5, 4.5)
    tw2 = env2.command_manager.get_term("twist")
    tw2.cfg.resampling_time_range = (4.5, 4.5)
    obs, _ = env2.reset()
    reh_o, reh_a = [], []
    target = teach_o.shape[0]
    with torch.no_grad():
        k = 0
        while sum(x.shape[0] for x in reh_o) < target:
            x = obs["actor"]
            a = student(x)
            if k >= 50 and k % 4 == 0:                          # thin out consecutive, near-identical samples
                sel = torch.randperm(n, device=dev)[: n // 4]
                reh_o.append(x[sel].half().cpu())
                reh_a.append(a[sel].float().cpu())
            obs, *_ = env2.step(a)
            k += 1
    reh_o, reh_a = torch.cat(reh_o)[:target], torch.cat(reh_a)[:target]
    torch.save({"teach_obs": teach_o, "teach_act": teach_a, "reh_obs": reh_o, "reh_act": reh_a, "log": log}, out_path)
    print(f"saved {teach_o.shape[0]} teacher + {reh_o.shape[0]} rehearsal transitions to {out_path}")
    env2.close()


def bc(ckpt_path, student_path, data_path, out_dir, epochs=3, lr=1e-4, mb=1024, w_pre=1.0):
    os.makedirs(out_dir, exist_ok=True)
    pol = torch.jit.load(student_path, map_location=dev)
    pol.train()
    params = [p for name, p in pol.named_parameters() if name.startswith("mlp.")]
    for name, p in pol.named_parameters():
        p.requires_grad_(name.startswith("mlp."))              # estimator frozen
    d = torch.load(data_path, map_location="cpu")
    to, ta, ro, ra = d["teach_obs"], d["teach_act"], d["reh_obs"], d["reh_act"]
    opt = torch.optim.Adam(params, lr=lr)
    half = mb // 2
    nb = max(to.shape[0], ro.shape[0]) // half
    for ep in range(1, epochs + 1):
        pt, pr = torch.randperm(to.shape[0]), torch.randperm(ro.shape[0])
        lt = lr_ = 0.0
        for b in range(nb):
            it = pt[(b * half) % to.shape[0]:][:half]
            ir = pr[(b * half) % ro.shape[0]:][:half]
            x = torch.cat((to[it], ro[ir])).float().to(dev)
            y = torch.cat((ta[it], ra[ir])).to(dev)
            out = pol(x)
            l_t = ((out[:half] - y[:half]) ** 2).mean()
            l_r = ((out[half:] - y[half:]) ** 2).mean()
            loss = (l_t + w_pre * l_r) / (1.0 + w_pre)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lt += float(l_t)
            lr_ += float(l_r)
        print(f"epoch {ep}: teacher MSE {lt / nb:.4f}  rehearsal MSE {lr_ / nb:.4f}", flush=True)
        pol.eval()
        torch.jit.save(pol, os.path.join(out_dir, f"bc_ep{ep}_jit.pt"))
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["actor_state_dict"]
        for name, p in pol.named_parameters():
            if name.startswith("mlp."):
                sd[name] = p.detach().cpu().clone()
        torch.save(ck, os.path.join(out_dir, f"bc_ep{ep}.pt"))
        pol.train()


def dagger(teacher_path, student_path, data_path, out_path, n=1024, beta=0.0, per_regime=8000):
    """One DAgger round: the STUDENT drives (with probability ``beta`` per step the teacher's action is executed
    instead), every visited state on the turning regimes is labelled with the teacher's action on the same state, and
    the labels are added to the teacher set of ``data_path``. Robots that fail are dropped."""
    teacher = torch.jit.load(teacher_path, map_location=dev).eval()
    student = torch.jit.load(student_path, map_location=dev).eval()
    env = make_env(n)
    tw = env.command_manager.get_term("twist")
    d = torch.load(data_path, map_location="cpu")
    new_o, new_a = [], []
    for regime in REGIMES:
        obs, _ = env.reset()
        force(env, tw)
        flat = env.scene.terrain.terrain_types == tw.flat_col
        ok = flat.clone()
        cmds = regime_cmds(n, regime)
        rec_o, rec_a = [], []
        with torch.no_grad():
            for k in range(300):
                tw.request[:] = cmds
                x = obs["actor"]
                a_t = teacher(teacher_obs(x))
                a_s = student(x)
                mix = (torch.rand(n, 1, device=dev) < beta).float()
                if k >= 2:
                    rec_o.append(x.half().cpu())
                    rec_a.append(a_t.float().cpu())
                obs, *_ = env.step(mix * a_t + (1 - mix) * a_s)
                ok &= ~(env.termination_manager.terminated | env.termination_manager.get_term("cs_self_contact"))
        o = torch.stack(rec_o, 1)[ok.cpu()].reshape(-1, x.shape[1])
        a = torch.stack(rec_a, 1)[ok.cpu()].reshape(-1, 16)
        sel = torch.randperm(o.shape[0])[:per_regime]
        new_o.append(o[sel])
        new_a.append(a[sel])
        print(f"dagger {regime}: {int(ok.sum())} robots kept, {len(sel)} labelled states", flush=True)
    d["teach_obs"] = torch.cat([d["teach_obs"]] + new_o)
    d["teach_act"] = torch.cat([d["teach_act"]] + new_a)
    torch.save(d, out_path)
    print(f"saved {d['teach_obs'].shape[0]} teacher-labelled + {d['reh_obs'].shape[0]} rehearsal to {out_path}")
    env.close()


def dagger2(teacher_path, base_path, student_path, data_path, out_path, n=1024, steps=1500, beta=0.0):
    teacher = torch.jit.load(teacher_path, map_location=dev).eval()
    base = torch.jit.load(base_path, map_location=dev).eval()
    student = torch.jit.load(student_path, map_location=dev).eval()
    env = make_env(n, rows=20, seed=41)
    st = cs.cs_state(env)
    for k, c in zip(cs.CLASSES, (2.0, 2.0, 1.25, 1.0)):
        st["exams"][k]["cap"] = c
    st["peak"] = 2.0
    st["yaw"]["cap"] = 1.0
    terrain = env.scene.terrain
    terrain.terrain_levels[:] = torch.randint(0, 12, (n,), device=dev)
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    tw = env.command_manager.get_term("twist")
    tw.cfg.resampling_time_range = (4.5, 4.5)
    obs, _ = env.reset()
    t_o, t_a, b_o, b_a = [], [], [], []
    with torch.no_grad():
        for k in range(steps):
            x = obs["actor"]
            a_s = student(x)
            if k >= 25 and k % 3 == 0:
                cmd = tw.command
                turning = ((cmd[:, 2].abs() >= 0.15) | (cmd[:, 1].abs() >= 0.10)) & (tw.raw_tile_class() == cs.FLAT)
                if turning.any():
                    t_o.append(x[turning].half().cpu())
                    t_a.append(teacher(teacher_obs(x[turning])).float().cpu())
                other = ~turning
                b_o.append(x[other].half().cpu())
                b_a.append(base(x[other]).float().cpu())
            obs, *_ = env.step(a_s)
    d = torch.load(data_path, map_location="cpu")
    to, ta = torch.cat(t_o), torch.cat(t_a)
    bo, ba = torch.cat(b_o), torch.cat(b_a)
    print(f"dagger2: {to.shape[0]} turning states labelled by the teacher, {bo.shape[0]} other states by the base")
    keep = torch.randperm(bo.shape[0])[:150000]
    d["teach_obs"] = torch.cat((d["teach_obs"], to))
    d["teach_act"] = torch.cat((d["teach_act"], ta))
    d["reh_obs"] = torch.cat((d["reh_obs"], bo[keep]))
    d["reh_act"] = torch.cat((d["reh_act"], ba[keep]))
    torch.save(d, out_path)
    print(f"saved {d['teach_obs'].shape[0]} teacher-labelled + {d['reh_obs'].shape[0]} base-labelled to {out_path}")
    env.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        report("teacher", torch.jit.load(sys.argv[2], map_location=dev).eval(), True,
               int(sys.argv[3]) if len(sys.argv) > 3 else 512)
    elif mode == "eval":
        report(sys.argv[3] if len(sys.argv) > 3 else "student", torch.jit.load(sys.argv[2], map_location=dev).eval(),
               False, 512)
    elif mode == "collect":
        collect(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "dagger":
        dagger(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], beta=float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
    elif mode == "dagger2":
        dagger2(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    elif mode == "bc":
        bc(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5],
           lr=float(sys.argv[6]) if len(sys.argv) > 6 else 1e-4, w_pre=float(sys.argv[7]) if len(sys.argv) > 7 else 1.0)
    elif mode == "trans":
        report_transitions(sys.argv[3] if len(sys.argv) > 3 else "student",
                           torch.jit.load(sys.argv[2], map_location=dev).eval(), False, 512)

"""Policy movement on a frozen observation bank (ChatGPT Round 75). Mode "build": roll the PARENT in the Arm20g training
env with its own command sampling and store a bank of actor observations with category labels (standing, launch = first
3 s after a stand, moderate run = straight 2-5.25 m/s command, fast run = straight >= 5.25, turning = |wz cmd| > 0.3,
obstacle = not a flat tile, payload = loaded). Mode "compare": evaluate several exported policies on the same bank and
report, per category, the RMS difference of the raw action outputs against the parent and of the resulting joint targets
(legs: rad, scale 0.125 hip / 0.25 thigh, calf; wheels: rad/s, scale 5).
Usage: policy_move.py build <parent jit> <bank.pt> [num_envs=1024] [steps=1500] [every=10]
       policy_move.py compare <bank.pt> <parent jit> <label>=<jit> [...]"""
import sys

import torch

SCALE = torch.tensor([0.125, 0.25, 0.25, 5.0] * 4)
CATS = ("standing", "launch", "moderate", "fast", "turning", "obstacle", "payload")

if sys.argv[1] == "build":
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g
    pol_p, bank_p = sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    every = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g")
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    pol = torch.jit.load(pol_p, map_location="cuda:0").eval()
    tw = env.command_manager.get_term("twist")
    obs, _ = env.reset()
    X, L = [], []
    with torch.no_grad():
        for i in range(steps):
            a = pol(obs["actor"])
            if i % every == 0 and i >= 50:
                c = tw.command
                t = env.episode_length_buf.float() * env.step_dt
                stand = getattr(env, "_xt_a20a_stand", torch.zeros(n, device=env.device))
                cx, straight = c[:, 0], (c[:, 1].abs() < 0.1) & (c[:, 2].abs() < 0.1)
                lab = torch.stack((
                    c[:, :3].norm(dim=1) < 0.1,
                    (stand > 0) & (t >= stand) & (t < stand + 3.0),
                    straight & (cx >= 2.0) & (cx < 5.25),
                    straight & (cx >= 5.25),
                    c[:, 2].abs() > 0.3,
                    ~g._flat_tile(env),
                    g._loaded(env)), dim=1)
                X.append(obs["actor"].cpu())
                L.append(lab.cpu())
            obs, *_ = env.step(a)
    X, L = torch.cat(X), torch.cat(L)
    torch.save({"obs": X, "labels": L, "cats": CATS}, bank_p)
    print(f"bank {X.shape[0]} samples; per category: " + ", ".join(f"{c} {int(L[:, j].sum())}" for j, c in enumerate(CATS)))
    env.close()
else:
    bank = torch.load(sys.argv[2])
    X, L = bank["obs"], bank["labels"]
    parent = torch.jit.load(sys.argv[3], map_location="cpu").eval()
    with torch.no_grad():
        a0 = torch.cat([parent(x) for x in X.split(4096)])
    print("label".ljust(22) + " ".join(c.rjust(10) for c in CATS) + "   (RMS raw action diff | RMS target diff legs rad / wheels rad/s)")
    for arg in sys.argv[4:]:
        lab, p = arg.split("=", 1)
        pol = torch.jit.load(p, map_location="cpu").eval()
        with torch.no_grad():
            a1 = torch.cat([pol(x) for x in X.split(4096)])
        d = a1 - a0
        dt = d * SCALE
        legs = [j for j in range(16) if j % 4 != 3]
        wheels = [3, 7, 11, 15]
        row, row2 = [], []
        for j in range(len(CATS)):
            m = L[:, j]
            if m.sum() == 0:
                row.append("     -    ")
                row2.append("     -    ")
                continue
            row.append(f"{float(d[m].square().mean().sqrt()):10.4f}")
            row2.append(f"{float(dt[m][:, legs].square().mean().sqrt()):5.3f}/{float(dt[m][:, wheels].square().mean().sqrt()):4.2f}")
        print(lab.ljust(22) + " ".join(row))
        print("".ljust(22) + " ".join(r.rjust(10) for r in row2))

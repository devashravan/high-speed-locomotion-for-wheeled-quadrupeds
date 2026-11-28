"""Mars smoke test for arm 19: the uneven cohort's courses match its depth level, ~25 % centred, commands, t20 crossing,
scoring runs. Usage: a19_smoke.py <policy_jit.pt>"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "0")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm19_env_cfg as a19

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm19")
cfg.scene.num_envs = 1024
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(sys.argv[1], map_location="cuda:0").eval()
obs, _ = env.reset()
twist = env.command_manager.get_term("twist")
logs = []
with torch.no_grad():
    for k in range(700):
        obs, _, _, _, extras = env.step(pol(obs["actor"]))
        lg = extras.get("log", {})
        row = {kk: float(v) for kk, v in lg.items() if "a19_levels" in kk}
        if row:
            logs.append(row)
        if k in (5, 300, 699):
            u = env._xt_a15_uneven
            ids = u.nonzero().flatten()
            lvl = env._xt_a15_lvl["uneven"][ids]
            rows = env.scene.terrain.terrain_levels[ids]
            depth_of_row = torch.tensor([a19.course_depth(int(r) // 3) for r in rows.tolist()])
            want = torch.tensor([a19.UNEVEN_LEVELS_19[int(l)][1] for l in lvl.tolist()])
            x = env.scene["robot"].data.root_link_pos_w[ids, 0] - env.scene.env_origins[ids, 0]
            print(f"step {k}: uneven {ids.numel()}, levels {torch.bincount(lvl, minlength=4).tolist()}, rows match depth "
                  f"{bool((depth_of_row - want).abs().max() < 1e-6)}, centred {float(env._xt_a19_centred[ids].float().mean()):.2f}, "
                  f"cmd {sorted(set(round(v, 2) for v in twist._dash_cmd[ids, 0].tolist()))[:6]}..., x max {float(x.max()):.1f}, "
                  f"t20 set {int(torch.isfinite(env._xt_a19_t20[ids]).sum())}")
print("curriculum logs seen:", len(logs), logs[-1] if logs else None)

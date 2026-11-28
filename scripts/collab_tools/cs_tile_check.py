"""CleanScratch-1: the six-tile terrain on the real simulator. Robots per column, ground class per column, heights of
every tile kind at row 0 and at the top row, simulation speed at 4096 robots, and what a wheels-only robot does on each
tile kind at row 0 and (moved there) at the top row. Usage: cs_tile_check.py [num_envs=4096]"""
import importlib
import sys
import time
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 9
cfg.scene.num_envs = N
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
print("build %.1f s" % (time.time() - t0))
env.reset()
tw = env.command_manager.get_term("twist")
terrain = env.scene.terrain
names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
print("columns:", names)
print("robots per column:", [int((terrain.terrain_types == i).sum()) for i in range(len(names))],
      "shares:", [round(float((terrain.terrain_types == i).float().mean()), 3) for i in range(len(names))])
print("class per column:", tw._col_class.tolist(), "flat column:", tw.flat_col, "rows:", int(terrain.max_terrain_level))
print("tile origins z (row 0 / top row) per column:", [(round(float(terrain.terrain_origins[0, c, 2]), 3),
                                                         round(float(terrain.terrain_origins[-1, c, 2]), 3)) for c in range(len(names))])
model = env.sim.mj_model
print("terrain geoms: %d  hfields: %d  ngeom total %d" % (
    sum(1 for g in range(model.ngeom) if model.geom_bodyid[g] == model.body("terrain").id), model.nhfield, model.ngeom))
robot = env.scene["robot"]
act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)


def drive(steps):
    fell = torch.zeros(N, dtype=torch.bool, device=env.device)
    rr = torch.zeros(N, dtype=torch.bool, device=env.device)
    t1 = time.time()
    for _ in range(steps):
        cmd = tw.command
        act.zero_()
        for j in (3, 7, 11, 15):
            act[:, j] = 1.25 * cmd[:, 0] / 0.086 / 5.0
        env.step(act)
        fell |= env.termination_manager.terminated
        rr |= env.termination_manager.get_term("cs_self_contact")
    dt = time.time() - t1
    return fell, rr, steps * N / dt


fell, rr, rate = drive(300)
print("simulation speed with zero legs / wheels-only: %.0f robot-steps per second (%.2f s per 48-step rollout)" % (rate, 48 * N / rate))
for i, name in enumerate(names):
    m = terrain.terrain_types == i
    print("  row 0  %-15s n=%4d ended by a failure in 6 s: %.3f  robot-robot contact: %.3f" % (
        name, int(m.sum()), float(fell[m].float().mean()), float(rr[m].float().mean())))
# move every hazard robot to the top row and repeat (10 cm shapes, wheels only: many should fail; this is a shape check)
top = int(terrain.max_terrain_level) - 1
terrain.terrain_levels[:] = top
terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
env.reset()
terrain.terrain_levels[:] = top
terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
env.reset()
fell, rr, rate = drive(300)
print("top row: %.0f robot-steps per second" % rate)
for i, name in enumerate(names):
    m = terrain.terrain_types == i
    z = robot.data.root_link_pos_w[m, 2]
    print("  row %d %-15s n=%4d ended by a failure in 6 s: %.3f  robot-robot contact: %.3f  trunk z now %.3f..%.3f" % (
        top, name, int(m.sum()), float(fell[m].float().mean()), float(rr[m].float().mean()), float(z.min()), float(z.max())))
env.close()

"""Dump a task's effective env + rl config: rewards, terminations, events, curricula, obs, actuators, sim, terrain,
MoE and algorithm (DISTIL_PROGRESS.md §2 audits the csw_sprint task with it).

    PYTHONPATH=. python scripts/distil/dump_cfg.py <task id> > cfg.txt
"""
import dataclasses, sys
import mjlab.tasks  # noqa
import xterra_loco.mjlab.tasks  # noqa: registers
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = sys.argv[1]
env = load_env_cfg(TASK)
rl = load_rl_cfg(TASK)

def short(v):
    s = repr(v)
    return s if len(s) < 160 else s[:157] + "..."

print("== rewards (weight, func, params)")
for k, t in env.rewards.items():
    if t is None: continue
    print(f"  {k:34s} {t.weight:>9.4g}  {getattr(t.func,'__name__',t.func)}  {short({a:b for a,b in (t.params or {}).items() if a not in ('asset_cfg','sensor_cfg')})}")
print("== terminations")
for k, t in env.terminations.items():
    if t is None: continue
    print(f"  {k:24s} time_out={t.time_out} {getattr(t.func,'__name__',t.func)} {short(t.params)}")
print("== events")
for k, t in env.events.items():
    if t is None: continue
    p = {a: b for a, b in (t.params or {}).items() if a not in ("asset_cfg",)}
    print(f"  {k:24s} {t.mode:9s} {getattr(t.func,'__name__',t.func)} {short(p)}")
print("== curriculum")
for k, t in env.curriculum.items():
    if t is None: continue
    print(f"  {k:24s} {getattr(t.func,'__name__',t.func)} {short(t.params)}")
print("== observations")
for g, grp in env.observations.items():
    terms = list(grp.terms.keys()) if hasattr(grp, "terms") else []
    print(f"  {g}: history={getattr(grp,'history_length',None)} terms={terms}")
print("== actuators")
for a in env.scene.entities["robot"].articulation.actuators:
    print("  ", type(a).__name__, a.target_names_expr, {k: getattr(a, k) for k in ("effort_limit","velocity_limit","delay_min_lag","delay_max_lag") if hasattr(a, k)})
print("== sim", env.sim.mujoco.timestep, env.decimation, env.episode_length_s)
tg = env.scene.terrain.terrain_generator
print("== terrain", {k: (v.proportion, type(v).__name__) for k, v in tg.sub_terrains.items()}, "size", tg.size, "rows", tg.num_rows)
print("== twist ranges", env.commands["twist"].ranges)
print("== rl actor", {k: v for k, v in dataclasses.asdict(rl.actor).items() if k not in ("distribution_cfg",)})
print("== rl alg", rl.algorithm.class_name, {k: v for k, v in dataclasses.asdict(rl.algorithm).items() if "coef" in k or "std" in k or "route" in k or "schedule" in k})

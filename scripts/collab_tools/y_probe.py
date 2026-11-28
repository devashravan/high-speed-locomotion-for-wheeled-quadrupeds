"""Print the reward manifest, events (friction), commands and runner cfg of Phase4-Arm21W2A (W3B's env)."""
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm21_env_cfg import arm21w2a_env_cfg, arm21w3a_runner_cfg

cfg = arm21w2a_env_cfg(False)
for k, r in cfg.rewards.items():
    f = r.func
    print(f"R {k:28s} w {r.weight:+8.4f} func {getattr(f, '__name__', type(f).__name__)} params {r.params}")
for k, e in cfg.events.items():
    ps = {a: b for a, b in (e.params or {}).items() if a != "asset_cfg"}
    print("E", k, getattr(e.func, "__name__", e.func), e.mode, ps)
tw = cfg.commands["twist"]
print("CMD", type(tw).__name__, {k: v for k, v in vars(tw).items() if not k.startswith("_")})
print("SENSORS", [getattr(s, "name", s) for s in getattr(cfg.scene, "sensors", [])])
rc = arm21w3a_runner_cfg()
print("ALG", rc.algorithm)
print("ACTOR", getattr(rc, "actor", None))
print("save", rc.save_interval, "steps", rc.num_steps_per_env)

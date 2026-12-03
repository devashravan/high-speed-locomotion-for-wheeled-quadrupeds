"""Mars probe (1 Dec): list the terminations, contact sensors and contact rewards of the ObjD2 training task as m14 ran it."""
import inspect, os, sys
os.environ.setdefault("XT_B_TERM_ALL", "1"); os.environ.setdefault("XT_B_TASK", "ObjD2")
sys.path.insert(0, os.path.expanduser("~/claude_stab"))
import xterra_loco.mjlab.tasks  # noqa
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm21s_env_cfg as M
cfg = M.arm21d2_env_cfg()
print("== terminations")
for k, t in cfg.terminations.items():
    f = t.func; src = ""
    try: src = inspect.getsource(f if inspect.isfunction(f) else type(f))
    except Exception: pass
    print(f"  {k:22s} {getattr(f,'__module__','?').split('.')[-1]}.{getattr(f,'__name__',type(f).__name__)} time_out={t.time_out} "
          f"flat_mask={'_flat_tile' in src or 'on_flat' in src} params={t.params}")
print("== sensors")
for s in cfg.scene.sensors:
    print("  ", s.name, type(s).__name__, {k: v for k, v in vars(s).items() if k in ("primary", "secondary", "geoms", "body", "track_air_time", "fields")})
print("== contact rewards")
for k, r in cfg.rewards.items():
    if "contact" in k or "coll" in k or "fail" in k:
        print(f"  {k:22s} w={r.weight} {getattr(r.func,'__name__',type(r.func).__name__)} params={r.params}")

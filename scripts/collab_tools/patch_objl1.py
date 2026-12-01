"""Launch run L1 (1 Dec 2026; the team lead: "Train launch on obstacles but maintain all stability etc", scope "uneven , flat ,
upto 10cm blocks , pushes , delays , 10kg payloads etc", "Go, dip mean <= 4"; plan collab/PLAN_M15_LAUNCH.md with GPT 200 / 201).
Idempotent patch; apply AFTER patch_objd2.py. Adds task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjL1 =
ObjD2 (exactly as m14 trained) plus:

  L cohort   at a reset, XT_L1_FRAC of the envs (default 0.20) become launch envs, by spawn column so that the cohort is
             XT_L1_MIX = flat / obstacles (blocks 2-10 cm) / random_rough (default 0.40 / 0.35 / 0.25). They start at the
             tile centre, standing, facing along their column (as the Arm10 / Arm15 aligned starts), on a uniformly drawn
             curriculum row (blocks and rough: every height equally often), and dash at XT_L1_CMD (7.0 = the package
             maximum the team eval commands), step command, never a cruise dash. Flat unloaded ones keep Arm20a's
             0-3 s stand first. Protected like the pure rows (background payload / pushes skip them, M2 pushes 30 % of
             them from 3-7 s); their own payload: 10 kg on XT_L1_LOAD (0.30) of them, half centred, half one of the 8
             off-centre full-extent cases (+-7 cm x / y, +14 cm z). Action delay 0 / 10 / 20 ms (XT_L1_LAGS 0,2,4 physics
             steps at XT_L1_LAGP 0.30,0.35,0.35) on all 16 actuators.
  release    extras["l1_release"] = L env, dash, inside [stand end, stand end + XT_L1_WIN) (3 s), not within 4 s after a
             push. LaunchBCPPO (patch_objl1_alg.txt) gives those transitions BC weight 0; every other transition keeps
             the parent (m14) at weight 1 x lambda.
  rewards    on the release window only (weights x step_dt by the manager):
               l1_prog   +W  forward speed along the spawn heading / (cmd x win), clipped to [-2, 8] m/s (max total ~ W)
               l1_dip    -W  ((nose-down pitch - 3.8 deg) / 2 deg)^2, capped at 4      (m14's own launch dip mean is 3.8)
               l1_up     -W  ((nose-up pitch - 1.0 deg) / 2 deg)^2, capped at 4
               l1_gap    -W  ((0.290 - same-side wheel-centre distance) / 0.02)^2, capped at 4   (gate 288.1 mm)
               l1_hip    -W  sum_hips (( |q - q_default| - 0.05 rad) / 0.05)^2, capped at 4 each  (leg spread)
               l1_wheel  -W  sum_wheels ((|wheel speed| - 40) / 2)^2, capped at 4 each             (40-41 rad/s rule)
             calf-vs-terrain stays the inherited limb_contact cost; falls / contacts end the episode (-100 failure).
  contact    b1_contact also ends the episode on the `self_contact` latch (hip subtrees vs the base subtree = a leg or
             wheel against the trunk OR another leg), every tile, from the second policy step (XT_L1_SELF=1). The team
             eval fails a run on ANY robot-robot contact; m14's task only charged leg-trunk contact -4.
  stats      l1_stats/*: cohort share by terrain, loaded share, lag shares, release share, window distance per terrain,
             window falls / contact ends per terrain, self-contact-only ends.
Usage: patch_objl1.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")
ALG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch_objl1_alg.txt"), encoding="utf-8").read()

ENV = '''

# ===================== Launch run L1 (1 Dec): launch cohort on flat / blocks / rough, BC released in the launch window =====================
import math as _l1_math  # noqa: E402
from dataclasses import dataclass as _l1_dataclass  # noqa: E402

from mjlab.envs.mdp.events import reset_root_state_uniform as _l1_reset_root  # noqa: E402
from mjlab.managers import EventTermCfg as _L1EventTermCfg  # noqa: E402
from mjlab.managers.event_manager import RecomputeLevel as _L1Recompute, requires_model_fields as _l1_fields  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import FULL_EXTENT_CASES as _L1_CASES  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_whole_body_com as _l1_set_payload  # noqa: E402

L1_FRAC = float(os.environ.get("XT_L1_FRAC", 0.20))
L1_MIX = tuple(float(v) for v in os.environ.get("XT_L1_MIX", "0.40,0.35,0.25").split(","))
L1_COLS = ("flat", "obstacles", "random_rough")
L1_CMD = float(os.environ.get("XT_L1_CMD", 7.0))
L1_WIN = float(os.environ.get("XT_L1_WIN", 3.0))
L1_LOAD = float(os.environ.get("XT_L1_LOAD", 0.30))
L1_LAGS = tuple(int(v) for v in os.environ.get("XT_L1_LAGS", "0,2,4").split(","))
L1_LAGP = tuple(float(v) for v in os.environ.get("XT_L1_LAGP", "0.30,0.35,0.35").split(","))
L1_SELF = os.environ.get("XT_L1_SELF", "1") == "1"
L1_STAND = float(os.environ.get("XT_L1_STAND", 1.0))
L1_FAIL = float(os.environ.get("XT_L1_FAIL", 100.0))
L1_W = {k: float(os.environ.get(f"XT_L1_W_{k.upper()}", v)) for k, v in
        (("prog", 3.0), ("dip", 1.0), ("up", 1.0), ("gap", 1.0), ("hip", 0.5), ("wheel", 0.5))}
L1_DIP0, L1_UP0, L1_PSCALE = _l1_math.radians(3.8), _l1_math.radians(1.0), _l1_math.radians(2.0)
L1_GAP0, L1_GAPS, L1_HIP0, L1_WMAX = 0.290, 0.02, 0.05, 40.0
L1_REC_S = 4.0
assert len(L1_MIX) == 3 and abs(sum(L1_MIX) - 1.0) < 1e-6 and 0.0 <= L1_FRAC <= 0.6, (L1_MIX, L1_FRAC)
assert len(L1_LAGS) == len(L1_LAGP) and all(0 <= v <= B1_MAX_LAG for v in L1_LAGS), (L1_LAGS, L1_LAGP)


def _l1_state(env):
    st = env.__dict__.get("_xt_l1_st")
    if st is None:
        n, dev = env.num_envs, env.device
        z = torch.zeros(n, device=dev)
        st = env._xt_l1_st = {"dir": torch.zeros(n, 2, device=dev), "p0": torch.zeros(n, 2, device=dev),
                              "done": torch.zeros(n, dtype=torch.bool, device=dev), "dist": z.clone(),
                              "init": torch.zeros(n, dtype=torch.bool, device=dev),
                              "col": torch.full((n,), -1, dtype=torch.long, device=dev),
                              "sum": {}}
        env._xt_l1 = torch.zeros(n, dtype=torch.bool, device=dev)
    return st


def _l1_acc(env, key, value):
    s = _l1_state(env)["sum"]
    a = s.get(key)
    if a is None:
        a = s[key] = torch.zeros(2, device=env.device)
    a += torch.stack((torch.ones((), device=env.device) * value.numel(), value.float().sum()))


def _l1_wrap_reset(orig):
    def _reset_l1(env, env_ids, pose_range, velocity_range, **kw):
        orig(env, env_ids, pose_range, velocity_range, **kw)
        st = _l1_state(env)
        terrain = env.scene.terrain
        names = tuple(env.cfg.commands["twist"].dash_terrains)
        cols = terrain.terrain_types[env_ids].long()
        share = torch.bincount(terrain.terrain_types.long(), minlength=len(names)).float() / env.num_envs
        p = torch.zeros(env_ids.numel(), device=env.device)
        for nm, mx in zip(L1_COLS, L1_MIX):
            c = names.index(nm)
            p = torch.where(cols == c, torch.full_like(p, min(1.0, L1_FRAC * mx / max(float(share[c]), 1e-6))), p)
        pick = torch.rand(env_ids.numel(), device=env.device) < p
        env._xt_l1[env_ids] = pick
        st["done"][env_ids] = False
        st["init"][env_ids] = False
        st["col"][env_ids] = torch.where(pick, cols, torch.full_like(cols, -1))
        ids = env_ids[pick]
        if ids.numel() == 0:
            return
        env._xt_pure[ids] = True              # background payload / pushes skip them; their payload comes last
        env._xt_force_dash[ids] = True
        env._xt_arm10_exam[ids] = False
        for nm in ("_xt_flat_extension", "_xt_a15_launch", "_xt_a15_uneven"):
            f = getattr(env, nm, None)
            if f is not None:
                f[ids] = False
        flat = names.index("flat")
        hz = ids[terrain.terrain_types[ids].long() != flat]
        if hz.numel():                         # blocks / rough: every curriculum row (height) equally often
            nrows = terrain.terrain_origins.shape[0]
            rows = torch.randint(nrows, (hz.numel(),), device=env.device)
            terrain.terrain_levels[hz] = rows
            terrain.env_origins[hz] = terrain.terrain_origins[rows, terrain.terrain_types[hz].long()]
        east = env.scene.env_origins[ids, 0] < 0
        for m, yaw in ((east, 0.0), (~east, _l1_math.pi)):
            sub = ids[m]
            if sub.numel():
                pose = dict(pose_range, x=(0.0, 0.0), y=(0.0, 0.0), yaw=(yaw, yaw))
                _l1_reset_root(env, sub, pose_range=pose, velocity_range={})
    return _reset_l1


def _l1_init(env, st):
    """Heading and start point of each L episode, read from the simulator at its first policy step (the root state
    written by the reset is not read back before the next physics step)."""
    new = env._xt_l1 & ~st["init"] & (env.episode_length_buf >= 1)
    if bool(new.any()):
        robot = env.scene["robot"]
        q = robot.data.root_link_quat_w[new]                       # w, x, y, z
        yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        st["dir"][new] = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=1)
        st["p0"][new] = robot.data.root_link_pos_w[new, :2]
        st["init"] |= new


@_l1_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=_L1Recompute.set_const)
def _l1_payload(env, env_ids, asset_cfg):
    """Last reset event: the L cohort's payload (10 kg, half centred, half off-centre) and its action delay."""
    l1 = getattr(env, "_xt_l1", None)
    if l1 is None:
        return
    ids = env_ids[l1[env_ids]]
    if ids.numel() == 0:
        return
    if not hasattr(env, "_xt_loaded"):
        env._xt_loaded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._xt_loaded[ids] = False
    load = ids[torch.rand(ids.numel(), device=env.device) < L1_LOAD]
    if load.numel():
        off = torch.rand(load.numel(), device=env.device) < 0.5
        case = torch.where(off, torch.randint(1, len(_L1_CASES), (load.numel(),), device=env.device),
                           torch.zeros(load.numel(), dtype=torch.long, device=env.device))
        for c in case.unique().tolist():
            sub = load[case == c]
            x, y, z = _L1_CASES[c]
            _l1_set_payload(env, sub, mass_range=(10.0, 10.0), shift_x=(x, x), shift_y=(y, y), shift_z=(z, z),
                            zero_frac=0.0, corner_frac=0.0, asset_cfg=asset_cfg)
        env._xt_loaded[load] = True
    if hasattr(env, "_xt_b1_lag"):
        pl = torch.tensor(L1_LAGP, device=env.device)
        lag = torch.tensor(L1_LAGS, dtype=torch.long, device=env.device)[torch.multinomial(pl, ids.numel(), replacement=True)]
        env._xt_b1_lag[ids] = lag
        for a in env.scene["robot"].actuators:
            a.set_lags(lag, ids)


def _l1_cmd_cfg(base):
    @_l1_dataclass(kw_only=True)
    class L1CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class L1Command(cls):
                def _fixed_dash_speed(self, ids, u):
                    out = super()._fixed_dash_speed(ids, u)
                    l1 = getattr(self._env, "_xt_l1", None)
                    return out if l1 is None else torch.where(l1[ids], torch.full_like(out, L1_CMD), out)

                def _dash_lane(self, env_ids):
                    super()._dash_lane(env_ids)
                    l1 = getattr(self._env, "_xt_l1", None)
                    if l1 is None or env_ids.numel() == 0:
                        return
                    new = env_ids[l1[env_ids] & self.is_dash_env[env_ids] & self._resetting[env_ids]]
                    if new.numel() == 0:
                        return
                    self.is_cruise_env[new] = False
                    if hasattr(self, "dash_profile"):
                        self.dash_profile[new] = 0                 # a step command, as the team eval
                    self._dash_cmd[new] = 0.0
                    self._dash_cmd[new, 0] = L1_CMD
                    self.vel_command_b[new] = self._dash_cmd[new]
                    self.vel_command_w[new] = self._dash_cmd[new]
                    # GPT 202: every L episode stands U(0, 1) s at zero command first (the team eval settles 1 s);
                    # Arm20a's _update_command holds the command at 0 until then (any tile, any load)
                    stand = getattr(self._env, "_xt_a20a_stand", None)
                    if stand is None:
                        stand = self._env._xt_a20a_stand = torch.zeros(self._env.num_envs, device=self._env.device)
                    stand[new] = torch.rand(new.numel(), device=self._env.device) * L1_STAND

                def _update_command(self):
                    super()._update_command()
                    # GPT 202: the team eval's line hold on EVERY L dash (the inherited M2 line covers half the fleet)
                    e = self._env
                    l1, st = getattr(e, "_xt_l1", None), e.__dict__.get("_xt_m2_line")
                    if l1 is None or st is None:
                        return
                    from .phase4_arm15_env_cfg import line_hold_wz
                    c = self.vel_command_b
                    on = l1 & ~st["sel"] & self.is_dash_env & (c[:, 0] > 5.0) & (c[:, 1].abs() < 1e-3) & (e.episode_length_buf > 1)
                    ids = on.nonzero(as_tuple=False).flatten()
                    if ids.numel():
                        data = self.robot.data
                        dxy = data.root_link_pos_w[ids, :2].to(st["xy"].dtype) - st["xy"][ids]
                        ry = st["yaw"][ids]
                        dy = -torch.sin(ry) * dxy[:, 0] + torch.cos(ry) * dxy[:, 1]
                        wz = line_hold_wz(data.heading_w[ids].to(ry.dtype), dy, ry)
                        self.vel_command_b[ids, 2] = wz.to(c.dtype)

            cmd.__class__ = L1Command
            return cmd

    return L1CommandCfg


def _l1_window(env):
    l1 = getattr(env, "_xt_l1", None)
    if l1 is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    tw = env.command_manager.get_term("twist")
    t = env.episode_length_buf.float() * env.step_dt
    stand = getattr(env, "_xt_a20a_stand", None)
    s0 = torch.zeros_like(t) if stand is None else stand
    return l1 & tw.is_dash_env & (t >= s0) & (t < s0 + L1_WIN) & (env.episode_length_buf > 1)


def _l1_mask_term(env):
    m = _l1_window(env)
    tp = env.__dict__.get("_xt_m2_tpush")
    if tp is not None:
        m = m & ~(tp < L1_REC_S)
    env.extras["l1_release"] = m
    _l1_acc(env, "release_frac", m)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _l1_joint_ids(env, key):
    c = env.__dict__.setdefault("_xt_l1_jids", {})
    if key not in c:
        names = list(env.scene["robot"].joint_names)
        ids = [i for i, n in enumerate(names) if key in n]
        assert len(ids) == 4, (key, names)
        c[key] = torch.tensor(ids, device=env.device)
    return c[key]


def _l1_prog(env):
    st = _l1_state(env)
    _l1_init(env, st)
    w = _l1_window(env) & st["init"]
    robot = env.scene["robot"]
    v = (robot.data.root_link_lin_vel_w[:, :2] * st["dir"]).sum(dim=1).clamp(-2.0, 8.0)
    # window distance, recorded once when the window ends (stats per spawn terrain)
    t = env.episode_length_buf.float() * env.step_dt
    stand = getattr(env, "_xt_a20a_stand", None)
    s0 = torch.zeros_like(t) if stand is None else stand
    end = env._xt_l1 & ~st["done"] & (t >= s0 + L1_WIN)
    if bool(end.any()):
        d = ((robot.data.root_link_pos_w[:, :2] - st["p0"]) * st["dir"]).sum(dim=1)
        for k, nm in enumerate(L1_COLS):
            names = tuple(env.cfg.commands["twist"].dash_terrains)
            m = end & (st["col"] == names.index(nm))
            if bool(m.any()):
                _l1_acc(env, f"win_dist_{nm}", d[m])
        st["done"] |= end
    return torch.where(w, v / (L1_CMD * L1_WIN), torch.zeros_like(v))


def _l1_pitch(env):
    g = env.scene["robot"].data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)
    return torch.asin(g)                      # + = nose down (as phase4_arm10_env_cfg._pitch_cost)


def _l1_dip(env):
    c = ((_l1_pitch(env) - L1_DIP0) / L1_PSCALE).clamp(0.0, 2.0).square()
    return torch.where(_l1_window(env), c, torch.zeros_like(c))


def _l1_up(env):
    c = ((-_l1_pitch(env) - L1_UP0) / L1_PSCALE).clamp(0.0, 2.0).square()
    return torch.where(_l1_window(env), c, torch.zeros_like(c))


def _l1_gap(env):
    from .phase4_arm20a_env_cfg import _wheel_ids
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]                # FL, RL, FR, RR
    dmin = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    c = ((L1_GAP0 - dmin) / L1_GAPS).clamp(0.0, 2.0).square()
    w = _l1_window(env)
    if bool(w.any()):
        _l1_acc(env, "win_gap_min_mm", 1000.0 * dmin[w])
    return torch.where(w, c, torch.zeros_like(c))


def _l1_hip(env):
    data = env.scene["robot"].data
    ids = _l1_joint_ids(env, "hip")
    dq = (data.joint_pos[:, ids] - data.default_joint_pos[:, ids]).abs()
    c = ((dq - L1_HIP0) / L1_HIP0).clamp(0.0, 2.0).square().sum(dim=1)
    return torch.where(_l1_window(env), c, torch.zeros_like(c))


def _l1_wheel(env):
    data = env.scene["robot"].data
    wv = data.joint_vel[:, _l1_joint_ids(env, "wheel")].abs()
    c = ((wv - L1_WMAX) / 2.0).clamp(0.0, 2.0).square().sum(dim=1)
    w = _l1_window(env)
    if bool(w.any()):
        _l1_acc(env, "win_wheel_max", wv[w].max(dim=1).values)
    return torch.where(w, c, torch.zeros_like(c))


def _l1_contact(env):
    hit = _b1b_contact(env)
    if L1_SELF:
        s = env.scene["self_contact"]
        own = s.touched & (env.episode_length_buf > 1)
        only = own & ~hit
        _l1_acc(env, "self_only_end", only)
        if bool(only.any()):                   # where do trunk-only contacts happen (smoke diagnosis)
            robot = env.scene["robot"]
            v = robot.data.root_link_lin_vel_b[:, 0].abs()
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
            tw = env.command_manager.get_term("twist")
            ld = getattr(env, "_xt_loaded", torch.zeros_like(only))
            for k, m in (("slow", v < 0.5), ("mid", (v >= 0.5) & (v < 3.0)), ("fast", v >= 3.0),
                         ("tilt30", tilt > 0.52), ("dash", tw.is_dash_env), ("loaded", ld),
                         ("turncmd", tw.command[:, 2].abs() > 0.3), ("early1s", env.episode_length_buf.float() * env.step_dt < 1.0)):
                _l1_acc(env, f"self_only_{k}", m[only])
        hit = hit | own
    l1 = getattr(env, "_xt_l1", None)
    if l1 is not None:
        w = _l1_window(env)
        st = _l1_state(env)
        names = tuple(env.cfg.commands["twist"].dash_terrains)
        for nm in L1_COLS:
            m = l1 & (st["col"] == names.index(nm))
            if bool(m.any()):
                _l1_acc(env, f"contact_end_{nm}", hit[m])
                _l1_acc(env, f"contact_end_win_{nm}", (hit & w)[m])
    return hit


def _l1_fail(env):
    """GPT 202: one failure charge for an L episode that ends by ANY termination other than a time-out (fall,
    trunk-terrain, robot-robot contact); b1_contact_fail already charges contacts on every env, so those are not
    charged twice here."""
    l1 = getattr(env, "_xt_l1", None)
    tm = env.termination_manager
    if l1 is None:
        return torch.zeros(env.num_envs, device=env.device)
    bad = tm.terminated & ~tm.get_term("b1_contact")
    return (l1 & bad).float()


def _l1_stats(env, env_ids):
    out = {}
    st = env.__dict__.get("_xt_l1_st")
    if st is None:
        return out
    for key, a in st["sum"].items():
        cnt, total = (float(v) for v in a)
        if cnt > 0:
            out[key] = total / cnt
        a.zero_()
    l1 = env._xt_l1
    names = tuple(env.cfg.commands["twist"].dash_terrains)
    out["cohort_frac"] = float(l1.float().mean())
    for nm in L1_COLS:
        out[f"cohort_{nm}_frac"] = float((l1 & (st["col"] == names.index(nm))).float().mean())
    ld = getattr(env, "_xt_loaded", None)
    if ld is not None and bool(l1.any()):
        out["cohort_loaded_frac"] = float(ld[l1].float().mean())
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is not None and bool(l1.any()):
        for v in L1_LAGS:
            out[f"cohort_lag{v}_frac"] = float((lag[l1] == v).float().mean())
    return out


def arm21l1_env_cfg(play=False):
    cfg = arm21d2_env_cfg(play)
    if play:
        return cfg
    rb = cfg.events["reset_base"]
    rb.func = _l1_wrap_reset(rb.func)
    asset = cfg.events["push_force"].params["asset_cfg"]
    cfg.events["l1_payload"] = _L1EventTermCfg(func=_l1_payload, mode="reset", params={"asset_cfg": asset})
    assert list(cfg.events.keys())[-1] == "l1_payload" and "b1_set_lag" in cfg.events, list(cfg.events.keys())
    cfg.commands["twist"] = _l1_cmd_cfg(cfg.commands["twist"])(**vars(cfg.commands["twist"]))
    assert cfg.terminations["b1_contact"].func is _b1b_contact, "L1: b1_contact anchor"
    cfg.terminations["b1_contact"] = TerminationTermCfg(func=_l1_contact)
    cfg.terminations["l1_release"] = TerminationTermCfg(func=_l1_mask_term)
    r = cfg.rewards
    r["l1_prog"] = RewardTermCfg(func=_l1_prog, weight=L1_W["prog"])
    r["l1_dip"] = RewardTermCfg(func=_l1_dip, weight=-L1_W["dip"])
    r["l1_up"] = RewardTermCfg(func=_l1_up, weight=-L1_W["up"])
    r["l1_gap"] = RewardTermCfg(func=_l1_gap, weight=-L1_W["gap"])
    r["l1_hip"] = RewardTermCfg(func=_l1_hip, weight=-L1_W["hip"])
    r["l1_wheel"] = RewardTermCfg(func=_l1_wheel, weight=-L1_W["wheel"])
    if L1_FAIL > 0.0:
        r["l1_fail"] = RewardTermCfg(func=_l1_fail, weight=-L1_FAIL)
    cfg.curriculum["l1_stats"] = CurriculumTermCfg(func=_l1_stats)
    return cfg


def arm21l1_runner_cfg():
    cfg = arm21d2_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.joint_bc:LaunchBCPPO"
    cfg.algorithm.anchor_mask_key = "l1_release"
    return cfg
# ===================== end Launch run L1 =====================
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21l1_env_cfg, arm21l1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjL1",
    env_cfg=arm21l1_env_cfg(),
    play_env_cfg=arm21l1_env_cfg(play=True),
    rl_cfg=arm21l1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

ALG_HEAD, ALG_END = "# ===== Launch run L1 LaunchBCPPO (1 Dec) =====", "# ===== end Launch run L1 LaunchBCPPO ====="
ENV_HEAD = "# ===================== Launch run L1 (1 Dec): launch cohort on flat / blocks / rough, BC released in the launch window ====================="
ENV_END = "# ===================== end Launch run L1 ====================="
assert ALG_HEAD in ALG and ALG_END in ALG and ENV_HEAD in ENV and ENV_END in ENV
targets = (
    (os.path.join(root, "xterra_loco", "mjlab", "rl", "joint_bc.py"), ALG, "class LaunchBCPPO(", ALG_HEAD, ALG_END,
     ("class TrackBCPPO(JointBCPPO):",)),
    (os.path.join(d, "phase4_arm21s_env_cfg.py"), ENV, "def arm21l1_env_cfg(", ENV_HEAD, ENV_END,
     ("def arm21d2_env_cfg(", "def arm21d2_runner_cfg(", "def _b1b_contact(", "B1_MAX_LAG = ")),
    (os.path.join(d, "__init__.py"), REG, 'Phase4-ObjL1"', None, None, ('Phase4-ObjD2"',)),
)
for path, block, marker, head, end, anchors in targets:
    s = open(path, encoding="utf-8", newline="").read()
    name = os.path.basename(path)
    for a in anchors:
        assert a in s, f"L1_PATCH_ANCHOR: {path}: {a!r} not found"
    compile(block, name + " L1 block", "exec")
    eol = "\r\n" if "\r\n" in s else "\n"
    body = block.replace("\n", eol).strip("\r\n")
    suffix = ""
    if marker in s:
        if head is None or body in s:
            print("already patched:", name)
            continue
        assert s.count(head) == 1 and s.count(end) == 1, f"L1_PATCH_MARKERS: {path}"
        i = s.index(head)
        suffix = s[s.index(end, i) + len(end):].strip("\r\n")
        s = s[:i]
        print("replacing the installed L1 block:", name)
    new = s.rstrip("\r\n") + eol + eol + eol + body + eol + ((eol + eol + suffix + eol) if suffix else "")
    compile(new, path, "exec")
    open(path, "w", encoding="utf-8", newline="").write(new)
    print("patched:", name)

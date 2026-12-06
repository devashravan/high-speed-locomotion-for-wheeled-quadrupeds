"""Tiger (6 Dec 2026): m36b @6997 + the corner-payload fix, as one more arm of the plan 41 / 42 route (full resume of
m36b, copy rows anchored to m36b itself, wheel at the 33-35 rad/s endpoint). Launcher: scripts/rl_ownfast/tiger_train.sh.

What m36b does with 10 kg at (+7, +7, +14) cm and 3 x 250 N pushes (speed ladder rung ``corner10``, deploy_w35): it
leans toward the loaded side before any push (about -3 deg standing, -8 to -10 deg at 3-7 m/s commands, yaw rate
wobbling +-0.4-0.5 rad/s) and a push toward the load turns the lean into a roll-over. It falls at -1, 0, 3 and 7 m/s.
Its own training already had 10 kg corner cases and 250 N side pushes, but every loaded row was held to the parent by
the copy loss (lambda 1000), so PPO never changed them.

Tiger = Phase4-W33 (m22's task and copy loss, as plan 41 / 42 run it from m36b) plus:

1. **More side / corner loads** (``payload_full_cases``): 30 % -> XT_TG_PAY (45 %) of resets, the case list weighted to
   the four corners and the two sides (about 70 % of the cases carry a sideways COM offset), mass drawn per robot from
   XT_TG_KGS (10 / 12.5 / 15 kg; the case event used a fixed 10 kg).
2. **Pushes at the loaded side** (``push_force``): m22's push (250 N, 0.1 s, lateral) with, for XT_TG_PUSH_LOAD (50 %)
   of the pushes on side-loaded robots, the force aimed at the loaded side (+-XT_TG_SPREAD deg); loaded robots wait
   x XT_TG_CD (0.6) as long between pushes.
3. **Level under load at every speed** (``tg_level``, -XT_TG_LEVEL_W): roll beyond 2 deg (units of 4 deg, squared) plus
   0.5 x roll rate squared, x 0 unloaded -> x 1 at 10 kg. No command gate.
4. **No yaw wobble under load** (``tg_yaw``, -XT_TG_YAW_W): (wz - wz_cmd)^2 / 0.5^2 on straight commands, same weight.
5. **Copy released where the fix happens**: extras["tg_mask"] = side-loaded robots (|COM y| >= XT_TG_Y_MIN, >= 5 kg) or
   loaded robots within XT_TG_PUSH_S of a push; the copy loss (rl/joint_bc_m22.py, XT_TG_BCW) scales those rows' copy
   weight by XT_TG_BCW (0.1). Unloaded, centre-loaded and unpushed rows keep the full m36b copy (speed, 20 kg centre
   loads, launch).

Logged per step: Tiger/loaded_share, Tiger/side_share, Tiger/mask_share, Tiger/roll_side_deg, Tiger/lean_to_load_deg
(+ = the loaded side is the low side), Tiger/roll_unloaded_deg, Tiger/aimed_pushes.
"""

from __future__ import annotations

import math
import os

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import FULL_EXTENT_CASES, payload_full_extent_cases

from .phase4_m22_env_cfg import _M2Push
from .phase4_w33_env_cfg import w33_env_cfg, w33_runner_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


TG_PAY = _f("XT_TG_PAY", 0.45)
TG_KGS = tuple(float(v) for v in os.environ.get("XT_TG_KGS", "10,12.5,15").split(","))
TG_PUSH_LOAD = _f("XT_TG_PUSH_LOAD", 0.5)
TG_SPREAD = math.radians(_f("XT_TG_SPREAD", 35.0))
TG_CD = _f("XT_TG_CD", 0.6)
TG_LEVEL_W = _f("XT_TG_LEVEL_W", 2.0)
TG_YAW_W = _f("XT_TG_YAW_W", 0.5)
TG_FREE_DEG = _f("XT_TG_FREE_DEG", 2.0)
TG_Y_MIN = _f("XT_TG_Y_MIN", 0.02)
TG_PUSH_S = _f("XT_TG_PUSH_S", 2.0)
TG_KG0, TG_KG_FULL = 3.0, 10.0

_CORNERS = tuple(c for c in FULL_EXTENT_CASES if c[0] != 0.0 and c[1] != 0.0)
_SIDES = tuple(c for c in FULL_EXTENT_CASES if c[0] == 0.0 and c[1] != 0.0)


def tiger_cases(base: tuple) -> tuple:
    """m36b's case list plus the four corners twice more and the two sides once more."""
    return tuple(base) + _CORNERS + _CORNERS + _SIDES


# ------------------------------------------------------------------ load state
def load_state(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(loaded [n] bool, payload kg [n], lateral COM shift y [n], + = left), valid for the current episode only:
    env._xt_payload_kg / _shift keep the last loaded episode's values, so they are gated by env._xt_loaded."""
    n, dev = env.num_envs, env.device
    loaded = env.__dict__.get("_xt_loaded")
    kg = env.__dict__.get("_xt_payload_kg")
    sh = env.__dict__.get("_xt_payload_shift")
    if loaded is None or kg is None or sh is None:
        z = torch.zeros(n, device=dev)
        return torch.zeros(n, dtype=torch.bool, device=dev), z, z
    kg = torch.where(loaded, kg, torch.zeros_like(kg))
    y = torch.where(loaded, sh[:, 1], torch.zeros_like(kg))
    return loaded, kg, y


def load_weight(kg: torch.Tensor) -> torch.Tensor:
    return ((kg - TG_KG0) / (TG_KG_FULL - TG_KG0)).clamp(0.0, 1.0)


def _roll(env) -> torch.Tensor:
    """Roll from projected gravity, + when the LEFT side (+y) is down."""
    g = env.scene["robot"].data.projected_gravity_b
    return torch.atan2(g[:, 1], -g[:, 2])


# ------------------------------------------------------------------ events
@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
def tiger_full_cases(env, env_ids, frac: float = 0.3, mass_kg: float = 10.0, cases=FULL_EXTENT_CASES, asset_cfg=None,
                     severity_attr=None, kgs: tuple[float, ...] = (10.0,)) -> None:
    """``payload_full_extent_cases`` with the mass drawn per robot from ``kgs`` (one call per mass group; each call
    clears and re-marks only its own robots)."""
    del mass_kg
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    grp = torch.randint(len(kgs), (env_ids.numel(),), device=env.device)
    kw = {} if asset_cfg is None else {"asset_cfg": asset_cfg}
    for i, kg in enumerate(kgs):
        ids = env_ids[grp == i]
        if ids.numel():
            payload_full_extent_cases(env, ids, frac=frac, mass_kg=float(kg), cases=cases, severity_attr=severity_attr,
                                      **kw)


class TigerPush(_M2Push):
    """m22's push; for ``TG_PUSH_LOAD`` of the pushes that start on a side-loaded robot the force is re-aimed at the
    loaded side (body lateral axis toward the load, +-TG_SPREAD), and loaded robots wait x TG_CD between pushes."""

    def __call__(self, env, env_ids, **kw):
        before = self._active.clone()
        super().__call__(env, env_ids, **kw)
        started = (self._active & ~before).to(env.device)
        if not bool(started.any()):
            return
        loaded, kg, y = load_state(env)
        if TG_CD != 1.0:
            ld = started & loaded
            if bool(ld.any()):
                self._interval_time_left[ld.to(self._interval_time_left.device)] *= TG_CD
        pick = started & loaded & (kg >= 5.0) & (y.abs() >= TG_Y_MIN) & (torch.rand_like(y) < TG_PUSH_LOAD)
        st = env.__dict__.setdefault("_xt_tg_aimed", [0, 0])
        st[1] += int(started.sum())
        if not bool(pick.any()):
            return
        st[0] += int(pick.sum())
        ids = pick.nonzero(as_tuple=False).squeeze(-1)
        lo, hi = kw["force_magnitude"]
        n = ids.numel()
        mag = lo + torch.rand(n, device=self._device) * (hi - lo)
        yaw = self._asset.data.heading_w[ids.to(self._device)]
        side = torch.sign(y[ids]).to(self._device)
        ang = yaw + side * (math.pi / 2) + (torch.rand(n, device=self._device) * 2.0 - 1.0) * TG_SPREAD
        forces = torch.zeros((n, self._num_bodies, 3), device=self._device)
        forces[:, :, 0] = (mag * torch.cos(ang)).unsqueeze(1)
        forces[:, :, 1] = (mag * torch.sin(ang)).unsqueeze(1)
        self._asset.write_external_wrench_to_sim(forces, torch.zeros_like(forces), env_ids=ids.to(self._device),
                                                 body_ids=self._body_ids)


# ------------------------------------------------------------------ rewards
def tg_level(env) -> torch.Tensor:
    _, kg, _ = load_state(env)
    roll = _roll(env).abs()
    over = ((roll - math.radians(TG_FREE_DEG)).clamp(min=0.0) / math.radians(4.0)).square().clamp(max=25.0)
    rate = env.scene["robot"].data.root_link_ang_vel_b[:, 0].square().clamp(max=25.0)
    return torch.nan_to_num((over + 0.5 * rate) * load_weight(kg), nan=0.0)


def tg_yaw(env) -> torch.Tensor:
    _, kg, _ = load_state(env)
    cmd = env.command_manager.get_term("twist").command
    wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    straight = (cmd[:, 2].abs() <= 0.2).float()
    err = ((wz - cmd[:, 2]) / 0.5).square().clamp(max=25.0)
    return torch.nan_to_num(err * straight * load_weight(kg), nan=0.0)


# ------------------------------------------------------------------ copy-release mask + logging
def tg_mask_term(env) -> torch.Tensor:
    """extras["tg_mask"] for the copy loss: side-loaded robots, or loaded robots shortly after a push. Never ends an
    episode. Also logs the Tiger statistics."""
    loaded, kg, y = load_state(env)
    side = loaded & (kg >= 5.0) & (y.abs() >= TG_Y_MIN)
    t = env.__dict__.get("_xt_m2_tpush")
    pushed = (t < TG_PUSH_S) if t is not None else torch.zeros_like(loaded)
    m = side | (loaded & pushed)
    env.extras["tg_mask"] = m.clone()
    if int(env.common_step_counter) % 24 == 0:
        roll = _roll(env)
        lg = env.extras.setdefault("log", {})
        lg["Tiger/loaded_share"] = float(loaded.float().mean())
        lg["Tiger/side_share"] = float(side.float().mean())
        lg["Tiger/mask_share"] = float(m.float().mean())
        if bool(side.any()):
            lg["Tiger/roll_side_deg"] = float(torch.rad2deg(roll[side].abs()).mean())
            lg["Tiger/lean_to_load_deg"] = float(torch.rad2deg(roll[side] * torch.sign(y[side])).mean())
            lg["Tiger/kg_side"] = float(kg[side].mean())
        if bool((~loaded).any()):
            lg["Tiger/roll_unloaded_deg"] = float(torch.rad2deg(roll[~loaded].abs()).mean())
        a = env.__dict__.get("_xt_tg_aimed")
        if a and a[1]:
            lg["Tiger/aimed_pushes"] = a[0] / a[1]
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def tiger_env_cfg(play: bool = False):
    cfg = w33_env_cfg(play)
    if play:
        return cfg
    ev = cfg.events
    assert {"payload_full_cases", "push_force"} <= ev.keys(), "TIGER_EVENT_ANCHORS"
    pf = ev["payload_full_cases"]
    assert pf.func is payload_full_extent_cases, ("TIGER_PAYLOAD_ANCHOR", pf.func)
    pf.func = tiger_full_cases
    pf.params = {**pf.params, "frac": TG_PAY, "cases": tiger_cases(pf.params.get("cases", FULL_EXTENT_CASES)),
                 "kgs": TG_KGS}
    pu = ev["push_force"]
    assert pu.func is _M2Push, ("TIGER_PUSH_ANCHOR", pu.func)
    pu.func = TigerPush
    if TG_LEVEL_W > 0.0:
        cfg.rewards["tg_level"] = RewardTermCfg(func=tg_level, weight=-TG_LEVEL_W)
    if TG_YAW_W > 0.0:
        cfg.rewards["tg_yaw"] = RewardTermCfg(func=tg_yaw, weight=-TG_YAW_W)
    cfg.terminations["tg_mask"] = TerminationTermCfg(func=tg_mask_term)
    return cfg


def tiger_runner_cfg():
    cfg = w33_runner_cfg()
    cfg.run_name = os.environ.get("XT_D2_RUN", "tiger")
    # critic warm-up (actor, std and estimator frozen): 10 updates as every D2 stage; XT_TG_FREEZE overrides (smoke tests)
    cfg.algorithm.actor_freeze_updates = int(os.environ.get("XT_TG_FREEZE", cfg.algorithm.actor_freeze_updates))
    return cfg

"""Phase12: high-speed policy trained from scratch (no warm start). See ``docs/phase12.md``.

Pieces that are new in Phase12 (everything else is the Phase11 stack):

1. ``p12_iter``: training iterations from ``env.common_step_counter``, which mjlab restores on ``--resume_from``.
2. ``stages12``: one schedule for everything that changes with training time:
   * IRRL (Phase8): trot imitation weights held, then relaxed;
   * BlackPanther2: speed-growing penalties at stage-A values, then ramped to final;
   * CaT strictness: the soft-termination probability ramps 0 -> 1.
3. ``cat12``: Phase7's CaT (tilt, tumbling rate) plus SELF-COLLISION and leg-terrain contact
   as soft terminations, scaled by the ``stages12`` CaT ramp.
4. ``self_collision_term``: hard termination on a leg hitting the body or another leg,
   from ``start_iter`` on. A termination counts as a failure in the speed exam
   (``Phase11VelocityCommand.count_falls`` charges every non-timeout termination).
5. ``terrain_sampler12``: where robots spawn.
   * rows (difficulty) unlock one at a time while the failure share of finished
     episodes stays low, and lock again if it climbs;
   * terrain type drawn from the base shares mixed with LEARNING PROGRESS
     (LP-ACRL, arXiv 2601.17428): types whose score (speed limit x survival) is
     changing get more robots, types that have plateaued get their base share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase7_rewards import cat_constraints

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

STEPS_PER_ITER = 24


# ------------------------------------------------------------------ clock
def p12_iter(env: "ManagerBasedRlEnv", steps_per_iter: int = STEPS_PER_ITER) -> float:
    """Training iterations since the start of the run. ``common_step_counter`` is restored
    by mjlab's runner on ``--resume_from`` (and zeroed on a warm start), so this is resume-safe.
    ``env._p12_iter_override`` (tests only) replaces it."""
    o = getattr(env, "_p12_iter_override", None)
    if o is not None:
        return float(o)
    return float(env.common_step_counter) / float(max(steps_per_iter, 1))


def _lin(it: float, hold: float, ramp: float) -> float:
    if hold < 0:
        return 1.0
    return min(max((it - hold) / max(ramp, 1.0), 0.0), 1.0)


# ------------------------------------------------------------------ schedules
def stages12(env: "ManagerBasedRlEnv", env_ids: torch.Tensor,
             imitation: dict, penalties: dict,
             imit_hold: int = 2000, imit_relax: int = 2000,
             pen_hold: int = 3000, pen_ramp: int = 3000,
             cat_ramp: int = 1000) -> dict[str, torch.Tensor]:
    """``imitation[term] = (w_imitation, w_relaxed)``;
    ``penalties[term] = {"weight" | <param>: (stage A, final)}``."""
    it = p12_iter(env)
    a_im = _lin(it, imit_hold, imit_relax)
    a_pen = _lin(it, pen_hold, pen_ramp)
    a_cat = min(it / max(cat_ramp, 1), 1.0)
    env._p12_cat_scale = a_cat
    rm = env.reward_manager
    out = {"iteration": torch.tensor(it), "relax": torch.tensor(a_im), "penalty_stage": torch.tensor(a_pen),
           "cat_scale": torch.tensor(a_cat)}
    for name, (w0, w1) in imitation.items():
        if name in rm.active_terms:
            rm.get_term_cfg(name).weight = w0 + a_im * (w1 - w0)
    for name, spec in penalties.items():
        if name not in rm.active_terms:
            continue
        t = rm.get_term_cfg(name)
        for key, (v0, v1) in spec.items():
            v = v0 + a_pen * (v1 - v0)
            if key == "weight":
                t.weight = v
            elif (t.params or {}).get(key) != v:
                t.params = {**t.params, key: v}
    for name in ("gait_imitation", "cot_excess", "energy_eff"):
        if name in rm.active_terms:
            out[f"w/{name}"] = torch.tensor(float(rm.get_term_cfg(name).weight))
    return out


# ------------------------------------------------------------------ safety
def _hit(env, sensor_name: str | None, force_min: float) -> torch.Tensor | None:
    if not sensor_name:
        return None
    try:
        data = env.scene[sensor_name].data
    except KeyError:
        return None
    found = data.found
    if found is None:
        return None
    hit = found.reshape(found.shape[0], -1) > 0
    force = getattr(data, "force", None)
    if force is not None and force_min > 0.0:
        f = torch.linalg.norm(force.reshape(force.shape[0], hit.shape[1], -1), dim=-1)
        hit = hit & (f > force_min)
    return hit.any(dim=-1)


def cat12(env: "ManagerBasedRlEnv", self_sensor_name: str | None = "self_contact", p_self: float = 0.5,
          leg_sensor12: str | None = "leg_terrain_contact", p_leg12: float = 0.15, force_min: float = 1.0,
          cat_max: float = 0.6, **cat_kwargs) -> torch.Tensor:
    """CaT soft-termination probability: Phase7 tilt / tumbling + self-collision + leg-terrain contact.

    Scaled by the ``stages12`` CaT ramp (``env._p12_cat_scale``). Writes ``env._xt_cat_delta``,
    which the Phase7 algorithm uses to shrink the discounted return.
    """
    scale = float(getattr(env, "_p12_cat_scale", 0.0))
    base = cat_constraints(env, cat_max=1.0, ramp_steps=0, **cat_kwargs)
    parts = [base]
    for name, p in ((self_sensor_name, p_self), (leg_sensor12, p_leg12)):
        h = _hit(env, name, force_min) if p > 0.0 else None
        if h is not None:
            parts.append(p * h.float())
    delta = torch.stack(parts, dim=-1).max(dim=-1).values
    delta = torch.nan_to_num(delta * scale, nan=0.0).clamp(0.0, cat_max)
    env._xt_cat_delta = delta.detach()
    return delta


def self_collision_term(env: "ManagerBasedRlEnv", sensor_name: str = "self_contact",
                        force_min: float = 5.0, start_iter: float = 300.0) -> torch.Tensor:
    """Terminate on a leg touching the body or another leg (net force > ``force_min`` N)."""
    hit = _hit(env, sensor_name, force_min)
    if hit is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if p12_iter(env) < start_iter:
        return torch.zeros_like(hit)
    return hit


def leg_torque_reserve(env: "ManagerBasedRlEnv", u0: float = 0.9,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """HOUND: stay inside the motor's torque-speed region (0 below ``u0`` of the available torque)."""
    from .rewards import torque_reserve

    return torque_reserve(env, u0=u0, asset_cfg=asset_cfg)


# ------------------------------------------------------------------ terrain
def lp_shares(base: list[float], lp: list[float], mix: float, floor: float = 0.5) -> list[float]:
    """Spawn shares: (1 - mix) * base + mix * LP / sum(LP), each at least ``floor`` x its base share."""
    b = [max(float(x), 0.0) for x in base]
    sb = sum(b) or 1.0
    b = [x / sb for x in b]
    if not any(float(x) > 0.0 for x in lp):
        return b
    lps =[max(float(x), 0.0) + 1e-4 for x in lp]
    sl = sum(lps)
    p = [(1.0 - mix) * bi + mix * li / sl for bi, li in zip(b, lps)]
    p = [max(pi, floor * bi) for pi, bi in zip(p, b)]
    s = sum(p)
    return [pi / s for pi in p]


def unlock_decision(fail: float, episodes: float, *, min_episodes: float, up: float, down: float) -> int:
    if episodes < min_episodes:
        return 0
    if fail < up:
        return 1
    if fail > down:
        return -1
    return 0


def terrain_sampler12(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, base_shares: dict,
                      rows_start: int = 2, unlock_fail: float = 0.08, relock_fail: float = 0.20,
                      min_episodes: float = 3000.0, min_iters: float = 150.0,
                      lp_mix: float = 0.5, lp_fast: float = 0.2, lp_slow: float = 0.04,
                      lp_every_iters: float = 10.0, speed_ceiling: float = 10.5) -> dict[str, torch.Tensor]:
    """Spawn row (difficulty) and terrain type of the robots being reset; see the module docstring.

    State (persisted): ``_xt_speed12_rows`` (highest unlocked row), ``_xt_speed12_lp`` (fast and slow
    EMA of each type's score), ``_xt_speed12_unlock_it`` (iteration of the last row change).
    """
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    names = list(gen.sub_terrains.keys())
    n = len(names)
    rows = int(terrain.terrain_origins.shape[0])
    it = p12_iter(env)

    if getattr(env, "_xt_speed12_rows", None) is None:
        env._xt_speed12_rows = int(min(max(rows_start, 0), rows - 1))
        env._xt_speed12_unlock_it = 0.0
    if getattr(env, "_xt_speed12_lp", None) is None or len(env._xt_speed12_lp) != 2 * n:
        env._xt_speed12_lp = [float("nan")] * (2 * n)
    st = getattr(env, "_p12_terrain", None)
    if st is None:
        st = env._p12_terrain = {"ep": torch.zeros(2, device=env.device), "lp_it": -1e9, "shares": None}

    # failure share of the episodes ending now (before the scene reset)
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        fell = env.termination_manager.terminated[env_ids].float()
        st["ep"] += torch.stack((fell.sum(), torch.tensor(float(env_ids.numel()), device=env.device)))

    # row unlock / relock
    fails, eps = (float(v) for v in st["ep"].tolist()) if it - float(env._xt_speed12_unlock_it) >= min_iters \
        else (0.0, 0.0)
    if eps > 0:
        d = unlock_decision(fails / eps, eps, min_episodes=min_episodes, up=unlock_fail, down=relock_fail)
        if d != 0 or eps >= 4 * min_episodes:
            st["fail_share"] = fails / eps
            st["ep"].zero_()
        new = int(min(max(int(env._xt_speed12_rows) + d, rows_start), rows - 1))
        if new != int(env._xt_speed12_rows):
            env._xt_speed12_rows = new
            env._xt_speed12_unlock_it = it
            print(f"[INFO] Phase12 terrain: rows 0-{new} open (episode failure share {fails / eps:.3f})")

    # learning progress per terrain type, from the speed exam's limits and fall probabilities
    caps = getattr(env, "_xt_speed_grid", None)
    stats = getattr(env, "_xt_speed11_stats", None)
    if caps is not None and len(caps) == n and it - st["lp_it"] >= lp_every_iters:
        st["lp_it"] = it
        lp = env._xt_speed12_lp
        for i in range(n):
            p_fall = stats[i][0] if stats is not None and stats[i][0] == stats[i][0] else 0.0
            score = float(caps[i]) / speed_ceiling * (1.0 - min(max(p_fall, 0.0), 1.0))
            f, s = lp[i], lp[n + i]
            lp[i] = score if f != f else f + lp_fast * (score - f)
            lp[n + i] = score if s != s else s + lp_slow * (score - s)
        st["shares"] = None
    if st["shares"] is None:
        lp = env._xt_speed12_lp
        prog = [abs(lp[i] - lp[n + i]) if lp[i] == lp[i] else 0.0 for i in range(n)]
        mix = lp_mix if any(p > 0 for p in prog) else 0.0
        st["shares"] = lp_shares([base_shares.get(nm, 0.0) for nm in names], prog, mix)
        st["shares_t"] = torch.tensor(st["shares"], device=env.device)

    # place the robots being reset
    if env_ids.numel() > 0 and terrain.terrain_origins is not None:
        k = env_ids.numel()
        types = torch.multinomial(st["shares_t"], k, replacement=True)
        levels = torch.randint(0, int(env._xt_speed12_rows) + 1, (k,), device=env.device)
        terrain.terrain_types[env_ids] = types.to(terrain.terrain_types.dtype)
        terrain.terrain_levels[env_ids] = levels.to(terrain.terrain_levels.dtype)
        terrain.env_origins[env_ids] = terrain.terrain_origins[levels, types]

    out = {"rows_open": torch.tensor(float(env._xt_speed12_rows)),
           "mean_row": terrain.terrain_levels.float().mean().detach().cpu()}
    if "fail_share" in st:
        out["episode_fail_share"] = torch.tensor(st["fail_share"])
    for nm, p in zip(names, st["shares"]):
        out[f"share/{nm}"] = torch.tensor(p)
    return out

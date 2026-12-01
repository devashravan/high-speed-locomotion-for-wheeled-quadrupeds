"""Whole-robot payload and the explicit 10 kg cases for the Phase4-Deploy tasks.

``payload_target_position`` / ``payload_whole_body_com`` are copied unchanged from the teammate's
branch ``team evaluator-run`` (``mdp/domain_randomization.py``, commit 0dffd14): a payload box on the trunk
placed so the WHOLE robot's COM moves by the requested shift (judge 14 Nov: the PS's +-7 / +-7 /
+14 cm is the whole robot's COM). ``payload_full_extent_cases`` is new (design review, 23 Nov).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


DHAV1W_WHOLE_COM_B = (-0.0306, 0.0, -0.0862)
DHAV1W_MASS_KG = 22.914


def payload_target_position(
    shift: torch.Tensor,
    payload_kg: torch.Tensor,
    whole_com_b: tuple[float, float, float] = DHAV1W_WHOLE_COM_B,
    robot_mass_kg: float = DHAV1W_MASS_KG,
    place_lo: tuple[float, float, float] = (-0.30, -0.25, 0.0),
    place_hi: tuple[float, float, float] = (0.30, 0.25, 0.55),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where to put ``payload_kg`` [N] so the WHOLE robot's COM moves by
    ``shift`` [N, 3] (base frame), and the shift actually obtained.

    New COM = (M c0 + m p) / (M + m) = c0 + shift  =>  p = c0 + shift (M + m) / m.
    ``p - c0`` is clipped to the placement box ``[place_lo, place_hi]`` (a payload
    is bolted on the robot, not 1 m away), so a light payload reaches a
    smaller shift than asked: the returned ``shift`` is the real one.
    """
    c0 = torch.tensor(whole_com_b, device=shift.device, dtype=shift.dtype)
    lo = torch.tensor(place_lo, device=shift.device, dtype=shift.dtype)
    hi = torch.tensor(place_hi, device=shift.device, dtype=shift.dtype)
    m = payload_kg.clamp(min=1e-6).unsqueeze(-1)
    rel = shift * (robot_mass_kg + m) / m
    rel = torch.maximum(torch.minimum(rel, hi), lo)
    p = c0 + rel
    real = m * rel / (robot_mass_kg + m)
    real = torch.where(payload_kg.unsqueeze(-1) > 1e-6, real, torch.zeros_like(real))
    return p, real


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def payload_whole_body_com(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    mass_range: tuple[float, float] = (0.0, 15.0),
    shift_x: tuple[float, float] = (-0.07, 0.07),
    shift_y: tuple[float, float] = (-0.07, 0.07),
    shift_z: tuple[float, float] = (0.0, 0.14),
    zero_frac: float = 0.15,
    corner_frac: float = 0.3,
    half_size: tuple[float, float, float] = (0.10, 0.08, 0.05),
    severity_start: float = 1.0,
    ramp_steps: int = 0,
    whole_com_b: tuple[float, float, float] = DHAV1W_WHOLE_COM_B,
    robot_mass_kg: float = DHAV1W_MASS_KG,
    place_lo: tuple[float, float, float] = (-0.30, -0.25, 0.0),
    place_hi: tuple[float, float, float] = (0.30, 0.25, 0.55),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
) -> None:
    """A payload box rigidly added to the trunk such that the WHOLE robot's COM
    moves by up to ``shift_*`` (problem statement: "the robot's COM could
    easily vary with at least +-7 cm in x & y and +14 cm in z"), read at its
    worst: the shift is the whole robot's, not the payload's.

    Per env (``mode="reset"``): payload mass ``m ~ U(mass_range)`` (0 for
    ``zero_frac`` of the envs); target shift uniform in the box, or (for
    ``corner_frac`` of the payload envs) at one of its 8 corners; the box
    position follows from :func:`payload_target_position`. The trunk's
    pseudo-inertia matrix becomes ``J_trunk + J_box`` (pseudo-inertia is
    additive in one frame, so mass, COM, inertia and principal axes stay
    exactly consistent). ``severity`` scales the shift box from
    ``severity_start`` to 1 over ``ramp_steps`` env steps.

    Writes ``env._xt_payload_kg`` and ``env._xt_payload_shift`` (real whole-COM
    shift, base frame) for logging and tests.
    """
    from mjlab.envs.mdp.dr._core import _get_entity_indices, _select_default_values
    from mjlab.envs.mdp.dr.body import _decompose_pseudo_inertia_J, _reconstruct_pseudo_inertia_J

    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)
    n = env_ids.numel()
    if n == 0:
        return
    dev = env.device
    entity_indices = _get_entity_indices(asset.indexing, asset_cfg, "body", False)
    assert len(entity_indices) == 1, "payload_whole_body_com: select exactly one body (the trunk)"

    r = 1.0
    if ramp_steps > 0:
        r = min(max(int(env.common_step_counter) / ramp_steps, 0.0), 1.0)
    sev = float(severity_start) + r * (1.0 - float(severity_start))

    lo = torch.tensor([shift_x[0], shift_y[0], shift_z[0]], device=dev) * sev
    hi = torch.tensor([shift_x[1], shift_y[1], shift_z[1]], device=dev) * sev
    u = torch.rand(n, 3, device=dev)
    shift = lo + u * (hi - lo)
    corner = torch.rand(n, device=dev) < float(corner_frac)
    corners = torch.where(torch.rand(n, 3, device=dev) < 0.5, lo, hi)
    shift = torch.where(corner.unsqueeze(-1), corners, shift)
    mass = mass_range[0] + torch.rand(n, device=dev) * (mass_range[1] - mass_range[0])
    mass = torch.where(torch.rand(n, device=dev) < float(zero_frac), torch.zeros_like(mass), mass)
    pos, real = payload_target_position(shift, mass, whole_com_b, robot_mass_kg, place_lo, place_hi)

    def_mass = _select_default_values(env, "body_mass", env_ids, entity_indices)      # [n, 1]
    def_ipos = _select_default_values(env, "body_ipos", env_ids, entity_indices)      # [n, 1, 3]
    def_inertia = _select_default_values(env, "body_inertia", env_ids, entity_indices)
    def_iquat = _select_default_values(env, "body_iquat", env_ids, entity_indices)
    J = _reconstruct_pseudo_inertia_J(def_mass, def_ipos, def_inertia, def_iquat)

    a, b, c = (float(v) for v in half_size)
    box_inertia = torch.tensor([b * b + c * c, a * a + c * c, a * a + b * b], device=dev) / 3.0
    p_mass = mass.unsqueeze(-1)                                                     # [n, 1]
    p_inertia = (p_mass.unsqueeze(-1) * box_inertia).expand(n, 1, 3)
    p_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(n, 1, 4)
    J_box = _reconstruct_pseudo_inertia_J(p_mass, pos.unsqueeze(1), p_inertia, p_quat)
    mass_new, ipos_new, inertia_new, iquat_new = _decompose_pseudo_inertia_J(J + J_box)

    env_grid, entity_grid = torch.meshgrid(env_ids, entity_indices, indexing="ij")
    env.sim.model.body_mass[env_grid, entity_grid] = mass_new
    env.sim.model.body_ipos[env_grid, entity_grid] = ipos_new
    env.sim.model.body_inertia[env_grid, entity_grid] = inertia_new
    env.sim.model.body_iquat[env_grid, entity_grid] = iquat_new

    if getattr(env, "_xt_payload_kg", None) is None:
        env._xt_payload_kg = torch.zeros(env.num_envs, device=dev)
        env._xt_payload_shift = torch.zeros(env.num_envs, 3, device=dev)
    ids = env_ids.long()
    env._xt_payload_kg[ids] = mass
    env._xt_payload_shift[ids] = real


def enroll_cohort(env, ids: torch.Tensor) -> None:
    """Payload curriculum cohort (design review): the first ``env._xt_cohort_cap`` loaded episodes that START
    after a severity decision are enrolled under ``env._xt_cohort_id``; the decision waits until every
    enrolled episode has FINISHED (a first-to-finish sample over-weights early falls)."""
    cap = int(getattr(env, "_xt_cohort_cap", 0) or 0)
    if cap <= 0 or ids.numel() == 0 or getattr(env, "_xt_cohort_of", None) is None:
        return
    room = cap - int(getattr(env, "_xt_cohort_enrolled", 0))
    if room <= 0:
        return
    take = ids[:room]
    env._xt_cohort_of[take] = int(getattr(env, "_xt_cohort_id", 0))
    env._xt_cohort_enrolled = int(getattr(env, "_xt_cohort_enrolled", 0)) + int(take.numel())


def mount_scale(s: float, mass_kg: float = 10.0, robot_mass_kg: float = DHAV1W_MASS_KG) -> float:
    """Factor on the full-mass whole-robot COM shift that keeps the payload at the SAME mount when its mass
    is ``s * mass_kg`` (p = c0 + shift (M + m) / m held fixed): k = s (M + m1) / (M + s m1)."""
    if s <= 0.0:
        return 0.0
    return s * (robot_mass_kg + mass_kg) / (robot_mass_kg + s * mass_kg)


# Whole-robot COM targets of the explicit 10 kg cases (PS: +-7 cm x / y, +14 cm z), all at +14 cm.
FULL_EXTENT_CASES = (
    (0.0, 0.0, 0.14),
    (0.07, 0.0, 0.14), (-0.07, 0.0, 0.14),
    (0.0, 0.07, 0.14), (0.0, -0.07, 0.14),
    (0.07, 0.07, 0.14), (0.07, -0.07, 0.14), (-0.07, 0.07, 0.14), (-0.07, -0.07, 0.14),
)


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat",
                       recompute=RecomputeLevel.set_const)
def payload_full_extent_cases(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    frac: float = 0.10,
    mass_kg: float = 10.0,
    cases: tuple[tuple[float, float, float], ...] = FULL_EXTENT_CASES,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    severity_attr: str | None = None,
) -> None:
    """On ``frac`` of the resetting envs: exactly ``mass_kg`` placed so the whole robot's COM sits at one
    of ``cases``. Must run AFTER the trunk payload event (``base_inertia``), which it overrides for those
    envs (it rebuilds the trunk inertia from the defaults). Counts per case in
    ``env._xt_full_case_counts``; realized shift in ``env._xt_payload_shift``.

    ``severity_attr`` (Stab5 payload curriculum, None = off): mass and COM shift are both scaled by
    ``s = getattr(env, severity_attr, 1.0)`` (0 < s <= 1). Envs that get a payload are flagged in
    ``env._xt_loaded`` (cleared here for every resetting env: this event runs first of the PS events)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    # The trunk payload event has just rebuilt these envs from the defaults: clear the marks of an
    # earlier explicit case so the telemetry only names the envs that carry one now.
    mark = getattr(env, "_xt_full_case", None)
    if mark is None:
        mark = env._xt_full_case = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    mark[env_ids] = -1
    loaded = getattr(env, "_xt_loaded", None)
    if loaded is None:
        loaded = env._xt_loaded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    loaded[env_ids] = False
    s = 1.0 if severity_attr is None else float(getattr(env, severity_attr, 1.0))
    if s <= 0.0:
        return
    # design review: FIXED mount, lighter mass. The box stays where the full-mass case puts it; with
    # m = s * mass_kg there the whole-robot shift is shift(1) * k, k = s (M + m1) / (M + s m1).
    k = mount_scale(s, mass_kg)
    mass_kg = mass_kg * s
    cases = tuple((x * k, y * k, z * k) for x, y, z in cases)
    pure = getattr(env, "_xt_pure", None)
    if pure is not None:
        env_ids = env_ids[~pure[env_ids]]                     # sprint rehearsal envs stay unloaded
    sev_at = getattr(env, "_xt_sev_at_reset", None)
    if sev_at is None:
        sev_at = env._xt_sev_at_reset = torch.zeros(env.num_envs, device=env.device)
    sev_at[env_ids] = s
    cid = getattr(env, "_xt_cohort_of", None)
    if cid is None:
        cid = env._xt_cohort_of = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    cid[env_ids] = -1
    pick = env_ids[torch.rand(env_ids.numel(), device=env.device) < frac]
    if pick.numel() == 0:
        return
    which = torch.randint(len(cases), (pick.numel(),), device=env.device)
    counts = getattr(env, "_xt_full_case_counts", None)
    if counts is None:
        counts = env._xt_full_case_counts = torch.zeros(len(cases), dtype=torch.long, device=env.device)
    for c, (x, y, z) in enumerate(cases):
        ids = pick[which == c]
        if ids.numel() == 0:
            continue
        counts[c] += ids.numel()
        mark[ids] = c
        loaded[ids] = True
        enroll_cohort(env, ids)
        payload_whole_body_com(env, ids, mass_range=(mass_kg, mass_kg), shift_x=(x, x), shift_y=(y, y),
                               shift_z=(z, z), zero_frac=0.0, corner_frac=0.0, asset_cfg=asset_cfg)

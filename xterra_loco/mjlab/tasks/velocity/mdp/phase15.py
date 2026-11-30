"""Phase15 terms: stance as a constraint, wheel impacts, knee fold, the sweep's exact payload.

Measured on ``p14_1500`` in the 114-run scenario sweep (9 failures):
* the stance penalties of Phase14 were paid, not obeyed: running wheels 0.115 m off the centre
  line (0.198 standing; hips 0.24 rad in), front wheels at x = +0.06 m, 0.16 m behind their hips
  (standing: under them), front wheels 8 cm apart at the closest (0.34 m standing);
* XTerra review (deployability gate): level body near stance height, hips at 0, wheels under the
  front of the body (not behind the hips), a safe gap between legs at every speed, smooth joints;
* ``blocks_10cm`` / ``mixed`` falls: one front wheel strikes a block face at ~4 m/s (8.5 kN,
  ~38x body weight) with the front wheels tucked to x = +0.02 m, then a nose-dive;
* ``stack_*`` falls: the knee folds past its limit (calf -2.83..-2.90 rad, limit -2.8) under the
  heavy corner payload and the calf hits its own hip; the robot then rolls over;
* the sweep's payload is a 10-25 kg box placed so the WHOLE-ROBOT centre of mass moves +-7 cm in
  x / y and +14 cm up (10 kg at (+0.20, +0.23, +0.375) m in the base frame). Phase14's stacked
  event moved only the trunk's CoM 5-7 cm: about half the whole-robot shift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.dr._core import _get_entity_indices, _select_default_values
from mjlab.envs.mdp.dr.body import _eigh_3x3_jacobi
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_matrix

from . import phase14 as p14
from .phase7_rewards import _ramp, cat_constraints
from .phase10 import _wheel_force

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# The sweep's payload geometry (scripts/eval_scenario_dhav1w.py, scripts/_scene_load.py), measured
# on xmls/dhav1w.xml at the default stance.
ROBOT_MASS = 22.914          # kg, bare robot
ROBOT_COM_B = (-0.0305, 0.0, -0.0861)   # whole-robot CoM in the base frame [m]
PAYLOAD_HALF = (0.10, 0.08, 0.05)       # payload box half sizes [m]


# ------------------------------------------------------------------ geometry
# Hip joints sit at x = +-0.224 m, y = +-0.054 m in the base frame (xmls/dhav1w.xml). Standing,
# the front wheels are under their hips (x = +0.229), the rear 8 cm behind (x = -0.307), every
# wheel 0.198 m off the centre line, the two front wheels 0.34 m apart (surface to surface).
FRONT_HIP_X = 0.224
REAR_HIP_X = -0.224
_FRONT = (0, 1)
_REAR = (2, 3)
_LATERAL_PAIRS = ((0, 1), (2, 3))


def _grounded(env, sensor_name: str, contact_force: float = 10.0) -> torch.Tensor:
    return _wheel_force(env, sensor_name) > contact_force


def behind_hip15(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str,
                 front_back: float = 0.05, rear_back: float = 0.15, contact_force: float = 10.0) -> torch.Tensor:
    """Per grounded wheel [m]: front axle more than ``front_back`` behind its hip, rear axle more than
    ``rear_back`` behind its hip (summed). XTerra review: wheels behind the hips / front wheels at the
    CoM are not accepted. p14_1500 above 3 m/s: front axles 0.16 m behind the hips."""
    x = p14.axle_pos_b(env, site_cfg)[..., 0]
    g = _grounded(env, sensor_name, contact_force).float()
    f = ((FRONT_HIP_X - front_back) - x[:, list(_FRONT)]).clamp(min=0.0) * g[:, list(_FRONT)]
    r = ((REAR_HIP_X - rear_back) - x[:, list(_REAR)]).clamp(min=0.0) * g[:, list(_REAR)]
    return f.sum(dim=1) + r.sum(dim=1)


def front_behind_hip15(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str,
                       front_back: float = 0.05, contact_force: float = 10.0) -> torch.Tensor:
    """Largest distance [m] a grounded front axle sits behind ``hip - front_back`` (for the CaT)."""
    x = p14.axle_pos_b(env, site_cfg)[..., 0][:, list(_FRONT)]
    g = _grounded(env, sensor_name, contact_force)[:, list(_FRONT)]
    return (((FRONT_HIP_X - front_back) - x).clamp(min=0.0) * g.float()).max(dim=1).values


def lateral_gap15(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, d_min: float = 0.32) -> torch.Tensor:
    """Summed shortfall [m] of the FL-FR and RL-RR axle distances below ``d_min`` (standing 0.396;
    surface gap = distance - 0.054). At every speed: the review flagged legs closing at 2 and 4 m/s,
    and p14_1500's front wheels came within 8 cm."""
    p = p14.axle_pos_b(env, site_cfg)
    d = torch.stack([torch.linalg.norm(p[:, a] - p[:, b], dim=-1) for a, b in _LATERAL_PAIRS], dim=1)
    return (d_min - d).clamp(min=0.0).sum(dim=1)


def min_lateral_gap15(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg) -> torch.Tensor:
    p = p14.axle_pos_b(env, site_cfg)
    return torch.stack([torch.linalg.norm(p[:, a] - p[:, b], dim=-1) for a, b in _LATERAL_PAIRS], dim=1).min(dim=1).values


def hip_zero15(env: "ManagerBasedRlEnv",
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint",))) -> torch.Tensor:
    """Sum of squared hip ab/adduction angles [rad^2] (default 0). Review advice: keep the hip-side
    joint at 0; inward hips narrow the track, outward hips raise COT. p14_1500 at speed: |q| 0.24."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    return q.square().sum(dim=1)


def body_level15(env: "ManagerBasedRlEnv", deadband: float = 0.035) -> torch.Tensor:
    """|pitch| + |roll| [rad] beyond ``deadband`` (2 deg). Phase14's ``flat_orientation`` is squared
    gravity: 5 deg of nose-down pitch costs ~0.008. p14_1500 rode 4-5 deg nose-down at 0-1.5 m/s."""
    g = env.scene["robot"].data.projected_gravity_b
    pitch = torch.asin(g[:, 0].clamp(-1.0, 1.0)).abs()
    roll = torch.asin(g[:, 1].clamp(-1.0, 1.0)).abs()
    return (pitch - deadband).clamp(min=0.0) + (roll - deadband).clamp(min=0.0)


# ------------------------------------------------------------------ constraints
def cat15(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str,
          hip_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint",)),
          hip_free: float = 0.30, hip_scale: float = 0.15, p_hip: float = 0.03,
          front_back: float = 0.05, front_free: float = 0.05, front_scale: float = 0.10, p_front: float = 0.03,
          gap_cat: float = 0.28, gap_scale: float = 0.06, p_gap: float = 0.03,
          stance_ramp_steps: int = 24 * 300, cat_max15: float = 0.06, **cat_kwargs) -> torch.Tensor:
    """CaT soft-termination probability: Phase7 tilt / tumbling, plus the stance as a constraint.

    * hip: largest |hip ab/adduction| beyond ``hip_free`` rad (full at +``hip_scale``);
    * front: a grounded front axle more than ``front_back`` behind its hip, beyond ``front_free``
      (p14_1500 at speed: 0.16 m behind -> 0.11 - 0.05 = 0.06 -> 0.6 x ``p_front``);
    * gap: FL-FR or RL-RR axle distance below ``gap_cat`` (surface gap ~0.23 m), full ``gap_scale``
      closer.

    At every speed, ramped in over ``stance_ramp_steps`` env steps so the warm start is not hit with
    a full constraint on its first iteration. A penalty can be paid for; a constraint shortens the
    return of every violating step.
    """
    base = cat_constraints(env, **cat_kwargs)
    q = env.scene[hip_cfg.name].data.joint_pos[:, hip_cfg.joint_ids].abs().max(dim=1).values
    f = front_behind_hip15(env, site_cfg, sensor_name, front_back=front_back)
    d = min_lateral_gap15(env, site_cfg)
    r = _ramp(env, stance_ramp_steps)
    dh = p_hip * ((q - hip_free) / hip_scale).clamp(0.0, 1.0)
    df = p_front * ((f - front_free) / front_scale).clamp(0.0, 1.0)
    dg = p_gap * ((gap_cat - d) / gap_scale).clamp(0.0, 1.0)
    delta = torch.stack((base, r * dh, r * df, r * dg), dim=-1).max(dim=-1).values
    delta = torch.nan_to_num(delta, nan=0.0).clamp(0.0, cat_max15)
    env._xt_cat_delta = delta.detach()
    return delta


# ------------------------------------------------------------------ penalties
def wheel_impact15(env: "ManagerBasedRlEnv", sensor_name: str, f0: float = 700.0,
                   cap: float = 10.0) -> torch.Tensor:
    """Sum over wheels of (|F| - f0) / f0 above ``f0`` N (~3x body weight; running peaks 300-600 N).

    The blocks fall hit 8564 N on one wheel; surviving block runs peaked at 2.2-2.6 kN.
    """
    f = _wheel_force(env, sensor_name)
    return ((f - f0) / f0).clamp(0.0, cap).sum(dim=1)


def knee_fold15(env: "ManagerBasedRlEnv", q_min: float = -2.55,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_calf_joint",))) -> torch.Tensor:
    """Sum over calves of how far [rad] the knee folds past ``q_min`` (limit -2.8; standing -1.44).

    In every stacked failure the calf sat at -2.83..-2.90 rad and touched its own hip.
    """
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    return (q_min - q).clamp(min=0.0).sum(dim=1)


# ------------------------------------------------------------------ payload
def _payload_draw(n: int, device, kg_bands, heavy_prob, corner_prob, xy, z) -> tuple[torch.Tensor, torch.Tensor]:
    """(kg [n], whole-robot CoM shift [n, 3]) like the sweep's C / H groups, any corner or one axis."""
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=device)
    heavy = torch.rand(n, device=device) < heavy_prob
    kg = torch.where(heavy, u(*kg_bands[1]), u(*kg_bands[0]))
    sign = lambda: torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    sx, sy, sz = sign() * u(*xy), sign() * u(*xy), u(*z)
    corner = torch.rand(n, device=device) < corner_prob
    axis = torch.randint(0, 3, (n,), device=device)
    keep = torch.stack((corner | (axis == 0), corner | (axis == 1), corner | (axis == 2)), dim=1).float()
    return kg, torch.stack((sx, sy, sz), dim=1) * keep


def combine_payload(m0: torch.Tensor, c0: torch.Tensor, I0: torch.Tensor, q0: torch.Tensor, kg: torch.Tensor,
                    p: torch.Tensor, half=PAYLOAD_HALF):
    """Trunk (mass, CoM, principal inertia, iquat) + a solid box of ``kg`` centred at ``p`` (base frame)
    -> the combined body's (mass, ipos, principal inertia, iquat). Parallel-axis, exact."""
    eye = torch.eye(3, device=m0.device, dtype=m0.dtype)
    mnew = m0 + kg
    cnew = (m0.unsqueeze(-1) * c0 + kg.unsqueeze(-1) * p) / mnew.unsqueeze(-1)
    R0 = matrix_from_quat(q0)
    It = R0 @ torch.diag_embed(I0) @ R0.transpose(-1, -2)
    a, b, c = (float(v) for v in half)
    Ip = (kg / 3.0).view(-1, 1, 1) * torch.diag(torch.tensor([b * b + c * c, a * a + c * c, a * a + b * b],
                                                             device=m0.device, dtype=m0.dtype))

    def shift(m, d):
        return m.view(-1, 1, 1) * ((d * d).sum(-1).view(-1, 1, 1) * eye - d.unsqueeze(-1) * d.unsqueeze(-2))

    I = It + shift(m0, c0 - cnew) + Ip + shift(kg, p - cnew)
    moments, V = _eigh_3x3_jacobi(I)
    neg = torch.linalg.det(V) < 0
    if bool(neg.any()):
        V = V.clone()
        V[neg, :, 2] *= -1
    return mnew, cnew, moments, quat_from_matrix(V)


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
def sweep_payload15(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, prob: float = 0.25,
                    kg_bands: tuple = ((6.0, 12.0), (12.0, 25.0)), heavy_prob: float = 0.3,
                    corner_prob: float = 0.6, xy: tuple[float, float] = (0.05, 0.07),
                    z: tuple[float, float] = (0.10, 0.14), robot_mass: float = ROBOT_MASS,
                    robot_com_b: tuple = ROBOT_COM_B,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",))) -> None:
    """Reset event: ``prob`` of the resetting robots carry the sweep's payload, built the sweep's way.

    A box of ``kg`` (70 % from 6-12 kg, 30 % from 12-25 kg) is placed where the scenario script puts
    it: p = robot CoM + shift * (M + kg) / kg, so the WHOLE-ROBOT CoM moves by ``shift`` (60 %: a
    corner, +-5-7 cm in x and y and +10-14 cm up; else one axis alone). It is merged into the trunk
    with exact parallel-axis inertia. Runs after ``base_inertia`` and overrides it for those robots.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sel = env_ids[torch.rand(env_ids.numel(), device=env_ids.device) < prob]
    if sel.numel() == 0:
        return
    asset = env.scene[asset_cfg.name]
    ent = _get_entity_indices(asset.indexing, asset_cfg, "body", False)
    ids = sel.to(env.device, dtype=torch.int)
    m0 = _select_default_values(env, "body_mass", ids, ent)[:, 0]
    c0 = _select_default_values(env, "body_ipos", ids, ent)[:, 0]
    I0 = _select_default_values(env, "body_inertia", ids, ent)[:, 0]
    q0 = _select_default_values(env, "body_iquat", ids, ent)[:, 0]
    kg, shift = _payload_draw(ids.numel(), env.device, kg_bands, heavy_prob, corner_prob, xy, z)
    kg, shift = kg.to(m0.dtype), shift.to(m0.dtype)
    com = torch.tensor(robot_com_b, device=env.device, dtype=m0.dtype)
    p = com + shift * ((robot_mass + kg) / kg).unsqueeze(-1)
    mass, ipos, inertia, iquat = combine_payload(m0, c0, I0, q0, kg, p)
    env_grid, ent_grid = torch.meshgrid(ids, ent, indexing="ij")
    env.sim.model.body_mass[env_grid, ent_grid] = mass.unsqueeze(-1)
    env.sim.model.body_ipos[env_grid, ent_grid] = ipos.unsqueeze(1)
    env.sim.model.body_inertia[env_grid, ent_grid] = inertia.unsqueeze(1)
    env.sim.model.body_iquat[env_grid, ent_grid] = iquat.unsqueeze(1)

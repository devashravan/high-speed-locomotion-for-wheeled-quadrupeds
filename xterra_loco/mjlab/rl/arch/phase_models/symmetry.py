"""Left-right (sagittal-plane) mirror for dhav1w observations and actions.

Used as rsl_rl's symmetry ``data_augmentation_func`` (Mittal et al., ICRA 2024):
every PPO mini-batch is doubled with its mirror image, so the policy and value
function are trained on both and learn a left-right symmetric gait. Targets the
Phase3 weak spots: sideways tracking and the yaw drift of a lopsided stance.

The mirror is the reflection y -> -y in the base frame:

* polar vectors (velocity, gravity, force):       (x, y, z) -> ( x, -y,  z)
* axial vectors (angular velocity, torque):       (x, y, z) -> (-x,  y, -z)
* twist command (vx, vy, wz):                      -> (vx, -vy, -wz)
* pose command (height, pitch, roll):              -> (h, pitch, -roll)
* joints: legs FL<->FR and RL<->RR swap. Every leg has the SAME joint axes
  (dhav1w.xml: hip about x, thigh/calf/wheel about y) and the same defaults on
  both sides, so a hip angle (rotation about x) flips sign and thigh, calf and
  wheel angles keep it.
* per-wheel scalars (contact, air time, friction): swap.
* ray grids: flip along y.

Approximation: ``foot_contact_forces`` is a world-frame net force; its y
component is negated as if the base yaw were zero. It only feeds the critic
and the teacher's privileged encoder, never the deployed policy.

Every observation term is mirrored by NAME; an unknown term raises, so a new
obs term cannot slip through un-mirrored. Layouts come from the live
observation manager (term order, widths, history length), so a change in
history length or term order is picked up automatically.
"""

from __future__ import annotations

from typing import Callable

import torch
from tensordict import TensorDict

# Interleaved 16-slot joint order FL, FR, RL, RR x (hip, thigh, calf, wheel).
_LEG_SWAP = (1, 0, 3, 2)
JOINT_PERM = torch.tensor([_LEG_SWAP[j // 4] * 4 + j % 4 for j in range(16)], dtype=torch.long)
JOINT_SIGN = torch.tensor([-1.0 if j % 4 == 0 else 1.0 for j in range(16)])
LEG_PERM = torch.tensor(_LEG_SWAP, dtype=torch.long)

_SIGNS: dict[str, tuple[float, ...]] = {
    "command": (1.0, -1.0, -1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "pose_commands": (1.0, 1.0, -1.0),
    "base_lin_vel": (1.0, -1.0, 1.0),
    # payload_system_privileged: [payload, system mass, com x, com y, com z, Ixx, Iyy, Izz]
    "payload_system": (1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0),
    # base-frame external wrench: force (polar), torque (axial)
    "base_external_wrench": (1.0, -1.0, 1.0, -1.0, 1.0, -1.0),
    # Phase8 TROT clock [sin, cos]: the mirrored trot is the same trot half a cycle later.
    "gait_phase_trot": (-1.0, -1.0),
}
_JOINT_TERMS = frozenset({"joint_pos", "joint_vel", "actions"})
_LEG_TERMS = frozenset({"foot_air_time", "foot_contact", "wheel_friction"})
# Left-right invariant terms: the Phase7b gait clock (a BOUND clock: front pair and rear pair).
# actuator_factors (Phase20): Kp / Kd / strength scale and delay averaged over all leg joints,
# the same for the robot and its mirror image.
_IDENTITY_TERMS = frozenset({"gait_phase", "actuator_factors"})


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    return a.index_select(-1, JOINT_PERM.to(a.device)) * JOINT_SIGN.to(a.device, a.dtype)


def _grid_shape(pattern) -> tuple[int, int, bool]:
    """(ny, nx, y_is_major) for a mjlab grid pattern, unwrapping ElevatedPatternCfg."""
    pattern = getattr(pattern, "inner", pattern)
    if hasattr(pattern, "patch_size"):  # IjGridPatternCfg: ij order, y fastest
        n = int(pattern.patch_size)
        return n, n, False
    size_x, size_y = pattern.size
    res = pattern.resolution
    # Same arange as mjlab's GridPatternCfg.generate_rays (indexing="xy": x fastest).
    nx = int(torch.arange(-size_x / 2, size_x / 2 + res * 0.5, res).numel())
    ny = int(torch.arange(-size_y / 2, size_y / 2 + res * 0.5, res).numel())
    return ny, nx, True


def _flip_grid(x: torch.Tensor, ny: int, nx: int, y_major: bool) -> torch.Tensor:
    lead = x.shape[:-1]
    if y_major:
        return x.reshape(*lead, ny, nx).flip(-2).reshape(*lead, ny * nx)
    return x.reshape(*lead, nx, ny).flip(-1).reshape(*lead, ny * nx)


def _sensor_pattern(env, name: str):
    for s in getattr(env.cfg.scene, "sensors", None) or ():
        if s.name == name:
            return s.pattern
    raise KeyError(f"symmetry: sensor {name!r} not found in the scene")


def _term_mirror(env, name: str, term_cfg, frame_dim: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Mirror for ONE frame of a term, applied to a [..., frame_dim] tensor."""
    if name in _SIGNS:
        sign = torch.tensor(_SIGNS[name])
        if sign.numel() != frame_dim:
            raise ValueError(f"symmetry: term {name!r} is {frame_dim}-d, sign table has {sign.numel()}")
        return lambda x: x * sign.to(x.device, x.dtype)
    if name in _IDENTITY_TERMS:
        return lambda x: x
    if name in _JOINT_TERMS:
        if frame_dim != 16:
            raise ValueError(f"symmetry: joint term {name!r} is {frame_dim}-d, expected 16")
        return mirror_actions
    if name in _LEG_TERMS:
        if frame_dim != 4:
            raise ValueError(f"symmetry: per-wheel term {name!r} is {frame_dim}-d, expected 4")
        return lambda x: x.index_select(-1, LEG_PERM.to(x.device))
    if name == "foot_contact_forces":  # 4 wheels x (fx, fy, fz), sign-log scaled
        sign = torch.tensor((1.0, -1.0, 1.0))

        def _forces(x):
            lead = x.shape[:-1]
            v = x.reshape(*lead, 4, 3).index_select(-2, LEG_PERM.to(x.device)) * sign.to(x.device, x.dtype)
            return v.reshape(*lead, 12)

        return _forces
    if name == "height_scan":
        ny, nx, y_major = _grid_shape(_sensor_pattern(env, term_cfg.params["sensor_name"]))
        if ny * nx != frame_dim:
            raise ValueError(f"symmetry: height_scan is {frame_dim}-d, grid is {ny}x{nx}")
        return lambda x: _flip_grid(x, ny, nx, y_major)
    if name == "foot_terrain_history":  # [frames][4 feet][patch], newest first
        ny, nx, y_major = _grid_shape(_sensor_pattern(env, term_cfg.params["sensor_name"]))
        per_frame = 4 * ny * nx
        if frame_dim % per_frame:
            raise ValueError(f"symmetry: foot_terrain_history {frame_dim}-d is not k x {per_frame}")
        k = frame_dim // per_frame

        def _patches(x):
            lead = x.shape[:-1]
            v = x.reshape(*lead, k, 4, ny * nx).index_select(-2, LEG_PERM.to(x.device))
            return _flip_grid(v, ny, nx, y_major).reshape(*lead, frame_dim)

        return _patches
    raise KeyError(
        f"symmetry: no mirror rule for observation term {name!r}. Add one to "
        "xterra_loco/mjlab/rl/symmetry.py (or disable symmetry with XT_SYMMETRY=0)."
    )


class _GroupMirror:
    """Mirror for one concatenated obs group: per-term slices, term-major history."""

    def __init__(self, env, group: str) -> None:
        om = env.observation_manager
        gcfg = env.cfg.observations[group]
        group_hist = getattr(gcfg, "history_length", None)
        self.parts: list[tuple[int, int, int, Callable]] = []
        start = 0
        for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group]):
            width = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                width *= int(d)
            tcfg = gcfg.terms[name]
            hist = int(group_hist or getattr(tcfg, "history_length", 0) or 1)
            if width % hist:
                raise ValueError(f"symmetry: {group}/{name} width {width} not divisible by history {hist}")
            frame = width // hist
            self.parts.append((start, hist, frame, _term_mirror(env, name, tcfg, frame)))
            start += width
        self.width = start

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.width:
            raise ValueError(f"symmetry: group width {x.shape[-1]} != expected {self.width}")
        lead = x.shape[:-1]
        out = []
        for start, hist, frame, fn in self.parts:
            seg = x[..., start:start + hist * frame].reshape(*lead, hist, frame)
            out.append(fn(seg).reshape(*lead, hist * frame))
        return torch.cat(out, dim=-1)


def _mirrors(env) -> dict[str, _GroupMirror]:
    uenv = getattr(env, "unwrapped", env)
    cache = getattr(uenv, "_xt_symmetry_mirrors", None)
    if cache is None:
        cache = {g: _GroupMirror(uenv, g) for g in uenv.observation_manager.active_terms}
        uenv._xt_symmetry_mirrors = cache
    return cache


def mirror_obs(env, obs: TensorDict) -> TensorDict:
    mirrors = _mirrors(env)
    out = obs.clone()
    for key in obs.keys():
        if key not in mirrors:
            raise KeyError(f"symmetry: no mirror for obs group {key!r}")
        out[key] = mirrors[key](obs[key])
    return out


def dhav1w_symmetry(env=None, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """rsl_rl ``data_augmentation_func``: returns ``[original; mirrored]`` stacked on dim 0."""
    obs_aug = None
    act_aug = None
    if obs is not None:
        obs_aug = torch.cat([obs, mirror_obs(env, obs)], dim=0)
    if actions is not None:
        act_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_aug, act_aug

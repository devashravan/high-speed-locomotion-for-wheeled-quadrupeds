"""Phase8: imitation-relaxation gait, terrain-local speed target, straight-line hold.

Why (Phase7b ``model_9999``, ``docs/phase8.md``):

* top speed 5.0 m/s but 6.5 deg/s of yaw drift on a straight dash, falls on the
  steps course and with payload at speed;
* the speed grid stalled: 21 of 36 cells sat on the 0.5 m/s floor for the whole
  run. Two structural causes, both fixed here:
  1. the full-stick lane's target was the cell cap while the robot (blind) ran
     whatever the stick said, and the exam scored |target - v|: at a 0.5 m/s
     cap that error is ~100 %, so the cell could never be raised;
  2. a cell's cap applied to the tile the robot SPAWNED on. Tiles are 24 m, so
     at 5 m/s the robot is on a neighbour (other terrain, other difficulty)
     within ~2.5 s and its falls there were charged to the spawn cell.

1. Imitation-relaxation (Jin et al., Nat. Mach. Intell. 2022). A manually
   designed reference gait, computed from the gait phase and the command, is
   imitated first (``gait_imitation``, IRRL's r_m) and then relaxed
   (``imitation_relaxation`` lowers its weight and raises the efficiency
   weight), so the final gait fits the robot's own dynamics.
   Reference: a TROT (diagonal pairs) whose stance feet sweep backwards at the
   speed the wheels cannot supply, ``v_push = v - v_wheel``; stride
   ``L = v_push * duty / f``. At or below ``v_wheel`` the reference is the
   nominal rolling pose, and the reward is gated off below ``v_on``.
   Mirror symmetry: a left-right mirrored trot is the same trot half a cycle
   later, so the phase observation mirrors as ``[sin, cos] -> [-sin, -cos]``
   (``rl/symmetry.py``: term ``gait_phase_trot``).

2. Terrain-local speed target (:class:`Phase8VelocityCommand`). The reward
   target's forward speed is ``min(segment command, cap of the tile the robot
   is on NOW)``; outside the grid (the flat border) the flat cap applies. The
   policy keeps observing the stick. It has to feel the ground and slow down,
   which is what the evaluator's full stick on every scene asks for.
   The exam's high-band error becomes the SHORTFALL against that target
   (overspeed is not an exam error; falls are), and the terrain curriculum's
   expected distance integrates the target.

3. Straight lane + ``straight_line_hold``: a share of forward segments is
   commanded exactly (vx, 0, 0) with no heading controller, for 6-12 s. The
   reward pays for keeping the start heading and staying on the start line.

4. ``cot_excess``: linear cost on cost of transport above a free allowance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.utils.lab_api.math import wrap_to_pi

from .phase7b import Phase7bVelocityCommand, Phase7bVelocityCommandCfg, _smooth_window

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# Gait clock (shared with the exported model through the actor cfg, see phase8_rl_cfg.py).
GAIT8_F0, GAIT8_K, GAIT8_F_MIN, GAIT8_F_MAX = 1.6, 0.40, 2.0, 4.0      # Hz, Hz per m/s
TROT_OFFSETS = (0.0, 0.5, 0.5, 0.0)                                    # FL, FR, RL, RR (cycles)
BOUND_OFFSETS = (0.0, 0.0, 0.5, 0.5)
LEGS = ("FL", "FR", "RL", "RR")
THIGH_LEN, CALF_LEN = 0.25, 0.2209                                     # m (dhav1w.xml)


def gait_frequency8(vx: torch.Tensor) -> torch.Tensor:
    return (GAIT8_F0 + GAIT8_K * vx.abs()).clamp(GAIT8_F_MIN, GAIT8_F_MAX)


# ------------------------------------------------------------------ leg kinematics
def leg_fk(thigh: torch.Tensor, calf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Wheel-axle position (x fwd, z up) in the hip frame; both joints rotate about +y."""
    x = -THIGH_LEN * torch.sin(thigh) - CALF_LEN * torch.sin(thigh + calf)
    z = -THIGH_LEN * torch.cos(thigh) - CALF_LEN * torch.cos(thigh + calf)
    return x, z


def leg_ik(x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`leg_fk` (knee bent backwards: calf < 0). Out-of-reach targets are pulled in."""
    # keep the knee bent past the soft joint limit (calf <= -1.0 rad)
    r_max = math.sqrt(THIGH_LEN ** 2 + CALF_LEN ** 2 + 2.0 * THIGH_LEN * CALF_LEN * math.cos(1.0))
    r_min = abs(THIGH_LEN - CALF_LEN) + 0.03
    r = torch.sqrt(x * x + z * z).clamp(min=1e-6)
    s = r.clamp(r_min, r_max) / r
    x, z = x * s, z * s
    r2 = x * x + z * z
    c = ((r2 - THIGH_LEN ** 2 - CALF_LEN ** 2) / (2.0 * THIGH_LEN * CALF_LEN)).clamp(-1.0, 1.0)
    calf = -torch.acos(c)
    thigh = torch.atan2(-x, -z) - torch.atan2(CALF_LEN * torch.sin(calf), THIGH_LEN + CALF_LEN * torch.cos(calf))
    return thigh, calf


def reference_foot(s: torch.Tensor, stride: torch.Tensor, lift: torch.Tensor, duty: float
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Foot offset (dx, dz) from the nominal point at cycle position ``s`` in [0, 1).

    Stance ``[0, duty)``: the foot sweeps from +L/2 to -L/2 at constant speed.
    Swing ``[duty, 1)``: cosine return with a half-sine lift.
    """
    s = torch.remainder(s, 1.0)
    in_stance = s < duty
    u_st = s / duty
    u_sw = ((s - duty) / (1.0 - duty)).clamp(0.0, 1.0)
    dx_st = stride * (0.5 - u_st)
    dx_sw = stride * (-0.5 + 0.5 * (1.0 - torch.cos(math.pi * u_sw)))
    dz_sw = lift * torch.sin(math.pi * u_sw)
    return torch.where(in_stance, dx_st, dx_sw), torch.where(in_stance, torch.zeros_like(s), dz_sw)


class Phase8VelocityCommand(Phase7bVelocityCommand):
    cfg: "Phase8VelocityCommandCfg"

    def __init__(self, cfg: "Phase8VelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.is_straight_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.straight_yaw0 = torch.zeros(n, device=dev)
        self.straight_pos0 = torch.zeros(n, 2, device=dev)
        self._target = torch.zeros(n, 3, device=dev)
        self._target_dirty = True
        self._tiles: dict | None = None
        self._ref_cache: tuple[int, torch.Tensor, torch.Tensor] | None = None
        self._leg_idx: dict | None = None
        self.metrics["straight_frac"] = torch.zeros(n, device=dev)
        self.metrics["local_cap_gap_x"] = torch.zeros(n, device=dev)
        self.metrics["off_tile_frac"] = torch.zeros(n, device=dev)

    # ------------------------------------------------------------ gait clock
    def gait_freq(self, vx: torch.Tensor) -> torch.Tensor:
        f0, k, lo, hi = self.cfg.gait_freq
        return (f0 + k * vx.abs()).clamp(lo, hi)

    # ----------------------------------------------- terrain under the robot
    def _tile_geometry(self) -> dict | None:
        if self._tiles is not None:
            return self._tiles or None
        terrain = getattr(self._env.scene, "terrain", None)
        origins = getattr(terrain, "terrain_origins", None) if terrain is not None else None
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if origins is None or gen is None or getattr(terrain, "terrain_types", None) is None:
            self._tiles = {}
            return None
        o = origins.to(self.device)                      # [rows, cols, 3]
        rows, cols = int(o.shape[0]), int(o.shape[1])
        # rows (difficulty) run along the axis on which origins of one column differ most
        row_axis = 0
        if rows > 1:
            d = (o[1:, 0, :2] - o[:-1, 0, :2]).abs().mean(dim=0)
            row_axis = int(torch.argmax(d))
        elif cols > 1:
            d = (o[0, 1:, :2] - o[0, :-1, :2]).abs().mean(dim=0)
            row_axis = 1 - int(torch.argmax(d))
        col_axis = 1 - row_axis
        size = (float(gen.size[0]), float(gen.size[1]))
        row_c = o[:, :, row_axis].mean(dim=1)             # centre of each row along row_axis
        col_c = o[:, :, col_axis].mean(dim=0)
        names = list(gen.sub_terrains.keys())
        # terrain type (sub-terrain index) of every column, from the envs standing on it
        # mjlab curriculum mode: one column per sub-terrain, in order (terrain_types == column).
        if cols == len(names):
            col_type = torch.arange(cols, dtype=torch.long, device=self.device)
        else:
            col_type = torch.full((cols,), -1, dtype=torch.long, device=self.device)
            col_of_env = torch.argmin((terrain.env_origins[:, col_axis].unsqueeze(1)
                                       - col_c.unsqueeze(0)).abs(), dim=1)
            col_type[col_of_env] = terrain.terrain_types.long()
        self._tiles = {"row_axis": row_axis, "col_axis": col_axis, "row_c": row_c, "col_c": col_c,
                       "half_r": 0.5 * size[row_axis], "half_c": 0.5 * size[col_axis],
                       "rows": rows, "cols": cols, "col_type": col_type,
                       "flat": names.index("flat") if "flat" in names else -1}
        return self._tiles

    def local_cell(self, pos_xy: torch.Tensor | None = None) -> torch.Tensor | None:
        """Grid cell (type * bins + bin) of the tile under every robot; -1 off the grid."""
        g = self._tile_geometry()
        if g is None or self.cap_grid is None:
            return None
        p = self.robot.data.root_link_pos_w[:, :2] if pos_xy is None else pos_xy
        pr, pc = p[:, g["row_axis"]], p[:, g["col_axis"]]
        r = torch.argmin((pr.unsqueeze(1) - g["row_c"].unsqueeze(0)).abs(), dim=1)
        c = torch.argmin((pc.unsqueeze(1) - g["col_c"].unsqueeze(0)).abs(), dim=1)
        inside = ((pr - g["row_c"][r]).abs() <= g["half_r"]) & ((pc - g["col_c"][c]).abs() <= g["half_c"])
        typ = g["col_type"][c]
        bins = int(self.cap_grid.shape[1])
        per_bin = max(1, -(-g["rows"] // bins))
        b = (r // per_bin).clamp(max=bins - 1)
        cell = typ * bins + b
        return torch.where(inside & (typ >= 0), cell, torch.full_like(cell, -1))

    def local_caps_x(self, pos_xy: torch.Tensor | None = None) -> torch.Tensor:
        """Forward cap of the ground under every robot (the env cap before the grid exists)."""
        cell = self.local_cell(pos_xy)
        if cell is None:
            return self.env_caps_x()
        g = self._tiles
        flat = self.cap_grid.flatten()
        border = self.cap_grid[g["flat"], 0] if g["flat"] >= 0 else self.cap_grid.max()
        return torch.where(cell >= 0, flat[cell.clamp(min=0)], border.expand_as(cell).to(flat.dtype))

    @property
    def target_command(self) -> torch.Tensor:
        if self._target_dirty:
            t = self.vel_command_b.clone()
            if bool(self.cfg.local_cap) and self.cap_grid is not None:
                lc = self.local_caps_x()
                t[:, 0] = torch.where(t[:, 0] > lc, lc, t[:, 0])
            self._target = t
            self._target_dirty = False
        return self._target

    # -------------------------------------------------------------- resample
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._stick_range(env_ids)
        self._straight_lane(env_ids)
        self._target_dirty = True

    def _stick_range(self, env_ids: torch.Tensor) -> None:
        """Full-stick lane: observed command up to ``stick_max`` (the deploy ceiling we aim for)."""
        top = float(self.cfg.stick_max)
        if top <= 0.0 or env_ids.numel() == 0:
            return
        ids = env_ids[self.is_fullstick_env[env_ids]]
        if ids.numel() == 0:
            return
        lo = self.vel_command_b[ids, 0]
        hi = torch.clamp(torch.full_like(lo, top), min=self.fleet_cap_x() + float(self.cfg.fullstick_margin))
        self.obs_x[ids] = lo + torch.rand_like(lo) * (hi - lo).clamp(min=0.0)

    def _straight_lane(self, env_ids: torch.Tensor) -> None:
        self.is_straight_env[env_ids] = False
        if env_ids.numel() == 0:
            return
        frac = float(self.cfg.rel_straight_envs)
        fwd = self.vel_command_b[env_ids, 0] > float(self.cfg.straight_min_x)
        sel = fwd & ~self.is_standing_env[env_ids] & ~self.is_probe_env[env_ids] & ~self.is_sweep_env[env_ids]
        sel &= torch.rand(env_ids.numel(), device=self.device) < frac
        sel |= self.is_dash_env[env_ids]                      # a dash is a straight line already
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        self.vel_command_b[ids, 1:] = 0.0
        self.vel_command_w[ids, 1:] = 0.0
        for flag in (self.is_heading_env, self.is_world_env, self.is_axis_only_env):
            flag[ids] = False
        self.is_forward_env[ids] = True
        lo, hi = self.cfg.straight_hold_s
        hold = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)
        self.time_left[ids] = torch.maximum(self.time_left[ids], hold)
        self.is_straight_env[ids] = True
        self.straight_yaw0[ids] = self.robot.data.heading_w[ids]
        self.straight_pos0[ids] = self.robot.data.root_link_pos_w[ids, :2]

    # ---------------------------------------------------------------- update
    def _update_command(self) -> None:
        super()._update_command()
        self._target_dirty = True

    def _update_metrics(self) -> None:
        err_before = self.metrics["band_x_err"].clone()
        super()._update_metrics()
        # ---- exam and terrain-curriculum bookkeeping against the TARGET ----
        dt = float(self._env.step_dt)
        cmd = self.vel_command_b[:, 0]
        tgt = self.target_command[:, 0]
        v = self.robot.data.root_link_lin_vel_b[:, 0]
        scored = self.metrics["band_x_err"] != err_before       # steps the parent put in the high band
        if bool(self.cfg.exam_shortfall_only):
            old = (cmd - v).abs()
            new = self.exam_error(cmd, tgt, v)
            self.metrics["band_x_err"] += torch.where(scored, new - old, torch.zeros_like(old))
            self.metrics["band_x_mag"] += torch.where(scored, tgt.abs() - cmd.abs(), torch.zeros_like(old))
        yaw = self.robot.data.heading_w
        self.metrics["expected_net_dx"] += torch.cos(yaw) * (tgt - cmd) * dt
        self.metrics["expected_net_dy"] += torch.sin(yaw) * (tgt - cmd) * dt
        n = max(int(self._env.max_episode_length), 1)
        self.metrics["straight_frac"] += self.is_straight_env.float() / n
        self.metrics["local_cap_gap_x"] += (cmd - tgt).clamp(min=0.0) / n
        cell = self.local_cell()
        if cell is not None:
            self.metrics["off_tile_frac"] += (cell != self.episode_cell).float() / n

    @staticmethod
    def exam_error(cmd: torch.Tensor, tgt: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """High-band exam error: the shortfall against the target for forward
        commands (overspeed is judged by falls, not here); |cmd - v| otherwise."""
        return torch.where(cmd > 0.0, (tgt - v).clamp(min=0.0), (cmd - v).abs())

    # --------------------------------------------------- reference gait (IRRL)
    def _legs(self) -> dict:
        if self._leg_idx is None:
            names = list(self.robot.joint_names)
            idx = {k: torch.tensor([names.index(f"{leg}_{k}_joint") for leg in LEGS], device=self.device)
                   for k in ("hip", "thigh", "calf")}
            q0 = self.robot.data.default_joint_pos[0]
            x0, z0 = leg_fk(q0[idx["thigh"]], q0[idx["calf"]])
            offs = TROT_OFFSETS if str(self.cfg.gait) == "trot" else BOUND_OFFSETS
            idx.update(x0=x0, z0=z0, hip0=q0[idx["hip"]],
                       offsets=torch.tensor(offs, device=self.device))
            self._leg_idx = idx
        return self._leg_idx

    def stride(self, v_ref: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        push = (v_ref - float(self.cfg.v_wheel_ref)).clamp(min=0.0)
        return (push * float(self.cfg.duty) / f).clamp(max=float(self.cfg.stride_max))

    def _reference_at(self, phase: torch.Tensor, v_ref: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Reference [N, 4 legs, (hip, thigh, calf)] at ``phase`` [rad]."""
        g = self._legs()
        L = self.stride(v_ref, f).unsqueeze(-1)
        lift = float(self.cfg.swing_lift) * (L / 0.08).clamp(max=1.0)
        s = phase.unsqueeze(-1) / (2.0 * math.pi) + g["offsets"]
        dx, dz = reference_foot(s, L, lift, float(self.cfg.duty))
        # long strides are centred under the hip (the rear nominal point sits 8 cm behind it)
        centre = g["x0"] * (1.0 - (L / float(self.cfg.stride_max)).clamp(max=1.0))
        thigh, calf = leg_ik(centre + dx, g["z0"] + dz)
        hip = g["hip0"].expand_as(thigh)
        return torch.stack((hip, thigh, calf), dim=-1)

    def gait_reference(self, v_ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(q_ref, qd_ref), each [N, 4, 3], for the current phase and reference speed."""
        step = int(self._env.common_step_counter)
        if self._ref_cache is not None and self._ref_cache[0] == step:
            return self._ref_cache[1], self._ref_cache[2]
        f = self.gait_freq(self.command[:, 0])
        dt = float(self._env.step_dt)
        q = self._reference_at(self.gait_phase, v_ref, f)
        q_next = self._reference_at(self.gait_phase + 2.0 * math.pi * f * dt, v_ref, f)
        qd = (q_next - q) / dt
        self._ref_cache = (step, q, qd)
        return q, qd

    def leg_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Measured (q, qd), each [N, 4, 3] in (hip, thigh, calf) order."""
        g = self._legs()
        jp, jv = self.robot.data.joint_pos, self.robot.data.joint_vel
        q = torch.stack((jp[:, g["hip"]], jp[:, g["thigh"]], jp[:, g["calf"]]), dim=-1)
        qd = torch.stack((jv[:, g["hip"]], jv[:, g["thigh"]], jv[:, g["calf"]]), dim=-1)
        return q, qd


@dataclass(kw_only=True)
class Phase8VelocityCommandCfg(Phase7bVelocityCommandCfg):
    gait: str = "trot"
    """Reference gait: ``trot`` (diagonal pairs) or ``bound`` (front pair / rear pair)."""
    gait_freq: tuple[float, float, float, float] = (GAIT8_F0, GAIT8_K, GAIT8_F_MIN, GAIT8_F_MAX)
    duty: float = 0.5
    """Stance share of the reference cycle."""
    v_wheel_ref: float = 3.0
    """Forward speed [m/s] the reference leaves to the wheels; the stride supplies the rest."""
    stride_max: float = 0.40
    swing_lift: float = 0.05
    local_cap: bool = True
    """Target forward speed is capped by the tile under the robot (not only the spawn tile)."""
    exam_shortfall_only: bool = True
    """High-band exam error = shortfall against the target for forward commands."""
    stick_max: float = 0.0
    """Top of the full-stick lane's observed forward command [m/s]; 0 keeps fleet cap + margin."""
    rel_straight_envs: float = 0.0
    """Share of forward segments commanded exactly (vx, 0, 0) with no heading controller."""
    straight_min_x: float = 0.8
    straight_hold_s: tuple[float, float] = (6.0, 12.0)

    def build(self, env: "ManagerBasedRlEnv") -> Phase8VelocityCommand:
        return Phase8VelocityCommand(self, env)


def upgrade_to_phase8_command(env_cfg, **overrides) -> Phase8VelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    names = {f.name for f in _dc.fields(Phase8VelocityCommandCfg)}
    new = Phase8VelocityCommandCfg(**{k: v for k, v in kw.items() if k in names})
    env_cfg.commands["twist"] = new
    return new


# ------------------------------------------------------------------ observations
def gait_phase_obs8(env: "ManagerBasedRlEnv", command_name: str = "twist") -> torch.Tensor:
    ph = env.command_manager.get_term(command_name).gait_phase
    return torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1)


def target_command_obs(env: "ManagerBasedRlEnv", command_name: str = "twist_target") -> torch.Tensor:
    """The reward target (critic only): the actor sees the stick, the critic also sees the goal."""
    return env.command_manager.get_command(command_name)


# ----------------------------------------------------------------------- rewards
def _gate(v: torch.Tensor, v_on: float, v_full: float) -> torch.Tensor:
    return ((v - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)


def gait_imitation(
    env: "ManagerBasedRlEnv",
    ref_command: str,
    clock_command: str = "twist",
    v_on: float = 3.0,
    v_full: float = 3.6,
    k_pos: float = 2.0,
    k_vel: float = 0.01,
    w_vel: float = 0.3,
) -> torch.Tensor:
    """IRRL's mimic term r_m = (1-w) exp(-k_pos |q_R - q|^2) + w exp(-k_vel |qd_R - qd|^2).

    Over the 12 leg joints, against the reference gait at the current phase and
    reference speed; gated on that speed (0 below ``v_on``, full at ``v_full``).
    """
    term: Phase8VelocityCommand = env.command_manager.get_term(clock_command)
    v = env.command_manager.get_command(ref_command)[:, 0]
    q_ref, qd_ref = term.gait_reference(v)
    q, qd = term.leg_state()
    e_pos = (q_ref - q).square().sum(dim=(-1, -2))
    e_vel = (qd_ref - qd).square().sum(dim=(-1, -2))
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    return r * _gate(v, v_on, v_full)


def gait_clock_contact(
    env: "ManagerBasedRlEnv",
    ref_command: str,
    clock_command: str = "twist",
    sensor_name: str = "wheels_ground_contact",
    force_scale: float = 30.0,
    v_on: float = 3.0,
    v_full: float = 3.6,
) -> torch.Tensor:
    """Contact schedule of the reference gait: stance wheels loaded, swing wheels unloaded."""
    term: Phase8VelocityCommand = env.command_manager.get_term(clock_command)
    g = term._legs()
    duty = float(term.cfg.duty)
    cyc = (term.gait_phase / (2.0 * math.pi)).unsqueeze(-1) + g["offsets"]
    in_swing = _smooth_window(cyc - duty, 1.0 - duty)
    f = env.scene[sensor_name].data.force
    fz = f.reshape(f.shape[0], -1, 3)[:, :4, 2].abs()
    loaded = 1.0 - torch.exp(-fz / force_scale)
    match = in_swing * (1.0 - loaded) + (1.0 - in_swing) * loaded
    v = env.command_manager.get_command(ref_command)[:, 0]
    return match.mean(dim=-1) * _gate(v, v_on, v_full)


def straight_line_hold(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    yaw_std: float = 0.12,
    track_std: float = 0.6,
    w_track: float = 0.4,
) -> torch.Tensor:
    """Straight-lane envs: keep the start heading and stay on the start line.

        r = (1 - w) exp(-(dyaw / yaw_std)^2) + w exp(-(cross_track / track_std)^2)

    The policy has no yaw observation, so the only way to earn this is a
    zero-mean yaw rate and no sideways creep, at every speed.
    """
    term: Phase8VelocityCommand = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    dyaw = wrap_to_pi(robot.data.heading_w - term.straight_yaw0)
    d = robot.data.root_link_pos_w[:, :2] - term.straight_pos0
    cross = -torch.sin(term.straight_yaw0) * d[:, 0] + torch.cos(term.straight_yaw0) * d[:, 1]
    r = (1.0 - w_track) * torch.exp(-(dyaw / yaw_std).square()) + w_track * torch.exp(-(cross / track_std).square())
    return r * term.is_straight_env.float()


def straight_yaw_rate(
    env: "ManagerBasedRlEnv",
    command_name: str,
    wz_free: float = 0.05,
    v_on: float = 2.0,
    v_full: float = 5.0,
    gain: float = 2.0,
) -> torch.Tensor:
    """Yaw rate and side slip under a straight command (|wz_cmd|, |vy_cmd| ~ 0), growing with speed."""
    cmd = env.command_manager.get_command(command_name)
    robot = env.scene["robot"]
    straight = (cmd[:, 2].abs() < 0.02) & (cmd[:, 1].abs() < 0.02) & (cmd[:, 0] > 0.5)
    wz = robot.data.root_link_ang_vel_b[:, 2].abs()
    vy = robot.data.root_link_lin_vel_b[:, 1].abs()
    cost = (wz - wz_free).clamp(min=0.0).square() + 0.25 * (vy - 0.05).clamp(min=0.0).square()
    return cost * straight.float() * (1.0 + gain * _gate(cmd[:, 0], v_on, v_full))


def cot_excess(
    env: "ManagerBasedRlEnv",
    command_name: str,
    mass_kg: float = 22.9,
    cot_free: float = 0.45,
    min_speed: float = 1.0,
    max_cost: float = 2.0,
) -> torch.Tensor:
    """clamp(CoT - cot_free, 0, max_cost) while moving, CoT = sum|tau qd| / (m g max(v, min_speed))."""
    robot = env.scene["robot"]
    power = (robot.data.qfrc_actuator * robot.data.joint_vel).abs().sum(dim=1)
    v = robot.data.root_link_lin_vel_b[:, 0].abs()
    cot = power / (mass_kg * 9.81 * v.clamp(min=min_speed))
    moving = env.command_manager.get_command(command_name)[:, 0].abs() > 0.5
    return (cot - cot_free).clamp(0.0, max_cost) * moving.float()


# -------------------------------------------------------------------- curriculum
def imitation_relaxation(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    schedule: dict[str, tuple[float, float]],
    hold_iters: int = 1000,
    relax_iters: int = 1500,
    steps_per_iter: int = 24,
) -> dict[str, torch.Tensor]:
    """IRRL's two steps as one schedule on reward weights.

    ``schedule[name] = (w_imitation, w_relaxed)``. The imitation weights hold for
    ``hold_iters`` policy iterations, then move linearly to the relaxed weights
    over ``relax_iters``.
    """
    it = float(env.common_step_counter) / max(steps_per_iter, 1)
    a = min(max((it - hold_iters) / max(relax_iters, 1), 0.0), 1.0)
    out = {"relax": torch.tensor(a)}
    for name, (w0, w1) in schedule.items():
        if name not in env.reward_manager.active_terms:
            continue
        w = w0 + a * (w1 - w0)
        env.reward_manager.get_term_cfg(name).weight = w
        out[f"w/{name}"] = torch.tensor(w)
    return out


def speed_grid_seeded(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                      inner=None, seed_base: float = 3.4, **kwargs) -> dict[str, torch.Tensor]:
    """Phase6 speed grid with an explicit seed: a run with no carried grid starts
    every column at ``seed_base * seed_frac`` (falling with difficulty) instead of the floor."""
    if getattr(env, "_xt_speed_grid", None) is None and getattr(env, "_xt_speed_cap_x", None) is None:
        env._xt_speed_cap_x = float(seed_base) / max(float(kwargs.get("seed_discount", 1.0)), 1e-6)
    return inner(env, env_ids, command_name, **kwargs)

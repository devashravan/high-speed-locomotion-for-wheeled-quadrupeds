"""Phase10: Phase8 (``model_4400``) + member A's leg-propulsion rewards, a strict
fall exam, flat-ground speed push, and actual-speed logging. See ``docs/phase10.md``.

1. Leg-propulsion rewards (member A's Phase3 Sprint/Robust, ``phase3_changes.md``),
   gated on the TARGET command, i.e. on the speed limit of the tile under the
   robot: where a tile allows less than ``v0`` they are off (wheels only), where
   it allows more than ``v1`` they are fully on.
   * ``stance_retraction``: body faster than the axles of the grounded wheels
     (a stance leg sweeping backward), the mechanism of speed above the rim limit;
   * ``wheel_brake``: friction power lost by grounded wheels whose rim is slower
     than their axle (a grounded wheel above ~3.9 m/s can only brake);
   * ``wheel_air_time``: the swing half of the stride;
   * ``wheel_overspeed``: wheel joints spun past their no-load speed.
2. ``flat_sprint``: forward speed above the rolling limit on flat tiles, paid up
   to the observed stick (not the flat cell's cap).
3. Exam: a fall is charged to the tile it happened on (``speed_grid10``), so the
   1 % / 2.5 % fall bars judge the right cell.
4. ``actual_speed_log``: measured forward speed per terrain while the robot is
   asked for that tile's limit, next to ``Curriculum/speed_levels/cap/*``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .phase8 import Phase8VelocityCommand, Phase8VelocityCommandCfg, speed_grid_seeded

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class Phase10VelocityCommand(Phase8VelocityCommand):
    cfg: "Phase10VelocityCommandCfg"

    def __init__(self, cfg: "Phase10VelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._spd: torch.Tensor | None = None       # [cells, 2] = (sum of v, steps)
        self._dash = torch.zeros(2, device=self.device)

    def flat_cells(self) -> tuple[int, int] | None:
        g = self._tile_geometry()
        if g is None or self.cap_grid is None or g["flat"] < 0:
            return None
        bins = int(self.cap_grid.shape[1])
        return g["flat"] * bins, bins

    def on_flat(self) -> torch.Tensor:
        """Robots on a flat tile or on the flat border around the grid."""
        cell = self.local_cell()
        fc = self.flat_cells()
        if cell is None or fc is None:
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        return (cell < 0) | ((cell >= fc[0]) & (cell < fc[0] + fc[1]))

    def _update_metrics(self) -> None:
        super()._update_metrics()
        cell = self.local_cell()
        if cell is None:
            return
        n_cells = int(self.cap_grid.numel())
        if self._spd is None or self._spd.shape[0] != n_cells:
            self._spd = torch.zeros(n_cells, 2, device=self.device)
        v = self.robot.data.root_link_lin_vel_b[:, 0]
        tgt = self.target_command[:, 0]
        lc = self.local_caps_x()
        try:
            ref = self._env.command_manager.get_command(self.cfg.ref_command)[:, 0]
        except Exception:  # noqa: BLE001  (no ramped reference in this env)
            ref = tgt
        # asked for this tile's limit, and past the acceleration ramp
        asked = (cell >= 0) & (tgt >= lc - 0.05) & (ref >= tgt - 0.25) & (tgt > 0.5)
        if bool(asked.any()):
            c = cell[asked]
            self._spd[:, 0].index_add_(0, c, v[asked])
            self._spd[:, 1].index_add_(0, c, torch.ones_like(v[asked]))
        fc = self.flat_cells()
        flat = (cell < 0) | ((cell >= fc[0]) & (cell < fc[0] + fc[1])) if fc is not None else cell < 0
        dash = self.is_dash_env & flat & (self._env.episode_length_buf * float(self._env.step_dt) > 3.0)
        if bool(dash.any()):
            self._dash[0] += v[dash].sum()
            self._dash[1] += dash.sum()

    def pop_speed_stats(self) -> tuple[list, list] | None:
        if self._spd is None:
            return None
        out = (self._spd.tolist(), self._dash.tolist())
        self._spd.zero_()
        self._dash.zero_()
        return out


@dataclass(kw_only=True)
class Phase10VelocityCommandCfg(Phase8VelocityCommandCfg):
    ref_command: str = "twist_ref"

    def build(self, env: "ManagerBasedRlEnv") -> Phase10VelocityCommand:
        return Phase10VelocityCommand(self, env)


def upgrade_to_phase10_command(env_cfg, **overrides) -> Phase10VelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    new = Phase10VelocityCommandCfg(**kw)
    env_cfg.commands["twist"] = new
    return new


# ----------------------------------------------------------------------- rewards
def _gate(env, command_name: str, v0: float, v1: float) -> torch.Tensor:
    vx = env.command_manager.get_command(command_name)[:, 0]
    return ((vx - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)


def _axle_vx_b(env, site_cfg: SceneEntityCfg) -> torch.Tensor:
    """Axle speed along base x, [B, 4]."""
    asset = env.scene[site_cfg.name]
    v_w = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]
    b, w, _ = v_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(b, w, 4)
    return quat_apply_inverse(quat.reshape(-1, 4), v_w.reshape(-1, 3)).view(b, w, 3)[..., 0]


def _wheel_force(env, sensor_name: str) -> torch.Tensor:
    f = env.scene[sensor_name].data.force
    return torch.linalg.norm(f.reshape(f.shape[0], -1, 3)[:, :4], dim=-1)


def stance_retraction(env: "ManagerBasedRlEnv", sensor_name: str, site_cfg: SceneEntityCfg,
                      command_name: str, v0: float = 3.0, v1: float = 3.5, max_rate: float = 2.0,
                      contact_force: float = 10.0) -> torch.Tensor:
    """Mean over grounded wheels of clamp(v_base_x - v_axle_x, 0, max_rate), gated."""
    in_contact = (_wheel_force(env, sensor_name) > contact_force).float()
    v_base = env.scene[site_cfg.name].data.root_link_lin_vel_b[:, 0:1]
    retract = (v_base - _axle_vx_b(env, site_cfg)).clamp(0.0, max_rate) * in_contact
    return _gate(env, command_name, v0, v1) * retract.sum(dim=1) / in_contact.sum(dim=1).clamp(min=1.0)


def wheel_brake(env: "ManagerBasedRlEnv", sensor_name: str, site_cfg: SceneEntityCfg, wheel_cfg: SceneEntityCfg,
                command_name: str, v0: float = 3.0, v1: float = 3.5, wheel_radius: float = 0.086,
                max_slip: float = 2.0) -> torch.Tensor:
    """sum over wheels of |F_i| * clamp(v_axle_x - omega_i R, 0, max_slip) [W], gated."""
    omega = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids]
    skid = (_axle_vx_b(env, site_cfg) - omega * wheel_radius).clamp(0.0, max_slip)
    return _gate(env, command_name, v0, v1) * (_wheel_force(env, sensor_name) * skid).sum(dim=1)


def wheel_air_time(env: "ManagerBasedRlEnv", sensor_name: str, command_name: str, v0: float = 3.0,
                   v1: float = 3.5, max_air: float = 0.25, min_air: float = 0.05) -> torch.Tensor:
    """Mean wheel air time between ``min_air`` and ``max_air`` s, gated."""
    air = env.scene[sensor_name].data.current_air_time
    paid = (air[:, :4] - min_air).clamp(0.0, max_air - min_air)
    return _gate(env, command_name, v0, v1) * paid.mean(dim=1)


def wheel_overspeed(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, limit: float = 44.0) -> torch.Tensor:
    """sum over wheels of max(0, |omega| - limit) [rad/s]."""
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    return (w - limit).clamp(min=0.0).sum(dim=1)


def flat_sprint(env: "ManagerBasedRlEnv", command_name: str = "twist", v_floor: float = 3.0,
                cmd_min: float = 3.5, v_ceiling: float = 7.0, wz_free: float = 0.05,
                yaw_std: float = 0.3) -> torch.Tensor:
    """clamp(v_x - v_floor, 0, stick - v_floor) on flat tiles under a forward stick >= ``cmd_min``.

    Paid up to the OBSERVED command, so speed above the flat cell's cap still
    earns (the exam raises the cap as the shortfall closes; falls lower it).
    Scaled by exp(-(wz err / yaw_std)^2): speed bought by veering does not pay.
    """
    term: Phase10VelocityCommand = env.command_manager.get_term(command_name)
    cmd = term.command
    robot = env.scene["robot"]
    v = robot.data.root_link_lin_vel_b[:, 0]
    top = cmd[:, 0].clamp(max=v_ceiling)
    pay = torch.minimum(v - v_floor, top - v_floor).clamp(min=0.0)
    werr = (robot.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]).abs()
    k = torch.exp(-((werr - wz_free).clamp(min=0.0) / yaw_std).square())
    return pay * k * (cmd[:, 0] >= cmd_min).float() * term.on_flat().float()


# -------------------------------------------------------------------- curriculum
def speed_grid10(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                 inner=None, **kwargs) -> dict[str, torch.Tensor]:
    """Phase8's seeded speed grid, with an episode examined on the tile it ended on.

    Phase8 pools an episode into its spawn cell. At 4-5 m/s a robot leaves its
    24 m tile within seconds, so with a 2.5 % fall bar a fall on the neighbouring
    tile would lower the wrong cell. This runs before the scene reset, so the
    robot is still where the episode ended.
    """
    term = env.command_manager.get_term(command_name)
    if env.common_step_counter > 0 and env_ids.numel() > 0 and hasattr(term, "local_cell"):
        # EVERY finished episode (fall or time-out) is pooled into the tile it ended on, so
        # the fall share of a cell is falls there / episodes that ended there. Moving only
        # the falls (and the off-grid ones onto flat) charged a cell with falls of robots
        # passing through while its survivors stayed with their spawn cells: flat read
        # 75 % falls and its cap went 5.4 -> 1.95. Off the grid = not examined (-1).
        cell = term.local_cell()
        if cell is not None:
            term.episode_cell[env_ids] = cell[env_ids]
    return speed_grid_seeded(env, env_ids, command_name, inner=inner, **kwargs)


def actual_speed_log(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str = "twist",
                     every_steps: int = 240, min_steps: float = 200.0) -> dict[str, torch.Tensor]:
    """Measured forward speed per terrain while the robot is asked for that tile's limit.

    ``<terrain>/easy`` and ``<terrain>/hard`` pair with ``Curriculum/speed_levels/cap/<terrain>/easy|hard``;
    ``flat_dash`` is the mean speed of dash-lane robots after their first 3 s.
    Averaged over ``every_steps`` env steps (10 iterations).
    """
    term = env.command_manager.get_term(command_name)
    state = getattr(env, "_p10_actual", None)
    if state is None:
        state = {"last": 0, "vals": {}}
        env._p10_actual = state
    step = int(env.common_step_counter)
    if step - state["last"] >= every_steps and hasattr(term, "pop_speed_stats"):
        stats = term.pop_speed_stats()
        state["last"] = step
        if stats is not None:
            spd, dash = stats
            gen = env.scene.terrain.cfg.terrain_generator
            names = list(gen.sub_terrains.keys())
            bins = len(spd) // max(len(names), 1)
            vals = state["vals"]
            best = None
            for c, n in enumerate(names):
                for tag, b in (("easy", 0), ("hard", bins - 1)):
                    s, k = spd[c * bins + b]
                    if k >= min_steps:
                        vals[f"{n}/{tag}"] = s / k
                tot = [spd[c * bins + b] for b in range(bins)]
                k = sum(t[1] for t in tot)
                if k >= min_steps:
                    vals[f"{n}/all"] = sum(t[0] for t in tot) / k
                    best = max(best or 0.0, vals[f"{n}/all"])
            if best is not None:
                vals["fastest_terrain"] = best
            if dash[1] >= min_steps:
                vals["flat_dash"] = dash[0] / dash[1]
    return {k: torch.tensor(float(v)) for k, v in state["vals"].items()}

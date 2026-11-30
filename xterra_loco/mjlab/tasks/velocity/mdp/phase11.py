"""Phase11: speed stage. See ``docs/phase11.md``.

Continues ``p8_4400_mirror`` (Phase8 weights + Phase10's mirror-symmetric actor)
to raise top speed without giving up its no-fall record. Why the earlier phases
stalled near 5 m/s: the fall-gated speed limits never asked for more than
5.5 m/s, the trot reference stops growing at ~6.2 m/s, every episode started
from standstill, and the exploration noise had been squeezed out.

1. One speed limit per terrain type, at ONE medium difficulty (rows span
   difficulty 0.4-0.6, no terrain-level curriculum). ``speed_cells11`` examines
   each terrain on its own:
   * the fall rate is a HAZARD: falls on that terrain / robot-seconds spent on
     it while asked for >= 70 % of its limit, reported as the probability of a
     fall during a ``run_s`` (15 s) run at the limit. Phase10 divided falls by
     30 s episodes that had crossed several terrains, so its 2.5 % bar was never
     met and every limit came down;
   * raise 0.25 m/s when that probability is < 2 % and the shortfall is small;
     lower when > 5 % (two strikes) or > 12 % (at once). Ceilings 9.5 m/s
     (flat), 9.0 (rough), 8.0 (others).
2. Running starts (KAIST Hound's carried-over episodes): a share of resets
   spawn the robot already moving at 30-100 % of its tile's limit, wheels
   spinning, gait clock at a random phase; the ramped reward reference starts
   at that speed. The robot meets terrain at speed instead of only after a
   3 s run-up.
3. Commands near the current speed (BlackPanther2): a share of mid-episode
   segments are drawn from [v - 1.0, v + 1.5] m/s around the robot's speed, so
   more training time is spent at the top of each limit.
4. Gait at speed: the clock runs to 5.2 Hz (was 4.0); the trot reference
   (kinematically limited to a 0.40 m stride, ~6.5 m/s) is faded out between
   5.5 and 7.0 m/s while the contact clock stays; leg drive is paid in both
   halves of the stride: ``stance_retraction`` (axle behind the body while the
   wheel is loaded, up to 4.5 m/s, was 2.0) and ``swing_protraction`` (axle
   ahead of the body while airborne). Below 3 m/s nothing asks the legs to
   move: the robot rolls.
5. Two-stage penalties (BlackPanther2): the speed-growing penalties start at
   half strength and ramp back to their Phase10 values (``penalty_stages``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from .phase6_rewards import _resolved
from .phase6b_commands import RampedReferenceCommand, RampedReferenceCommandCfg
from .phase8 import Phase8VelocityCommand
from .phase10 import Phase10VelocityCommand, Phase10VelocityCommandCfg, _axle_vx_b, _gate, _wheel_force

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# Medium-difficulty limits of p8_4400 (its 13 x 4 grid, mean of difficulty bins 1-2 = rows 5-14;
# flat: bin 0, flat is flat on every row). Seed of a fresh Phase11 grid.
SEED_11 = {"flat": 5.4, "random_rough": 5.4, "hf_pyramid_slope": 5.75, "hf_pyramid_slope_inv": 4.3,
           "obstacles": 3.5, "stairs": 0.9, "waves": 2.9, "perlin": 4.1, "steps": 4.3, "washboard": 3.7,
           "rubble": 5.0, "side_slope": 3.5, "ridges": 4.25}
# exam window: (exposure s, scored s, shortfall s*m/s, target s*m/s, speed s*m/s, falls)
_WIN = 6


class Phase11VelocityCommand(Phase10VelocityCommand):
    cfg: "Phase11VelocityCommandCfg"

    def __init__(self, cfg: "Phase11VelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.running_v0 = torch.zeros(n, device=dev)          # set by the running_start reset event
        self.is_near_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.win: torch.Tensor | None = None                  # [_WIN, cells]
        self._dash11 = torch.zeros(2, device=dev)
        self.metrics["near_frac"] = torch.zeros(n, device=dev)
        self.metrics["running_start"] = torch.zeros(n, device=dev)

    # -------------------------------------------------------------- resample
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        fresh = self.command_counter[env_ids] == 0
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        # running start: the clock is mid-stride, not at the standing-start phase 0
        run = fresh & (self.running_v0[env_ids] > 0.0)
        ids = env_ids[run]
        if ids.numel():
            self.gait_phase[ids] = torch.rand(ids.numel(), device=self.device) * 2.0 * math.pi
        self._near_lane(env_ids, fresh)
        self._target_dirty = True

    def _near_lane(self, env_ids: torch.Tensor, fresh: torch.Tensor) -> None:
        """Forward command drawn around the robot's current speed (mid-episode segments only)."""
        self.is_near_env[env_ids] = False
        frac = float(self.cfg.rel_near_envs)
        if frac <= 0.0 or self.cap_grid is None:
            return
        sel = ~fresh & (self.vel_command_b[env_ids, 0] > 0.5)
        for flag in (self.is_standing_env, self.is_probe_env, self.is_dash_env, self.is_fullstick_env,
                     self.is_sweep_env, self.is_world_env):
            sel &= ~flag[env_ids]
        sel &= torch.rand(env_ids.numel(), device=self.device) < frac
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        lo, hi = self.cfg.near_band
        v = self.robot.data.root_link_lin_vel_b[ids, 0].clamp(min=0.0)
        cap = self.local_caps_x()[ids]
        x = (v + lo + torch.rand_like(v) * (hi - lo)).clamp(min=0.5)
        x = torch.minimum(x, cap.clamp(min=0.5))
        self.vel_command_b[ids, 0] = x
        self.vel_command_w[ids, 0] = x
        self.is_near_env[ids] = True
        self._settle_and_hold(ids)

    # ---------------------------------------------------------------- update
    def _update_metrics(self) -> None:
        # Phase8's bookkeeping; Phase10's per-cell speed log is replaced by the exam window below
        Phase8VelocityCommand._update_metrics(self)
        n = max(int(self._env.max_episode_length), 1)
        self.metrics["near_frac"] += self.is_near_env.float() / n
        self.metrics["running_start"] += (self.running_v0 > 0.0).float() / n
        cell = self.local_cell()
        if cell is None:
            return
        cells = int(self.cap_grid.numel())
        if self.win is None or self.win.shape[1] != cells:
            self.win = torch.zeros(_WIN, cells, device=self.device)
        dt = float(self._env.step_dt)
        v = self.robot.data.root_link_lin_vel_b[:, 0]
        tgt = self.target_command[:, 0]
        lc = self.local_caps_x()
        try:
            ref = self._env.command_manager.get_command(self.cfg.ref_command)[:, 0]
        except Exception:  # noqa: BLE001
            ref = tgt
        on = cell >= 0
        fast = (on & (tgt > 0.5) & (tgt >= float(self.cfg.fast_frac) * lc)).float()
        settled = (ref >= tgt - 0.25) & (self.time_since_resample >= float(self.cfg.band_settle_s))
        scored = fast * settled.float()
        c = cell.clamp(min=0)
        vals = torch.stack((fast * dt, scored * dt, (tgt - v).clamp(min=0.0) * scored * dt,
                            tgt * scored * dt, v * scored * dt))
        for k in range(5):                                   # index_add without a host sync
            self.win[k].index_add_(0, c, vals[k])
        flat = self.on_flat()
        dash = (self.is_dash_env & flat & (self._env.episode_length_buf * dt > 3.0)).float()
        self._dash11 += torch.stack(((v * dash).sum(), dash.sum()))

    def count_falls(self, env_ids: torch.Tensor) -> None:
        """Charge falls of finishing episodes to the tile under the robot, if it was running fast there.

        Called by the curriculum before the scene reset, so the robot is where it fell.
        """
        if self.win is None or env_ids.numel() == 0:
            return
        cell = self.local_cell()
        if cell is None:
            return
        fell = self._env.termination_manager.terminated[env_ids]
        tgt = self.target_command[env_ids, 0]
        fast = (tgt > 0.5) & (tgt >= float(self.cfg.fast_frac) * self.local_caps_x()[env_ids])
        c = cell[env_ids]
        hit = (fell & fast & (c >= 0)).float()
        self.win[5].index_add_(0, c.clamp(min=0), hit)

    def pop_dash(self) -> tuple[float, float]:
        s, k = self._dash11.tolist()
        self._dash11.zero_()
        return s, k


@dataclass(kw_only=True)
class Phase11VelocityCommandCfg(Phase10VelocityCommandCfg):
    rel_near_envs: float = 0.0
    """Share of mid-episode forward segments commanded around the robot's speed. 0 disables."""
    near_band: tuple[float, float] = (-1.0, 1.5)
    """Command = current forward speed + U(near_band) [m/s], clipped to [0.5, local limit]."""
    fast_frac: float = 0.7
    """A robot asked for >= this share of its tile's limit is 'at the limit' for the exam."""

    def build(self, env: "ManagerBasedRlEnv") -> Phase11VelocityCommand:
        return Phase11VelocityCommand(self, env)


def upgrade_to_phase11_command(env_cfg, **overrides) -> Phase11VelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    new = Phase11VelocityCommandCfg(**kw)
    env_cfg.commands["twist"] = new
    return new


class RunningStartReference(RampedReferenceCommand):
    """``twist_ref`` that starts from the running-start speed instead of 0."""

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        twist = self._env.command_manager.get_term(self.cfg.twist_name)
        v0 = getattr(twist, "running_v0", None)
        if v0 is None or env_ids.numel() == 0:
            return
        src = self._source()[env_ids, 0]
        start = torch.minimum(v0[env_ids], src.clamp(min=0.0))
        self._ref[env_ids, 0] = torch.where(src > 0.0, start, self._ref[env_ids, 0])


@dataclass(kw_only=True)
class RunningStartReferenceCfg(RampedReferenceCommandCfg):
    twist_name: str = "twist"

    def build(self, env: "ManagerBasedRlEnv") -> RunningStartReference:
        return RunningStartReference(self, env)


# ------------------------------------------------------------------------ events
def running_start(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, prob: float = 0.25,
                  frac_range: tuple[float, float] = (0.3, 1.0), v_min: float = 0.5,
                  command_name: str = "twist", wheel_cfg: SceneEntityCfg | None = None,
                  wheel_radius: float = 0.086) -> None:
    """Reset event (after ``reset_base`` / ``reset_robot_joints``): a share of robots start moving.

    Forward speed ``v0 = U(frac_range) * limit of the spawn tile`` along the new heading,
    wheels spinning at ``v0 / R`` (no slip on touchdown). The twist term remembers v0
    for the gait clock and the ramped reference; it is 0 for everyone else.
    """
    term = env.command_manager.get_term(command_name)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if env_ids.numel() == 0 or not hasattr(term, "running_v0"):
        return
    term.running_v0[env_ids] = 0.0
    if prob <= 0.0 or term.cap_grid is None:
        return
    sel = torch.rand(env_ids.numel(), device=env.device) < prob
    ids = env_ids[sel]
    if ids.numel() == 0:
        return
    lo, hi = frac_range
    cap = term.env_caps_x()[ids]
    v0 = cap * (lo + torch.rand_like(cap) * (hi - lo))
    v0 = torch.where(cap >= v_min, v0.clamp(min=v_min), torch.zeros_like(v0))
    keep = v0 > 0.0
    ids, v0 = ids[keep], v0[keep]
    if ids.numel() == 0:
        return
    robot = env.scene["robot"]
    d = robot.data
    quat = d.data.qpos[ids][:, d.indexing.free_joint_q_adr[3:7]]   # pose just written by reset_base
    lin_b = torch.zeros(ids.numel(), 3, device=env.device)
    lin_b[:, 0] = v0
    vel = torch.cat((quat_apply(quat, lin_b), torch.zeros_like(lin_b)), dim=-1)
    robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
    if wheel_cfg is not None:
        w = (v0 / wheel_radius).unsqueeze(-1).expand(-1, len(wheel_cfg.joint_ids))
        robot.write_joint_velocity_to_sim(w.contiguous(), joint_ids=wheel_cfg.joint_ids, env_ids=ids)
    term.running_v0[ids] = v0


# ----------------------------------------------------------------------- rewards
def fade_above(env: "ManagerBasedRlEnv", inner: Callable[..., torch.Tensor], inner_params: dict,
               command_name: str = "twist_ref", v_off0: float = 5.5, v_off1: float = 7.0) -> torch.Tensor:
    """``inner * (1 - gate(v, v_off0, v_off1))``: full below ``v_off0`` command, off above ``v_off1``.

    For the trot reference: it cannot follow a stride longer than the leg reaches
    (0.40 m at the nominal height, ~6.5 m/s at 4.8-5.2 Hz), so above that it would
    pull the gait back; the contact clock and the leg-drive terms take over.
    """
    val = inner(env, **_resolved(env, inner_params))
    return val * (1.0 - _gate(env, command_name, v_off0, v_off1))


def swing_protraction(env: "ManagerBasedRlEnv", sensor_name: str, site_cfg: SceneEntityCfg,
                      command_name: str, v0: float = 3.0, v1: float = 3.5, max_rate: float = 4.0,
                      contact_force: float = 10.0) -> torch.Tensor:
    """Mean over airborne wheels of clamp(v_axle_x - v_base_x, 0, max_rate), gated.

    The recovery half of the stride: a swing leg brings its wheel forward faster
    than the body moves. With ``stance_retraction`` (the push half) it pays a leg
    cycle that adds speed on top of the wheels.
    """
    air = (_wheel_force(env, sensor_name) <= contact_force).float()
    v_base = env.scene[site_cfg.name].data.root_link_lin_vel_b[:, 0:1]
    fwd = (_axle_vx_b(env, site_cfg) - v_base).clamp(0.0, max_rate) * air
    return _gate(env, command_name, v0, v1) * fwd.sum(dim=1) / air.sum(dim=1).clamp(min=1.0)


def easy_sprint(env: "ManagerBasedRlEnv", command_name: str = "twist", terrains: tuple[str, ...] = ("flat",),
                v_floor: float = 3.0, cmd_min: float = 3.5, v_ceiling: float = 9.5, wz_free: float = 0.05,
                yaw_std: float = 0.3) -> torch.Tensor:
    """Phase10's ``flat_sprint`` on the named terrain types (and the flat border).

    clamp(v_x - v_floor, 0, stick - v_floor) under a stick >= ``cmd_min``, paid up to
    the OBSERVED stick, scaled by exp(-(yaw-rate error / yaw_std)^2).
    """
    term: Phase11VelocityCommand = env.command_manager.get_term(command_name)
    cmd = term.command
    robot = env.scene["robot"]
    v = robot.data.root_link_lin_vel_b[:, 0]
    top = cmd[:, 0].clamp(max=v_ceiling)
    pay = torch.minimum(v - v_floor, top - v_floor).clamp(min=0.0)
    werr = (robot.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]).abs()
    k = torch.exp(-((werr - wz_free).clamp(min=0.0) / yaw_std).square())
    return pay * k * (cmd[:, 0] >= cmd_min).float() * _on_terrains(env, term, terrains).float()


def _on_terrains(env, term: Phase11VelocityCommand, terrains: tuple[str, ...]) -> torch.Tensor:
    cell = term.local_cell()
    if cell is None:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    key = ("_p11_cols", terrains)
    cols = getattr(term, "_p11_cols", None)
    if cols is None or cols[0] != key:
        names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains.keys())
        bins = int(term.cap_grid.shape[1])
        ids = [names.index(t) * bins + b for t in terrains if t in names for b in range(bins)]
        cols = (key, torch.tensor(ids, dtype=torch.long, device=env.device))
        term._p11_cols = cols
    return (cell < 0) | torch.isin(cell, cols[1])


# -------------------------------------------------------------------- curriculum
def exam11(cap: float, p_fall: float, rel: float, ab: float, *, roll_limit: float = 3.4,
           fall_up: float = 0.02, fall_down: float = 0.05, fall_hard: float = 0.12,
           promote_rel: float = 0.15, abs_up_at_roll: float = 0.5, abs_up_slope: float = 0.08,
           demote_rel: float = 0.35, abs_down_margin: float = 0.6) -> tuple[int, bool]:
    """(+1 raise / -1 lower / 0 hold, at once) for one terrain's exam.

    ``p_fall``: probability of a fall during one run at the limit (see ``speed_cells11``).
    ``rel``, ``ab``: shortfall against the target, relative and in m/s (overspeed is not an error).
    """
    if p_fall > fall_hard:
        return -1, True
    a_up = abs_up_at_roll + abs_up_slope * max(0.0, cap - roll_limit)
    ok = rel < promote_rel and ab < a_up
    bad = rel > demote_rel or ab > a_up + abs_down_margin
    if ok and p_fall < fall_up:
        return 1, False
    if bad or p_fall > fall_down:
        return -1, False
    return 0, False


def seed_caps11(names: list[str], stored: list | None, seed: dict, x_min: float,
                x_max_by_terrain: dict) -> tuple[list[float], str]:
    """Limits for a fresh run: a Phase11 grid as is, a Phase6-10 grid (4 bins) at medium
    difficulty (mean of bins 1-2; flat: bin 0), else ``seed``."""
    n = len(names)
    src = "seed"
    if stored is not None and len(stored) == n:
        vals, src = [float(v) for v in stored], "phase11 grid"
    elif stored is not None and len(stored) == 4 * n:
        vals = [float(stored[4 * c]) if names[c] == "flat" else 0.5 * (float(stored[4 * c + 1]) + float(stored[4 * c + 2]))
                for c in range(n)]
        src = "4-bin grid at medium difficulty"
    else:
        vals = [float(seed.get(nm, seed.get("*", 3.0))) for nm in names]
    out = []
    for nm, v in zip(names, vals):
        top = float(x_max_by_terrain.get(nm, x_max_by_terrain.get("*", 9.0)))
        out.append(round(min(max(v, x_min), top), 3))
    return out, src


def speed_cells11(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    x_min: float = 0.8,
    x_reverse: float = 1.0,
    x_max_by_terrain: dict | None = None,
    seed_by_terrain: dict | None = None,
    step_up: float = 0.25,
    step_down: float = 0.25,
    min_exposure_s: float = 4000.0,
    min_scored_s: float = 1000.0,
    run_s: float = 15.0,
    cooldown_steps: int = 720,
    demote_strikes: int = 2,
    exam_every: int = 24,
    exam_kwargs: dict | None = None,
) -> dict[str, torch.Tensor]:
    """One forward speed limit per terrain type, examined on time spent at the limit.

    State on ``env._xt_speed_*`` (persisted in checkpoints by the runner):
    ``_xt_speed_grid`` (one limit per terrain), ``_xt_speed11_last`` (step of the
    last change), ``_xt_speed11_strikes``, ``_xt_speed11_stats``.
    """
    term = env.command_manager.get_term(command_name)
    gen = env.scene.terrain.cfg.terrain_generator
    names = list(gen.sub_terrains.keys())
    n = len(names)
    x_max_by_terrain = x_max_by_terrain or {"*": 9.0}
    exam_kwargs = exam_kwargs or {}

    caps = getattr(env, "_xt_speed_grid", None)
    if caps is None or len(caps) != n or getattr(env, "_xt_speed11_last", None) is None \
            or len(env._xt_speed11_last) != n:
        caps, src = seed_caps11(names, caps, seed_by_terrain or SEED_11, x_min, x_max_by_terrain)
        env._xt_speed_grid = caps
        env._xt_speed11_last = [0] * n
        env._xt_speed11_strikes = [0] * n
        env._xt_speed11_stats = [[float("nan")] * 4 for _ in range(n)]
        print(f"[INFO] Phase11 speed limits ({src}):\n"
              + "\n".join(f"  {nm:24s} {v:5.2f}" for nm, v in zip(names, caps)))
    step_now = int(env.common_step_counter)
    env._xt_speed11_last = [min(int(v), step_now) for v in env._xt_speed11_last]

    # falls of the episodes ending now (the robot is still where it fell)
    if step_now > 0 and env_ids.numel() > 0 and hasattr(term, "count_falls"):
        term.count_falls(env_ids)

    # exams, once per ``exam_every`` env steps (one host sync)
    state = getattr(env, "_p11_exam", None)
    if state is None:
        state = env._p11_exam = {"last": -10 ** 9, "out": {}, "dash": None}
    win = getattr(term, "win", None)
    changed = False
    if win is not None and step_now - state["last"] >= exam_every:
        state["last"] = step_now
        W = win.tolist()
        for i in range(n):
            if W[0][i] < min_exposure_s or W[1][i] < min_scored_s:
                continue
            hazard = W[5][i] / max(W[0][i], 1e-6)
            p_fall = 1.0 - math.exp(-hazard * run_s)
            rel = W[2][i] / max(W[3][i], 1e-6)
            ab = W[2][i] / max(W[1][i], 1e-6)
            v_meas = W[4][i] / max(W[1][i], 1e-6)
            env._xt_speed11_stats[i] = [p_fall, rel, ab, v_meas]
            win[:, i] = 0.0
            if step_now - env._xt_speed11_last[i] < cooldown_steps:
                continue
            verdict, hard = exam11(caps[i], p_fall, rel, ab, **exam_kwargs)
            if verdict < 0 and not hard:
                env._xt_speed11_strikes[i] += 1
                if env._xt_speed11_strikes[i] < demote_strikes:
                    continue
            if verdict == 0:
                env._xt_speed11_strikes[i] = 0
                continue
            env._xt_speed11_strikes[i] = 0
            top = float(x_max_by_terrain.get(names[i], x_max_by_terrain.get("*", 9.0)))
            new = caps[i] + (step_up if verdict > 0 else -step_down)
            new = round(min(max(new, x_min), top), 3)
            if new != caps[i]:
                caps[i] = new
                env._xt_speed11_last[i] = step_now
                changed = True
        if hasattr(term, "pop_dash"):
            s, k = term.pop_dash()
            if k >= 200.0:
                state["dash"] = s / k
        state["out"] = None
    env._xt_speed_grid = caps

    grid = torch.tensor(caps, dtype=torch.float32).view(n, 1)
    fleet = float(grid.max())
    env._xt_speed_cap_x = fleet
    term.cfg.ranges.lin_vel_x = (-min(x_reverse, fleet), fleet)
    if changed or term.cap_grid is None or state.get("pushed") != caps:
        term.set_cap_grid(grid)
        state["pushed"] = list(caps)
        state["out"] = None

    if not state["out"]:
        out = {"fleet_cap": fleet}
        worst = None
        for i, nm in enumerate(names):
            out[f"cap/{nm}"] = caps[i]
            p, rel, ab, vm = env._xt_speed11_stats[i]
            if p == p:
                out[f"p_fall_run/{nm}"] = p
                out[f"shortfall_rel/{nm}"] = rel
                out[f"measured/{nm}"] = vm
                worst = p if worst is None else max(worst, p)
        if worst is not None:
            out["p_fall_run/worst"] = worst
        if state["dash"] is not None:
            out["measured/flat_dash"] = state["dash"]
        state["out"] = out
    return {k: torch.tensor(float(v)) for k, v in state["out"].items()}


def penalty_stages(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, schedule: dict,
                   hold_iters: int = 2000, ramp_iters: int = 1500, steps_per_iter: int = 24
                   ) -> dict[str, torch.Tensor]:
    """Two-stage penalties: stage-A values for ``hold_iters``, then linear to the final values.

    ``schedule[term] = {"weight": (a, b)}`` and/or ``{"<param>": (a, b)}`` (a param of the
    term, e.g. ``gain`` of a ``speed_scaled`` penalty, ``relax`` of a ``speed_relaxed`` one).
    """
    it = float(env.common_step_counter) / max(steps_per_iter, 1)
    a = min(max((it - hold_iters) / max(ramp_iters, 1), 0.0), 1.0)
    out = {"stage": torch.tensor(a)}
    rm = env.reward_manager
    for name, spec in schedule.items():
        if name not in rm.active_terms:
            continue
        t = rm.get_term_cfg(name)
        for key, (v0, v1) in spec.items():
            v = v0 + a * (v1 - v0)
            if key == "weight":
                t.weight = v
            elif (t.params or {}).get(key) != v:
                t.params = {**t.params, key: v}
        if "weight" in spec:
            out[f"w/{name}"] = torch.tensor(float(t.weight))
    return out

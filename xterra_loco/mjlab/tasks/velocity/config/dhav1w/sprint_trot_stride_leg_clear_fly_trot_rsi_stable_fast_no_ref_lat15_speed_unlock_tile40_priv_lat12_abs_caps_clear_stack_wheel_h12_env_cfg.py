"""...Tile40PrivLat12AbsCapsClearStackWheel: the Clear env with the judge's obstacles, a stacked-disturbance
curriculum, wheel drive headroom and one-sided forward tracking. The common base of stage M.25
(MOE_IMPLEMENTATION_REPORT.md): ``ClearStackWheel`` (this env: the control), ``...Gap`` (clearance),
``...Speed`` (leg propulsion) and ``...GapSpeed`` (both) all resume ``model_6800`` of the Clear run (85/93,
5 self-collision runs, 19.36 s flat dash; REPORT_stage_analysis.md 4.1).

Four changes, each in its own ``apply_*`` so the stages built on this env reuse them unchanged:

* **Terrain** (:func:`apply_judge_terrain`). The sweep's ``uneven`` track has potholes (deck gaps 0.25-0.50 x
  0.40-1.00 m, 50-100 % of the bump height deep) and its ``bars`` are 5 cm thin, full-width, every 2 m;
  training had neither. ``uneven`` becomes :class:`HfPerlinPotholeTerrainCfg` (the same Perlin bumps on a
  deck with pits up to ``POTHOLE_DEPTH`` 12 cm, 0.1 m grid) and a ``bars`` column is added
  (:class:`BoxBarRingsTerrainCfg`, concentric rings 3-15 cm tall, 1.5-3 m apart). ``bars`` gets the
  per-terrain cap, and every reward-parameter list or gain table that names ``blocks`` names ``bars`` too.
* **Stacked disturbances** (:func:`apply_stack`). :func:`.mdp.curriculums.stack_levels`: ``STACK_ENV_FRAC``
  of the envs on ``STACK_TERRAINS`` run an episode with the whole judge stack at once (payload on the COM
  corner, full pushes every 2-4 s, friction 0.3-1.0, 20-25 ms latency) at an intensity that rises only while
  those episodes finish without a fall or a self-contact. Training latency otherwise tops out at 15 ms
  against the sweep's 20 ms; dropping latency was the one factor that delayed the clear_6800 fall in the
  stack re-run (12.5). Stack episodes do not move the terrain rows or the column caps.
* **Wheel drive headroom** (:func:`apply_wheel_headroom`). The judges: a wheel asked for more speed at its top
  speed demands torque the motor cannot give and derates; keep the wheels at 40-41 rad/s and take the rest
  of the speed from the legs. The policy now asks ~65 rad/s (raw action p50 13 against the 45 clip, clipped
  98 % of steps, torque-saturated 98.7 %; 12.2) and the wheels run above 40 rad/s more than half the time. At
  38 rad/s a wheel has ~0.7 N.m left after its own damping and friction (~8 N of thrust): near the top speed it
  pushes nothing. Four costs, ramped in over ``RAMP_ITERS`` updates: the asked target past
  ``WHEEL_TARGET_LIMIT`` 39 rad/s (raw action); the wheel speed in the band ``WHEEL_SPEED_SOFT`` 37 ->
  ``WHEEL_SPEED_LIMIT`` 40 rad/s, ground or air, with the largest weight (:func:`.rewards.wheel_speed_band`);
  a stance wheel above 32-38 rad/s that gives no net drive torque (:func:`.rewards.wheel_idle_spin`); and
  torque past 85 % of the motor curve above 30-38 rad/s. The deploy clip (45) is not changed.
* **Forward tracking** (:func:`apply_tracking`). ``directional_progress`` stops paying 5 % beyond the
  command (``cmd_cap_factor`` 1.05 -> 1.0); new one-sided costs on overshoot up to 4-5 m/s commands and on
  shortfall above 3.5-5 m/s commands (12.4: 4.30 / 4.78 m/s held on 4.2 / 4.6; 5.0-5.5 on 6.0).

Rewards, observations, commands, the other events and curricula, the RL config and the deploy contract are
Clear's: the network is unchanged, so ``model_6800`` resumes strictly.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_WHEEL_ACTION_SCALE
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.terrains import BoxBarRingsTerrainCfg, HfPerlinPotholeTerrainCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)

# ---------------------------------------------------------------- terrain
TERRAIN_PROPORTIONS = {  # was flat 0.30, rough / obstacles / blocks / uneven 0.15, drop 0.10
    "flat": 0.27, "random_rough": 0.13, "obstacles": 0.13, "blocks": 0.13, "drop": 0.09, "uneven": 0.13,
    "bars": 0.12,
}
POTHOLE_DEPTH = (0.0, 0.12)  # [m] deck height (deepest pit) at row 0 and the last row
POTHOLE_RES = 0.1  # [m] grid of the pothole column (pit walls one cell wide)
BARS_CAP = (2.0, 5.5)  # [m/s] start, ceiling of the bars column's speed cap (as blocks)

# ---------------------------------------------------------------- stack
STACK_TERRAINS = ("bars", "uneven", "blocks", "obstacles")
STACK_ENV_FRAC = 0.3  # share of the envs on those columns in a stack episode
STACK_START = 0.3  # first intensity (1.0 = the sweep's stack)
STACK_FRICTION = (0.3, 1.0)
STACK_LAG = (4, 5)  # [physics steps of 5 ms]

# ---------------------------------------------------------------- wheel headroom
WHEEL_TARGET_LIMIT = 39.0  # [rad/s] asked wheel target (steady wheel speed ~36 with no load)
WHEEL_SPEED_SOFT, WHEEL_SPEED_LIMIT = 37.0, 40.0  # [rad/s] the speed band: 0 at 37, 1 at 40
WHEEL_COMMAND_WEIGHT = -1.0  # x (excess / 4.5 rad/s); the policy's 65 rad/s costs 5.8 per second
WHEEL_BAND_WEIGHT = -4.0  # x ((|w| - 37) / 3)^2, the largest of the wheel costs
WHEEL_IDLE_WEIGHT = -2.0  # stance wheel above 32-38 rad/s with < 2 N.m of net drive
WHEEL_TORQUE_WEIGHT = -2.0  # x ((use - 0.85) / 0.15)^2 above 30-38 rad/s
WHEEL_TERMS = ("wheel_command_excess", "wheel_speed_band", "wheel_idle_spin", "wheel_torque_at_speed")
RAMP_ITERS, STEPS_PER_ITER = 300, 24

# ---------------------------------------------------------------- tracking
PROGRESS_CAP_FACTOR = 1.0  # was 1.05
OVERSHOOT_WEIGHT = -3.0  # per m/s above the command (dead zone 0.05)
SHORTFALL_WEIGHT = -1.0  # per m/s below a high command (dead zone 0.1)


def _add_bars(value):
    """``value`` with ``bars`` added wherever ``blocks`` is: a tuple of terrain names or a gain table."""
    if isinstance(value, dict) and "blocks" in value and "bars" not in value:
        return {**value, "bars": value["blocks"]}
    if isinstance(value, tuple) and "blocks" in value and "bars" not in value:
        return (*value, "bars")
    return value


def apply_judge_terrain(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Potholes in ``uneven`` and a ``bars`` column (play keeps the terrain grid, so it gets both)."""
    # A copy: a generator config shared with the parent's tasks must not change under them.
    gen = cfg.scene.terrain.terrain_generator = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    sub = gen.sub_terrains
    assert set(sub) == set(TERRAIN_PROPORTIONS) - {"bars"}, sorted(sub)
    old = sub["uneven"]
    sub["uneven"] = HfPerlinPotholeTerrainCfg(
        proportion=old.proportion, size=old.size, height_range=old.height_range, octaves=old.octaves,
        persistence=old.persistence, lacunarity=old.lacunarity, scale=old.scale,
        horizontal_scale=POTHOLE_RES, resolution=POTHOLE_RES, pothole_depth_range=POTHOLE_DEPTH,
    )
    sub["bars"] = BoxBarRingsTerrainCfg(proportion=0.0, size=gen.size)
    for name, p in TERRAIN_PROPORTIONS.items():
        sub[name].proportion = p

    for r in cfg.rewards.values():
        if r.params:
            r.params = {k: _add_bars(v) for k, v in r.params.items()}
    twist = cfg.commands["twist"]
    twist.terrain_speed_caps = {**twist.terrain_speed_caps, "bars": BARS_CAP[0]}
    if play:
        return cfg
    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {**caps.params, "caps": {**caps.params["caps"], "bars": BARS_CAP}}
    return cfg


def _present(cfg: ManagerBasedRlEnvCfg, names: tuple[str, ...]) -> tuple[str, ...]:
    """``names`` that are columns of ``cfg``'s terrain (Clear alone has no ``bars``)."""
    return tuple(n for n in names if n in cfg.scene.terrain.terrain_generator.sub_terrains)


def apply_stack(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """The stacked-disturbance curriculum and the reset events' stack hooks. On an env without the ``bars``
    column (the ``only_stack`` stage) it runs on the stack columns that exist."""
    ev = cfg.events
    if "payload" in ev:  # play configs drop the disturbance events
        ev["payload"].params["stack"] = True
        ev["push_force"].params["stack"] = True
        ev["foot_friction"].params["stack_range"] = STACK_FRICTION
        ev["friction_change"].params["stack_range"] = STACK_FRICTION
    ev["actuator_latency"].params["stack_lag"] = STACK_LAG
    if play:  # no curriculum: no stack episodes
        return cfg
    C = cfg.curriculum
    C["terrain_levels"].params = {**C["terrain_levels"].params, "exclude_stack": True}
    C["terrain_speed_caps"].params = {**C["terrain_speed_caps"].params, "exclude_stack": True}
    assert "stack_levels" not in C
    C["stack_levels"] = CurriculumTermCfg(  # last: the terms above read the ending episode's flag
        func=xc.stack_levels,
        params={"terrains": _present(cfg, STACK_TERRAINS), "env_frac": STACK_ENV_FRAC, "start": STACK_START},
    )
    return cfg


def _wheels() -> SceneEntityCfg:
    """The four wheel joints in contact-sensor order (FL, FR, RL, RR), resolved by the reward manager."""
    return SceneEntityCfg("robot", joint_names=tuple(f"{l}_wheel_joint" for l in ("FL", "FR", "RL", "RR")), preserve_order=True)


def apply_wheel_headroom(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Costs on asked wheel target, wheel speed and wheel torque at top speed, ramped in."""
    R = cfg.rewards
    scale = float(next(iter(DHAV1W_WHEEL_ACTION_SCALE.values())))
    R["wheel_command_excess"] = RewardTermCfg(
        func=xr.wheel_command_excess, weight=WHEEL_COMMAND_WEIGHT,
        params={"target_limit": WHEEL_TARGET_LIMIT, "action_scale": scale},
    )
    R["wheel_speed_band"] = RewardTermCfg(
        func=xr.wheel_speed_band, weight=WHEEL_BAND_WEIGHT,
        params={"speed_soft": WHEEL_SPEED_SOFT, "speed_limit": WHEEL_SPEED_LIMIT, "asset_cfg": _wheels()},
    )
    R["wheel_idle_spin"] = RewardTermCfg(
        func=xr.wheel_idle_spin, weight=WHEEL_IDLE_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "asset_cfg": _wheels()},
    )
    R["wheel_torque_at_speed"] = RewardTermCfg(
        func=xr.wheel_torque_at_speed, weight=WHEEL_TORQUE_WEIGHT, params={"asset_cfg": _wheels()},
    )
    if play:
        return cfg
    cfg.curriculum["wheel_headroom_ramp"] = CurriculumTermCfg(
        func=xc.reward_weight_ramp,
        params={"terms": WHEEL_TERMS, "ramp_steps": RAMP_ITERS * STEPS_PER_ITER},
    )
    return cfg


def apply_tracking(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """No pay beyond the command, and one-sided costs on low-speed overshoot and high-speed shortfall."""
    R = cfg.rewards
    R["directional_progress"].params["cmd_cap_factor"] = PROGRESS_CAP_FACTOR
    R["track_lin_vel_x_overshoot"] = RewardTermCfg(
        func=xr.track_lin_vel_x_overshoot, weight=OVERSHOOT_WEIGHT, params={"command_name": "twist"},
    )
    R["track_lin_vel_x_shortfall"] = RewardTermCfg(
        func=xr.track_lin_vel_x_shortfall, weight=SHORTFALL_WEIGHT, params={"command_name": "twist"},
    )
    return cfg


def apply_clear_stack_wheel(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """All four changes (the stages built on this env call this on the Clear env)."""
    cfg = apply_judge_terrain(cfg, play)
    cfg = apply_stack(cfg, play)
    cfg = apply_wheel_headroom(cfg, play)
    cfg = apply_tracking(cfg)
    if not play:  # the stack curriculum reads the ending episodes before anything is redrawn: keep it last
        C = cfg.curriculum
        C["stack_levels"] = C.pop("stack_levels")
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_clear_stack_wheel(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(
            play=play
        ),
        play,
    )

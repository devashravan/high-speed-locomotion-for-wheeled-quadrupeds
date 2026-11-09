"""The 6 m/s V2Cont env plus a sprint lane and leg-propulsion rewards.

Why: the M3bEstV2ContS6 run (``m3bestv2conts6_scratch_s42``, model_4999)
levels off at ~3.2 m/s in sim2sim for every command from 3.3 to 4.0 m/s, with
the legs doing <= 8 % of the positive work and no wheel ever near 45 rad/s.
Near its rolling limit a wheel has almost no torque left (14 N m x (1 - w/45)
minus damping and frictionloss: ~1 N m net at 37 rad/s), so rolling tops out
at ~3.2-3.4 m/s and the rest has to come from the legs. The speed exam cannot
take the cap there: it promotes only on tracking AT the cap, which rolling
cannot do past ~3.4 m/s, so the cap sat at 3.9 (at-cap |err| 0.47 m/s,
between the 0.39 promote and 0.585 demote bars) from iteration ~2000 and the
policy never saw a 4.5-6 m/s command.

This is soumil_old's Phase3 Stage 5 + 5b (commits 410a0d1, a282371), which
took the same robot in the same sim2sim from rolling at ~3.6 m/s to
4.55-4.65 m/s steady at a 5 m/s command (``runs/p3_s5b/model_9799``):

1. Sprint lane (``twist.rel_sprint_envs``): 70 % of the eligible envs on the
   flat and rough columns (non-standing, non-heading) are commanded straight
   ahead at U(3.5, 6) m/s whatever the cap. They never certify, so the speed
   exam keeps judging the rest of the fleet as before. Rough is capped at
   4.5 m/s (``terrain_speed_caps``).
2. Speed pays directly: ``sprint_speed`` (+1 per m/s above 3.0 on commands
   >= 3.5), and clock-free shaping of the two halves of a stride:
   ``stance_retraction`` (+0.5, body outruns the stance axles; pure rolling
   scores 0) and ``wheel_air_time`` (+0.3, swing), plus ``bound_gait``
   (+0.25) and ``wheel_overspeed`` (-0.005 per rad/s over 44).
3. What charges a stride fades with the COMMANDED speed, gate
   g = clip((|vx_cmd| - 3.2) / 1.0, 0, 1): joint_pos_penalty x(1 - 0.9 g),
   wheel_air_dwell and wheel_contact_cycles x(1 - g), lin_vel_z x(1 - 0.9 g),
   ang_vel_xy x(1 - 0.8 g), flat_orientation / base_height / action_rate /
   smoothness x(1 - 0.5 g), energy_eff x(1 - g) (AER, Liang et al. ICRA 2025:
   a strong energy term collapses top speed). Below 3.2 m/s nothing changes.
4. The wheel contact of dhav1w.xml (condim 6, friction 0.8/0.02/0.01), which
   sim2sim and xTerra's evaluator simulate (``xml_wheel_contact_env_cfg``):
   the S6 run lost ~0.2 m/s between training (3.43) and sim2sim (3.2).

Not taken from Stage 5b: its terrain mix (flat 0.30, rough 0.20, slopes 0.05
each). A resume restores every env's terrain column from the checkpoint
(``TerrainCurriculumMixin``), so new proportions would be ignored; the flat
and rough columns already hold 40 % of the envs.

Only env terms change (no observation, action or network change), so a
M3bEstV2ContS6 checkpoint resumes onto it. Play mode keeps the 6 m/s play
range and no sprint lane.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .speed6_env_cfg import X_MAX, dhav1w_speed6_env_cfg
from .xml_wheel_contact_env_cfg import apply_xml_wheel_contact

SPRINT_RANGE = (3.5, 6.0)
SPRINT_FRAC = 0.7
SPRINT_TERRAINS = ("flat", "random_rough")
ROUGH_SPEED_CAP = 4.5
SPEED_V0, SPEED_V1 = 3.2, 4.2  # speed gate: 0 at this commanded |vx|, 1 from the next
_LEGS = ("FL", "FR", "RL", "RR")

# term -> fraction of it removed at full gate (wrapped in rewards.speed_relaxed)
SPEED_RELAXED = {
    "lin_vel_z": 0.9,
    "ang_vel_xy": 0.8,
    "flat_orientation": 0.5,
    "base_height": 0.5,
    "action_rate": 0.5,
    "smoothness": 0.5,
    "energy_eff": 1.0,
}


def _speed_relax(R: dict, name: str, relax: float) -> None:
    """Wrap ``R[name]`` in :func:`xr.speed_relaxed` so it fades by ``relax`` with
    the commanded speed. Params stay at the top level (the manager resolves
    SceneEntityCfg values there)."""
    t = R[name]
    assert "_inner" not in t.params, f"{name} is already speed-relaxed"
    t.params = {
        "_inner": f"{t.func.__module__}.{t.func.__qualname__}",
        "_cmd": "twist", "_v0": SPEED_V0, "_v1": SPEED_V1, "_relax": relax,
        **t.params,
    }
    t.func = xr.speed_relaxed


def apply_sprint(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
    """Sprint lane, speed rewards and speed-gated stride penalties (1-3 above)."""
    if not play:
        twist = cfg.commands["twist"]
        twist.rel_sprint_envs = SPRINT_FRAC
        twist.sprint_range = SPRINT_RANGE
        twist.sprint_terrains = SPRINT_TERRAINS
        twist.terrain_speed_caps = {**twist.terrain_speed_caps, "random_rough": ROUGH_SPEED_CAP}

    R = cfg.rewards
    gate = {"speed_v0": SPEED_V0, "speed_v1": SPEED_V1}
    R["joint_pos_penalty"].params = {**R["joint_pos_penalty"].params, "speed_relax": 0.9, **gate}
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        R[name].params = {**R[name].params, "command_name": "twist", "speed_relax": 1.0, **gate}
    for name, relax in SPEED_RELAXED.items():
        _speed_relax(R, name, relax)

    contact = {"sensor_name": "wheels_ground_contact", "command_name": "twist",
               "v0": SPEED_V0, "v1": SPEED_V1}
    R["sprint_speed"] = RewardTermCfg(
        func=xr.sprint_speed, weight=1.0,
        params={"command_name": "twist", "cmd_min": SPRINT_RANGE[0], "v_floor": 3.0,
                "v_ceiling": X_MAX},
    )
    R["stance_retraction"] = RewardTermCfg(
        func=xr.stance_retraction, weight=0.5,
        params={**contact, "max_rate": 2.0,
                "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)},
    )
    R["wheel_air_time"] = RewardTermCfg(
        func=xr.wheel_air_time, weight=0.3, params={**contact, "max_air": 0.25},
    )
    R["bound_gait"] = RewardTermCfg(func=xr.bound_gait, weight=0.25, params=dict(contact))
    R["wheel_overspeed"] = RewardTermCfg(
        func=xr.wheel_overspeed, weight=-0.005,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in _LEGS),
                preserve_order=True,
            ),
            "limit": 44.0,
        },
    )
    return cfg


def dhav1w_sprint_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """V2Cont at 6 m/s + sprint lane + speed rewards, on the XML wheel contact."""
    return apply_xml_wheel_contact(apply_sprint(dhav1w_speed6_env_cfg(play=play), play))

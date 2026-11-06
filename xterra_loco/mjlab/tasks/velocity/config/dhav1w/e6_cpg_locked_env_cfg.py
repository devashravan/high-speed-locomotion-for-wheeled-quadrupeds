"""E6: speed-scheduled, phase-locked CPG with speed-gated swing terms.

Builds on :func:`.e5_cpg_patch_slip_env_cfg.dhav1w_cpg_patch_slip_env_cfg`
(same three CPG rewards and weights) plus E6c's probe lane. What changes vs E5:

- Gait from the commanded speed (``speed_scheduled``): drive (C = 1, all
  wheels stance) below ``V_DRIVE`` = 3.4 m/s, the unloaded rolling limit;
  trot above it, frequency rising / duty falling up to 6 m/s.
- Phase lock: the trot clock is pulled toward the robot's own wheel
  touchdowns and liftoffs (``wheels_ground_contact``), so the swing windows
  follow the stride the robot takes instead of a hidden random clock.
- Swing clearance and swing contact force are scaled by a ramp on the
  commanded |vx|: 0 below 3.4, full at 3.7 m/s. Rolling below the wheel
  ceiling is never charged; neither term ever penalises lifting a leg.
- Stance slip uses the real contact point and normal (new
  ``wheels_contact_point`` sensor) instead of the wheel bottom, so on a step
  riser the slip is measured where the wheel actually touches.

Critic stays 418 (same ``cpg_contact`` term), so E5/E2+ checkpoints warm
start directly and 414 donors are widened by ``Dhav1wCpgRunner``.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .e2_cpg_critic_env_cfg import CPG_COMMAND
from .e5_cpg_patch_slip_env_cfg import dhav1w_cpg_patch_slip_env_cfg
from .e6c_hs6_probe_env_cfg import apply_probe_lane
from .env_cfgs import LEG_ORDER

V_DRIVE = 3.4
SWING_GATE = (3.4, 3.7)
LOCK_GAIN = 0.3
CONTACT_POINT_SENSOR = "wheels_contact_point"


def dhav1w_cpg_locked_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_cpg_patch_slip_env_cfg(play=play)

    cpg_cmd = cfg.commands[CPG_COMMAND]
    cpg_cmd.gait_mode = "speed_scheduled"
    cpg_cmd.v_drive = V_DRIVE
    cpg_cmd.lock_sensor_name = "wheels_ground_contact"
    cpg_cmd.lock_gain = LOCK_GAIN

    for name in ("cpg_swing_clearance", "cpg_swing_contact_force"):
        cfg.rewards[name].params = {**cfg.rewards[name].params, "speed_gate": SWING_GATE}

    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name=CONTACT_POINT_SENSOR,
            primary=ContactMatch(
                mode="geom",
                pattern=tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER),
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "pos", "normal"),
            reduce="maxforce",
            num_slots=1,
        ),
    )
    slip = cfg.rewards["cpg_stance_patch_slip"]
    slip.params = {**slip.params, "contact_point_sensor_name": CONTACT_POINT_SENSOR}

    if not play:
        apply_probe_lane(cfg)
    return cfg

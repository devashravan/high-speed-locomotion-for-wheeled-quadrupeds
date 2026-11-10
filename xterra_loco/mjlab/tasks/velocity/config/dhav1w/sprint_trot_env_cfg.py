"""SprintTurn with a diagonal trot instead of a bound, and stability restored at speed.

Why (sprint-turn run ``m3bestv2conts6_sprintturnxml``, model_12900, sim2sim):
fast and no falls (100 m in 21.2 s, 4.97 m/s at a 5.0 command), but above
4 m/s it BOUNDS: airborne 24-39 % of the time, each wheel down only 17-24 %,
CoT 0.58-0.64 (0.42-0.46 rolling at 3.0-3.5). With its wheels in the air it
cannot resist yaw or roll: one bump or step turns it 20-27 deg (52 deg on the
mixed course with 10 kg) and it drives on in the new direction (strip kept
27-47 % on 10 cm bumps and steps), pitch reaches 25 deg on steps, and yaw RMS
at speed is 0.41-0.56 rad/s. The sprint stage paid for exactly this:
``bound_gait`` (front and rear pairs in phase, flight free) and
``wheel_air_time``, with the flight and bounce penalties faded out at speed.

1. Gait: ``bound_gait`` and ``wheel_air_time`` removed; ``trot_gait`` (+0.5,
   diagonal pairs FL-RR / FR-RL alternating, speed-gated like the bound term)
   and ``flight_penalty`` (-1.0 per wheel up beyond two, at any speed). A trot
   keeps two opposite corners on the ground; ``stance_retraction`` still pays
   the legs for pushing during stance.
2. Flight and bounce charged again at speed: ``wheel_air_dwell`` and
   ``wheel_contact_cycles`` fade by half (was fully), ``lin_vel_z`` by half
   (was 90 %).
3. Roll and pitch stability at every speed: ``flat_orientation`` and
   ``ang_vel_xy`` no longer fade.
4. Heading: ``heading_hold`` -0.5 -> -2.0, and the ``obstacles`` column joins
   the sprint lane (capped at 4.0 m/s) so impacts are trained at speed.
5. CoT: ``energy_eff`` fades by half at speed (was fully).
6. Pushes 150-300 N (was 150-250): margin over the 250 N test.

Only env terms change (no observation, action or network change), so a
sprint-turn checkpoint resumes onto it. The trot may top out below the bound's
5 m/s: two legs push at a time instead of four.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_env_cfg import SPEED_V0, SPEED_V1
from .sprint_turn_env_cfg import dhav1w_sprint_turn_env_cfg

REMOVED = ("bound_gait", "wheel_air_time")
TROT_WEIGHT = 0.5
FLIGHT_WEIGHT = -1.0
# speed_relaxed term -> fraction removed at full gate (sprint_env_cfg had
# lin_vel_z 0.9, ang_vel_xy 0.8, flat_orientation 0.5, energy_eff 1.0)
RELAX = {"lin_vel_z": 0.5, "ang_vel_xy": 0.0, "flat_orientation": 0.0, "energy_eff": 0.5}
FLIGHT_RELAX = 0.5  # wheel_air_dwell / wheel_contact_cycles (was 1.0)
HEADING_HOLD_WEIGHT = -2.0
OBSTACLE_SPRINT_CAP = 4.0
PUSH_FORCE = (150.0, 300.0)


def dhav1w_sprint_trot_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTurn with trot guidance, a flight penalty and stability terms kept at speed."""
    cfg = dhav1w_sprint_turn_env_cfg(play=play)
    R = cfg.rewards
    for name in REMOVED:
        R.pop(name)
    contact = {"sensor_name": "wheels_ground_contact"}
    R["trot_gait"] = RewardTermCfg(
        func=xr.trot_gait, weight=TROT_WEIGHT,
        params={**contact, "command_name": "twist", "v0": SPEED_V0, "v1": SPEED_V1},
    )
    R["flight_penalty"] = RewardTermCfg(
        func=xr.flight_penalty, weight=FLIGHT_WEIGHT, params={**contact, "max_air_wheels": 2},
    )
    for name, relax in RELAX.items():
        R[name].params = {**R[name].params, "_relax": relax}
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        R[name].params = {**R[name].params, "speed_relax": FLIGHT_RELAX}
    R["heading_hold"].weight = HEADING_HOLD_WEIGHT

    if not play:
        twist = cfg.commands["twist"]
        twist.sprint_terrains = (*twist.sprint_terrains, "obstacles")
        twist.terrain_speed_caps = {**twist.terrain_speed_caps, "obstacles": OBSTACLE_SPRINT_CAP}
    push = cfg.events.get("push_force")
    if push is not None:
        push.params = {**push.params, "force_magnitude": PUSH_FORCE}
    return cfg

"""dhav1w ``highspeed_stride3_gait_sprint10_robust5`` envs (Robust5 E / Y / EY /
EYS): Robust3 (NOT Robust4) plus fixes for the three failure types left in
Deva's sweep. Warm start Robust3 ``model_1499`` (75/93 at 7.5 m/s, one in-spec
fall). Reasons: repo ``docs/doc.md`` section 58, project doc
``claude/two-day-robust-plan.md``.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust5<X>-Dhav1w-Phase3``,
X in {E, Y, EY, EYS} (teacher anchor, ``highspeed_stride3_gait_sprint10_robust_rl_cfg.py``).
Builds on :func:`.highspeed_stride3_gait_sprint10_robust3_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg`.
Robust4's changes (payload lane at full severity, 50 % straight dashes,
line_drift -2) are NOT included: they doubled every lane's fall share and
fixed nothing. Motor constants, kp / kd, action scales, joint limits, actor
observations, the network and the deploy contract are untouched, so
``--warm_start`` loads strictly.

E. TERRAIN AT SPEED (in-spec falls on 10 cm steps / blocks / bars / mixed
   at the deploy limit, on 7 of 10 Robust4 checkpoints). Feature columns get
   more envs: flat 0.62 -> 0.50, obstacles / curbs / curbs_inv 0.08 -> 0.12
   each (random_rough 0.14 kept). The curbs' reward-side cap starts at 5 m/s
   instead of 3 (Robust4: it never left 3, so a curb at speed was never paid).
Y. YAW BIAS UNDER LOAD (C: a steady ~0.2 rad/s yaw rate from the gallop onset
   with 10 kg at y +-7 cm; with the line-hold driver commanding -1 rad/s the
   robot still turned +0.1: it never learned to steer while loaded, because
   the turn lane carries no payload and the payload lane drives straight).
   - new ``yaw_rate_bias`` (-5.0): linear |EMA 0.5 s| of the yaw-rate error
     on straight commands (all lanes);
   - the payload lane also turns, on 40 % of its dash segments (the rest stay
     straight); ``track_yaw_run`` x3 there as on the turn lane.
S. LEG-TO-LEG CONTACT ENDS THE EPISODE (wheel brushes FL-RL / FR-RR in the
   sweep). The training ``self_contact`` sensor only matches legs against
   the trunk, so leg-to-leg contacts were never charged. Three sensors that
   together cover all six leg pairs, and a termination on each (same rule
   as ``self_contact``: force > 1 N in any substep).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt

from .highspeed_stride3_gait_sprint10_robust_env_cfg import PAYLOAD, TURN
from .highspeed_stride3_gait_sprint10_robust3_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg

# E
_TERRAIN_OLD = {"flat": 0.62, "random_rough": 0.14, "obstacles": 0.08, "curbs": 0.08, "curbs_inv": 0.08}
_TERRAIN = {"flat": 0.50, "random_rough": 0.14, "obstacles": 0.12, "curbs": 0.12, "curbs_inv": 0.12}
_CURBS = ("curbs", "curbs_inv")
_CURB_CAP_OLD, _CURB_CAP = (3.0, 9.0), (5.0, 9.0)
# Y
_YAW_BIAS_WEIGHT = -5.0
_YAW_BIAS_PARAMS = {"command_name": "twist", "tau_s": 0.5, "wz_max": 0.05, "v_min": 0.5, "max_err": 1.0}
_PAYLOAD_TURN_PROB = 0.4
# S
# mjlab allows one secondary subtree per sensor: three sensors cover all six
# leg pairs (FL-RL, FR-RL, RR-RL / FL-RR, FR-RR / FL-FR).
_LEG_PAIRS = {
    "leg_contact_rl": (("FL_hip_link", "FR_hip_link", "RR_hip_link"), "RL_hip_link"),
    "leg_contact_rr": (("FL_hip_link", "FR_hip_link"), "RR_hip_link"),
    "leg_contact_fr": (("FL_hip_link",), "FR_hip_link"),
}
_LEG_CONTACT_HISTORY = 4                     # = decimation, as self_contact
_LEG_CONTACT_FORCE = 1.0                     # [N], as self_contact


def _robust5_env_cfg(play: bool, terrain: bool, yaw: bool, legs: bool) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(play=play)

    # ================= E: terrain proportions =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if terrain and gen is not None:
        assert {k: round(v.proportion, 4) for k, v in gen.sub_terrains.items()} == _TERRAIN_OLD, \
            {k: v.proportion for k, v in gen.sub_terrains.items()}
        for name, p in _TERRAIN.items():
            gen.sub_terrains[name].proportion = p

    # ================= S: leg-to-leg contact sensors (scene: also in play) =================
    if legs:
        sensors = list(cfg.scene.sensors)
        names = [s.name for s in sensors]
        for name, (prim, sec) in _LEG_PAIRS.items():
            assert name not in names, names
            sensors.append(ContactSensorCfg(
                name=name,
                primary=ContactMatch(mode="subtree", entity="robot", pattern=prim),
                secondary=ContactMatch(mode="subtree", entity="robot", pattern=sec),
                fields=("found", "force"),
                reduce="netforce",
                num_slots=1,
                history_length=_LEG_CONTACT_HISTORY,
            ))
        cfg.scene.sensors = tuple(sensors)

    if play:
        return cfg
    R = cfg.rewards

    # ================= E: curbs paid at speed =================
    if terrain:
        tgt = cfg.commands["twist_target"]
        for c in _CURBS:
            assert tuple(tgt.caps[c]) == _CURB_CAP_OLD, tgt.caps
        tgt.caps = {**tgt.caps, **{c: _CURB_CAP for c in _CURBS}}

    # ================= Y: yaw bias, steering under load =================
    if yaw:
        assert "yaw_rate_bias" not in R
        R["yaw_rate_bias"] = RewardTermCfg(func=xr.yaw_rate_bias, weight=_YAW_BIAS_WEIGHT,
                                           params=dict(_YAW_BIAS_PARAMS))
        tw = cfg.commands["twist"]
        assert tuple(tw.turn_lanes) == (TURN,) and not tw.turn_lane_prob, (tw.turn_lanes, tw.turn_lane_prob)
        tw.turn_lanes = (TURN, PAYLOAD)
        tw.turn_lane_prob = {PAYLOAD: _PAYLOAD_TURN_PROB}
        ty = R["track_yaw_run"]
        assert tuple(ty.params["_llanes"]) == (TURN,), ty.params["_llanes"]
        ty.params = {**ty.params, "_llanes": (TURN, PAYLOAD)}

    # ================= S: leg-to-leg contact ends the episode =================
    if legs:
        assert "self_contact" in cfg.terminations
        for name in _LEG_PAIRS:
            cfg.terminations[name] = TerminationTermCfg(
                func=xt.self_contact, params={"sensor_name": name, "force_threshold": _LEG_CONTACT_FORCE})
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_robust5e_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _robust5_env_cfg(play, terrain=True, yaw=False, legs=False)


def dhav1w_highspeed_stride3_gait_sprint10_robust5y_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _robust5_env_cfg(play, terrain=False, yaw=True, legs=False)


def dhav1w_highspeed_stride3_gait_sprint10_robust5ey_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _robust5_env_cfg(play, terrain=True, yaw=True, legs=False)


def dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _robust5_env_cfg(play, terrain=True, yaw=True, legs=True)

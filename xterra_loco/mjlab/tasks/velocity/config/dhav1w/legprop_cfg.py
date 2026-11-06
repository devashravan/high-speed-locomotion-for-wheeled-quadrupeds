"""Opt-in leg-propulsion study, run 0 (``-V2-LegProp`` tasks): baseline + logging.

Starts from V2-Mid ``model_1200`` (best on the obstacle course, most robust to
latency / noise; same top speed as later models, ~3.0 m/s = the wheel limit,
no leg use). Applied on top of V2-Mid (``apply_mid``), NOT Mid2: Mid2's hip
penalty -0.5 came with weaker block crossing. Obs, actions and network are
unchanged, so V2-Mid checkpoints RESUME here.

L1  ``off_direction`` stays at V2-Mid's -0.5. A first run at -1.0 (Mid2's
    heading fix) lost terrain levels on every column (mean 12.50 -> 11.74,
    blocks -1.2 in 460 iterations), raised action noise (0.68 -> 0.73) and its
    checkpoints fell on the 3.0 m/s course (stairs, drop) that 1200 finishes:
    the penalty also charges the sideways motion needed on obstacles. With
    -0.5 this task is V2-Mid + logging, i.e. also the V2-Mid control run.
    1200's straight-dash heading drift is left for a separate, flat-only fix.
L2  Speed cap SET once to 3.0 m/s (``cap_override``; fires only if the
    checkpoint's lineage never applied an override, which holds for 1200, whose
    own cap is also 3.0). From there it rises only through the unchanged V2
    exam (+0.25 on track >= 0.8, falls <= 5 %, |err| < 0.35). At-cap commands
    then span 2.7-3.0 m/s, so the 2.8 m/s high-speed gate still sees many
    steps. (A first try at 3.5 made the policy noisier, eroded block climbing
    and produced occasional non-finite physics states.)
L3  No reward changes. Log-only gait / propulsion metrics
    (``mdp/gait_metrics.py``), over all steps and over high-speed steps
    (forward command >= ``HS_V_MIN``): contact thrust (+, -, net), wheel power,
    leg power under load / without load, body-minus-wheel speed, loaded leg
    stroke, diagonal sync, contact fraction, touchdowns and swing time, plus
    ``two_plus_airborne``. They pick and size the propulsion reward of run 1.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import gait_metrics as gm
from xterra_loco.mjlab.tasks.velocity.mdp import step_metrics as sm

OFF_DIRECTION_WEIGHT = -0.5  # = V2-Mid (the -1.0 try eroded climbing)
CAP = 3.0
HS_V_MIN = 2.8  # high-speed gate: the wheels saturate from ~2.95 m/s in the evaluator


def _gait_metrics(v_min: float | None, suffix: str) -> dict[str, MetricsTermCfg]:
    def m(func, **params):
        return MetricsTermCfg(func=func, params={**params, "v_min": v_min})

    return {
        f"thrust_pos{suffix}": m(gm.contact_thrust, part="pos"),
        f"thrust_neg{suffix}": m(gm.contact_thrust, part="neg"),
        f"thrust_net{suffix}": m(gm.contact_thrust, part="net"),
        f"wheel_power{suffix}": m(gm.wheel_power),
        f"leg_power_loaded_pos{suffix}": m(gm.leg_power_loaded, part="pos"),
        f"leg_power_loaded_neg{suffix}": m(gm.leg_power_loaded, part="neg"),
        f"leg_power_unloaded_pos{suffix}": m(gm.leg_power_unloaded, part="pos"),
        f"body_minus_wheel{suffix}": m(gm.body_minus_wheel),
        f"leg_stroke_loaded{suffix}": m(gm.leg_stroke_loaded),
        f"trot_pattern{suffix}": m(gm.trot_pattern),
        f"diag_agree{suffix}": m(gm.diag_agree),
        f"contact_frac{suffix}": m(gm.contact_frac),
        f"touchdowns{suffix}": m(gm.touchdowns),
        f"swing_time_td{suffix}": m(gm.swing_time_td),
    }


def apply_legprop(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``cfg`` must already have ``apply_mid`` applied."""
    if play:  # play keeps its fixed commands, no curriculum and no extra logging
        return cfg
    assert "body_lift_when_stalled" in cfg.rewards, "apply_legprop goes on top of apply_mid"
    cfg.rewards["off_direction"].weight = OFF_DIRECTION_WEIGHT

    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "cap_override": CAP}
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-min(CAP, speed.params["reverse_max"]), CAP)

    cfg.metrics = dict(cfg.metrics)
    cfg.metrics["two_plus_airborne"] = MetricsTermCfg(func=sm.two_plus_airborne)
    cfg.metrics["hs_command"] = MetricsTermCfg(func=gm.hs_command, params={"v_min": HS_V_MIN})
    cfg.metrics.update(_gait_metrics(None, ""))
    cfg.metrics.update(_gait_metrics(HS_V_MIN, "_hs"))
    return cfg

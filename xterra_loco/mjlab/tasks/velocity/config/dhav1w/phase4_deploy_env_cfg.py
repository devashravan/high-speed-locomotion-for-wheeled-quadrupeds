"""dhav1w ``phase4_deploy`` envs (Phase4-Deploy / Phase4-DeploySpeed): Track2 trained on BOTH leg
motor laws, with latched any-contact terminations and the PS disturbances; the Speed variant
adds fast commands from update 0. Warm start Track2 ``model_5500``.

Plan agreed in design review (23 Nov, ``<repo>/07_*`` and design review): two arms,
same donor, seed and batch; only S differs. Promote on >= 7.0 m/s held for 3 s from standing on
both leg laws, zero falls / forbidden contacts, in-lane completion on held-out layouts.

Why: Track2 never trained above 6 m/s (its speed cap stayed at 6; dashes follow the cap) and only
on the linear leg law, on which a level-trunk trot runs out of thrust near 7.5 m/s; the judge's
measured dyno curve (21 Nov) gives ~8.5 m/s and real spare thrust at 7 (design review rig).

On top of Track2 (``phase4_track2_env_cfg.py``):
M. MOTOR LAW: hip / thigh / calf use ``MeasuredLegActuatorCfg``; at every reset each env runs the
   linear DC line (official sim) or the measured P50 curve (p 0.5); a quarter run the exact nominal
   motor, the rest a +-3 N.m motor-side offset and braking 0.7-1.0 x plateau (no data: a guess);
   derating (kp x 0.3 within 0.05 rad of a limit) on 25 % of the non-exact envs. Leg actuator
   delay unchanged from Track2 (design review review: 8 steps would add fleet-wide 5-40 ms jitter redrawn
   every substep); 20 / 40 ms latency is an evaluation case. Wheels unchanged.
C. CONTACT: per-substep latched ANY-contact termination on legs vs trunk (``self_contact``), all six
   leg pairs (three new sensors, as Robust5 on ``team evaluator-run``), hip / thigh / calf on the ground
   (``leg_terrain_contact``) and the trunk on the ground (``base_contact``).
P. PAYLOAD: on 10 % of resets exactly 10 kg at one of nine whole-robot COM targets (centre, +-x,
   +-y, four corners, all +14 cm), after Track2's trunk payload event.
S. SPEED (DeploySpeed only): standing dashes on flat at 5.5-7.5 m/s independent of the speed cap
   (Track2 drew 0.85-1.0 x cap = 5.1-6.0), plus 5 % sparse straight sprint probes at 8.0-8.5.
Deployment gains, actuator values in deploy.yaml, action scales, observations and the network are
untouched, so ``--warm_start`` loads strictly.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuatorCfg, measured_leg_law
from xterra_loco.mjlab.tasks.velocity.mdp.contact_terminations import (
    apply_contact_latch,
    apply_ground_contact_latch,
)
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_full_extent_cases

from .phase3_sprint2_rl_cfg import dhav1w_phase3_sprint2_ppo_runner_cfg
from .phase4_track2_env_cfg import dhav1w_phase4_track2_env_cfg

STAGE = 5
LEG_LAW = {"measured_frac": 0.5, "exact_frac": 0.25, "offset_nm": 3.0, "brake_range": (0.7, 1.0),
           "derate_frac": 0.25, "derate_kp": 0.3, "derate_margin": 0.05}
LEG_PAIRS = {                                       # three sensors cover all six leg pairs
    "leg_contact_rl": (("FL_hip_link", "FR_hip_link", "RR_hip_link"), "RL_hip_link"),
    "leg_contact_rr": (("FL_hip_link", "FR_hip_link"), "RR_hip_link"),
    "leg_contact_fr": (("FL_hip_link",), "FR_hip_link"),
}
LATCHED = ("self_contact", *LEG_PAIRS)
PAYLOAD_FULL_FRAC = 0.10
DASH_RANGE = (5.5, 7.5)
PROBE_FRAC, PROBE_RANGE = 0.05, (8.0, 8.5)
MAX_ITERATIONS = 150                                # first comparison point (design review)


def _leg_actuator(a):
    names = tuple(a.target_names_expr)
    if any("calf" in n for n in names):
        gear = 2.0
    elif any("hip" in n or "thigh" in n for n in names):
        gear = 1.0
    else:
        return a
    fields = {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.init}
    return MeasuredLegActuatorCfg(**fields, gear=gear)


def _deploy_env_cfg(play: bool, speed: bool) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase4_track2_env_cfg(play=play, stage=STAGE)

    # ================= M: both leg motor laws =================
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = tuple(_leg_actuator(a) for a in art.actuators)
    assert sum(isinstance(a, MeasuredLegActuatorCfg) for a in acts) == 2, [type(a) for a in acts]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=acts))

    # ================= C: leg-pair sensors, then latch everything =================
    names = {s.name for s in cfg.scene.sensors}
    assert {"self_contact", "leg_terrain_contact", "trunk_ground_touch"} <= names, sorted(names)
    extra = tuple(
        ContactSensorCfg(name=n, primary=ContactMatch(mode="subtree", entity="robot", pattern=prim),
                         secondary=ContactMatch(mode="subtree", entity="robot", pattern=sec),
                         fields=("found", "force"), reduce="netforce", num_slots=1)
        for n, (prim, sec) in LEG_PAIRS.items())
    cfg.scene.sensors = tuple(cfg.scene.sensors) + extra
    apply_contact_latch(cfg, LATCHED)
    apply_ground_contact_latch(cfg)
    assert all(isinstance(cfg.terminations[n], TerminationTermCfg) for n in (*LATCHED, "leg_terrain_contact",
                                                                            "base_contact"))
    if play:
        return cfg

    # ================= M + D: per-env law at every reset (after the motor-strength event) ==========
    assert "leg_motor_law" not in cfg.events
    cfg.events["leg_motor_law"] = EventTermCfg(func=measured_leg_law, mode="reset", params=dict(LEG_LAW))

    # ================= P: explicit full-extent 10 kg cases (after the trunk payload) =================
    assert "base_inertia" in cfg.events
    cfg.events["payload_full_cases"] = EventTermCfg(
        func=payload_full_extent_cases, mode="reset",
        params={"frac": PAYLOAD_FULL_FRAC, "asset_cfg": cfg.events["base_inertia"].params["asset_cfg"]})
    ev = list(cfg.events)
    assert ev.index("payload_full_cases") > ev.index("base_inertia")

    # ================= S: fast commands from update 0 =================
    if speed:
        tw = cfg.commands["twist"]
        assert tw.dash_cap_band > 0.0, tw.dash_cap_band
        tw.dash_cap_band = 0.0                      # dash_range, not the top of the stuck cap
        tw.dash_range = DASH_RANGE
        tw.rel_sprint_envs = PROBE_FRAC
        tw.sprint_range = PROBE_RANGE
        tw.sprint_terrains = ("flat",)
        tw.sprint_turn_frac = 0.0
    return cfg


def dhav1w_phase4_deploy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _deploy_env_cfg(play, speed=False)


def dhav1w_phase4_deploy_speed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _deploy_env_cfg(play, speed=True)


def _runner(name: str):
    cfg = dhav1w_phase3_sprint2_ppo_runner_cfg(stage=STAGE)
    cfg.experiment_name = f"mjlab/dhav1w_{name}"
    cfg.max_iterations = MAX_ITERATIONS
    cfg.save_interval = 50
    return cfg


def dhav1w_phase4_deploy_ppo_runner_cfg():
    return _runner("phase4_deploy")


def dhav1w_phase4_deploy_speed_ppo_runner_cfg():
    return _runner("phase4_deploy_speed")

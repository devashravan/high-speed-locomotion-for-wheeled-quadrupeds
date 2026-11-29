"""dhav1w ``phase4_motor`` envs: the team lead's Track2 ``model_5500`` retrained on both leg motor laws,
second attempt (Claude + Codex, round 9, 23 Nov; ``D:/inter iit/own-fast/CODEX_ROUND9.md``).

The first attempt (``phase4_deploy_env_cfg.py``) made every limb contact end the episode from update 0;
5500's gait still touches (a calf grazing the ground, legs brushing at speed), so the policy learned to
stop using its legs (Deploy: rolled at ~3.2 m/s) or to stop dashing (DeploySpeed: fell, backed off).

Two matched arms, same donor / seed / batch, both with M (both leg motor laws + scatter + braking +
derating, ``measured_leg_law``) and P (exact 10 kg whole-robot COM cases on 10 % of resets):
- ``Phase4-M``    : Track2's own contact handling (self_collision termination at 0 N, -10 reward,
                    -1 load-bearing leg-terrain reward, trunk-ground termination at 1 N).
- ``Phase4-MPen`` : limb contacts become a PENALTY instead of a termination: the leg-trunk termination
                    and the two limb-contact rewards are replaced by -2 per contact group that touched
                    at any physics substep of the policy step (groups: legs vs robot, the six leg pairs
                    in three sensors, hip / thigh / calf on the ground), capped at -4. Falls and the
                    trunk-ground termination stay. Evaluation keeps the full any-contact rules.
Speed stages (registered separately, resume between them): ``""`` = Track2's dashes (top 15 % of the
speed cap, 5.1-6.0 m/s), ``V65`` 5.5-6.5, ``V70`` 6.0-7.0, ``V75`` 6.5-7.5 (flat, independent of the cap).
Advance a stage only after the arm has recovered the donor's speed with clean launches (Codex round 9).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.actuator.measured_leg import measured_leg_law
from xterra_loco.mjlab.tasks.velocity.mdp.contact_terminations import apply_contact_latch
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_full_extent_cases
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_rewards import step_contact_penalty

from .phase3_sprint2_rl_cfg import dhav1w_phase3_sprint2_ppo_runner_cfg
from .phase4_deploy_env_cfg import LEG_LAW, LEG_PAIRS, PAYLOAD_FULL_FRAC, STAGE, _leg_actuator
from .phase4_track2_env_cfg import dhav1w_phase4_track2_env_cfg

PEN_GROUPS = ("self_contact", *LEG_PAIRS, "leg_terrain_contact")
PEN_WEIGHT, PEN_CAP = -2.0, 2.0
DASH_STAGES = {"": None, "V65": (5.5, 6.5), "V70": (6.0, 7.0), "V75": (6.5, 7.5)}
MAX_ITERATIONS = 100


def _motor_env_cfg(play: bool, pen: bool, dash: tuple[float, float] | None) -> ManagerBasedRlEnvCfg:
    import dataclasses

    from mjlab.sensor import ContactMatch, ContactSensorCfg

    cfg = dhav1w_phase4_track2_env_cfg(play=play, stage=STAGE)

    # ================= M: both leg motor laws (scene) =================
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=dataclasses.replace(art, actuators=tuple(_leg_actuator(a) for a in art.actuators)))

    # ================= Pen: per-step contact groups (scene) =================
    if pen:
        cfg.scene.sensors = tuple(cfg.scene.sensors) + tuple(
            ContactSensorCfg(name=n, primary=ContactMatch(mode="subtree", entity="robot", pattern=prim),
                             secondary=ContactMatch(mode="subtree", entity="robot", pattern=sec),
                             fields=("found", "force"), reduce="netforce", num_slots=1)
            for n, (prim, sec) in LEG_PAIRS.items())
        apply_contact_latch(cfg, PEN_GROUPS)
        for n in PEN_GROUPS:                       # latched sensors, but NOT terminations here
            cfg.terminations.pop(n, None)
        cfg.terminations.pop("self_collision")     # Track2's 0 N leg-trunk termination -> penalty
        assert "base_contact" in cfg.terminations and "fell_over" in cfg.terminations

    if play:
        return cfg

    # ================= M: per-env law at every reset =================
    cfg.events["leg_motor_law"] = EventTermCfg(func=measured_leg_law, mode="reset", params=dict(LEG_LAW))

    # ================= P: exact 10 kg whole-robot COM cases =================
    cfg.events["payload_full_cases"] = EventTermCfg(
        func=payload_full_extent_cases, mode="reset",
        params={"frac": PAYLOAD_FULL_FRAC, "asset_cfg": cfg.events["base_inertia"].params["asset_cfg"]})
    ev = list(cfg.events)
    assert ev.index("payload_full_cases") > ev.index("base_inertia")

    # ================= Pen: rewards =================
    if pen:
        for r in ("self_collision", "leg_terrain_contact"):
            cfg.rewards.pop(r)
        cfg.rewards["limb_contact"] = RewardTermCfg(func=step_contact_penalty, weight=PEN_WEIGHT,
                                                    params={"sensor_names": PEN_GROUPS, "cap": PEN_CAP})

    # ================= speed stage =================
    if dash is not None:
        tw = cfg.commands["twist"]
        tw.dash_cap_band = 0.0
        tw.dash_range = dash
    return cfg


def _runner(name: str):
    cfg = dhav1w_phase3_sprint2_ppo_runner_cfg(stage=STAGE)
    cfg.experiment_name = f"mjlab/dhav1w_{name}"
    cfg.max_iterations = MAX_ITERATIONS
    cfg.save_interval = 50
    return cfg


def phase4_motor_tasks():
    """(task suffix, env fn, runner fn) for every arm x speed stage."""
    out = []
    for arm, pen in (("M", False), ("MPen", True)):
        for stage, dash in DASH_STAGES.items():
            suffix = f"{arm}{stage}"

            def env_fn(play: bool = False, _pen=pen, _dash=dash):
                return _motor_env_cfg(play, _pen, _dash)

            def rl_fn(_s=suffix):
                return _runner(f"phase4_{_s.lower()}")

            out.append((suffix, env_fn, rl_fn))
    return out
